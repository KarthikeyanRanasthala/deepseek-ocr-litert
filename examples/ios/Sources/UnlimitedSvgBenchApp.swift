import Foundation
import SwiftUI
import UIKit
import CoreGraphics
import CLiteRTLM

/// Minimal physical-iOS validation app calling Google's official `CLiteRTLM.xcframework`
/// C API directly — zero custom inference SDK or wrapper.
///
/// Supports both interactive taps and headless CLI launches via `xcrun devicectl device process launch`:
///   --backend gpu|cpu --model <filename in Documents> --image <filename in Documents> \
///   --ctx 4096 --repeat 2 [--image-size 2048|1024] [--task svg|ocr] [--prompt <text>] \
///   [--no-residency|--enable-residency] --autorun
@main
struct UnlimitedSvgBenchApp: App {
    @StateObject private var model = BenchState()

    var body: some Scene {
        WindowGroup {
            VStack(alignment: .leading, spacing: 10) {
                Text("Unlimited-SVG · Official CLiteRTLM iOS Bench")
                    .font(.headline)
                HStack {
                    Picker("Backend", selection: $model.backend) {
                        Text("Metal GPU").tag("gpu")
                        Text("CPU 4t").tag("cpu")
                    }
                    .pickerStyle(.segmented)
                    Button(model.running ? "Running..." : "Run") {
                        model.startRun()
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(model.running)
                }
                ScrollView {
                    Text(model.logText)
                        .font(.system(size: 11, design: .monospaced))
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .border(Color.gray.opacity(0.3))
            }
            .padding()
            .onAppear {
                model.handleLaunchArguments()
            }
        }
    }
}

private final class SvgXmlValidator: NSObject, XMLParserDelegate {
    private(set) var rootTag: String?
    private(set) var sawDisallowedDtd = false

    func parser(
        _ parser: XMLParser,
        didStartElement elementName: String,
        namespaceURI: String?,
        qualifiedName qName: String?,
        attributes attributeDict: [String: String] = [:]
    ) {
        if rootTag == nil {
            rootTag = elementName.lowercased()
        }
    }

    func parser(_ parser: XMLParser, foundNotationDeclarationWithName name: String, publicID: String?, systemID: String?) {
        sawDisallowedDtd = true
        parser.abortParsing()
    }

    func parser(_ parser: XMLParser, foundUnparsedEntityDeclarationWithName name: String, publicID: String?, systemID: String?, notationName: String?) {
        sawDisallowedDtd = true
        parser.abortParsing()
    }

    func parser(_ parser: XMLParser, foundAttributeDeclarationWithName attributeName: String, forElement elementName: String, type: String?, defaultValue: String?) {
        sawDisallowedDtd = true
        parser.abortParsing()
    }

    func parser(_ parser: XMLParser, foundElementDeclarationWithName elementName: String, model: String) {
        sawDisallowedDtd = true
        parser.abortParsing()
    }

    func parser(_ parser: XMLParser, foundInternalEntityDeclarationWithName name: String, value: String?) {
        sawDisallowedDtd = true
        parser.abortParsing()
    }

    func parser(_ parser: XMLParser, foundExternalEntityDeclarationWithName name: String, publicID: String?, systemID: String?) {
        sawDisallowedDtd = true
        parser.abortParsing()
    }
}

final class BenchState: ObservableObject, @unchecked Sendable {
    @Published var backend: String = "gpu"
    @Published var running: Bool = false
    @Published var logText: String = ""

    private var modelFileName = "unlimited-svg-m7-mobile-4k-int4_b32.litertlm"
    private var imageFileName = "play_icon.png"
    private var maxNumTokens: Int32 = 4096
    private var repeatCount: Int = 2
    private var imageSizeOverride: Int = 0
    private var taskModeOverride: String = ""
    private var promptOverride: String? = nil
    private var cleanStorage: Bool = false
    private var resetCache: Bool = false
    // Default off on 6-8 GB iPhones to prevent Metal residency-set jetsam across repeated conversations.
    private var enableMetalResidency: Bool = ProcessInfo.processInfo.physicalMemory > UInt64(8) * 1024 * 1024 * 1024
    private var launched = false

    private func docsDir() -> URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    private func log(_ line: String) {
        NSLog("[UnlimitedSvgBench] %@", line)
        let logURL = docsDir().appendingPathComponent("bench_log.txt")
        if let data = (line + "\n").data(using: .utf8) {
            if FileManager.default.fileExists(atPath: logURL.path) {
                if let fh = try? FileHandle(forWritingTo: logURL) {
                    fh.seekToEndOfFile()
                    fh.write(data)
                    try? fh.close()
                }
            } else {
                try? data.write(to: logURL)
            }
        }
        DispatchQueue.main.async {
            self.logText += line + "\n"
        }
    }

    private func checkStatus(_ status: LiteRtLmStatusCode, _ op: String) -> Bool {
        guard status == kLiteRtLmStatusOk else {
            let msg = litert_lm_get_last_error_message().map { String(cString: $0) } ?? "(null)"
            self.log("RUN_ERROR \(op) status=\(status.rawValue) err=\(msg)")
            return false
        }
        return true
    }

    private func memoryStats() -> (physMB: Double, availMB: Double, totalGB: Double) {
        var vm = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &vm) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        let physMB = (kr == KERN_SUCCESS) ? Double(vm.phys_footprint) / (1024.0 * 1024.0) : -1.0
        let availMB = Double(os_proc_available_memory()) / (1024.0 * 1024.0)
        let totalGB = Double(ProcessInfo.processInfo.physicalMemory) / (1024.0 * 1024.0 * 1024.0)
        return (physMB, availMB, totalGB)
    }

    /// DeepSeek-OCR / Unlimited-SVG square preprocessing (2048x2048 or 1024x1024): EXIF orientation
    /// via UIImage.draw, explicit sRGB standard-range rendering, alpha composited on white, gray
    /// (127,127,127) letterbox pad.
    private func preprocessImage(srcURL: URL, dstURL: URL, canvasSize: Int) throws {
        guard let uiImg = UIImage(contentsOfFile: srcURL.path) else {
            throw NSError(domain: "Bench", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to load \(srcURL.path)"])
        }
        let pixelW = uiImg.size.width * uiImg.scale
        let pixelH = uiImg.size.height * uiImg.scale
        guard pixelW > 0, pixelH > 0 else {
            throw NSError(domain: "Bench", code: 2, userInfo: [NSLocalizedDescriptionKey: "Invalid image dimensions for \(srcURL.path)"])
        }
        guard let srgb = CGColorSpace(name: CGColorSpace.sRGB),
              let grayColor = CGColor(colorSpace: srgb, components: [127.0 / 255.0, 127.0 / 255.0, 127.0 / 255.0, 1.0]),
              let whiteColor = CGColor(colorSpace: srgb, components: [1.0, 1.0, 1.0, 1.0]) else {
            throw NSError(domain: "Bench", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to create sRGB color space"])
        }

        let size = CGFloat(canvasSize)
        let scale = min(size / pixelW, size / pixelH)
        let drawW = max(1.0, (pixelW * scale).rounded())
        let drawH = max(1.0, (pixelH * scale).rounded())
        let dstRect = CGRect(
            x: ((size - drawW) / 2.0).rounded(.down),
            y: ((size - drawH) / 2.0).rounded(.down),
            width: drawW,
            height: drawH
        )

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = true
        format.preferredRange = .standard

        let renderer = UIGraphicsImageRenderer(size: CGSize(width: size, height: size), format: format)
        let png = renderer.pngData { ctx in
            let cg = ctx.cgContext
            cg.interpolationQuality = .high
            cg.setFillColor(grayColor)
            cg.fill(CGRect(x: 0, y: 0, width: size, height: size))
            cg.setFillColor(whiteColor)
            cg.fill(dstRect)
            // UIImage.draw(in:) honors EXIF imageOrientation and composites alpha onto the white rect.
            uiImg.draw(in: dstRect)
        }
        try png.write(to: dstURL, options: .atomic)
    }

    private func extractAssistantText(fromJsonResponse respText: String) -> String {
        guard let data = respText.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return respText
        }
        if let str = obj["content"] as? String {
            return str
        }
        if let parts = obj["content"] as? [[String: Any]] {
            let texts = parts.compactMap { part -> String? in
                if let t = part["text"] as? String {
                    return t
                }
                return nil
            }
            if !texts.isEmpty {
                return texts.joined()
            }
        }
        return respText
    }

    private func extractAndValidateSvg(from text: String) -> (validXml: Bool, svg: String?) {
        guard let startRange = text.range(of: "<svg\\b", options: [.regularExpression, .caseInsensitive]),
              let endRange = text.range(of: "</svg>", options: [.backwards, .caseInsensitive]),
              endRange.lowerBound >= startRange.lowerBound else {
            return (false, nil)
        }
        let svg = String(text[startRange.lowerBound..<endRange.upperBound])
        if svg.range(of: "<!\\s*(DOCTYPE|ENTITY)\\b", options: [.regularExpression, .caseInsensitive]) != nil {
            return (false, nil)
        }
        guard let xmlData = svg.data(using: .utf8) else {
            return (false, nil)
        }
        let parser = XMLParser(data: xmlData)
        let validator = SvgXmlValidator()
        parser.delegate = validator
        parser.shouldProcessNamespaces = true
        parser.shouldResolveExternalEntities = false
        let ok = parser.parse()
        let valid = ok && parser.parserError == nil && !validator.sawDisallowedDtd && validator.rootTag == "svg"
        return (valid, svg)
    }

    @MainActor
    func handleLaunchArguments() {
        guard !launched else { return }
        launched = true

        // Clear prior log
        try? FileManager.default.removeItem(at: docsDir().appendingPathComponent("bench_log.txt"))

        let args = ProcessInfo.processInfo.arguments
        var autorun = false
        var i = 1
        while i < args.count {
            switch args[i] {
            case "--backend": if i + 1 < args.count { backend = args[i + 1].lowercased(); i += 1 }
            case "--model": if i + 1 < args.count { modelFileName = args[i + 1]; i += 1 }
            case "--image": if i + 1 < args.count { imageFileName = args[i + 1]; i += 1 }
            case "--ctx": if i + 1 < args.count { maxNumTokens = max(512, Int32(args[i + 1]) ?? 4096); i += 1 }
            case "--repeat": if i + 1 < args.count { repeatCount = max(1, Int(args[i + 1]) ?? 2); i += 1 }
            case "--image-size": if i + 1 < args.count { imageSizeOverride = max(224, Int(args[i + 1]) ?? 0); i += 1 }
            case "--task": if i + 1 < args.count { taskModeOverride = args[i + 1].lowercased(); i += 1 }
            case "--prompt": if i + 1 < args.count { promptOverride = args[i + 1]; i += 1 }
            case "--clean-storage": cleanStorage = true
            case "--reset-cache": resetCache = true
            case "--no-residency": enableMetalResidency = false
            case "--enable-residency": enableMetalResidency = true
            case "--autorun": autorun = true
            default: break
            }
            i += 1
        }

        let m = memoryStats()
        var maj: Int32 = 0, minVer: Int32 = 0, pat: Int32 = 0
        let verSt = litert_lm_get_api_version(&maj, &minVer, &pat)
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        log("=== PHYSICAL iOS DEVICE INFO ===")
        log("Device: \(UIDevice.current.model) | OS: \(UIDevice.current.systemName) \(UIDevice.current.systemVersion)")
        log("RAM total=\(String(format: "%.2f", m.totalGB))GB | app_avail=\(String(format: "%.0f", m.availMB))MiB | phys=\(String(format: "%.1f", m.physMB))MiB | thermal=\(thermal)")
        log("CLiteRTLM C API: \(verSt == kLiteRtLmStatusOk ? "\(maj).\(minVer).\(pat)" : "err(\(verSt.rawValue))") | cores=\(ProcessInfo.processInfo.processorCount) | residency=\(enableMetalResidency)")

        if autorun {
            startRun(exitOnFinish: true)
        }
    }

    @MainActor
    func startRun(exitOnFinish: Bool = false) {
        guard !running else { return }
        running = true
        let prevIdleTimerDisabled = UIApplication.shared.isIdleTimerDisabled
        UIApplication.shared.isIdleTimerDisabled = true
        let selectedBackend = backend.lowercased()
        let keepModelFileName = modelFileName
        let modelURL = docsDir().appendingPathComponent(keepModelFileName)
        let imageURL = docsDir().appendingPathComponent(imageFileName)
        let ctxLen = max(512, maxNumTokens)
        let repeats = max(1, repeatCount)
        let residency = enableMetalResidency
        let lowerModel = modelFileName.lowercased()
        let isOcr2 = lowerModel.contains("ocr-2") || lowerModel.contains("ocr2")
        let resolvedTask = taskModeOverride.isEmpty ? (isOcr2 ? "ocr" : "svg") : taskModeOverride
        let resolvedSize = imageSizeOverride > 0 ? imageSizeOverride : (isOcr2 ? 1024 : 2048)
        let resolvedPrompt = promptOverride ?? (
            resolvedTask == "ocr"
                ? "<image_soft_token>\n<|grounding|>Convert the document to markdown."
                : "<image_soft_token> SVG:"
        )
        let modelStem = modelURL.deletingPathExtension().lastPathComponent
        let modelSlug = modelStem.replacingOccurrences(
            of: "[^A-Za-z0-9._-]",
            with: "_",
            options: .regularExpression
        )

        let cachesRoot = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        let doCleanStorage = cleanStorage
        let doResetCache = resetCache

        DispatchQueue.global(qos: .userInitiated).async {
            var exitCode: Int32 = 1
            defer {
                DispatchQueue.main.async {
                    UIApplication.shared.isIdleTimerDisabled = prevIdleTimerDisabled
                    self.running = false
                }
                if exitOnFinish {
                    fflush(stdout)
                    fflush(stderr)
                    Thread.sleep(forTimeInterval: 0.25)
                    Foundation.exit(exitCode)
                }
            }

            guard selectedBackend == "gpu" || selectedBackend == "cpu" else {
                self.log("RUN_ERROR unsupported backend '\(selectedBackend)' (expected gpu or cpu)")
                return
            }
            guard resolvedTask == "svg" || resolvedTask == "ocr" else {
                self.log("RUN_ERROR unsupported task '\(resolvedTask)' (expected svg or ocr)")
                return
            }
            guard FileManager.default.fileExists(atPath: modelURL.path) else {
                self.log("RUN_ERROR missing model at \(modelURL.path)")
                return
            }
            guard FileManager.default.fileExists(atPath: imageURL.path) else {
                self.log("RUN_ERROR missing image at \(imageURL.path)")
                return
            }

            let cacheDirName = "litert_cache_\(selectedBackend)_\(modelSlug)"
            let cacheURL = cachesRoot.appendingPathComponent(cacheDirName, isDirectory: true)
            if doCleanStorage {
                let fm = FileManager.default
                if let docsItems = try? fm.contentsOfDirectory(at: self.docsDir(), includingPropertiesForKeys: nil) {
                    for item in docsItems where item.pathExtension.lowercased() == "litertlm" && item.lastPathComponent != keepModelFileName {
                        try? fm.removeItem(at: item)
                        self.log("CLEAN_STORAGE removed old model \(item.lastPathComponent)")
                    }
                }
                if let cacheItems = try? fm.contentsOfDirectory(at: cachesRoot, includingPropertiesForKeys: nil) {
                    for item in cacheItems where item.lastPathComponent.hasPrefix("litert_cache_") && item.lastPathComponent != cacheDirName {
                        try? fm.removeItem(at: item)
                        self.log("CLEAN_STORAGE removed old cache \(item.lastPathComponent)")
                    }
                }
            }
            if doResetCache {
                try? FileManager.default.removeItem(at: cacheURL)
                self.log("RESET_CACHE cleared \(cacheDirName)")
            }
            if let vals = try? self.docsDir().resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey]) {
                let impGB = Double(vals.volumeAvailableCapacityForImportantUsage ?? 0) / (1024.0 * 1024.0 * 1024.0)
                let availGB = Double(vals.volumeAvailableCapacity ?? 0) / (1024.0 * 1024.0 * 1024.0)
                self.log("STORAGE avail=\(String(format: "%.2f", availGB))GiB important_avail=\(String(format: "%.2f", impGB))GiB")
            }

            do {
                try FileManager.default.createDirectory(at: cacheURL, withIntermediateDirectories: true)
            } catch {
                self.log("RUN_ERROR create cache dir failed: \(error.localizedDescription)")
                return
            }
            let prepURL = cacheURL.appendingPathComponent("prepared_\(resolvedSize).png")

            do {
                try self.preprocessImage(srcURL: imageURL, dstURL: prepURL, canvasSize: resolvedSize)
            } catch {
                self.log("RUN_ERROR preprocess failed: \(error.localizedDescription)")
                return
            }

            var settings: OpaquePointer? = nil
            var st = litert_lm_engine_settings_create(
                modelURL.path,
                selectedBackend,
                selectedBackend,
                nil,
                &settings
            )
            guard self.checkStatus(st, "settings_create"), let s = settings else { return }

            let settingsConfigured =
                self.checkStatus(litert_lm_engine_settings_set_max_num_tokens(s, ctxLen), "set_max_num_tokens") &&
                self.checkStatus(litert_lm_engine_settings_set_max_num_images(s, 1), "set_max_num_images") &&
                self.checkStatus(litert_lm_engine_settings_set_cache_dir(s, cacheURL.path), "set_cache_dir") &&
                self.checkStatus(litert_lm_engine_settings_enable_benchmark(s), "enable_benchmark") &&
                self.checkStatus(litert_lm_engine_settings_set_gpu_enable_metal_residency_set(s, residency), "set_gpu_enable_metal_residency_set") &&
                (selectedBackend != "cpu" || self.checkStatus(litert_lm_engine_settings_set_num_threads(s, 4), "set_num_threads"))

            if !settingsConfigured {
                litert_lm_engine_settings_delete(s)
                return
            }

            let tInit0 = CFAbsoluteTimeGetCurrent()
            var engine: OpaquePointer? = nil
            st = litert_lm_engine_create(s, &engine)
            let initSec = CFAbsoluteTimeGetCurrent() - tInit0
            litert_lm_engine_settings_delete(s)
            guard st == kLiteRtLmStatusOk, let eng = engine else {
                let msg = litert_lm_get_last_error_message().map { String(cString: $0) } ?? "(null)"
                let m = self.memoryStats()
                self.log("RUN_ERROR engine_create backend=\(selectedBackend) status=\(st.rawValue) elapsed=\(String(format: "%.2f", initSec))s phys=\(String(format: "%.0f", m.physMB))MiB avail=\(String(format: "%.0f", m.availMB))MiB err=\(msg)")
                return
            }
            defer { litert_lm_engine_delete(eng) }

            let mInit = self.memoryStats()
            self.log("ENGINE_INIT backend=\(selectedBackend) task=\(resolvedTask) img_size=\(resolvedSize) residency=\(residency) ctx=\(ctxLen) init_s=\(String(format: "%.3f", initSec)) phys=\(String(format: "%.0f", mInit.physMB))MiB avail=\(String(format: "%.0f", mInit.availMB))MiB")

            let msgDict: [String: Any] = [
                "role": "user",
                "content": [
                    ["type": "image", "path": prepURL.path],
                    ["type": "text", "text": resolvedPrompt],
                ],
            ]
            guard let msgData = try? JSONSerialization.data(withJSONObject: msgDict),
                  let msgJSON = String(data: msgData, encoding: .utf8) else {
                self.log("RUN_ERROR JSON serialize failed")
                return
            }

            let reservedPromptTok: Int32 = resolvedSize <= 1024 ? 384 : 1200
            let maxOut = max(512, ctxLen - reservedPromptTok)
            for iter in 1...repeats {
                let keepGoing: Bool = autoreleasepool {
                    let thermBefore = ProcessInfo.processInfo.thermalState.rawValue
                    // Non-NULL ConversationConfig is mandatory in CLiteRTLM v0.21.0 to enable Vision!
                    var convCfg: OpaquePointer? = nil
                    guard self.checkStatus(litert_lm_conversation_config_create(&convCfg), "conversation_config_create"),
                          let cfg = convCfg else {
                        return false
                    }
                    var conv: OpaquePointer? = nil
                    st = litert_lm_conversation_create(eng, cfg, &conv)
                    litert_lm_conversation_config_delete(cfg)
                    guard self.checkStatus(st, "conversation_create"), let c = conv else {
                        return false
                    }
                    defer { litert_lm_conversation_delete(c) }

                    var opt: OpaquePointer? = nil
                    guard self.checkStatus(litert_lm_conversation_optional_args_create(&opt), "optional_args_create"),
                          let optPtr = opt else {
                        return false
                    }
                    let optSet = self.checkStatus(
                        litert_lm_conversation_optional_args_set_max_output_tokens(optPtr, maxOut),
                        "optional_args_set_max_output_tokens"
                    )
                    if !optSet {
                        litert_lm_conversation_optional_args_delete(optPtr)
                        return false
                    }

                    let tGen0 = CFAbsoluteTimeGetCurrent()
                    var resp: OpaquePointer? = nil
                    st = litert_lm_conversation_send_message(c, msgJSON, "{}", optPtr, &resp)
                    let genSec = CFAbsoluteTimeGetCurrent() - tGen0
                    litert_lm_conversation_optional_args_delete(optPtr)

                    guard st == kLiteRtLmStatusOk, let respPtr = resp else {
                        let msg = litert_lm_get_last_error_message().map { String(cString: $0) } ?? "(null)"
                        let m = self.memoryStats()
                        self.log("RUN_ERROR send_message iter=\(iter) status=\(st.rawValue) elapsed=\(String(format: "%.2f", genSec))s phys=\(String(format: "%.0f", m.physMB))MiB avail=\(String(format: "%.0f", m.availMB))MiB err=\(msg)")
                        return false
                    }
                    defer { litert_lm_json_response_delete(respPtr) }

                    var respCStr: UnsafePointer<CChar>? = nil
                    guard self.checkStatus(litert_lm_json_response_get_string(respPtr, &respCStr), "json_response_get_string") else {
                        return false
                    }
                    let respText = respCStr.map { String(cString: $0) } ?? ""

                    var ttft = 0.0, preTps = 0.0, decTps = 0.0
                    var preTok = 0, decTok = 0
                    var binfo: OpaquePointer? = nil
                    if litert_lm_conversation_get_benchmark_info(c, &binfo) == kLiteRtLmStatusOk, let bi = binfo {
                        defer { litert_lm_benchmark_info_delete(bi) }
                        _ = litert_lm_benchmark_info_get_time_to_first_token(bi, &ttft)
                        var nPre = 0, nDec = 0
                        if litert_lm_benchmark_info_get_num_prefill_turns(bi, &nPre) == kLiteRtLmStatusOk, nPre > 0 {
                            _ = litert_lm_benchmark_info_get_prefill_tokens_per_sec_at(bi, nPre - 1, &preTps)
                            _ = litert_lm_benchmark_info_get_prefill_token_count_at(bi, nPre - 1, &preTok)
                        }
                        if litert_lm_benchmark_info_get_num_decode_turns(bi, &nDec) == kLiteRtLmStatusOk, nDec > 0 {
                            _ = litert_lm_benchmark_info_get_decode_tokens_per_sec_at(bi, nDec - 1, &decTps)
                            _ = litert_lm_benchmark_info_get_decode_token_count_at(bi, nDec - 1, &decTok)
                        }
                    }

                    let outURL = self.docsDir().appendingPathComponent("out_\(selectedBackend)_iter\(iter).json")
                    do {
                        try respText.write(to: outURL, atomically: true, encoding: .utf8)
                    } catch {
                        self.log("RUN_ERROR write_output iter=\(iter) path=\(outURL.path) err=\(error.localizedDescription)")
                        return false
                    }

                    let assistantText = self.extractAssistantText(fromJsonResponse: respText)
                    let mAfter = self.memoryStats()
                    let thermAfter = ProcessInfo.processInfo.thermalState.rawValue
                    if resolvedTask == "ocr" {
                        let txtURL = self.docsDir().appendingPathComponent("out_\(selectedBackend)_iter\(iter).txt")
                        do {
                            try assistantText.write(to: txtURL, atomically: true, encoding: .utf8)
                        } catch {
                            self.log("RUN_ERROR write_txt iter=\(iter) path=\(txtURL.path) err=\(error.localizedDescription)")
                            return false
                        }
                        let hasGrounding = assistantText.contains("<|ref|>")
                        self.log(
                            "RUN_RESULT backend=\(selectedBackend) task=ocr img_size=\(resolvedSize) residency=\(residency) iter=\(iter)/\(repeats) " +
                            "wall_s=\(String(format: "%.3f", genSec)) dec_ttft_s=\(String(format: "%.3f", ttft)) " +
                            "pre=\(preTok)tok(\(String(format: "%.1f", preTps))t/s) " +
                            "dec=\(decTok)tok(\(String(format: "%.2f", decTps))t/s) " +
                            "text_chars=\(assistantText.count) has_grounding=\(hasGrounding) resp_len=\(respText.count) " +
                            "phys=\(String(format: "%.0f", mAfter.physMB))MiB avail=\(String(format: "%.0f", mAfter.availMB))MiB " +
                            "thermal=\(thermBefore)->\(thermAfter)"
                        )
                    } else {
                        let (xmlValid, svg) = self.extractAndValidateSvg(from: assistantText)
                        if xmlValid, let validSvg = svg {
                            let svgURL = self.docsDir().appendingPathComponent("out_\(selectedBackend)_iter\(iter).svg")
                            do {
                                try validSvg.write(to: svgURL, atomically: true, encoding: .utf8)
                            } catch {
                                self.log("RUN_ERROR write_svg iter=\(iter) path=\(svgURL.path) err=\(error.localizedDescription)")
                                return false
                            }
                        }
                        self.log(
                            "RUN_RESULT backend=\(selectedBackend) task=svg img_size=\(resolvedSize) residency=\(residency) iter=\(iter)/\(repeats) " +
                            "wall_s=\(String(format: "%.3f", genSec)) dec_ttft_s=\(String(format: "%.3f", ttft)) " +
                            "pre=\(preTok)tok(\(String(format: "%.1f", preTps))t/s) " +
                            "dec=\(decTok)tok(\(String(format: "%.2f", decTps))t/s) " +
                            "xml_valid=\(xmlValid) has_svg=\(svg != nil) svg_chars=\(svg?.count ?? 0) resp_len=\(respText.count) " +
                            "phys=\(String(format: "%.0f", mAfter.physMB))MiB avail=\(String(format: "%.0f", mAfter.availMB))MiB " +
                            "thermal=\(thermBefore)->\(thermAfter)"
                        )
                    }
                    return true
                }
                if !keepGoing { return }
            }
            exitCode = 0
            self.log("BENCH_DONE backend=\(selectedBackend)")
        }
    }
}
