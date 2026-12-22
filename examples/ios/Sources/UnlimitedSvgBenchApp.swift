import Foundation
import SwiftUI
import UIKit
import CoreGraphics
import CLiteRTLM

/// Minimal physical-iOS validation app calling Google's official `CLiteRTLM.xcframework`
/// C API directly — zero custom inference SDK or wrapper.
///
/// Supports both interactive taps and headless CLI launches via `xcrun devicectl device process launch`:
///   --backend gpu|cpu --model <filename in Documents> --image <filename in Documents> --ctx 4096 --repeat 2 --autorun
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

final class BenchState: ObservableObject {
    @Published var backend: String = "gpu"
    @Published var running: Bool = false
    @Published var logText: String = ""

    private var modelFileName = "unlimited-svg-m7-mobile-4k-int4_b32.litertlm"
    private var imageFileName = "play_icon.png"
    private var maxNumTokens: Int32 = 4096
    private var repeatCount: Int = 2
    private var enableMetalResidency: Bool = true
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

    /// Exact Unlimited-SVG 2048x2048 preprocessing: alpha on white + gray (127,127,127) letterbox pad.
    private func preprocess2048(srcURL: URL, dstURL: URL) throws {
        guard let uiImg = UIImage(contentsOfFile: srcURL.path), let cgImg = uiImg.cgImage else {
            throw NSError(domain: "Bench", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to load \(srcURL.path)"])
        }
        let size = 2048
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil,
            width: size,
            height: size,
            bitsPerComponent: 8,
            bytesPerRow: size * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            throw NSError(domain: "Bench", code: 2, userInfo: [NSLocalizedDescriptionKey: "CGContext init failed"])
        }
        ctx.interpolationQuality = .high
        ctx.setFillColor(red: 127.0 / 255.0, green: 127.0 / 255.0, blue: 127.0 / 255.0, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: size, height: size))

        let w = CGFloat(cgImg.width), h = CGFloat(cgImg.height)
        let scale = min(CGFloat(size) / w, CGFloat(size) / h)
        let drawW = (w * scale).rounded()
        let drawH = (h * scale).rounded()
        let rect = CGRect(x: ((CGFloat(size) - drawW) / 2.0).rounded(.down),
                          y: ((CGFloat(size) - drawH) / 2.0).rounded(.down),
                          width: drawW, height: drawH)
        ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
        ctx.fill(rect)
        ctx.draw(cgImg, in: rect)

        guard let outCG = ctx.makeImage(), let png = UIImage(cgImage: outCG).pngData() else {
            throw NSError(domain: "Bench", code: 3, userInfo: [NSLocalizedDescriptionKey: "PNG encode failed"])
        }
        try png.write(to: dstURL)
    }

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
            case "--backend": if i + 1 < args.count { backend = args[i + 1]; i += 1 }
            case "--model": if i + 1 < args.count { modelFileName = args[i + 1]; i += 1 }
            case "--image": if i + 1 < args.count { imageFileName = args[i + 1]; i += 1 }
            case "--ctx": if i + 1 < args.count { maxNumTokens = Int32(args[i + 1]) ?? 4096; i += 1 }
            case "--repeat": if i + 1 < args.count { repeatCount = Int(args[i + 1]) ?? 2; i += 1 }
            case "--no-residency": enableMetalResidency = false
            case "--autorun": autorun = true
            default: break
            }
            i += 1
        }

        let m = memoryStats()
        var maj: Int32 = 0, min: Int32 = 0, pat: Int32 = 0
        litert_lm_get_api_version(&maj, &min, &pat)
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        log("=== PHYSICAL iOS DEVICE INFO ===")
        log("Device: \(UIDevice.current.model) | OS: \(UIDevice.current.systemName) \(UIDevice.current.systemVersion)")
        log("RAM total=\(String(format: "%.2f", m.totalGB))GB | app_avail=\(String(format: "%.0f", m.availMB))MiB | phys=\(String(format: "%.1f", m.physMB))MiB | thermal=\(thermal)")
        log("CLiteRTLM C API: \(maj).\(min).\(pat) | cores=\(ProcessInfo.processInfo.processorCount)")

        if autorun {
            startRun()
        }
    }

    func startRun() {
        running = true
        let selectedBackend = backend
        let modelURL = docsDir().appendingPathComponent(modelFileName)
        let imageURL = docsDir().appendingPathComponent(imageFileName)
        let ctxLen = maxNumTokens
        let repeats = repeatCount

        DispatchQueue.global(qos: .userInitiated).async {
            defer { DispatchQueue.main.async { self.running = false } }

            guard FileManager.default.fileExists(atPath: modelURL.path) else {
                self.log("RUN_ERROR missing model at \(modelURL.path)")
                return
            }
            guard FileManager.default.fileExists(atPath: imageURL.path) else {
                self.log("RUN_ERROR missing image at \(imageURL.path)")
                return
            }

            let cacheURL = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
                .appendingPathComponent("litert_cache_\(selectedBackend)", isDirectory: true)
            try? FileManager.default.createDirectory(at: cacheURL, withIntermediateDirectories: true)
            let prepURL = cacheURL.appendingPathComponent("prepared_2048.png")

            do {
                try self.preprocess2048(srcURL: imageURL, dstURL: prepURL)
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
            guard st == kLiteRtLmStatusOk, let s = settings else {
                let msg = litert_lm_get_last_error_message().map { String(cString: $0) } ?? "(null)"
                self.log("RUN_ERROR settings_create status=\(st.rawValue) err=\(msg)")
                return
            }
            litert_lm_engine_settings_set_max_num_tokens(s, ctxLen)
            litert_lm_engine_settings_set_max_num_images(s, 1)
            litert_lm_engine_settings_set_cache_dir(s, cacheURL.path)
            litert_lm_engine_settings_enable_benchmark(s)
            if selectedBackend == "gpu" && !self.enableMetalResidency {
                litert_lm_engine_settings_set_gpu_enable_metal_residency_set(s, false)
            }
            if selectedBackend == "cpu" {
                litert_lm_engine_settings_set_num_threads(s, 4)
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
            self.log("ENGINE_INIT backend=\(selectedBackend) ctx=\(ctxLen) init_s=\(String(format: "%.3f", initSec)) phys=\(String(format: "%.0f", mInit.physMB))MiB avail=\(String(format: "%.0f", mInit.availMB))MiB")

            let msgDict: [String: Any] = [
                "role": "user",
                "content": [
                    ["type": "image", "path": prepURL.path],
                    ["type": "text", "text": "<image_soft_token> SVG:"],
                ],
            ]
            guard let msgData = try? JSONSerialization.data(withJSONObject: msgDict),
                  let msgJSON = String(data: msgData, encoding: .utf8) else {
                self.log("RUN_ERROR JSON serialize failed")
                return
            }

            let maxOut = max(512, ctxLen - 1200)
            for iter in 1...repeats {
                let keepGoing: Bool = autoreleasepool {
                    let thermBefore = ProcessInfo.processInfo.thermalState.rawValue
                    // Non-NULL ConversationConfig is mandatory in CLiteRTLM v0.21.0 to enable Vision!
                    var convCfg: OpaquePointer? = nil
                    litert_lm_conversation_config_create(&convCfg)
                    var conv: OpaquePointer? = nil
                    st = litert_lm_conversation_create(eng, convCfg, &conv)
                    litert_lm_conversation_config_delete(convCfg)
                    guard st == kLiteRtLmStatusOk, let c = conv else {
                        let msg = litert_lm_get_last_error_message().map { String(cString: $0) } ?? "(null)"
                        self.log("RUN_ERROR conversation_create status=\(st.rawValue) err=\(msg)")
                        return false
                    }

                    var opt: OpaquePointer? = nil
                    litert_lm_conversation_optional_args_create(&opt)
                    litert_lm_conversation_optional_args_set_max_output_tokens(opt, maxOut)

                    let tGen0 = CFAbsoluteTimeGetCurrent()
                    var resp: OpaquePointer? = nil
                    st = litert_lm_conversation_send_message(c, msgJSON, "{}", opt, &resp)
                    let genSec = CFAbsoluteTimeGetCurrent() - tGen0
                    litert_lm_conversation_optional_args_delete(opt)

                    if st != kLiteRtLmStatusOk || resp == nil {
                        let msg = litert_lm_get_last_error_message().map { String(cString: $0) } ?? "(null)"
                        let m = self.memoryStats()
                        self.log("RUN_ERROR send_message iter=\(iter) status=\(st.rawValue) elapsed=\(String(format: "%.2f", genSec))s phys=\(String(format: "%.0f", m.physMB))MiB avail=\(String(format: "%.0f", m.availMB))MiB err=\(msg)")
                        litert_lm_conversation_delete(c)
                        return false
                    }

                    var respCStr: UnsafePointer<CChar>? = nil
                    litert_lm_json_response_get_string(resp, &respCStr)
                    let respText = respCStr.map { String(cString: $0) } ?? ""
                    litert_lm_json_response_delete(resp)

                    var ttft = 0.0, preTps = 0.0, decTps = 0.0
                    var preTok = 0, decTok = 0
                    var binfo: OpaquePointer? = nil
                    if litert_lm_conversation_get_benchmark_info(c, &binfo) == kLiteRtLmStatusOk, let bi = binfo {
                        litert_lm_benchmark_info_get_time_to_first_token(bi, &ttft)
                        var nPre = 0, nDec = 0
                        litert_lm_benchmark_info_get_num_prefill_turns(bi, &nPre)
                        litert_lm_benchmark_info_get_num_decode_turns(bi, &nDec)
                        if nPre > 0 {
                            litert_lm_benchmark_info_get_prefill_tokens_per_sec_at(bi, nPre - 1, &preTps)
                            litert_lm_benchmark_info_get_prefill_token_count_at(bi, nPre - 1, &preTok)
                        }
                        if nDec > 0 {
                            litert_lm_benchmark_info_get_decode_tokens_per_sec_at(bi, nDec - 1, &decTps)
                            litert_lm_benchmark_info_get_decode_token_count_at(bi, nDec - 1, &decTok)
                        }
                        litert_lm_benchmark_info_delete(bi)
                    }
                    litert_lm_conversation_delete(c)

                    let outURL = self.docsDir().appendingPathComponent("out_\(selectedBackend)_iter\(iter).json")
                    try? respText.write(to: outURL, atomically: true, encoding: .utf8)

                    let mAfter = self.memoryStats()
                    let thermAfter = ProcessInfo.processInfo.thermalState.rawValue
                    let hasSvg = respText.contains("<svg") && respText.contains("</svg>")
                    self.log(
                        "RUN_RESULT backend=\(selectedBackend) residency=\(self.enableMetalResidency) iter=\(iter)/\(repeats) " +
                        "wall_s=\(String(format: "%.3f", genSec)) dec_ttft_s=\(String(format: "%.3f", ttft)) " +
                        "pre=\(preTok)tok(\(String(format: "%.1f", preTps))t/s) " +
                        "dec=\(decTok)tok(\(String(format: "%.2f", decTps))t/s) " +
                        "has_svg=\(hasSvg) resp_len=\(respText.count) " +
                        "phys=\(String(format: "%.0f", mAfter.physMB))MiB avail=\(String(format: "%.0f", mAfter.availMB))MiB " +
                        "thermal=\(thermBefore)->\(thermAfter)"
                    )
                    return true
                }
                if !keepGoing { return }
            }
            self.log("BENCH_DONE backend=\(selectedBackend)")
        }
    }
}
