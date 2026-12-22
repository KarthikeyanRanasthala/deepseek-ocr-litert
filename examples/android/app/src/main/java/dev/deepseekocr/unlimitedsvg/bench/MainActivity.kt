package dev.deepseekocr.unlimitedsvg.bench

import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.media.ExifInterface
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalFlags
import com.google.ai.edge.litertlm.Message
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.xml.sax.InputSource
import java.io.File
import java.io.FileOutputStream
import java.io.StringReader
import java.util.concurrent.Executors
import javax.xml.parsers.DocumentBuilderFactory
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Minimal physical-device benchmark & validation app calling Google's official
 * `com.google.ai.edge.litertlm:litertlm-android:0.21.0` API directly (no SDK wrapper).
 *
 * Supports both interactive UI runs and automated ADB Intent launches:
 *   adb shell am start -n dev.deepseekocr.unlimitedsvg.bench/.MainActivity \
 *     --es model_path /data/user/0/dev.deepseekocr.unlimitedsvg.bench/files/unlimited-svg-m7-mobile-4k-int4_b32.litertlm \
 *     --es image_path /data/user/0/dev.deepseekocr.unlimitedsvg.bench/files/play_icon.png \
 *     --es backend cpu --ei threads 4 --ei max_num_tokens 4096 --ei repeat 2 --ez autorun true
 */
class MainActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "UnlimitedSvgBench"
        private const val DEFAULT_SVG_IMAGE_SIZE = 2048
        private const val DEFAULT_OCR2_IMAGE_SIZE = 1024
        private const val DEFAULT_SVG_PROMPT = "<image_soft_token> SVG:"
        private const val DEFAULT_OCR2_PROMPT = "<image_soft_token>\n<|grounding|>Convert the document to markdown."
        private val SUPPORTED_BACKENDS = listOf("cpu", "gpu", "npu")
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    // Official LiteRT-LM Android mandate: one single-thread executor owns Engine + Conversation.
    private val engineDispatcher = Executors.newSingleThreadExecutor { r ->
        Thread(r, "litert-lm-owner")
    }.asCoroutineDispatcher()
    private var activeJob: Job? = null
    private var activeLogFile: File? = null
    private lateinit var logView: TextView
    private lateinit var backendSpinner: Spinner
    private lateinit var runButton: Button

    private fun resolveDefaultFile(fileName: String): String {
        val privateFile = File(filesDir, fileName)
        if (privateFile.exists()) return privateFile.absolutePath
        val extDir = getExternalFilesDir(null)
        if (extDir != null) {
            val extFile = File(extDir, fileName)
            if (extFile.exists()) return extFile.absolutePath
        }
        return privateFile.absolutePath
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(32, 32, 32, 32)
        }
        val title = TextView(this).apply {
            text = "Unlimited-SVG · Official LiteRT-LM Android Bench"
            textSize = 18f
        }
        backendSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_dropdown_item,
                SUPPORTED_BACKENDS
            )
        }
        runButton = Button(this).apply {
            text = "Run Benchmark"
        }
        logView = TextView(this).apply {
            textSize = 12f
            typeface = android.graphics.Typeface.MONOSPACE
        }
        val scroll = ScrollView(this).apply { addView(logView) }
        root.addView(title)
        root.addView(backendSpinner)
        root.addView(runButton)
        root.addView(scroll)
        setContentView(root)

        val defaultModel = intent.getStringExtra("model_path")
            ?: resolveDefaultFile("unlimited-svg-m7-mobile-4k-int4_b32.litertlm")
        val defaultImage = intent.getStringExtra("image_path")
            ?: resolveDefaultFile("play_icon.png")
        val reqBackend = (intent.getStringExtra("backend") ?: "cpu").trim().lowercase()
        val spinnerIdx = SUPPORTED_BACKENDS.indexOf(reqBackend)
        if (spinnerIdx >= 0) {
            backendSpinner.setSelection(spinnerIdx)
        }
        val threads = intent.getIntExtra("threads", 6).coerceAtLeast(1)
        val maxNumTokens = intent.getIntExtra("max_num_tokens", 4096).coerceAtLeast(512)
        val modelFileNameLower = File(defaultModel).name.lowercase()
        val isOcr2 = modelFileNameLower.contains("ocr-2") || modelFileNameLower.contains("ocr2")
        val reqTask = (intent.getStringExtra("task") ?: "").trim().lowercase()
            .ifEmpty { if (isOcr2) "ocr" else "svg" }
        val reqImageSize = intent.getIntExtra("image_size", 0).let { sz ->
            if (sz > 0) sz.coerceAtLeast(224) else if (isOcr2) DEFAULT_OCR2_IMAGE_SIZE else DEFAULT_SVG_IMAGE_SIZE
        }
        val reqPrompt = intent.getStringExtra("prompt")
            ?: if (reqTask == "ocr") DEFAULT_OCR2_PROMPT else DEFAULT_SVG_PROMPT
        val reservedPromptTok = if (reqImageSize <= 1024) 384 else 1200
        val maxOutTokens = intent.getIntExtra(
            "max_output_tokens",
            (maxNumTokens - reservedPromptTok).coerceAtLeast(512)
        ).coerceAtLeast(1)
        val repeat = intent.getIntExtra("repeat", 1).coerceAtLeast(1)
        val autorun = intent.getBooleanExtra("autorun", false)

        appendLog(collectDeviceSummary())
        appendLog("Model: $defaultModel\nImage: $defaultImage\nTask: $reqTask | ImageSize: $reqImageSize\n")

        runButton.setOnClickListener {
            val be = backendSpinner.selectedItem.toString()
            launchRun(
                defaultModel, defaultImage, be, threads, maxNumTokens, maxOutTokens, repeat,
                reqTask, reqImageSize, reqPrompt
            )
        }

        if (autorun && savedInstanceState == null) {
            launchRun(
                defaultModel, defaultImage, reqBackend, threads, maxNumTokens, maxOutTokens, repeat,
                reqTask, reqImageSize, reqPrompt
            )
        }
    }

    override fun onDestroy() {
        val job = activeJob
        scope.cancel()
        if (job != null) {
            job.invokeOnCompletion { engineDispatcher.close() }
        } else {
            engineDispatcher.close()
        }
        super.onDestroy()
    }

    private fun appendLog(line: String) {
        Log.i(TAG, line)
        activeLogFile?.let { f ->
            runCatching { f.appendText(line + "\n") }
        }
        runOnUiThread { logView.append(line + "\n") }
    }

    private fun collectDeviceSummary(): String {
        val am = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        val thermal = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) pm.currentThermalStatus else -1
        return buildString {
            appendLine("=== DEVICE INFO ===")
            appendLine("Model: ${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE})")
            appendLine("SoC/HW: ${if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else Build.HARDWARE} | ABI: ${Build.SUPPORTED_ABIS.joinToString()}")
            appendLine("Android: ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")
            appendLine("RAM total=${mi.totalMem / (1024 * 1024)} MiB avail=${mi.availMem / (1024 * 1024)} MiB lowMem=${mi.lowMemory}")
            appendLine("ThermalStatus: $thermal | Cores: ${Runtime.getRuntime().availableProcessors()}")
        }
    }

    private fun readProcVmMb(): Pair<Long, Long> {
        var rssKb = 0L
        var hwmKb = 0L
        runCatching {
            File("/proc/self/status").forEachLine { ln ->
                when {
                    ln.startsWith("VmRSS:") -> rssKb = ln.split(Regex("\\s+")).getOrNull(1)?.toLongOrNull() ?: 0L
                    ln.startsWith("VmHWM:") -> hwmKb = ln.split(Regex("\\s+")).getOrNull(1)?.toLongOrNull() ?: 0L
                }
            }
        }
        return Pair(rssKb / 1024L, hwmKb / 1024L)
    }

    /**
     * DeepSeek-OCR / Unlimited-SVG square preprocessing (2048x2048 or 1024x1024): EXIF orientation
     * normalization -> high-quality aspect resize onto integer pixel bounds -> alpha composited on
     * white -> neutral gray (127,127,127) letterbox pad.
     */
    private fun preprocessImage(srcPath: String, dstFile: File, canvasSize: Int): File {
        val raw = BitmapFactory.decodeFile(srcPath)
            ?: error("Failed to decode input image: $srcPath")
        var oriented: Bitmap? = null
        var scaled: Bitmap? = null
        var out: Bitmap? = null
        try {
            val orientation = runCatching {
                ExifInterface(srcPath).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL
                )
            }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)

            val matrix = Matrix()
            when (orientation) {
                ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.setScale(-1f, 1f)
                ExifInterface.ORIENTATION_ROTATE_180 -> matrix.setRotate(180f)
                ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.setScale(1f, -1f)
                ExifInterface.ORIENTATION_TRANSPOSE -> {
                    matrix.setRotate(90f)
                    matrix.postScale(-1f, 1f)
                }
                ExifInterface.ORIENTATION_ROTATE_90 -> matrix.setRotate(90f)
                ExifInterface.ORIENTATION_TRANSVERSE -> {
                    matrix.setRotate(-90f)
                    matrix.postScale(-1f, 1f)
                }
                ExifInterface.ORIENTATION_ROTATE_270 -> matrix.setRotate(270f)
            }

            val src = if (!matrix.isIdentity) {
                Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, true).also {
                    if (it !== raw) oriented = it
                }
            } else {
                raw
            }
            src.setHasMipMap(true)

            val scale = min(canvasSize.toFloat() / src.width, canvasSize.toFloat() / src.height)
            val drawW = (src.width * scale).roundToInt().coerceIn(1, canvasSize)
            val drawH = (src.height * scale).roundToInt().coerceIn(1, canvasSize)
            val left = (canvasSize - drawW) / 2
            val top = (canvasSize - drawH) / 2
            val dstRect = Rect(left, top, left + drawW, top + drawH)

            val drawBitmap = if (src.width != drawW || src.height != drawH) {
                Bitmap.createScaledBitmap(src, drawW, drawH, true).also {
                    it.setHasMipMap(true)
                    if (it !== src) scaled = it
                }
            } else {
                src
            }

            out = Bitmap.createBitmap(canvasSize, canvasSize, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(out)
            canvas.drawColor(Color.rgb(127, 127, 127))
            val whitePaint = Paint().apply { color = Color.WHITE }
            canvas.drawRect(dstRect, whitePaint)
            val bmpPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
            canvas.drawBitmap(drawBitmap, null, dstRect, bmpPaint)

            FileOutputStream(dstFile).use { fos ->
                check(out.compress(Bitmap.CompressFormat.PNG, 100, fos)) {
                    "Failed to encode prepared PNG: ${dstFile.absolutePath}"
                }
            }
            return dstFile
        } finally {
            out?.recycle()
            scaled?.recycle()
            oriented?.recycle()
            raw.recycle()
        }
    }

    private fun isValidSvgXml(raw: String): Pair<Boolean, String?> {
        // Greedy match from first <svg\b to last </svg> so nested <svg> elements parse intact.
        val m = Regex("<svg\\b[\\s\\S]*</svg>", RegexOption.IGNORE_CASE).find(raw) ?: return Pair(false, null)
        val svg = m.value
        if (Regex("<!\\s*(DOCTYPE|ENTITY)\\b", RegexOption.IGNORE_CASE).containsMatchIn(svg)) {
            return Pair(false, svg)
        }
        return try {
            val dbf = DocumentBuilderFactory.newInstance().apply {
                isNamespaceAware = true
                // Android's Expat DocumentBuilderFactory rejects Apache Xerces feature URIs
                runCatching { setFeature("http://apache.org/xml/features/disallow-doctype-decl", true) }
            }
            val doc = dbf.newDocumentBuilder().parse(InputSource(StringReader(svg)))
            val rootTag = (doc.documentElement?.localName ?: doc.documentElement?.nodeName ?: "").lowercase()
            Pair(rootTag == "svg", svg)
        } catch (_: Exception) {
            Pair(false, svg)
        }
    }

    private fun launchRun(
        modelPath: String,
        imagePath: String,
        backendName: String,
        threads: Int,
        maxNumTokens: Int,
        maxOutTokens: Int,
        repeat: Int,
        taskMode: String,
        imageSize: Int,
        promptText: String,
    ) {
        if (activeJob?.isActive == true) return
        val normalizedBackend = backendName.trim().lowercase()
        val normalizedTask = taskMode.trim().lowercase()
        val safeLogTag = normalizedBackend.replace(Regex("[^a-z0-9_-]"), "_").ifEmpty { "unknown" }
        val safeRepeat = repeat.coerceAtLeast(1)

        runButton.isEnabled = false
        activeLogFile = File(filesDir, "bench_log_${safeLogTag}.txt").apply {
            writeText("")
        }
        activeJob = scope.launch {
            try {
                withContext(engineDispatcher) {
                    require(normalizedTask == "svg" || normalizedTask == "ocr") {
                        "Unsupported task '$taskMode' (expected svg or ocr)"
                    }
                    val backend: Backend = when (normalizedBackend) {
                        "cpu" -> Backend.CPU(threadCount = threads)
                        "gpu" -> Backend.GPU()
                        "npu" -> Backend.NPU(applicationInfo.nativeLibraryDir)
                        else -> throw IllegalArgumentException(
                            "Unsupported backend '$backendName' (expected one of: cpu, gpu, npu)"
                        )
                    }

                    val modelFile = File(modelPath)
                    require(modelFile.exists()) { "Model file not found: $modelPath" }
                    val imageFile = File(imagePath)
                    require(imageFile.exists()) { "Image file not found: $imagePath" }

                    val modelSlug = modelFile.nameWithoutExtension
                        .replace(Regex("[^A-Za-z0-9._-]"), "_")
                    val prepFile = preprocessImage(
                        imageFile.absolutePath,
                        File(cacheDir, "prepared_${imageSize}.png"),
                        imageSize
                    )
                    val litertCache = File(cacheDir, "litert_cache_${normalizedBackend}_${modelSlug}").apply { mkdirs() }

                    ExperimentalFlags.enableBenchmark = true

                    // IMPORTANT: Do NOT override activationDataType to FLOAT16 on the decoder!
                    val cfg = EngineConfig(
                        modelPath = modelFile.absolutePath,
                        backend = backend,
                        visionBackend = backend,
                        maxNumTokens = maxNumTokens,
                        maxNumImages = 1,
                        cacheDir = litertCache.absolutePath,
                    )

                    appendLog("--- Initializing Engine (backend=$normalizedBackend, task=$normalizedTask, img_size=$imageSize, ctx=$maxNumTokens) ---")
                    val tInit0 = SystemClock.elapsedRealtime()
                    // Official LiteRT-LM Android mandate: never close() an Engine whose initialize() threw.
                    val engine = Engine(cfg)
                    engine.initialize()
                    try {
                        val initSec = (SystemClock.elapsedRealtime() - tInit0) / 1000.0
                        val (rssInit, hwmInit) = readProcVmMb()
                        appendLog("ENGINE_INIT backend=$normalizedBackend task=$normalizedTask img_size=$imageSize init_s=${"%.3f".format(initSec)} VmRSS=${rssInit}MiB VmHWM=${hwmInit}MiB")

                        for (iter in 1..safeRepeat) {
                            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
                            val thermBefore = if (Build.VERSION.SDK_INT >= 29) pm.currentThermalStatus else -1

                            val convCfg = ConversationConfig(maxOutputToken = maxOutTokens)
                            val conv = engine.createConversation(convCfg)
                            try {
                                val msg = Message.user(
                                    Contents.of(
                                        Content.ImageFile(prepFile.absolutePath),
                                        Content.Text(promptText),
                                    )
                                )
                                val sb = StringBuilder()
                                val tSend = SystemClock.elapsedRealtime()
                                var tFirst = -1L
                                var chunks = 0
                                conv.sendMessageAsync(msg).collect { chunk ->
                                    val piece = chunk.toString()
                                    if (piece.isNotEmpty()) {
                                        if (tFirst < 0) {
                                            tFirst = SystemClock.elapsedRealtime()
                                            val (r1, h1) = readProcVmMb()
                                            appendLog("FIRST_TOKEN backend=$normalizedBackend iter=$iter/$safeRepeat wall_ttft_s=${"%.3f".format((tFirst - tSend) / 1000.0)} VmRSS=${r1}MiB VmHWM=${h1}MiB")
                                        }
                                        sb.append(piece)
                                        chunks++
                                    }
                                }
                                val tEnd = SystemClock.elapsedRealtime()
                                val wallTtft = if (tFirst >= 0) (tFirst - tSend) / 1000.0 else -1.0
                                val wallTotal = (tEnd - tSend) / 1000.0
                                val genSec = if (tFirst >= 0) ((tEnd - tFirst) / 1000.0).coerceAtLeast(1e-3) else 1e-3
                                val approxTps = if (chunks > 1) (chunks - 1) / genSec else 0.0
                                val bi = runCatching { conv.getBenchmarkInfo() }.getOrNull()
                                val decTtft = bi?.timeToFirstTokenInSecond ?: -1.0
                                val visSec = if (wallTtft >= 0 && decTtft >= 0) (wallTtft - decTtft) else -1.0
                                val preTok = bi?.lastPrefillTokenCount ?: 0
                                val preTps = bi?.lastPrefillTokensPerSecond ?: 0.0
                                val decTok = bi?.lastDecodeTokenCount ?: chunks
                                val decTps = bi?.lastDecodeTokensPerSecond ?: approxTps
                                val (rss, hwm) = readProcVmMb()
                                val thermAfter = if (Build.VERSION.SDK_INT >= 29) pm.currentThermalStatus else -1

                                val raw = sb.toString()
                                if (normalizedTask == "ocr") {
                                    val outTxt = File(filesDir, "out_${normalizedBackend}_iter${iter}.txt")
                                    outTxt.writeText(raw)
                                    val hasGrounding = raw.contains("<|ref|>")
                                    appendLog(
                                        "RUN_RESULT backend=$normalizedBackend task=ocr img_size=$imageSize iter=$iter/$safeRepeat " +
                                        "wall_ttft_s=${"%.3f".format(wallTtft)} dec_ttft_s=${"%.3f".format(decTtft)} " +
                                        "vis_s=${"%.3f".format(visSec)} wall_total_s=${"%.3f".format(wallTotal)} " +
                                        "pre=${preTok}tok(${"%.1f".format(preTps)}t/s) " +
                                        "dec=${decTok}tok(${"%.2f".format(decTps)}t/s) approx_tps=${"%.2f".format(approxTps)} " +
                                        "text_chars=${raw.length} has_grounding=$hasGrounding " +
                                        "VmRSS=${rss}MiB VmHWM=${hwm}MiB thermal=${thermBefore}->${thermAfter} " +
                                        "saved=${outTxt.absolutePath}"
                                    )
                                } else {
                                    val (validXml, svg) = isValidSvgXml(raw)
                                    val outSvg = File(filesDir, "out_${normalizedBackend}_iter${iter}.svg")
                                    val outRaw = File(filesDir, "out_${normalizedBackend}_iter${iter}.raw.txt")
                                    val savedPath = if (validXml && svg != null) {
                                        outSvg.writeText(svg)
                                        outSvg.absolutePath
                                    } else {
                                        if (outSvg.exists()) outSvg.delete()
                                        outRaw.writeText(raw)
                                        outRaw.absolutePath
                                    }

                                    appendLog(
                                        "RUN_RESULT backend=$normalizedBackend task=svg img_size=$imageSize iter=$iter/$safeRepeat " +
                                        "wall_ttft_s=${"%.3f".format(wallTtft)} dec_ttft_s=${"%.3f".format(decTtft)} " +
                                        "vis_s=${"%.3f".format(visSec)} wall_total_s=${"%.3f".format(wallTotal)} " +
                                        "pre=${preTok}tok(${"%.1f".format(preTps)}t/s) " +
                                        "dec=${decTok}tok(${"%.2f".format(decTps)}t/s) approx_tps=${"%.2f".format(approxTps)} " +
                                        "xml_valid=$validXml svg_chars=${if (validXml) (svg?.length ?: 0) else 0} " +
                                        "VmRSS=${rss}MiB VmHWM=${hwm}MiB thermal=${thermBefore}->${thermAfter} " +
                                        "saved=$savedPath"
                                    )
                                }
                            } finally {
                                conv.close()
                            }
                        }
                        appendLog("BENCH_DONE backend=$normalizedBackend")
                    } finally {
                        engine.close()
                    }
                }
            } catch (t: Throwable) {
                appendLog("RUN_ERROR backend=$normalizedBackend error=${t.javaClass.simpleName}: ${t.message}")
                Log.e(TAG, "Benchmark failed", t)
            } finally {
                runButton.isEnabled = true
            }
        }
    }
}
