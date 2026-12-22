package dev.deepseekocr.unlimitedsvg.bench

import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.ArrayAdapter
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

/**
 * Minimal physical-device benchmark & validation app calling Google's official
 * `com.google.ai.edge.litertlm:litertlm-android:0.21.0` API directly (no SDK wrapper).
 *
 * Supports both interactive UI runs and automated ADB Intent launches:
 *   adb shell am start -n dev.deepseekocr.unlimitedsvg.bench/.MainActivity \
 *     --es model_path /data/local/tmp/unlimited-svg-m7-mobile-4k-int4_b32.litertlm \
 *     --es image_path /data/local/tmp/play_icon.png \
 *     --es backend cpu --ei threads 6 --ei max_num_tokens 4096 --ei repeat 2 --ez autorun true
 */
class MainActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "UnlimitedSvgBench"
        private const val IMAGE_SIZE = 2048
        private const val PROMPT = "<image_soft_token> SVG:"
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    // Official LiteRT-LM Android mandate: one single-thread executor owns Engine + Conversation.
    private val engineDispatcher = Executors.newSingleThreadExecutor { r ->
        Thread(r, "litert-lm-owner")
    }.asCoroutineDispatcher()
    private var activeLogFile: File? = null
    private lateinit var logView: TextView
    private lateinit var backendSpinner: Spinner
    private lateinit var runButton: Button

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
                listOf("cpu", "gpu", "npu")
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
            ?: File(getExternalFilesDir(null), "unlimited-svg-m7-mobile-4k-int4_b32.litertlm").absolutePath
        val defaultImage = intent.getStringExtra("image_path")
            ?: File(getExternalFilesDir(null), "play_icon.png").absolutePath
        val reqBackend = intent.getStringExtra("backend") ?: "cpu"
        val threads = intent.getIntExtra("threads", 6)
        val maxNumTokens = intent.getIntExtra("max_num_tokens", 4096)
        val maxOutTokens = intent.getIntExtra("max_output_tokens", (maxNumTokens - 1200).coerceAtLeast(512))
        val repeat = intent.getIntExtra("repeat", 1)
        val autorun = intent.getBooleanExtra("autorun", false)

        appendLog(collectDeviceSummary())
        appendLog("Model: $defaultModel\nImage: $defaultImage\n")

        runButton.setOnClickListener {
            val be = backendSpinner.selectedItem.toString()
            launchRun(defaultModel, defaultImage, be, threads, maxNumTokens, maxOutTokens, repeat)
        }

        if (autorun) {
            launchRun(defaultModel, defaultImage, reqBackend, threads, maxNumTokens, maxOutTokens, repeat)
        }
    }

    override fun onDestroy() {
        scope.cancel()
        engineDispatcher.close()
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

    /** Exact Unlimited-SVG 2048x2048 preprocessing: alpha on white + neutral gray (127,127,127) letterbox pad. */
    private fun preprocess2048(srcPath: String, dstFile: File): File {
        val src = BitmapFactory.decodeFile(srcPath)
            ?: error("Failed to decode input image: $srcPath")
        val out = Bitmap.createBitmap(IMAGE_SIZE, IMAGE_SIZE, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(Color.rgb(127, 127, 127))
        val scale = min(IMAGE_SIZE.toFloat() / src.width, IMAGE_SIZE.toFloat() / src.height)
        val drawW = src.width * scale
        val drawH = src.height * scale
        val left = (IMAGE_SIZE - drawW) / 2f
        val top = (IMAGE_SIZE - drawH) / 2f
        val dstRect = RectF(left, top, left + drawW, top + drawH)
        val whitePaint = Paint().apply { color = Color.WHITE }
        canvas.drawRect(dstRect, whitePaint)
        val bmpPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
        canvas.drawBitmap(src, null, dstRect, bmpPaint)
        src.recycle()
        FileOutputStream(dstFile).use { fos -> out.compress(Bitmap.CompressFormat.PNG, 100, fos) }
        out.recycle()
        return dstFile
    }

    private fun isValidSvgXml(raw: String): Pair<Boolean, String?> {
        val m = Regex("<svg\\b[\\s\\S]*?</svg>").find(raw) ?: return Pair(false, null)
        val svg = m.value
        if (svg.contains("<!DOCTYPE", ignoreCase = true) || svg.contains("<!ENTITY", ignoreCase = true)) {
            return Pair(false, svg)
        }
        return try {
            val dbf = DocumentBuilderFactory.newInstance().apply {
                isNamespaceAware = true
                // Android's Expat DocumentBuilderFactory rejects Apache Xerces feature URIs
                runCatching { setFeature("http://apache.org/xml/features/disallow-doctype-decl", true) }
            }
            dbf.newDocumentBuilder().parse(InputSource(StringReader(svg)))
            Pair(true, svg)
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
    ) {
        runButton.isEnabled = false
        activeLogFile = File(filesDir, "bench_log_${backendName}.txt").apply {
            writeText("")
        }
        scope.launch {
            try {
                withContext(engineDispatcher) {
                    val modelFile = File(modelPath)
                    require(modelFile.exists()) { "Model file not found: $modelPath" }
                    val prepFile = preprocess2048(imagePath, File(cacheDir, "prepared_2048.png"))
                    val litertCache = File(cacheDir, "litert_cache_$backendName").apply { mkdirs() }

                    val backend: Backend = when (backendName.lowercase()) {
                        "gpu" -> Backend.GPU()
                        "npu" -> Backend.NPU(applicationInfo.nativeLibraryDir)
                        else -> Backend.CPU(threadCount = threads)
                    }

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

                    appendLog("--- Initializing Engine (backend=$backendName, ctx=$maxNumTokens) ---")
                    val tInit0 = SystemClock.elapsedRealtime()
                    // Official LiteRT-LM Android mandate: never close() an Engine whose initialize() threw.
                    val engine = Engine(cfg)
                    engine.initialize()
                    try {
                        val initSec = (SystemClock.elapsedRealtime() - tInit0) / 1000.0
                        val (rssInit, hwmInit) = readProcVmMb()
                        appendLog("ENGINE_INIT backend=$backendName init_s=${"%.3f".format(initSec)} VmRSS=${rssInit}MiB VmHWM=${hwmInit}MiB")

                        for (iter in 1..repeat) {
                            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
                            val thermBefore = if (Build.VERSION.SDK_INT >= 29) pm.currentThermalStatus else -1

                            val convCfg = ConversationConfig(maxOutputToken = maxOutTokens)
                            val conv = engine.createConversation(convCfg)
                            try {
                                val msg = Message.user(
                                    Contents.of(
                                        Content.ImageFile(prepFile.absolutePath),
                                        Content.Text(PROMPT),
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
                                            appendLog("FIRST_TOKEN backend=$backendName iter=$iter/$repeat wall_ttft_s=${"%.3f".format((tFirst - tSend) / 1000.0)} VmRSS=${r1}MiB VmHWM=${h1}MiB")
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
                                val (validXml, svg) = isValidSvgXml(raw)
                                val outSvg = File(filesDir, "out_${backendName}_iter${iter}.svg")
                                if (svg != null) outSvg.writeText(svg)

                                appendLog(
                                    "RUN_RESULT backend=$backendName iter=$iter/$repeat " +
                                    "wall_ttft_s=${"%.3f".format(wallTtft)} dec_ttft_s=${"%.3f".format(decTtft)} " +
                                    "vis_s=${"%.3f".format(visSec)} wall_total_s=${"%.3f".format(wallTotal)} " +
                                    "pre=${preTok}tok(${"%.1f".format(preTps)}t/s) " +
                                    "dec=${decTok}tok(${"%.2f".format(decTps)}t/s) approx_tps=${"%.2f".format(approxTps)} " +
                                    "xml_valid=$validXml svg_chars=${svg?.length ?: 0} " +
                                    "VmRSS=${rss}MiB VmHWM=${hwm}MiB thermal=${thermBefore}->${thermAfter} " +
                                    "saved=${outSvg.absolutePath}"
                                )
                            } finally {
                                conv.close()
                            }
                        }
                        appendLog("BENCH_DONE backend=$backendName")
                    } finally {
                        engine.close()
                    }
                }
            } catch (t: Throwable) {
                appendLog("RUN_ERROR backend=$backendName error=${t.javaClass.simpleName}: ${t.message}")
                Log.e(TAG, "Benchmark failed", t)
            } finally {
                runButton.isEnabled = true
            }
        }
    }
}
