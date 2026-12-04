package org.mobilefcmvit.busi

import android.app.ActivityManager
import android.content.Context
import android.graphics.BitmapFactory
import android.os.Build
import android.os.Bundle
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.ImageView
import android.widget.Spinner
import android.widget.TextView
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ceil

/**
 * Three functions, each writing a JSON report to the app's external files dir
 * (adb pull /sdcard/Android/data/org.mobilefcmvit.busi/files/):
 *   1. Classify a picked image (shows probabilities and stage timings).
 *   2. Parity test: bundled validation images vs reference probabilities that
 *      the Python pipeline computed (assets/reference/reference.json).
 *   3. Benchmark: per-stage median / p95 over the bundled images x repeats.
 */
class MainActivity : AppCompatActivity() {
    private lateinit var out: TextView
    private lateinit var image: ImageView
    private lateinit var variant: Spinner
    private lateinit var threads: Spinner

    private val picker = registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) {
            val bytes = contentResolver.openInputStream(uri)!!.use { it.readBytes() }
            image.setImageBitmap(BitmapFactory.decodeByteArray(bytes, 0, bytes.size))
            run("classify") { c -> classifyReport(c, bytes) }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        out = findViewById(R.id.output)
        image = findViewById(R.id.image)
        variant = findViewById(R.id.variant)
        threads = findViewById(R.id.threads)
        variant.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item,
            listOf("fp32", "fp16", "int8_dynamic"))
        threads.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item,
            listOf("1", "2", "4"))
        findViewById<Button>(R.id.pick).setOnClickListener {
            picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }
        findViewById<Button>(R.id.parity).setOnClickListener { run("parity") { c -> parityReport(c) } }
        findViewById<Button>(R.id.bench).setOnClickListener { run("benchmark") { c -> benchReport(c, 5) } }
        out.text = getString(R.string.disclaimer) + "\n\n" + deviceInfo().toString(2)
    }

    private fun run(kind: String, body: (Classifier) -> JSONObject) {
        val v = variant.selectedItem as String
        val t = (threads.selectedItem as String).toInt()
        out.text = "Running $kind ($v, $t threads)…"
        lifecycleScope.launch {
            val report = withContext(Dispatchers.Default) {
                try {
                    Classifier(this@MainActivity, v, t).use { c ->
                        body(c).put("kind", kind).put("variant", v).put("threads", t)
                            .put("device", deviceInfo()).put("model_source", c.meta.opt("source"))
                    }
                } catch (e: Exception) {
                    JSONObject().put("error", e.toString())
                }
            }
            val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val f = File(getExternalFilesDir(null), "${kind}_${v}_t${t}_$stamp.json")
            f.writeText(report.toString(2))
            out.text = summary(report) + "\n\nSaved: ${f.absolutePath}"
        }
    }

    private fun classifyReport(c: Classifier, bytes: ByteArray): JSONObject {
        val p = c.classify(bytes)
        return JSONObject()
            .put("prediction", c.classes[p.label])
            .put("probs", JSONObject(c.classes.indices.associate { c.classes[it] to p.probs[it].toDouble() }))
            .put("times_ms", times(p.times))
    }

    private fun refList(): JSONArray =
        JSONObject(assets.open("reference/reference.json").bufferedReader().readText()).getJSONArray("images")

    private fun parityReport(c: Classifier): JSONObject {
        val refs = refList()
        var maxDiff = 0.0
        var agree = 0
        val rows = JSONArray()
        val key = "probs_${c.variant}"
        for (i in 0 until refs.length()) {
            val r = refs.getJSONObject(i)
            val bytes = assets.open("reference/" + r.getString("file")).readBytes()
            val p = c.classify(bytes)
            val ref = r.getJSONArray(key)
            var d = 0.0
            for (k in c.classes.indices) d = maxOf(d, abs(p.probs[k] - ref.getDouble(k)))
            maxDiff = maxOf(maxDiff, d)
            val refLabel = (0 until ref.length()).maxBy { ref.getDouble(it) }
            if (refLabel == p.label) agree++
            rows.put(JSONObject().put("file", r.getString("file")).put("max_abs_prob_diff", d)
                .put("device_label", c.classes[p.label]).put("reference_label", c.classes[refLabel]))
        }
        // FP32 must match the Python pipeline tightly: this is what validates the bit-exact
        // preprocessing port. FP16/INT8 kernels differ between x86 (reference) and ARM, so
        // they get a looser probability tolerance but must still agree on every argmax.
        val tol = if (c.variant == "fp32") 1e-3 else 2e-2
        return JSONObject().put("n", refs.length()).put("max_abs_prob_diff", maxDiff)
            .put("argmax_agreement", agree.toDouble() / refs.length())
            .put("tolerance", tol)
            .put("pass", maxDiff < tol && agree == refs.length())
            .put("per_image", rows)
    }

    private fun benchReport(c: Classifier, repeats: Int): JSONObject {
        val refs = refList()
        val imgs = (0 until refs.length()).map { assets.open("reference/" + refs.getJSONObject(it).getString("file")).readBytes() }
        imgs.take(3).forEach { c.classify(it) }                      // warm-up
        val stages = listOf("decode", "preprocess", "inference", "postprocess", "end_to_end")
        val acc = stages.associateWith { mutableListOf<Double>() }
        repeat(repeats) {
            for (b in imgs) {
                val t = c.classify(b).times
                acc["decode"]!!.add(t.decode); acc["preprocess"]!!.add(t.preprocess)
                acc["inference"]!!.add(t.inference); acc["postprocess"]!!.add(t.postprocess)
                acc["end_to_end"]!!.add(t.endToEnd)
            }
        }
        val res = JSONObject()
        for (s in stages) {
            val v = acc[s]!!.sorted()
            res.put(s, JSONObject().put("median_ms", pct(v, 50.0)).put("p95_ms", pct(v, 95.0)).put("n", v.size))
        }
        val am = getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        return JSONObject().put("stages", res)
            .put("java_heap_used_mb", (Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory()) / 1e6)
            .put("native_heap_allocated_mb", android.os.Debug.getNativeHeapAllocatedSize() / 1e6)
            .put("device_avail_mem_mb", mi.availMem / 1e6)
            .put("target_ms", 500)
    }

    /** Nearest-rank percentile on a sorted list (numpy 'linear' would differ slightly; reported as such). */
    private fun pct(sorted: List<Double>, q: Double): Double =
        sorted[(ceil(q / 100.0 * sorted.size).toInt() - 1).coerceIn(0, sorted.size - 1)]

    private fun times(t: StageTimes) = JSONObject().put("decode", t.decode).put("preprocess", t.preprocess)
        .put("inference", t.inference).put("postprocess", t.postprocess).put("end_to_end", t.endToEnd)

    private fun deviceInfo(): JSONObject = JSONObject()
        .put("manufacturer", Build.MANUFACTURER).put("model", Build.MODEL)
        .put("soc", if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else "n/a")
        .put("abis", Build.SUPPORTED_ABIS.joinToString()).put("android", Build.VERSION.RELEASE)
        .put("sdk", Build.VERSION.SDK_INT).put("cores", Runtime.getRuntime().availableProcessors())
        .put("is_emulator", Build.FINGERPRINT.contains("generic") || Build.HARDWARE.contains("ranchu")
            || Build.MODEL.contains("sdk_gphone") || Build.PRODUCT.contains("sdk"))

    private fun summary(r: JSONObject): String {
        if (r.has("error")) return "ERROR: " + r.getString("error")
        val sb = StringBuilder()
        sb.append("${r.getString("kind")}  ${r.getString("variant")}  threads=${r.getInt("threads")}\n")
        when (r.getString("kind")) {
            "classify" -> sb.append("Prediction: ${r.getString("prediction")}\n${r.getJSONObject("probs").toString(2)}\n" +
                    "Times (ms): ${r.getJSONObject("times_ms").toString(2)}")
            "parity" -> sb.append("n=${r.getInt("n")}  max|Δp|=${"%.2e".format(r.getDouble("max_abs_prob_diff"))}  " +
                    "argmax agreement=${r.getDouble("argmax_agreement")}  PASS=${r.getBoolean("pass")}")
            "benchmark" -> {
                val s = r.getJSONObject("stages")
                for (k in s.keys()) {
                    val o = s.getJSONObject(k)
                    sb.append("%-12s median %8.2f ms   p95 %8.2f ms\n".format(k, o.getDouble("median_ms"), o.getDouble("p95_ms")))
                }
            }
        }
        if (r.getJSONObject("device").getBoolean("is_emulator"))
            sb.append("\n\nEMULATOR: timings are NOT phone performance (P3.2 needs a physical device).")
        return sb.toString()
    }
}
