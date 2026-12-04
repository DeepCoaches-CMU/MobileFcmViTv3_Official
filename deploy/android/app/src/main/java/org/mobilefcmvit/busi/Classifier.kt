package org.mobilefcmvit.busi

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ColorSpace
import org.json.JSONObject
import java.nio.FloatBuffer

/** Timings of one end-to-end classification, milliseconds. */
data class StageTimes(val decode: Double, val preprocess: Double, val inference: Double,
                      val postprocess: Double) {
    val endToEnd get() = decode + preprocess + inference + postprocess
}

data class Prediction(val probs: FloatArray, val label: Int, val times: StageTimes)

/**
 * Loads model_<variant>.onnx + model_meta.json from assets/models/ and runs the
 * same pipeline as the Python evaluation (decode -> Preprocess.toTensor -> ORT ->
 * argmax). The ONNX graph outputs softmax probabilities.
 */
class Classifier(context: Context, val variant: String, val threads: Int) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    val classes: List<String>
    private val mean: FloatArray
    private val std: FloatArray
    val meta: JSONObject

    init {
        meta = JSONObject(context.assets.open("models/model_meta.json").bufferedReader().readText())
        val pp = meta.getJSONObject("preprocess")
        mean = FloatArray(3) { pp.getJSONArray("mean").getDouble(it).toFloat() }
        std = FloatArray(3) { pp.getJSONArray("std").getDouble(it).toFloat() }
        val cl = meta.getJSONArray("classes")
        classes = List(cl.length()) { cl.getString(it) }
        val bytes = context.assets.open("models/model_$variant.onnx").readBytes()
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
        }
        session = env.createSession(bytes, opts)
    }

    /** Decode PNG/JPEG bytes to packed RGB without colour management (PIL does none). */
    fun decode(bytes: ByteArray): Triple<IntArray, Int, Int> {
        val o = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inPremultiplied = false
            inPreferredColorSpace = ColorSpace.get(ColorSpace.Named.SRGB)
        }
        val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, o)
            ?: throw IllegalArgumentException("cannot decode image")
        val px = IntArray(bmp.width * bmp.height)
        bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        for (i in px.indices) px[i] = px[i] and 0xFFFFFF
        return Triple(px, bmp.width, bmp.height)
    }

    fun classify(imageBytes: ByteArray): Prediction {
        val t0 = System.nanoTime()
        val (rgb, w, h) = decode(imageBytes)
        val t1 = System.nanoTime()
        val x = Preprocess.toTensor(rgb, w, h, mean, std)
        val t2 = System.nanoTime()
        val probs = OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, 3, 224, 224)).use { t ->
            session.run(mapOf("input" to t)).use { r ->
                @Suppress("UNCHECKED_CAST")
                (r[0].value as Array<FloatArray>)[0].copyOf()
            }
        }
        val t3 = System.nanoTime()
        var best = 0
        for (i in probs.indices) if (probs[i] > probs[best]) best = i
        val t4 = System.nanoTime()
        val ms = { a: Long, b: Long -> (b - a) / 1e6 }
        return Prediction(probs, best, StageTimes(ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4)))
    }

    override fun close() = session.close()
}
