package org.mobilefcmvit.busi

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Bit-exact port of the Python evaluation preprocessing
 *   torchvision Resize(256, BICUBIC) -> CenterCrop(224) -> ToTensor -> Normalize(mean, std)
 * on a PIL RGB image. Resize follows Pillow's 8-bit Resample.c (bicubic a=-0.5,
 * antialiased support, 22-bit fixed point, horizontal pass then vertical pass).
 * Line-by-line twin of deploy/tools/pil_resample_ref.py, which was verified
 * bit-exact against PIL. Android's Bitmap scaling is NOT used (it is bilinear).
 */
object Preprocess {
    private const val PRECISION_BITS = 32 - 8 - 2

    private fun bicubic(xIn: Double): Double {
        val a = -0.5
        val x = abs(xIn)
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
        if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a
        return 0.0
    }

    private class Coeffs(val xmin: IntArray, val n: IntArray, val k: Array<IntArray>)

    private fun coeffs(inSize: Int, outSize: Int): Coeffs {
        val scale = inSize.toDouble() / outSize
        val fscale = max(scale, 1.0)
        val support = 2.0 * fscale
        val xminA = IntArray(outSize)
        val nA = IntArray(outSize)
        val kA = Array(outSize) { IntArray(0) }
        for (xx in 0 until outSize) {
            val center = (xx + 0.5) * scale
            val ss = 1.0 / fscale
            val xmin = max((center - support + 0.5).toInt(), 0)   // C (int) cast truncates
            val xmax = min((center + support + 0.5).toInt(), inSize) - xmin
            val w = DoubleArray(xmax) { x -> bicubic((x + xmin - center + 0.5) * ss) }
            val ww = w.sum()
            val ki = IntArray(xmax) { x ->
                val v = if (ww != 0.0) w[x] / ww else w[x]
                if (v < 0) (-0.5 + v * (1 shl PRECISION_BITS)).toInt()
                else (0.5 + v * (1 shl PRECISION_BITS)).toInt()
            }
            xminA[xx] = xmin; nA[xx] = xmax; kA[xx] = ki
        }
        return Coeffs(xminA, nA, kA)
    }

    private fun clip8(v: Long): Int = when {
        v >= (1L shl PRECISION_BITS) shl 8 -> 255
        v <= 0L -> 0
        else -> (v shr PRECISION_BITS).toInt()
    }

    /** rgb: packed 0xRRGGBB per pixel, row-major (w*h). Returns 3 planes of uint8 values (as Int). */
    fun resize(rgb: IntArray, w: Int, h: Int, outW: Int, outH: Int): Array<IntArray> {
        var planes = Array(3) { c -> IntArray(w * h) { i -> (rgb[i] shr (16 - 8 * c)) and 0xFF } }
        var curW = w
        if (outW != w) {
            val cf = coeffs(w, outW)
            val tmp = Array(3) { IntArray(outW * h) }
            for (c in 0 until 3) for (y in 0 until h) {
                val row = y * w
                for (xx in 0 until outW) {
                    var acc = 1L shl (PRECISION_BITS - 1)
                    val xmin = cf.xmin[xx]; val k = cf.k[xx]
                    for (x in 0 until cf.n[xx]) acc += planes[c][row + xmin + x].toLong() * k[x]
                    tmp[c][y * outW + xx] = clip8(acc)
                }
            }
            planes = tmp; curW = outW
        }
        if (outH != h) {
            val cf = coeffs(h, outH)
            val out = Array(3) { IntArray(curW * outH) }
            for (c in 0 until 3) for (yy in 0 until outH) {
                val ymin = cf.xmin[yy]; val k = cf.k[yy]
                for (x in 0 until curW) {
                    var acc = 1L shl (PRECISION_BITS - 1)
                    for (y in 0 until cf.n[yy]) acc += planes[c][(ymin + y) * curW + x].toLong() * k[y]
                    out[c][yy * curW + x] = clip8(acc)
                }
            }
            planes = out
        }
        return planes
    }

    /** Python round(): half-to-even, same as Math.rint. */
    private fun pyRound(v: Double): Int = Math.rint(v).toInt()

    /**
     * Full pipeline. Returns CHW float tensor (1x3x224x224 flattened) ready for ORT.
     */
    fun toTensor(rgb: IntArray, w: Int, h: Int, mean: FloatArray, std: FloatArray,
                 short: Int = 256, crop: Int = 224): FloatArray {
        val (nw, nh) = if (w <= h) Pair(short, (short.toDouble() * h / w).toInt())
                       else Pair((short.toDouble() * w / h).toInt(), short)
        val planes = resize(rgb, w, h, nw, nh)
        val top = pyRound((nh - crop) / 2.0)
        val left = pyRound((nw - crop) / 2.0)
        val out = FloatArray(3 * crop * crop)
        for (c in 0 until 3) for (y in 0 until crop) for (x in 0 until crop) {
            val v = planes[c][(top + y) * nw + (left + x)] / 255.0f
            out[c * crop * crop + y * crop + x] = (v - mean[c]) / std[c]
        }
        return out
    }
}
