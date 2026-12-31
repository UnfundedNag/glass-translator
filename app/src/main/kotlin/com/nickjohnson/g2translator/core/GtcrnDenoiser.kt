package com.nickjohnson.g2translator.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * GTCRN noise removal, [chunk] frames per model call (0.5.1).
 *
 * sherpa-onnx runs GTCRN's streaming export one 16 ms frame at a time: ~415 tiny operators 62 times a second, so
 * nearly all the time went into per-call overhead (phone log: 200-650 ms per second of audio per mic). This export
 * (tools/gtcrn-chunk) takes 16 frames per call with the same weights and caches: same output to 1e-5, about a
 * quarter of the CPU on the dev box, and the static shape a phone NPU needs. Cost: 256 ms more delay.
 *
 * STFT: 512-point, hop 256, sqrt-Hann analysis and synthesis (their product, a Hann window, sums to 1 at 50 % overlap).
 */
class GtcrnDenoiser(model: ByteArray, private val chunk: Int = 16, threads: Int = 1) : Denoiser {
  override val name = "gtcrn"
  private val env = OrtEnvironment.getEnvironment()
  private val opts = OrtSession.SessionOptions().apply {
    setIntraOpNumThreads(threads)
    setInterOpNumThreads(1)
    addConfigEntry("session.intra_op.allow_spinning", "0")
    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
  }
  private val session = env.createSession(model, opts)
  private val stft = Stft()

  private var conv = FloatArray(2 * 16 * 16 * 33)
  private var tra = FloatArray(2 * 3 * 16)
  private var inter = FloatArray(2 * 33 * 16)

  private val hop = FloatArray(Stft.HOP)
  private var have = 0
  /** model input [1, 257, chunk, 2]: (f * chunk + t) * 2 + re/im */
  private val spec = FloatArray(Stft.BINS * chunk * 2)
  private var frames = 0
  private val re = FloatArray(Stft.BINS)
  private val im = FloatArray(Stft.BINS)

  override fun run(samples: FloatArray): FloatArray {
    val out = FloatArray(((have + samples.size) / (Stft.HOP * chunk) + 1) * Stft.HOP * chunk)
    var outLen = 0
    for (x in samples) {
      hop[have++] = x
      if (have < Stft.HOP) continue
      have = 0
      stft.analyze(hop, re, im)
      for (f in 0 until Stft.BINS) {
        val k = (f * chunk + frames) * 2
        spec[k] = re[f]; spec[k + 1] = im[f]
      }
      if (++frames == chunk) {
        frames = 0
        val enh = infer()
        for (t in 0 until chunk) {
          for (f in 0 until Stft.BINS) {
            val k = (f * chunk + t) * 2
            re[f] = enh[k]; im[f] = enh[k + 1]
          }
          stft.synthesize(re, im, out, outLen)
          outLen += Stft.HOP
        }
      }
    }
    return out.copyOf(outLen)
  }

  private fun infer(): FloatArray {
    val inputs = mapOf(
      "mix" to OnnxTensor.createTensor(env, FloatBuffer.wrap(spec), longArrayOf(1, Stft.BINS.toLong(), chunk.toLong(), 2)),
      "conv_cache" to OnnxTensor.createTensor(env, FloatBuffer.wrap(conv), longArrayOf(2, 1, 16, 16, 33)),
      "tra_cache" to OnnxTensor.createTensor(env, FloatBuffer.wrap(tra), longArrayOf(2, 3, 1, 1, 16)),
      "inter_cache" to OnnxTensor.createTensor(env, FloatBuffer.wrap(inter), longArrayOf(2, 1, 33, 16)),
    )
    try {
      session.run(inputs).use { r ->
        fun floats(i: Int) = (r.get(i) as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } }
        val enh = floats(0)
        conv = floats(1); tra = floats(2); inter = floats(3)
        return enh
      }
    } finally {
      inputs.values.forEach { it.close() }
    }
  }

  override fun close() {
    session.close()
    opts.close()
  }
}

/** Streaming STFT / inverse STFT, 512 points, hop 256, sqrt-Hann windows. One instance per stream. */
class Stft {
  private val win = FloatArray(N) { sqrt(0.5 - 0.5 * cos(2 * PI * it / N)).toFloat() }
  private val frame = FloatArray(N)
  private val bufRe = DoubleArray(N)
  private val bufIm = DoubleArray(N)
  private val tail = FloatArray(HOP)

  /** Push [HOP] new samples; spectrum of the last [N] samples goes to re/im ([BINS] each). */
  fun analyze(newSamples: FloatArray, re: FloatArray, im: FloatArray) {
    System.arraycopy(frame, HOP, frame, 0, N - HOP)
    System.arraycopy(newSamples, 0, frame, N - HOP, HOP)
    for (i in 0 until N) { bufRe[i] = (frame[i] * win[i]).toDouble(); bufIm[i] = 0.0 }
    fft(bufRe, bufIm, inverse = false)
    for (f in 0 until BINS) { re[f] = bufRe[f].toFloat(); im[f] = bufIm[f].toFloat() }
  }

  /** One frame's spectrum in, [HOP] finished samples written to out[at..]. */
  fun synthesize(re: FloatArray, im: FloatArray, out: FloatArray, at: Int) {
    for (f in 0 until BINS) { bufRe[f] = re[f].toDouble(); bufIm[f] = im[f].toDouble() }
    bufIm[0] = 0.0; bufIm[N / 2] = 0.0
    for (f in BINS until N) { bufRe[f] = bufRe[N - f]; bufIm[f] = -bufIm[N - f] }
    fft(bufRe, bufIm, inverse = true)
    for (i in 0 until HOP) out[at + i] = tail[i] + (bufRe[i] / N).toFloat() * win[i]
    for (i in 0 until HOP) tail[i] = (bufRe[HOP + i] / N).toFloat() * win[HOP + i]
  }

  companion object {
    const val N = 512
    const val HOP = 256
    const val BINS = N / 2 + 1

    /** In-place radix-2 FFT (unnormalized both ways). */
    fun fft(re: DoubleArray, im: DoubleArray, inverse: Boolean) {
      val n = re.size
      var j = 0
      for (i in 1 until n) {
        var bit = n shr 1
        while (j and bit != 0) { j = j xor bit; bit = bit shr 1 }
        j = j xor bit
        if (i < j) {
          var t = re[i]; re[i] = re[j]; re[j] = t
          t = im[i]; im[i] = im[j]; im[j] = t
        }
      }
      var len = 2
      while (len <= n) {
        val ang = 2 * PI / len * (if (inverse) 1 else -1)
        val wr = cos(ang); val wi = sin(ang)
        var i = 0
        while (i < n) {
          var cr = 1.0; var ci = 0.0
          for (k in 0 until len / 2) {
            val ar = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci
            val ai = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr
            re[i + k + len / 2] = re[i + k] - ar; im[i + k + len / 2] = im[i + k] - ai
            re[i + k] += ar; im[i + k] += ai
            val nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr
          }
          i += len
        }
        len = len shl 1
      }
    }
  }
}
