package com.nickjohnson.g2translator.core

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.sin
import kotlin.random.Random
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class GtcrnDenoiserTest {
  /** the LCG test signal of tools/gtcrn-chunk/ref.py: a 220 Hz tone plus noise */
  private fun signal(n: Int): FloatArray {
    var s = 12345L
    return FloatArray(n) { i ->
      s = (s * 1103515245L + 12345L) % (1L shl 31)
      (0.3 * sin(2 * Math.PI * 220 * i / 16000) + 0.1 * (s.toDouble() / (1L shl 31) - 0.5)).toFloat()
    }
  }

  @Test fun stftRoundTripIsTheInputOneHopLate() {
    val rnd = Random(1)
    val x = FloatArray(16 * Stft.HOP) { rnd.nextFloat() - 0.5f }
    val stft = Stft()
    val re = FloatArray(Stft.BINS); val im = FloatArray(Stft.BINS)
    val out = FloatArray(x.size)
    for (h in 0 until x.size / Stft.HOP) {
      stft.analyze(x.copyOfRange(h * Stft.HOP, (h + 1) * Stft.HOP), re, im)
      stft.synthesize(re, im, out, h * Stft.HOP)
    }
    // output hop h = input hop h-1 (the first hop is a half-windowed fade-in)
    for (i in Stft.HOP until x.size) assertEquals("sample $i", x[i - Stft.HOP], out[i], 1e-5f)
  }

  @Test fun matchesThePythonReference() {
    val model = File("src/main/assets/gtcrn_t16.onnx").readBytes()
    val expected = javaClass.getResourceAsStream("/gtcrn_ref_t16.f32")!!.readBytes().let { b ->
      val fb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
      FloatArray(fb.remaining()).also { fb.get(it) }
    }
    val x = signal(32000)
    GtcrnDenoiser(model).use { d ->
      // odd chunk sizes, like mic packets: output must not depend on how the input is split
      val out = ArrayList<Float>()
      var i = 0
      var step = 1
      while (i < x.size) {
        val n = minOf(x.size - i, 37 * step % 1700 + 1)
        d.run(x.copyOfRange(i, i + n)).forEach { out += it }
        i += n; step++
      }
      assertEquals(expected.size, out.size)
      var maxDiff = 0f
      for (k in expected.indices) maxDiff = maxOf(maxDiff, abs(expected[k] - out[k]))
      assertTrue("max diff $maxDiff", maxDiff < 1e-4f)
      // and it did something: the noise floor went down (output is not the input)
      assertTrue(out.indices.any { abs(out[it] - x[maxOf(0, it - Stft.HOP)]) > 0.01f })
    }
  }

  private inline fun <T> GtcrnDenoiser.use(block: (GtcrnDenoiser) -> T): T = try { block(this) } finally { close() }
}
