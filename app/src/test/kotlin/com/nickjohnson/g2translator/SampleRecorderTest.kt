package com.nickjohnson.g2translator

import com.nickjohnson.g2translator.core.SAMPLE_RATE
import com.nickjohnson.g2translator.core.Source
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class SampleRecorderTest {
  @Test fun wavHeaderIs16kMonoS16() {
    val out = ByteArrayOutputStream()
    SampleRecorder.writeWav(out, shortArrayOf(1, -2, 3))
    val b = ByteBuffer.wrap(out.toByteArray()).order(ByteOrder.LITTLE_ENDIAN)
    assertEquals(44 + 6, out.size())
    assertEquals("RIFF", String(out.toByteArray(), 0, 4))
    assertEquals(36 + 6, b.getInt(4))
    assertEquals(1, b.getShort(22).toInt()) // mono
    assertEquals(SAMPLE_RATE, b.getInt(24))
    assertEquals(16, b.getShort(34).toInt()) // bits
    assertEquals(6, b.getInt(40))
    assertEquals((-2).toShort(), b.getShort(46))
  }

  @Test fun recordsEachMicForThirtySecondsThenStops() {
    val r = SampleRecorder(seconds = 30)
    r.start("test", nowNs = 0)
    val chunk = ShortArray(SAMPLE_RATE / 20) { 7 } // 50 ms
    var t = 0L
    var done: Map<Source, ShortArray>? = null
    while (done == null && t < 40_000_000_000L) {
      done = r.feed(Source.GLASSES_WS, chunk, t) ?: r.feed(Source.PHONE_MIC, chunk, t)
      t += 50_000_000L
    }
    assertEquals(setOf(Source.GLASSES_WS, Source.PHONE_MIC), done!!.keys)
    assertEquals(30 * SAMPLE_RATE, done.getValue(Source.GLASSES_WS).size) // capped at 30 s
    assertNull("stopped", r.feed(Source.GLASSES_WS, chunk, t))
  }
}
