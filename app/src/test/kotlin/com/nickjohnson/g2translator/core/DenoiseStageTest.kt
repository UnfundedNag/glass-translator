package com.nickjohnson.g2translator.core

import java.util.Collections
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class DenoiseStageTest {
  /** halves every sample, remembers which thread ran it */
  private class Halve(val threads: MutableSet<String>) : Denoiser {
    override val name = "halve"
    var closed = false
    override fun run(samples: FloatArray): FloatArray {
      threads += Thread.currentThread().name
      return FloatArray(samples.size) { samples[it] / 2 }
    }
    override fun close() { closed = true }
  }

  @Test fun eachMicGetsItsOwnThreadAndDenoiserInOrder() {
    val threads = Collections.synchronizedSet(mutableSetOf<String>())
    val made = Collections.synchronizedList(mutableListOf<Halve>())
    val out = Collections.synchronizedList(mutableListOf<Pair<Source, Short>>())
    val st = DenoiseStage({ Halve(threads).also { made += it } }, sink = { s, x, _ -> out += s to x[0] })
    for (i in 1..50) {
      st.submit(Source.GLASSES_WS, shortArrayOf((i * 100).toShort()), System.nanoTime())
      st.submit(Source.PHONE_MIC, shortArrayOf((i * 10).toShort()), System.nanoTime())
    }
    st.drain()
    assertEquals(2, made.size) // one denoiser per mic
    assertEquals(setOf("denoise-glasses", "denoise-phone"), threads.toSet())
    assertEquals((1..50).map { (it * 50).toShort() }, out.filter { it.first == Source.GLASSES_WS }.map { it.second })
    assertEquals((1..50).map { (it * 5).toShort() }, out.filter { it.first == Source.PHONE_MIC }.map { it.second })
    st.close()
    Thread.sleep(200)
    assertTrue(made.all { it.closed })
  }

  /** A chunk that waited longer than the limit passes raw, so the delay can't grow without bound. */
  @Test fun lateChunksPassRaw() {
    var now = 10_000_000_000L
    val out = mutableListOf<Short>()
    val st = DenoiseStage({ Halve(mutableSetOf()) }, sink = { _, x, _ -> out += x[0] }, clock = { now }, maxLagNs = 2_000_000_000L)
    st.submit(Source.GLASSES_WS, shortArrayOf(1000), now - 100_000_000L) // waited 0.1 s: cleaned
    st.submit(Source.GLASSES_WS, shortArrayOf(1000), now - 3_000_000_000L) // waited 3 s: raw
    st.drain()
    assertEquals(listOf<Short>(500, 1000), out)
    st.close()
  }

  @Test fun brokenModelFallsBackToRaw() {
    val out = mutableListOf<Short>()
    val logs = mutableListOf<String>()
    val st = DenoiseStage({ error("no model") }, sink = { _, x, _ -> out += x[0] }, log = { logs += it })
    st.submit(Source.GLASSES_WS, shortArrayOf(1234), System.nanoTime())
    st.submit(Source.GLASSES_WS, shortArrayOf(1234), System.nanoTime())
    st.drain()
    assertEquals(listOf<Short>(1234, 1234), out)
    assertEquals(1, logs.count { "failed to start" in it })
    st.close()
  }

  /** Engine that records the first sample of every chunk it gets. */
  private class Capture : Engine {
    override val name = "capture"
    val got = Collections.synchronizedList(mutableListOf<Short>())
    override fun configure(language: String?) {}
    override fun accept(source: Source, samples: ShortArray, listener: EngineListener) { got += samples[0] }
    override fun flush(source: Source?, listener: EngineListener) {}
  }

  @Test fun pipelineFeedsCleanedAudioToTheEngineAndRawToTheRecorder() {
    val e = Capture()
    val p = Pipeline(e)
    val tapped = Collections.synchronizedList(mutableListOf<Short>())
    p.tap = { _, x, _ -> tapped += x[0] }
    p.setDenoiser("halve") { Halve(mutableSetOf()) }
    assertEquals("halve", p.state.value.denoiser)
    p.accept(Source.GLASSES_WS, shortArrayOf(800))
    p.drainAll()
    p.setDenoiser(null, null)
    assertEquals("off", p.state.value.denoiser)
    p.accept(Source.GLASSES_WS, shortArrayOf(800))
    p.drainAll()
    assertEquals(listOf<Short>(400, 800), e.got.toList())
    assertEquals(listOf<Short>(800, 800), tapped.toList())
    p.close()
  }
}
