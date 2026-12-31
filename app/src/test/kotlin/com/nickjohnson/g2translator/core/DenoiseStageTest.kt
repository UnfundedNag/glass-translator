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

  /** costs [costNs] of the fake clock per chunk */
  private class Slow(val clock: LongArray, val costNs: Long, override val name: String) : Denoiser {
    var closed = false
    override fun run(samples: FloatArray): FloatArray { clock[0] += costNs; return samples }
    override fun close() { closed = true }
  }

  /** 0.6.2: a model that can't keep up (DPDFNet2 on a warm phone) is swapped for the lighter one, once. */
  @Test fun tooSlowModelSwitchesToFallback() {
    val now = longArrayOf(10_000_000_000L)
    val logs = mutableListOf<String>()
    val heavy = Slow(now, 45_000_000L, "dpdfnet2") // 45 ms per 50 ms chunk = 900 ms per s
    var light: Slow? = null
    val st = DenoiseStage({ heavy }, sink = { _, _, _ -> }, log = { logs += it }, clock = { now[0] }, maxLagNs = Long.MAX_VALUE,
      fallback = { Slow(now, 5_000_000L, "gtcrn").also { light = it } })
    val chunk = ShortArray(SAMPLE_RATE / 20)
    repeat(400) { st.submit(Source.GLASSES_WS, chunk, now[0]) } // 2 windows of 10 s
    st.drain()
    assertTrue(heavy.closed)
    assertEquals("gtcrn", st.fellBackTo)
    assertEquals(1, logs.count { "too slow" in it && "switched to gtcrn" in it })
    repeat(800) { st.submit(Source.GLASSES_WS, chunk, now[0]) } // the light one is fast: no more switching
    st.drain()
    assertEquals(1, logs.count { "switched" in it })
    assertTrue(light != null && !light!!.closed)
    st.close()
  }

  /** one slow window (a burst) is not enough, and a fast model never switches */
  @Test fun oneSlowWindowDoesNotSwitch() {
    val now = longArrayOf(10_000_000_000L)
    var cost = 45_000_000L
    val d = object : Denoiser {
      override val name = "dpdfnet2"
      override fun run(samples: FloatArray): FloatArray { now[0] += cost; return samples }
    }
    val st = DenoiseStage({ d }, sink = { _, _, _ -> }, clock = { now[0] }, maxLagNs = Long.MAX_VALUE, fallback = { error("should not be used") })
    val chunk = ShortArray(SAMPLE_RATE / 20)
    repeat(400) { st.submit(Source.GLASSES_WS, chunk, now[0]); if (it == 199) st.drain().also { cost = 10_000_000L } }
    st.drain()
    assertEquals(null, st.fellBackTo)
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
    p.setDenoiser(null, make = null)
    assertEquals("off", p.state.value.denoiser)
    p.accept(Source.GLASSES_WS, shortArrayOf(800))
    p.drainAll()
    assertEquals(listOf<Short>(400, 800), e.got.toList())
    assertEquals(listOf<Short>(800, 800), tapped.toList())
    p.close()
  }

  /** Quiet gate: after 3 s near the noise floor the model is skipped (audio 20 dB down); a louder chunk reopens it. */
  @Test fun quietGateSkipsModelInSilenceAndReopensOnSpeech() {
    val threads = Collections.synchronizedSet(mutableSetOf<String>())
    var calls = 0
    val out = mutableListOf<Short>()
    val st = DenoiseStage({ object : Denoiser {
      override val name = "count"
      override fun run(samples: FloatArray): FloatArray { calls++; threads += "x"; return samples }
    } }, sink = { _, x, _ -> out += x[0] }, quietGate = true)
    val quiet = ShortArray(800) { 100 }     // 50 ms chunks at the noise floor
    val loud = ShortArray(800) { 5000 }      // 34 dB above it: speech
    repeat(100) { st.submit(Source.GLASSES_WS, quiet, System.nanoTime()) }   // 5 s of quiet
    st.drain()
    assertEquals(59, calls)                  // the model ran until 3 s of quiet
    assertEquals(10.toShort(), out.last())   // then audio passed 20 dB down
    st.submit(Source.GLASSES_WS, loud, System.nanoTime())
    st.drain()
    assertEquals(60, calls)                  // speech: the model is back at once
    assertEquals(5000.toShort(), out.last())
    st.close()
  }

  @Test fun gateOffRunsModelOnEveryChunk() {
    var calls = 0
    val st = DenoiseStage({ object : Denoiser {
      override val name = "count"
      override fun run(samples: FloatArray): FloatArray { calls++; return samples }
    } }, sink = { _, _, _ -> })
    repeat(100) { st.submit(Source.GLASSES_WS, ShortArray(800) { 100 }, System.nanoTime()) }
    st.drain()
    assertEquals(100, calls)
    st.close()
  }
}
