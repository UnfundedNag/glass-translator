package com.nickjohnson.g2translator.core

import kotlin.math.max
import kotlin.math.sqrt

/**
 * Placeholder engine (no model): a simple energy VAD per source that cuts utterances, so plumbing, protocol and timings
 * can be tested without downloads. "Transcript" = utterance length + loudness. Loudness-only, so steady noise can hold
 * an utterance open (Nick saw this in step 1); the real engine uses Silero VAD.
 */
class StubEngine(
  private val clock: () -> Long = System::nanoTime,
  private val hangoverMs: Int = 600,
  private val minSpeechMs: Int = 250,
) : Engine {
  override val name = "stub-vad"
  override val placeholder = true

  private inner class State(val source: Source) {
    val frame = SAMPLE_RATE / 50 // 20 ms
    val pending = ShortArray(frame)
    var pendingLen = 0
    var noiseFloor = 300.0
    var inSpeech = false
    var speechFrames = 0
    var silenceFrames = 0
    var peakRms = 0.0
    var id = 0L
    var lastPartialFrames = 0

    fun accept(samples: ShortArray, l: EngineListener) {
      var i = 0
      while (i < samples.size) {
        val n = minOf(frame - pendingLen, samples.size - i)
        System.arraycopy(samples, i, pending, pendingLen, n)
        pendingLen += n
        i += n
        if (pendingLen == frame) {
          processFrame(rms(pending), l)
          pendingLen = 0
        }
      }
    }

    private fun processFrame(level: Double, l: EngineListener) {
      val speech = level > max(noiseFloor * 3.0, 500.0)
      if (!inSpeech) {
        noiseFloor = 0.95 * noiseFloor + 0.05 * level
        if (speech) {
          inSpeech = true
          id++
          speechFrames = 1
          silenceFrames = 0
          peakRms = level
          lastPartialFrames = 0
        }
        return
      }
      speechFrames++
      peakRms = max(peakRms, level)
      silenceFrames = if (speech) 0 else silenceFrames + 1
      if (speechFrames - lastPartialFrames >= 25) {
        lastPartialFrames = speechFrames
        l.onPartial(source, id, "… speaking ${"%.1f".format(speechFrames * 0.02)} s")
      }
      if (silenceFrames * 20 >= hangoverMs) finish(l, eosNs = clock() - silenceFrames * 20_000_000L)
    }

    fun finish(l: EngineListener, eosNs: Long) {
      if (!inSpeech) return
      val voicedMs = (speechFrames - silenceFrames) * 20L
      inSpeech = false
      if (voicedMs < minSpeechMs) return
      l.onTranscript(source, id, "[utterance ${"%.1f".format(voicedMs / 1000.0)} s, peak ${peakRms.toInt()}]", eosNs, clock(), voicedMs)
    }
  }

  private val states = HashMap<Source, State>()

  override fun configure(language: String?) = states.clear()

  override fun accept(source: Source, samples: ShortArray, listener: EngineListener) =
    states.getOrPut(source) { State(source) }.accept(samples, listener)

  override fun flush(source: Source?, listener: EngineListener) {
    states.values.filter { source == null || it.source == source }.forEach { it.finish(listener, clock()) }
  }

  private fun rms(buf: ShortArray): Double {
    var sum = 0.0
    for (s in buf) sum += s.toDouble() * s
    return sqrt(sum / buf.size)
  }
}
