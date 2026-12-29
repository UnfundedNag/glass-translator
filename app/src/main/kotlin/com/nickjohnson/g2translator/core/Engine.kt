package com.nickjohnson.g2translator.core

/**
 * Speech -> text, per audio source. Each source (phone mic, glasses) has its own voice-activity state, because in
 * conversation mode both mics run at once; the speech-to-text model itself is shared. Translation happens in the
 * Pipeline, after the engine. Called from the single pipeline thread only.
 */
interface Engine {
  val name: String

  /** True for the stub: its "transcripts" are placeholders and must never be translated or shown as speech. */
  val placeholder: Boolean get() = false

  /** Spoken language for models that need it (Whisper): "en", "pt", or null = detect it (Parakeet always detects). */
  fun configure(language: String?)

  fun accept(source: Source, samples: ShortArray, listener: EngineListener)

  /** End the current utterance of [source] now (null = all sources). */
  fun flush(source: Source?, listener: EngineListener)

  fun close() {}
}

interface EngineListener {
  /** Progress note while someone speaks ("… listening 2.0 s"), no transcript yet. */
  fun onPartial(source: Source, id: Long, text: String)

  /**
   * Interim transcript of the utterance SO FAR (streaming, : long talkers made people wait 15+ s). Replaced by
   * [onTranscript] when the utterance ends. [continued] = this utterance is the rest of one that was cut at
   * [Segmenter.MAX_SEC] (same speaker, still talking), so the caller may keep the previous piece's language.
   */
  fun onPartialTranscript(source: Source, id: Long, text: String, continued: Boolean = false, audio: FloatArray? = null) {}

  /**
   * [eosNs] = when speech ended (System.nanoTime), [textNs] = when the transcript was ready. [audio] (here and in
   * [onPartialTranscript]) = the utterance's 16 kHz samples, for speaker recognition; null from engines without it.
   */
  fun onTranscript(source: Source, id: Long, text: String, eosNs: Long, textNs: Long, audioMs: Long, audio: FloatArray? = null)

  /** How far behind real time the pipeline is (ms of queued work). Engines skip optional work (interims) when behind. */
  fun backlogMs(): Long = 0

  /** Phone is hot (thermal status >= moderate): engines do less optional work (fewer interim decodes). */
  fun hot(): Boolean = false
}
