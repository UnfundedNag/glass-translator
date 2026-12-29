package com.nickjohnson.g2translator.engine

import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractor
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractorConfig
import com.nickjohnson.g2translator.core.ModelSpec
import com.nickjohnson.g2translator.core.ModelStore
import com.nickjohnson.g2translator.core.SAMPLE_RATE
import com.nickjohnson.g2translator.core.VoiceEmbedder

/** sherpa-onnx speaker embedding ("voiceprint") model, one per app; called on the pipeline thread only. */
class SherpaVoice(store: ModelStore, spec: ModelSpec) : VoiceEmbedder {
  override val name = spec.id
  private val ex = SpeakerEmbeddingExtractor(
    null,
    SpeakerEmbeddingExtractorConfig(model = store.path(spec, spec.files.first().name), numThreads = 1, debug = false, provider = "cpu"),
  )

  override fun embed(samples: FloatArray): FloatArray {
    val st = ex.createStream()
    try {
      st.acceptWaveform(samples, SAMPLE_RATE)
      st.inputFinished()
      check(ex.isReady(st)) { "voice model: not enough audio (${samples.size} samples)" }
      return ex.compute(st)
    } finally {
      st.release()
    }
  }

  override fun close() = ex.release()
}
