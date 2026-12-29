package com.nickjohnson.g2translator.engine

import com.k2fsa.sherpa.onnx.OfflineSpeechDenoiserDpdfNetModelConfig
import com.k2fsa.sherpa.onnx.OfflineSpeechDenoiserGtcrnModelConfig
import com.k2fsa.sherpa.onnx.OfflineSpeechDenoiserModelConfig
import com.k2fsa.sherpa.onnx.OnlineSpeechDenoiser
import com.k2fsa.sherpa.onnx.OnlineSpeechDenoiserConfig
import com.nickjohnson.g2translator.core.Denoiser
import com.nickjohnson.g2translator.core.ModelCatalog
import com.nickjohnson.g2translator.core.ModelSpec
import com.nickjohnson.g2translator.core.ModelStore
import com.nickjohnson.g2translator.core.SAMPLE_RATE

/** sherpa-onnx streaming noise removal (GTCRN or DPDFNet2), one instance per mic. */
class SherpaDenoiser(store: ModelStore, spec: ModelSpec) : Denoiser {
  override val name = spec.id
  private val d: OnlineSpeechDenoiser

  init {
    val file = store.path(spec, spec.files.first().name)
    val model = if (spec.id == ModelCatalog.dpdfnet2.id) {
      OfflineSpeechDenoiserModelConfig(dpdfnet = OfflineSpeechDenoiserDpdfNetModelConfig(model = file), numThreads = 1)
    } else {
      OfflineSpeechDenoiserModelConfig(gtcrn = OfflineSpeechDenoiserGtcrnModelConfig(model = file), numThreads = 1)
    }
    d = OnlineSpeechDenoiser(null, OnlineSpeechDenoiserConfig(model = model))
    if (d.sampleRate != SAMPLE_RATE) {
      d.release()
      error("${spec.id} runs at ${d.sampleRate} Hz, the pipeline at $SAMPLE_RATE")
    }
  }

  override fun run(samples: FloatArray): FloatArray = d.run(samples, SAMPLE_RATE).samples

  override fun close() = d.release()
}
