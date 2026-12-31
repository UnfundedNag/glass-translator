package com.nickjohnson.g2translator.core.mt

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

/**
 * Opus-MT (Marian) translation with onnxruntime, for the Xenova ONNX exports (int8 "quantized" encoder + merged
 * decoder with KV cache). Greedy decoding: ~2-4x faster than the default beam 4 and good enough on our test sentences
 * (golden vectors from the Python reference, ).
 *
 * Files in [dir]: encoder_model_quantized.onnx, decoder_model_merged_quantized.onnx, source.spm, vocab.json.
 * [targetTag] e.g. ">>pt_br<<" for the multi-target en-ROMANCE model, ">>por<<" for tc-bible-big-...-itc; null for
 * single-target models. Also runs the bigger tc-bible-big exports (0.4.8): their KV cache has 16 heads, read from the
 * decoder inputs instead of assumed.
 */
class MarianTranslator(dir: File, private val targetTag: String?, threads: Int = 4) : AutoCloseable {
  private val env = OrtEnvironment.getEnvironment()
  private val opts = OrtSession.SessionOptions().apply {
    setIntraOpNumThreads(threads)
    setInterOpNumThreads(1)
    // ORT's thread pool busy-waits for work by default: fast, but it keeps cores awake between and after runs.
    // Off costs a little latency and saves battery (0.5.1).
    addConfigEntry("session.intra_op.allow_spinning", "0")
    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
  }
  private val encoder = env.createSession(File(dir, "encoder_model_quantized.onnx").path, opts)
  private val decoder = env.createSession(File(dir, "decoder_model_merged_quantized.onnx").path, opts)
  private val spm = SentencePiece.load(File(dir, "source.spm"))
  private val vocab: Map<String, Int>
  private val inverse: Array<String?>
  private val pastNames = decoder.inputNames.filter { it.startsWith("past_key_values.") }.sorted()
  /** empty cache [1, heads, 0, headDim]; heads/headDim are fixed in the export (opus-mt 8x64, tc-big 16x64) */
  private val emptyShape: Map<String, LongArray> = pastNames.associateWith { name ->
    val dims = (decoder.inputInfo.getValue(name).info as ai.onnxruntime.TensorInfo).shape
    longArrayOf(1, dims[1].takeIf { it > 0 } ?: 8, 0, dims[3].takeIf { it > 0 } ?: 64)
  }
  private val unkId: Int
  private val eosId: Int
  private val padId: Int

  init {
    vocab = Json.parseToJsonElement(File(dir, "vocab.json").readText()).jsonObject.mapValues { it.value.jsonPrimitive.int }
    inverse = arrayOfNulls(vocab.values.max() + 1)
    vocab.forEach { (k, v) -> inverse[v] = k }
    unkId = vocab.getValue("<unk>")
    eosId = vocab.getValue("</s>")
    padId = vocab.getValue("<pad>") // also the decoder start token for Marian
  }

  /** = transformers MarianTokenizer: optional >>tag<<, sentencepiece pieces mapped through vocab.json, then </s>. */
  fun encode(text: String): LongArray {
    val ids = mutableListOf<Long>()
    var rest = text
    val tag = Regex("^\\s*(>>.+?<<)\\s*").find(rest)
    if (tag != null) {
      ids += (vocab[tag.groupValues[1]] ?: unkId).toLong()
      rest = rest.substring(tag.range.last + 1)
    }
    spm.encode(rest).mapTo(ids) { (vocab[it] ?: unkId).toLong() }
    ids += eosId.toLong()
    return ids.toLongArray()
  }

  fun decode(ids: List<Int>): String =
    SentencePiece.detokenize(ids.filter { it != eosId && it != padId }.map { inverse.getOrNull(it) ?: "" })

  /**
   * Translate text, one sentence at a time: Marian tends to DROP a sentence when given two at once (seen in the
   * reference run: "Can you speak more slowly? I am still learning Portuguese." lost the question).
   */
  fun translate(text: String): String =
    splitSentences(text).joinToString(" ") { s -> cleanOutput(decode(translateIds(encode((targetTag?.let { "$it " } ?: "") + s)))) }

  /** Greedy decode with the merged decoder's KV cache. Returns output token ids without </s>. */
  fun translateIds(inputIds: LongArray, maxNew: Int = 256): List<Int> {
    val n = inputIds.size.toLong()
    val out = mutableListOf<Int>()
    OnnxTensor.createTensor(env, LongBuffer.wrap(inputIds), longArrayOf(1, n)).use { ids ->
      OnnxTensor.createTensor(env, LongBuffer.wrap(LongArray(inputIds.size) { 1 }), longArrayOf(1, n)).use { mask ->
        encoder.run(mapOf("input_ids" to ids, "attention_mask" to mask)).use { encOut ->
          val hidden = encOut.get(0) as OnnxTensor
          val empty = pastNames.associateWith { OnnxTensor.createTensor(env, FloatBuffer.allocate(0), emptyShape.getValue(it)) }
          var firstStep: OrtSession.Result? = null // holds the encoder K/V for all later steps
          var prevStep: OrtSession.Result? = null
          try {
            var cur = padId.toLong()
            val limit = minOf(maxNew, 3 * inputIds.size + 10)
            for (step in 0 until limit) {
              val useCache = step > 0
              val past = HashMap<String, OnnxTensor>()
              for (name in pastNames) {
                past[name] = when {
                  !useCache -> empty.getValue(name)
                  name.contains(".encoder.") -> firstStep!!.get(name.replace("past_key_values", "present")).get() as OnnxTensor
                  else -> prevStep!!.get(name.replace("past_key_values", "present")).get() as OnnxTensor
                }
              }
              val res = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(cur)), longArrayOf(1, 1)).use { tok ->
                OnnxTensor.createTensor(env, booleanArrayOf(useCache)).use { flag ->
                  decoder.run(
                    past + mapOf(
                      "encoder_attention_mask" to mask, "input_ids" to tok,
                      "encoder_hidden_states" to hidden, "use_cache_branch" to flag,
                    ),
                  )
                }
              }
              // logits [1, 1, vocab]: argmax over the last position, never the pad/start token
              val logits = (res.get(0) as OnnxTensor).floatBuffer
              var bestId = 0
              var bestV = Float.NEGATIVE_INFINITY
              for (i in 0 until logits.remaining()) {
                val v = logits.get(i)
                if (i != padId && v > bestV) { bestV = v; bestId = i }
              }
              if (step == 0) firstStep = res else { if (prevStep !== firstStep) prevStep?.close() }
              prevStep = res
              if (bestId == eosId) break
              out += bestId
              if (cutRepeat(out)) break
              cur = bestId.toLong()
            }
          } finally {
            if (prevStep !== firstStep) prevStep?.close()
            firstStep?.close()
            empty.values.forEach { it.close() }
          }
        }
      }
    }
    return out
  }

  override fun close() {
    decoder.close()
    encoder.close()
    opts.close()
  }

  companion object {
    /** tc-bible-big learned subtitle dialogue dashes: "- É longe?" -> "É longe?" */
    fun cleanOutput(s: String): String = s.replace(Regex("^[-–—]\\s+"), "")

    /**
     * Greedy decoding can loop ("a nice, cold, sweet, sweet, sweet, sweet..." in the 0.4.8 comparison). If the last
     * 1-4 tokens have just repeated [REPEATS] times in a row, drop the extra copies (keep one) and return true = stop.
     */
    fun cutRepeat(out: MutableList<Int>): Boolean {
      for (n in 1..4) {
        if (out.size < n * REPEATS) continue
        val end = out.size
        val unit = out.subList(end - n, end)
        if ((2..REPEATS).all { k -> out.subList(end - k * n, end - (k - 1) * n) == unit }) {
          repeat((REPEATS - 1) * n) { out.removeAt(out.size - 1) }
          return true
        }
      }
      return false
    }
    const val REPEATS = 4

    /** Split after . ! ? … (keeping the mark) when followed by whitespace; never returns blanks. */
    fun splitSentences(text: String): List<String> =
      text.trim().split(Regex("(?<=[.!?…])\\s+")).map { it.trim() }.filter { it.isNotEmpty() }
  }
}
