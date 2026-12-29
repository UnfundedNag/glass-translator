package com.nickjohnson.g2translator.core.mt

import com.nickjohnson.g2translator.core.Translators
import com.nickjohnson.g2translator.core.mt.LangId.Lang
import java.io.File

/**
 * Both directions kept loaded (Opus-MT ~230 MB, tc-bible-big ~700 MB of models), because in conversation mode
 * utterances alternate direction and reloading per utterance would cost seconds. [log] gets one line per translation
 * with its timing. Tags: see [com.nickjohnson.g2translator.core.MtSet].
 */
class OpusMt(
  enPtDir: File, ptEnDir: File, threads: Int = 2, private val log: (String) -> Unit = {},
  enPtTag: String? = ">>pt_br<<", ptEnTag: String? = null, override val name: String = "opus-mt",
) : Translators {
  private val enPt = MarianTranslator(enPtDir, enPtTag, threads)
  private val ptEn = MarianTranslator(ptEnDir, ptEnTag, threads)

  override fun translate(from: Lang, to: Lang, text: String): String {
    if (from == to) return text
    val t0 = System.nanoTime()
    val out = (if (from == Lang.EN) enPt else ptEn).translate(text)
    log("mt ${from.name.lowercase()}->${to.name.lowercase()} ${text.length}->${out.length} chars in ${(System.nanoTime() - t0) / 1_000_000} ms")
    return out
  }

  override fun close() {
    enPt.close()
    ptEn.close()
  }
}
