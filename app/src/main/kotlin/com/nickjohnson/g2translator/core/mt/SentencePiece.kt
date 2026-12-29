package com.nickjohnson.g2translator.core.mt

import java.io.File
import java.text.Normalizer

/**
 * Minimal SentencePiece *unigram* encoder that reads a .spm model file directly (protobuf ModelProto), so tokenization
 * matches what Marian/Opus-MT was trained with. (The Xenova tokenizer.json export lost the normalizer, see .)
 *
 * Normalization approximates SentencePiece's default "nmt_nfkc": NFKC, control chars dropped, whitespace collapsed,
 * a leading "▁" added and spaces replaced by "▁". Verified against the Python sentencepiece library (golden tests).
 */
class SentencePiece(bytes: ByteArray) {
  private class Piece(val text: String, val score: Float, val type: Int)

  private val pieces: List<Piece>
  private val index = HashMap<String, Int>()
  private val maxLen: Int
  private val unkPenalty: Float
  val unkPiece: String
  /** model has <0x00>..<0xFF> pieces (tc-bible-big, 0.4.8): uncovered characters become their UTF-8 bytes, not <unk> */
  val byteFallback: Boolean

  init {
    val list = mutableListOf<Piece>()
    Proto(bytes).forEach { field, r ->
      if (field == 1) { // repeated SentencePiece pieces
        var text = ""
        var score = 0f
        var type = 1
        Proto(r.bytes()).forEach { f, pr ->
          when (f) {
            1 -> text = String(pr.bytes(), Charsets.UTF_8)
            2 -> score = pr.float()
            3 -> type = pr.varint().toInt()
            else -> pr.skip()
          }
        }
        list += Piece(text, score, type)
      } else {
        r.skip()
      }
    }
    pieces = list
    list.forEachIndexed { i, p -> if (p.type == NORMAL || p.type == USER_DEFINED) index[p.text] = i }
    maxLen = list.maxOf { it.text.length }
    unkPenalty = (list.filter { it.type == NORMAL }.minOfOrNull { it.score } ?: 0f) - 10f
    unkPiece = list.firstOrNull { it.type == UNKNOWN }?.text ?: "<unk>"
    byteFallback = list.count { it.type == BYTE } == 256
  }

  fun normalize(text: String): String {
    val n = Normalizer.normalize(text, Normalizer.Form.NFKC)
      .filter { !Character.isISOControl(it) || it == ' ' || it == '\t' || it == '\n' }
      .trim()
      .replace(Regex("\\s+"), " ")
    return if (n.isEmpty()) "" else WS + n.replace(' ', WS)
  }

  /**
   * Viterbi segmentation into pieces (best total score). Characters no piece covers become [unkPiece], or with
   * [byteFallback] one <0xHH> piece per UTF-8 byte (as the sentencepiece library does: "Ô" -> <0xC3> <0x94>).
   */
  fun encode(text: String): List<String> {
    val s = normalize(text)
    if (s.isEmpty()) return emptyList()
    val n = s.length
    val best = FloatArray(n + 1) { Float.NEGATIVE_INFINITY }
    val from = IntArray(n + 1)
    val pieceAt = arrayOfNulls<String>(n + 1)
    best[0] = 0f
    for (i in 0 until n) {
      if (best[i] == Float.NEGATIVE_INFINITY) continue
      var matched = false
      val end = minOf(n, i + maxLen)
      for (j in i + 1..end) {
        val sub = s.substring(i, j)
        val idx = index[sub] ?: continue
        val p = pieces[idx]
        // user-defined symbols always win (as in sentencepiece)
        val sc = best[i] + if (p.type == USER_DEFINED) 0f else p.score
        if (sc > best[j]) { best[j] = sc; from[j] = i; pieceAt[j] = sub }
        if (j == i + Character.charCount(s.codePointAt(i))) matched = true
      }
      if (!matched) {
        val j = i + Character.charCount(s.codePointAt(i))
        val sc = best[i] + unkPenalty
        if (sc > best[j]) { best[j] = sc; from[j] = i; pieceAt[j] = s.substring(i, j) }
      }
    }
    val out = ArrayDeque<String>()
    var k = n
    while (k > 0) {
      val p = pieceAt[k]!!
      when {
        index.containsKey(p) -> out.addFirst(p)
        byteFallback -> p.toByteArray(Charsets.UTF_8).reversed().forEach { b -> out.addFirst(bytePiece(b.toInt() and 0xFF)) }
        else -> out.addFirst(unkPiece)
      }
      k = from[k]
    }
    // sentencepiece merges consecutive unknowns into one <unk>
    val merged = mutableListOf<String>()
    for (p in out) if (!(p == unkPiece && merged.lastOrNull() == unkPiece)) merged += p
    return merged
  }

  companion object {
    const val WS = '▁'
    private const val NORMAL = 1
    private const val UNKNOWN = 2
    private const val USER_DEFINED = 4
    private const val BYTE = 6
    fun bytePiece(b: Int) = "<0x%02X>".format(b)
    private val BYTE_PIECE = Regex("^<0x([0-9A-F]{2})>$")
    /** byte value of a "<0xHH>" piece, else null */
    fun byteOf(piece: String): Int? = BYTE_PIECE.find(piece)?.groupValues?.get(1)?.toInt(16)

    /** Join output pieces into text: runs of <0xHH> pieces are decoded as UTF-8 (tc-bible writes "Ç" as two bytes). */
    fun detokenize(pieces: List<String>): String {
      val sb = StringBuilder()
      val bytes = java.io.ByteArrayOutputStream()
      fun flush() { if (bytes.size() > 0) { sb.append(bytes.toByteArray().toString(Charsets.UTF_8)); bytes.reset() } }
      for (p in pieces) {
        val b = byteOf(p)
        if (b != null) bytes.write(b) else { flush(); sb.append(p) }
      }
      flush()
      return sb.toString().replace(WS, ' ').trim()
    }
    fun load(file: File) = SentencePiece(file.readBytes())
  }
}

/** Tiny protobuf wire-format reader: just enough for sentencepiece ModelProto. */
internal class Proto(private val buf: ByteArray, private var pos: Int = 0, private val end: Int = buf.size) {
  inner class Field(private val wire: Int) {
    fun varint(): Long = readVarint()
    fun float(): Float {
      val v = (buf[pos].toInt() and 0xFF) or ((buf[pos + 1].toInt() and 0xFF) shl 8) or
        ((buf[pos + 2].toInt() and 0xFF) shl 16) or ((buf[pos + 3].toInt() and 0xFF) shl 24)
      pos += 4
      return java.lang.Float.intBitsToFloat(v)
    }
    fun bytes(): ByteArray {
      val len = readVarint().toInt()
      return buf.copyOfRange(pos, pos + len).also { pos += len }
    }
    fun skip() {
      when (wire) {
        0 -> readVarint()
        1 -> pos += 8
        2 -> {
          // NOT `pos += readVarint()`: Kotlin reads pos before readVarint() advances it
          val len = readVarint().toInt()
          pos += len
        }
        5 -> pos += 4
        else -> error("unsupported wire type $wire")
      }
    }
  }

  private fun readVarint(): Long {
    var shift = 0
    var result = 0L
    while (true) {
      val b = buf[pos++].toInt() and 0xFF
      result = result or ((b and 0x7F).toLong() shl shift)
      if (b and 0x80 == 0) return result
      shift += 7
    }
  }

  fun forEach(block: (Int, Field) -> Unit) {
    while (pos < end) {
      val key = readVarint().toInt()
      block(key ushr 3, Field(key and 7))
    }
  }
}
