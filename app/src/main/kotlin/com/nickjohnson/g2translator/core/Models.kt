package com.nickjohnson.g2translator.core

import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URI
import java.security.MessageDigest

/**
 * One-time model download (Nick, ): every file is pinned to an exact commit/release asset and verified by SHA-256,
 * so a repo that changes, moves or gets gated makes the download fail loudly instead of fetching something else.
 * After download the app never touches the network again.
 */
data class ModelFile(val name: String, val url: String, val size: Long, val sha256: String)

enum class ModelKind { VAD, STT_WHISPER, STT_TRANSDUCER, MT_MARIAN, DENOISE, SPEAKER }

/** A translation choice: one model per direction plus the target tags they need. */
data class MtSet(
  val id: String, val label: String, val engineName: String,
  val enPt: ModelSpec, val enPtTag: String?, val ptEn: ModelSpec, val ptEnTag: String?,
) {
  val specs get() = listOf(enPt, ptEn)
  val totalBytes get() = specs.sumOf { it.totalBytes }
}

data class ModelSpec(val id: String, val label: String, val kind: ModelKind, val files: List<ModelFile>, val license: String) {
  val totalBytes: Long get() = files.sumOf { it.size }
}

private fun hf(repo: String, commit: String, name: String, size: Long, sha: String) =
  ModelFile(name, "https://huggingface.co/$repo/resolve/$commit/$name", size, sha)

object ModelCatalog {
  private const val TURBO = "csukuangfj/sherpa-onnx-whisper-turbo"
  private const val TURBO_C = "2ca6ff69fc878651b770880507669577ac41c2ff"
  private const val SMALL = "csukuangfj/sherpa-onnx-whisper-small"
  private const val SMALL_C = "8f3c18b358db4d1f2fc1eae49d75cd20989e4309"
  private const val PARAKEET = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
  private const val PARAKEET_C = "47ae16ffe8296c615b38407145d645adf5f9e8c0"
  private const val WHISPER_VOCAB_FILE_HASH = "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126"

  val sileroVad = ModelSpec(
    "silero-vad", "Silero VAD", ModelKind.VAD,
    listOf(
      ModelFile(
        "silero_vad.onnx", "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
        643_854, "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
      ),
    ),
    "MIT",
  )

  val whisperSmall = ModelSpec(
    "whisper-small", "Whisper small (int8)", ModelKind.STT_WHISPER,
    listOf(
      hf(SMALL, SMALL_C, "small-encoder.int8.onnx", 112_442_483, "4cbe7b22fa9026b843b60a68640c747de05bafb1a11b57edc0e66c232d9f33a9"),
      hf(SMALL, SMALL_C, "small-decoder.int8.onnx", 262_226_114, "acad50b5c782696e91b55914cc5ab4f756f1532f76e22aa6fc615f39fb69a8ee"),
      hf(SMALL, SMALL_C, "small-tokens.txt", 816_730, WHISPER_VOCAB_FILE_HASH),
    ),
    "MIT",
  )

  val whisperTurbo = ModelSpec(
    "whisper-turbo", "Whisper large-v3-turbo (int8)", ModelKind.STT_WHISPER,
    listOf(
      hf(TURBO, TURBO_C, "turbo-encoder.int8.onnx", 674_716_297, "b02dcdf54f348741e93fe732b67d933c8dcb6735655f710640143081db38878b"),
      hf(TURBO, TURBO_C, "turbo-decoder.int8.onnx", 361_080_764, "20accd02388482eb3a46bd615631adfdc85e1eb2c7db9ea3f02a40ffe6b81547"),
      hf(TURBO, TURBO_C, "turbo-tokens.txt", 816_730, WHISPER_VOCAB_FILE_HASH),
    ),
    "MIT",
  )

  val parakeetV3 = ModelSpec(
    "parakeet-v3", "Parakeet TDT 0.6B v3 (int8)", ModelKind.STT_TRANSDUCER,
    listOf(
      hf(PARAKEET, PARAKEET_C, "encoder.int8.onnx", 653_312_901, "269c3819b33395c9a85b68afa6378d76cb52ccb2f38cb9e657285c23e0a1ebe8"),
      hf(PARAKEET, PARAKEET_C, "decoder.int8.onnx", 11_845_274, "0222a86147299d4dee90edf95b6d13827edb42ad8b7c9cf0b2582f030937c0b5"),
      hf(PARAKEET, PARAKEET_C, "joiner.int8.onnx", 6_355_277, "cbd02f3696e9944970111fb439d9c3fd365a80374565f13f2b9c7007d253fc98"),
      hf(PARAKEET, PARAKEET_C, "tokens.txt", 93_939, "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d"),
    ),
    "CC-BY-4.0",
  )

  private const val EN_ROM = "Xenova/opus-mt-en-ROMANCE"
  private const val EN_ROM_C = "9d2ba69ac80c8e8453c3d9a1e2323a0e7b8ca3cd"
  private const val ROM_EN = "Xenova/opus-mt-ROMANCE-en"
  private const val ROM_EN_C = "f60feaabe8bb435a5871e7702b25f53a01e770f8"

  private fun xen(repo: String, commit: String, path: String, size: Long, sha: String) =
    ModelFile(path.substringAfterLast('/'), "https://huggingface.co/$repo/resolve/$commit/$path", size, sha)

  /** Opus-MT en -> ROMANCE, used with the >>pt_br<< target tag (Brazilian Portuguese). */
  val opusEnPt = ModelSpec(
    "opus-en-pt", "Opus-MT en→pt-BR (int8)", ModelKind.MT_MARIAN,
    listOf(
      xen(EN_ROM, EN_ROM_C, "onnx/encoder_model_quantized.onnx", 52_899_742, "b4ddfd9338ba3d7c6b9c2d1410ed94fb7e06741226918cef6148031101bbd019"),
      xen(EN_ROM, EN_ROM_C, "onnx/decoder_model_merged_quantized.onnx", 60_212_804, "b5f6d442da7fa69f9d500df90373d2fdca4f799c43696b41888353b5c3c8eb13"),
      xen(EN_ROM, EN_ROM_C, "source.spm", 779_155, "b1f89e7b05828846baf19109a61029a36838f1c4f3defc218e6aee0ee2787864"),
      xen(EN_ROM, EN_ROM_C, "vocab.json", 1_587_364, "d9c3b6b01d3a9c9403befa60fd17e4a50dc4929698e3d6b9c2e7f066a9d1f041"),
    ),
    "Apache-2.0",
  )

  /** Opus-MT ROMANCE -> en (multi-source; covers pt-BR). */
  val opusPtEn = ModelSpec(
    "opus-pt-en", "Opus-MT pt→en (int8)", ModelKind.MT_MARIAN,
    listOf(
      xen(ROM_EN, ROM_EN_C, "onnx/encoder_model_quantized.onnx", 52_899_741, "13750ba31ee80c88f6bbb28aa03320674c50394efb95f791d5c4f5c8894232bf"),
      xen(ROM_EN, ROM_EN_C, "onnx/decoder_model_merged_quantized.onnx", 60_212_803, "5c0d95a8072a463c747343cf25ac9b4a17e9a90e08131e7efab12691ca13c979"),
      xen(ROM_EN, ROM_EN_C, "source.spm", 800_087, "baeab21ec00d0b490382b82499ef0348235c5a8e75de28aec8290adf62b007c4"),
      xen(ROM_EN, ROM_EN_C, "vocab.json", 1_590_308, "32c8eeec099b448425a7da4e09ec10acbe424a733780c9bcec2062846f03e706"),
    ),
    "Apache-2.0",
  )

  private const val SE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models"

  /** Live noise removal before the voice detector (0.4.5 restaurant test). Tiny and light: ~8% of a core per mic on the dev box. */
  val gtcrn = ModelSpec(
    "gtcrn", "GTCRN noise removal", ModelKind.DENOISE,
    listOf(ModelFile("gtcrn_simple.onnx", "$SE/gtcrn_simple.onnx", 535_638, "e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534")),
    "see upstream (unverified)",
  )

  /** Stronger, heavier noise removal: ~19% of a core per mic on the dev box (more heat). */
  val dpdfnet2 = ModelSpec(
    "dpdfnet2", "DPDFNet2 noise removal", ModelKind.DENOISE,
    listOf(ModelFile("dpdfnet2.onnx", "$SE/dpdfnet2.onnx", 10_249_356, "ce35d6025fc71df0ef10d1540e1b7916837bbfe5f6896deb744508d2cad487a9")),
    "see upstream (unverified)",
  )

  private const val SPK = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models"

  /** "Who is talking" voiceprints (0.4.7); chosen offline on Portuguese speech, see tools/speaker-eval. */
  val voice = ModelSpec(
    "voice", "Voice model (3D-Speaker CAM++)", ModelKind.SPEAKER,
    listOf(ModelFile("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx", "$SPK/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx", 29_596_979, "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5")),
    "Apache-2.0 (3D-Speaker)",
  )

  /**
   * Translation models made with tools/mt-compare (export.py, fix_lm_head.py), hosted as GitHub release assets of
   * this repo. Every file is checked against the sha256 below.
   */
  private const val LAB = "https://github.com/UnfundedNag/glass-translator/releases/download/models-2026-12-28"
  private fun lab(file: String, name: String, size: Long, sha: String) = ModelFile(name, "$LAB/$file", size, sha)
  private fun marian(prefix: String, sizes: LongArray, shas: List<String>) = listOf(
    lab("$prefix.encoder.onnx", "encoder_model_quantized.onnx", sizes[0], shas[0]),
    lab("$prefix.decoder.onnx", "decoder_model_merged_quantized.onnx", sizes[1], shas[1]),
    lab("$prefix.source.spm", "source.spm", sizes[2], shas[2]),
    lab("$prefix.vocab.json", "vocab.json", sizes[3], shas[3]),
  )

  /** "Better" en -> pt: Helsinki-NLP/opus-mt-tc-bible-big-deu_eng_fra_por_spa-itc, >>por<< (FLORES chrF 70.7 vs 66.7) */
  val betterEnPt = ModelSpec(
    "mt-better-en-pt", "tc-bible-big en→pt (int8)", ModelKind.MT_MARIAN,
    marian(
      "tcbible-5-itc", longArrayOf(123_547_606, 196_106_586, 806_917, 1_118_147),
      listOf(
        "931a855b2e19a8df0713fc6951787076f0144f97d7e65127458c589fa496a54f", "b60c1abfb6dacaa6dd2be059f7170711ec3188446701f70babf2975248898315",
        "54be9a51c39e97d551ad21e4c7fd753ef18176f36e7a4546092cc038229a86de", "8727c50665ce323f8e3e48e489f199b7e39b867e52eaac19883cb7b4ef18fb8a",
      ),
    ),
    "Apache-2.0 (Helsinki-NLP)",
  )

  /** "Better" pt -> en: Helsinki-NLP/opus-mt-tc-bible-big-roa-en (FLORES chrF 72.3 vs 69.8) */
  val betterPtEn = ModelSpec(
    "mt-better-pt-en", "tc-bible-big pt→en (int8)", ModelKind.MT_MARIAN,
    marian(
      "tcbible-roa-en", longArrayOf(133_864_405, 216_780_485, 808_605, 1_370_666),
      listOf(
        "73b69eb67cace1c221a978bc84f089a6512c2d960a93061cbdd3be1e7741a624", "3054ad6bf6b692fb441896bc9d17b04b9a265e5702d93b746930978c5ce7ae20",
        "adda68b5bfa9a3dd63794193af5423933eb86896aa2be1f4f8a750994dbee140", "73a3f6c2d9de47e128ae1109ad39a7657e5e316e77308e5ecad3374015bd6b80",
      ),
    ),
    "Apache-2.0 (Helsinki-NLP)",
  )

  /** "Fast": the same Opus-MT models with the output layer kept int8 (fix_lm_head.py): ~3x faster, identical output */
  val fastEnPt = ModelSpec(
    "mt-fast-en-pt", "Opus-MT en→pt-BR, sped up (int8)", ModelKind.MT_MARIAN,
    marian(
      "opusmt-en-romance-fixed", longArrayOf(52_899_742, 93_492_976, 779_155, 1_587_364),
      listOf(
        "b4ddfd9338ba3d7c6b9c2d1410ed94fb7e06741226918cef6148031101bbd019", "d43f24e1edbc86ea73f1081854718e57258e036377e8bdfb793847ae743e6f8a",
        "b1f89e7b05828846baf19109a61029a36838f1c4f3defc218e6aee0ee2787864", "d9c3b6b01d3a9c9403befa60fd17e4a50dc4929698e3d6b9c2e7f066a9d1f041",
      ),
    ),
    "Apache-2.0",
  )

  val fastPtEn = ModelSpec(
    "mt-fast-pt-en", "Opus-MT pt→en, sped up (int8)", ModelKind.MT_MARIAN,
    marian(
      "opusmt-romance-en-fixed", longArrayOf(52_899_741, 93_492_975, 800_087, 1_590_308),
      listOf(
        "13750ba31ee80c88f6bbb28aa03320674c50394efb95f791d5c4f5c8894232bf", "b4889bb6b77828bbac4af59d54d73a8a241f2410b33f857543dd70ff910450a6",
        "baeab21ec00d0b490382b82499ef0348235c5a8e75de28aec8290adf62b007c4", "32c8eeec099b448425a7da4e09ec10acbe424a733780c9bcec2062846f03e706",
      ),
    ),
    "Apache-2.0",
  )

  val better = MtSet("better", "Better", "tc-bible-big", betterEnPt, ">>por<<", betterPtEn, null)
  val fast = MtSet("fast", "Fast", "opus-mt-fast", fastEnPt, ">>pt_br<<", fastPtEn, null)
  /** what 0.4.7 and earlier downloaded from Hugging Face; kept so an existing install still translates */
  val original = MtSet("original", "Original", "opus-mt", opusEnPt, ">>pt_br<<", opusPtEn, null)
  val mtSets = listOf(better, fast, original)
  fun mtSet(id: String?) = mtSets.firstOrNull { it.id == id }

  val stt = listOf(whisperSmall, parakeetV3, whisperTurbo)
  val mt = mtSets.flatMap { it.specs }
  val denoise = listOf(gtcrn, dpdfnet2)
  val all = listOf(sileroVad) + stt + mt + denoise + voice
  fun byId(id: String) = all.firstOrNull { it.id == id }
}

class ModelStore(private val root: File, private val connect: (URI) -> HttpURLConnection = { it.toURL().openConnection() as HttpURLConnection }) {
  fun dir(spec: ModelSpec) = File(root, spec.id)
  fun path(spec: ModelSpec, name: String) = File(dir(spec), name).absolutePath

  /** Installed = marker written after every file passed its checksum, and sizes still match. */
  fun isInstalled(spec: ModelSpec): Boolean =
    File(dir(spec), ".verified").exists() && spec.files.all { File(dir(spec), it.name).length() == it.size }

  /**
   * Downloads missing files (resuming partial ones) and verifies each SHA-256. [progress] gets (bytesDone, bytesTotal).
   * Throws IOException with a readable message on any mismatch; a bad file is deleted so a retry starts clean.
   */
  fun install(spec: ModelSpec, progress: (Long, Long) -> Unit = { _, _ -> }, cancelled: () -> Boolean = { false }) {
    val d = dir(spec).apply { mkdirs() }
    File(d, ".verified").delete()
    var doneBefore = 0L
    for (f in spec.files) {
      val target = File(d, f.name)
      if (target.length() == f.size && sha256(target) == f.sha256) {
        doneBefore += f.size
        progress(doneBefore, spec.totalBytes)
        continue
      }
      target.delete()
      val part = File(d, f.name + ".part")
      if (part.length() > f.size) part.delete()
      download(f, part, cancelled) { n -> progress(doneBefore + n, spec.totalBytes) }
      val got = sha256(part)
      if (got != f.sha256) {
        part.delete()
        throw IOException("${f.name}: checksum mismatch (got ${got.take(12)}…, expected ${f.sha256.take(12)}…)")
      }
      if (!part.renameTo(target)) throw IOException("${f.name}: rename failed")
      doneBefore += f.size
    }
    File(d, ".verified").writeText(spec.files.joinToString("\n") { "${it.sha256}  ${it.name}" } + "\n")
  }

  fun remove(spec: ModelSpec) = dir(spec).deleteRecursively()

  private fun download(f: ModelFile, part: File, cancelled: () -> Boolean, progress: (Long) -> Unit) {
    var have = part.length()
    val conn = connect(URI(f.url)).apply {
      instanceFollowRedirects = true
      connectTimeout = 15_000
      readTimeout = 30_000
      if (have > 0) setRequestProperty("Range", "bytes=$have-")
    }
    try {
      val code = conn.responseCode
      if (code == 200 && have > 0) have = 0 // server ignored Range: start over
      else if (code != 200 && code != 206) throw IOException("${f.name}: HTTP $code")
      RandomAccessFile(part, "rw").use { out ->
        out.setLength(have)
        out.seek(have)
        conn.inputStream.use { input ->
          val buf = ByteArray(1 shl 16)
          var lastReport = 0L
          while (true) {
            if (cancelled()) throw IOException("cancelled")
            val n = input.read(buf)
            if (n < 0) break
            out.write(buf, 0, n)
            have += n
            if (have - lastReport >= 1 shl 20) {
              lastReport = have
              progress(have)
            }
          }
        }
      }
      progress(have)
      if (have != f.size) throw IOException("${f.name}: got $have bytes, expected ${f.size}")
    } finally {
      conn.disconnect()
    }
  }

  companion object {
    fun sha256(file: File): String {
      val md = MessageDigest.getInstance("SHA-256")
      file.inputStream().use { input ->
        val buf = ByteArray(1 shl 16)
        while (true) {
          val n = input.read(buf)
          if (n < 0) break
          md.update(buf, 0, n)
        }
      }
      return md.digest().joinToString("") { "%02x".format(it) }
    }
  }
}
