package com.nickjohnson.g2translator

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import java.io.File
import java.io.PrintWriter
import java.io.StringWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Crash evidence without adb: Android 11+ keeps why this app's process died (Java crash, native crash in
 * sherpa/onnxruntime, low-memory kill, ...) plus, for native crashes, the tombstone. We read our own history on start,
 * keep Java stack traces ourselves, and persist the log so the lines before a crash survive it.
 */
object Diagnostics {
  private lateinit var dir: File
  private val ts = SimpleDateFormat("MM-dd HH:mm:ss", Locale.US)

  val logFile get() = File(dir, "log.txt")
  private val javaCrashFile get() = File(dir, "java-crash.txt")
  private val exitsFile get() = File(dir, "exits.txt")
  /** the few lines that matter over a whole session (battery, mic, service, mode); the full log fills in minutes */
  private val summaryFile get() = File(dir, "summary.txt")
  private val summaryMarkers = listOf(" status: ", " service ", " mode: ", " phone mic o", " client ", "CRASH", "threshold", "MISSED")

  fun init(ctx: Context) {
    dir = File(ctx.filesDir, "diag").apply { mkdirs() }
    val previous = Thread.getDefaultUncaughtExceptionHandler()
    Thread.setDefaultUncaughtExceptionHandler { t, e ->
      try {
        val sw = StringWriter()
        e.printStackTrace(PrintWriter(sw))
        javaCrashFile.writeText("${ts.format(Date())} thread=${t.name}\n$sw")
        appendLog("CRASH (Java) in ${t.name}: $e")
      } catch (_: Throwable) {}
      previous?.uncaughtException(t, e)
    }
    exitsFile.writeText(describeExits(ctx))
  }

  fun appendLog(line: String) {
    if (!::dir.isInitialized) return
    try {
      val f = logFile
      if (f.length() > 512 * 1024) f.writeText(f.readLines().takeLast(1500).joinToString("\n", postfix = "\n"))
      f.appendText(line + "\n")
      if (summaryMarkers.any { it in line }) {
        val sf = summaryFile
        if (sf.length() > 64 * 1024) sf.writeText(sf.readLines().takeLast(400).joinToString("\n", postfix = "\n"))
        sf.appendText("${ts.format(Date()).take(5)} $line\n")
      }
    } catch (_: Exception) {}
  }

  fun lastExitsSummary(): String = if (::dir.isInitialized && exitsFile.exists()) exitsFile.readText() else ""

  /** Everything needed to diagnose a crash, as one paste-able text. */
  fun report(): String = buildString {
    appendLine("=== G2 Translator ${BuildConfig.VERSION_NAME} diagnostics, ${ts.format(Date())}")
    appendLine("=== last process exits (newest first)")
    appendLine(lastExitsSummary())
    if (javaCrashFile.exists()) {
      appendLine("=== last Java crash")
      appendLine(javaCrashFile.readText().take(6000))
    }
    appendLine("=== session summary (status every minute, mic, service; last 300)")
    if (summaryFile.exists()) summaryFile.readLines().takeLast(300).forEach { appendLine(it) }
    // 400, not 120: a dropout early in a long session must still be in the report (Nick, car test 2026-12-21)
    appendLine("=== log (last 400 lines)")
    if (logFile.exists()) logFile.readLines().takeLast(400).forEach { appendLine(it) }
  }

  private fun describeExits(ctx: Context): String {
    val am = ctx.getSystemService(ActivityManager::class.java)
    val exits = am.getHistoricalProcessExitReasons(ctx.packageName, 0, 6)
    if (exits.isEmpty()) return "(none recorded)\n"
    return buildString {
      for (e in exits) {
        appendLine(
          "${ts.format(Date(e.timestamp))}  ${reasonName(e.reason)}  status=${e.status}  " +
            "pss=${e.pss / 1024}MB rss=${e.rss / 1024}MB  importance=${e.importance}  ${e.description ?: ""}",
        )
        if (e.reason == ApplicationExitInfo.REASON_CRASH_NATIVE) appendLine(nativeSummary(e))
      }
    }
  }

  /**
   * Native crash tombstones come as protobuf. Rather than parse it, pull out the readable strings (signal, abort
   * message, library + function names of the backtrace), which is what we need to see where it died.
   */
  private fun nativeSummary(e: ApplicationExitInfo): String = try {
    val bytes = e.traceInputStream?.use { it.readBytes() } ?: return "    (no tombstone)"
    val runs = Regex("[\\x20-\\x7e]{6,}").findAll(String(bytes, Charsets.ISO_8859_1)).map { it.value }.toList()
    val interesting = runs.filter {
      it.contains("signal", true) || it.contains("abort", true) || it.contains("SIG") || it.contains(".so") ||
        it.contains("sherpa", true) || it.contains("onnx", true) || it.contains("Ort", false) || it.contains("fault", true) ||
        it.contains("std::", false) || it.contains("terminate", true) || it.contains("exception", true)
    }.distinct().take(60)
    "    tombstone (${bytes.size} bytes):\n" + interesting.joinToString("\n") { "      " + it.take(200) }
  } catch (t: Throwable) {
    "    (tombstone unreadable: $t)"
  }

  private fun reasonName(r: Int) = when (r) {
    ApplicationExitInfo.REASON_ANR -> "ANR"
    ApplicationExitInfo.REASON_CRASH -> "CRASH_JAVA"
    ApplicationExitInfo.REASON_CRASH_NATIVE -> "CRASH_NATIVE"
    ApplicationExitInfo.REASON_DEPENDENCY_DIED -> "DEPENDENCY_DIED"
    ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "EXCESSIVE_RESOURCE_USAGE"
    ApplicationExitInfo.REASON_EXIT_SELF -> "EXIT_SELF"
    ApplicationExitInfo.REASON_FREEZER -> "FREEZER"
    ApplicationExitInfo.REASON_INITIALIZATION_FAILURE -> "INITIALIZATION_FAILURE"
    ApplicationExitInfo.REASON_LOW_MEMORY -> "LOW_MEMORY"
    ApplicationExitInfo.REASON_OTHER -> "OTHER"
    ApplicationExitInfo.REASON_PERMISSION_CHANGE -> "PERMISSION_CHANGE"
    ApplicationExitInfo.REASON_SIGNALED -> "SIGNALED"
    ApplicationExitInfo.REASON_USER_REQUESTED -> "USER_REQUESTED"
    ApplicationExitInfo.REASON_USER_STOPPED -> "USER_STOPPED"
    else -> "reason$r"
  }
}
