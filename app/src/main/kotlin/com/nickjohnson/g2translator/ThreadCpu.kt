package com.nickjohnson.g2translator

import java.io.File

/**
 * Per-thread CPU since the previous call, grouped by thread name, from /proc/self/task (0.5.2). The status line's
 * "cpu 25%" said how much, not where: this says e.g. "denoise-glasses 9%, pipeline 7%, WebSocketWorker 2%".
 */
object ThreadCpu {
  private var last = HashMap<Int, Long>()
  private var lastMs = 0L

  @Synchronized fun top(n: Int = 6): String {
    val now = android.os.SystemClock.elapsedRealtime()
    val cur = HashMap<Int, Long>()
    val names = HashMap<Int, String>()
    File("/proc/self/task").listFiles()?.forEach { d ->
      val tid = d.name.toIntOrNull() ?: return@forEach
      val s = try { File(d, "stat").readText() } catch (e: Exception) { return@forEach }
      val l = s.indexOf('(')
      val r = s.lastIndexOf(')')
      if (l < 0 || r < l) return@forEach
      val f = s.substring(r + 2).split(' ')
      // fields after ")": state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime stime
      cur[tid] = (f.getOrNull(11)?.toLongOrNull() ?: 0L) + (f.getOrNull(12)?.toLongOrNull() ?: 0L)
      names[tid] = s.substring(l + 1, r)
    }
    val wall = now - lastMs
    val out = if (lastMs == 0L || wall <= 0) "" else {
      val by = HashMap<String, Long>()
      for ((tid, t) in cur) {
        val d = t - (last[tid] ?: 0L)
        if (d > 0) group(names[tid] ?: "?").let { by[it] = (by[it] ?: 0L) + d }
      }
      // clock ticks are 10 ms: percent of one core = ticks * 10 ms / wall ms * 100
      by.entries.sortedByDescending { it.value }.take(n).joinToString(", ") { "${it.key} ${it.value * 1000 / wall}%" }
    }
    last = cur
    lastMs = now
    return out
  }

  /** "pool-3-thread-2" -> "pool-thread", "ORT 3" -> "ORT": threads doing the same job add up */
  fun group(name: String) = name.replace(Regex("[-_ #:]?\\d+"), "").ifEmpty { name }
}
