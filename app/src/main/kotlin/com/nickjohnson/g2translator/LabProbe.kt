package com.nickjohnson.g2translator

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.os.SystemClock
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit

/**
 * Lab checks (0.6.1): no timer. A check (one ping + one 12 KB upload, never speech) runs only
 *  - when the network changes (Wi-Fi <-> mobile data, a new Wi-Fi), at once, and
 *  - when the lab is benched for being slow or failing: after 5, 10, 30, then every 120 s ([PathChooser.LADDER_SEC]).
 * While the lab answers well, real decodes keep the estimate current and nothing extra is sent. Nothing at all is sent
 * on a network the lab is not allowed on (Wi-Fi only mode on mobile data), or when the lab path is off.
 */
object LabProbe {
  @Volatile var last: String = ""
    private set
  private val exec = Executors.newSingleThreadScheduledExecutor { r -> Thread(r, "labprobe").apply { isDaemon = true } }
  private var pending: ScheduledFuture<*>? = null
  private var callback: ConnectivityManager.NetworkCallback? = null
  @Volatile private var ctx: Context? = null
  @Volatile private var lastNet = ""

  @Synchronized fun start(c: Context) {
    if (callback != null) return
    ctx = c.applicationContext
    lastNet = networkNow(c)
    val cm = c.getSystemService(ConnectivityManager::class.java) ?: return
    // the real transports (not the WireGuard VPN on top): Wi-Fi joined/lost, mobile data up/down
    val cb = object : ConnectivityManager.NetworkCallback() {
      override fun onAvailable(network: Network) = changed()
      override fun onLost(network: Network) = changed()
    }
    runCatching { cm.registerNetworkCallback(NetworkRequest.Builder().build(), cb) }
      .onSuccess { callback = cb }.onFailure { AppGraph.log("lab: network watch unavailable: $it") }
    checkIn(3_000)
  }

  @Synchronized fun stop() {
    pending?.cancel(false)
    pending = null
    callback?.let { cb -> runCatching { ctx?.getSystemService(ConnectivityManager::class.java)?.unregisterNetworkCallback(cb) } }
    callback = null
  }

  /** run a check after [delayMs] (replaces any check already waiting) */
  @Synchronized fun checkIn(delayMs: Long) {
    if (callback == null && ctx == null) return
    pending?.cancel(false)
    pending = exec.schedule({ runCatching { check() }.onFailure { AppGraph.log("lab check error: $it") } }, delayMs, TimeUnit.MILLISECONDS)
  }

  private fun changed() {
    // callbacks come in bursts while networks settle: act on the network 2 s later, if it really is different
    exec.schedule({
      val c = ctx ?: return@schedule
      val now = networkNow(c)
      netCache = now to SystemClock.elapsedRealtime()
      if (now != lastNet) {
        AppGraph.log("network: $lastNet -> $now")
        lastNet = now
        LabStt.chooser.networkChanged()
        checkIn(0)
      }
    }, 2, TimeUnit.SECONDS)
  }

  @Volatile private var netCache = "" to 0L

  /** current network, cached 10 s (asked on every utterance) */
  fun network(c: Context): String {
    val (v, at) = netCache
    if (v.isNotEmpty() && SystemClock.elapsedRealtime() - at < 10_000) return v
    return networkNow(c).also { netCache = it to SystemClock.elapsedRealtime() }
  }

  /** may the lab be used (and checked) on the current network? */
  fun allowedHere(c: Context): Boolean {
    if (!LabStt.configured()) return false
    if (AppGraph.labMode.value == "always") return true
    val n = network(c)
    return n.startsWith("wifi") || n.startsWith("ethernet")
  }

  private fun networkNow(c: Context): String {
    val cm = c.getSystemService(ConnectivityManager::class.java) ?: return "?"
    // WireGuard is the active (VPN) network; the transport underneath is found among all networks
    @Suppress("DEPRECATION")
    val caps = cm.allNetworks.mapNotNull { cm.getNetworkCapabilities(it) }
    val vpn = caps.any { it.hasTransport(NetworkCapabilities.TRANSPORT_VPN) }
    val under = when {
      caps.any { it.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) && !it.hasTransport(NetworkCapabilities.TRANSPORT_VPN) } -> "wifi"
      caps.any { it.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) } -> "cellular"
      caps.any { it.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET) } -> "ethernet"
      else -> "none"
    }
    return under + if (vpn) "+vpn" else ""
  }

  private fun request(body: ByteArray?): Long {
    val t0 = System.nanoTime()
    val c = URL(AppGraph.labUrl.value.trim().trimEnd('/') + "/ping").openConnection() as HttpURLConnection
    c.connectTimeout = 3000
    c.readTimeout = 3000
    try {
      if (body != null) {
        c.requestMethod = "POST"
        c.doOutput = true
        c.setFixedLengthStreamingMode(body.size)
        c.outputStream.use { it.write(body) }
      }
      c.inputStream.use { it.readBytes() }
      if (c.responseCode != 200) error("HTTP ${c.responseCode}")
    } finally {
      c.disconnect()
    }
    return (System.nanoTime() - t0) / 1_000_000
  }

  private fun check() {
    val c = ctx ?: return
    if (!allowedHere(c)) { last = if (LabStt.configured()) "lab: not on this network" else ""; return }
    val net = network(c)
    val now = SystemClock.elapsedRealtime()
    val next = try {
      request(null)                          // opens the connection (and wakes the radio): not counted
      val rtt = request(null)
      val up = request(ByteArray(12_000))
      val n = LabStt.chooser.checked(rtt, up, now)
      last = "lab $net: rtt $rtt ms, 12 KB $up ms, " + if (n == null) "using lab" else "phone, recheck in ${n / 1000} s"
      n
    } catch (e: Exception) {
      val n = LabStt.chooser.strike(now)
      last = "lab $net: unreachable (${e.javaClass.simpleName}), recheck in ${n / 1000} s"
      n
    }
    AppGraph.log(last)
    if (next != null) checkIn(next)
  }
}
