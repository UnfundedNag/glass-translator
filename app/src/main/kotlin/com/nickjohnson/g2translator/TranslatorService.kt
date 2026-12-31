package com.nickjohnson.g2translator

import android.Manifest
import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.BatteryManager
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import com.nickjohnson.g2translator.core.LocalWsServer
import com.nickjohnson.g2translator.core.PORT
import com.nickjohnson.g2translator.core.SAMPLE_RATE
import com.nickjohnson.g2translator.core.Source

/**
 * Foreground service that keeps the pipeline alive with the screen off: the loopback WebSocket server for the glasses,
 * plus optional phone-mic capture. Type "microphone" because it records; Android only allows starting it while the
 * app is in the foreground with RECORD_AUDIO granted, so the UI starts it.
 */
class TranslatorService : Service() {
  private var server: LocalWsServer? = null
  private var wakeLock: PowerManager.WakeLock? = null
  @Volatile private var micThread: Thread? = null
  private val ticker = Handler(Looper.getMainLooper())
  /** heat changes as they happen (the once-a-minute status line is too slow to react to) */
  private val thermalListener = PowerManager.OnThermalStatusChangedListener { level ->
    AppGraph.log("thermal -> $level")
    AppGraph.pipeline.setThermal(level)
  }

  /**
   * Once a minute: battery, screen, thermal state, memory, glasses mic and how far behind real time we are. Answers
   * "how much battery does an hour cost", "did the glasses mic stop" and "is the phone slower in a pocket".
   */
  private val status = object : Runnable {
    private var lastCpuMs = -1L
    private var lastWallMs = 0L

    override fun run() {
      val cpuMs = android.os.Process.getElapsedCpuTime()
      val wallMs = android.os.SystemClock.elapsedRealtime()
      val cpu = if (lastCpuMs < 0 || wallMs <= lastWallMs) "" else ", cpu ${(cpuMs - lastCpuMs) * 100 / (wallMs - lastWallMs)}%"
      lastCpuMs = cpuMs
      lastWallMs = wallMs
      val pm = getSystemService(POWER_SERVICE) as PowerManager
      val bm = getSystemService(BATTERY_SERVICE) as BatteryManager
      val st = AppGraph.pipeline.state.value
      AppGraph.log(
        "status: battery ${bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)}%" +
          (if (bm.isCharging) " charging" else "") +
          ", screen ${if (pm.isInteractive) "on" else "off"}, thermal ${pm.currentThermalStatus}" +
          ", pss ${android.os.Debug.getPss() / 1024} MB, glasses mic ${st.glassesMic ?: "not connected"}" +
          ", backlog ${AppGraph.pipeline.backlogNs / 1_000_000} ms" + cpu +
          ", live text ${if (AppGraph.liveText.value) "every ${AppGraph.liveTextEvery.value.toInt()} s" else "off"}" +
          ", noise ${AppGraph.denoise.value ?: "off"}${AppGraph.pipeline.denoiseFellBackTo()?.let { " -> $it (too slow)" } ?: ""}${if (AppGraph.denoise.value != null && AppGraph.quietGate.value) " (quiet skip)" else ""}" +
          LabProbe.last.let { if (it.isEmpty()) "" else ", $it" } +
          LabStt.usage().let { if (it.isEmpty()) "" else ", $it" } +
          runCatching { ThreadCpu.top() }.getOrDefault("").let { if (it.isEmpty()) "" else ", threads: $it" },
      )
      ticker.postDelayed(this, 60_000)
    }
  }

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onCreate() {
    super.onCreate()
    AppGraph.init(applicationContext)
    startForeground(NOTIFICATION_ID, notification(), ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
    wakeLock = (getSystemService(POWER_SERVICE) as PowerManager)
      .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "G2Translator:pipeline")
      .apply { acquire() }
    server = LocalWsServer(AppGraph.pipeline, PORT, AppGraph::log).also { it.start() }
    AppGraph.serviceRunning.value = true
    AppGraph.log("service started")
    ticker.post(status)
    LabProbe.start(applicationContext)
    // fires once right away with the current status
    (getSystemService(POWER_SERVICE) as PowerManager).addThermalStatusListener(mainExecutor, thermalListener)
  }

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    when (intent?.action) {
      ACTION_MIC_ON -> startMic()
      ACTION_MIC_OFF -> stopMic()
      ACTION_MIC_RESTART -> if (micThread != null) { stopMic(); startMic() }
      ACTION_STOP -> {
        stopSelf()
        return START_NOT_STICKY
      }
    }
    return START_STICKY
  }

  override fun onDestroy() {
    ticker.removeCallbacks(status)
    LabProbe.stop()
    (getSystemService(POWER_SERVICE) as PowerManager).removeThermalStatusListener(thermalListener)
    stopMic()
    try {
      server?.stop(1000)
    } catch (e: Exception) {
      AppGraph.log("server stop: $e")
    }
    server = null
    AppGraph.pipeline.sourceStopped(Source.GLASSES_WS)
    AppGraph.pipeline.setClients(0)
    wakeLock?.takeIf { it.isHeld }?.release()
    AppGraph.serviceRunning.value = false
    AppGraph.log("service stopped")
    super.onDestroy()
  }

  @SuppressLint("MissingPermission") // checked just below
  private fun startMic() {
    if (micThread != null) return
    if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
      AppGraph.log("phone mic: RECORD_AUDIO not granted")
      return
    }
    val minBuf = AudioRecord.getMinBufferSize(SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
    // VOICE_RECOGNITION = (nearly) unprocessed; VOICE_COMMUNICATION = the phone-call path with the Pixel's own
    // multi-mic noise suppression and echo cancellation (0.4.5 switch, to compare in restaurant noise)
    val voiceCall = AppGraph.micVoiceCall.value
    val rec = AudioRecord(
      if (voiceCall) MediaRecorder.AudioSource.VOICE_COMMUNICATION else MediaRecorder.AudioSource.VOICE_RECOGNITION, SAMPLE_RATE,
      AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(minBuf, SAMPLE_RATE), // >= 0.5 s buffer
    )
    if (rec.state != AudioRecord.STATE_INITIALIZED) {
      AppGraph.log("phone mic: AudioRecord init failed")
      rec.release()
      return
    }
    val t = Thread({
      val buf = ShortArray(SAMPLE_RATE / 20) // 50 ms, same cadence as the glasses
      rec.startRecording()
      AppGraph.phoneMicOn.value = true
      AppGraph.log("phone mic on (${if (voiceCall) "voice call" else "speech"}, noise suppressor available: ${android.media.audiofx.NoiseSuppressor.isAvailable()})")
      try {
        while (!Thread.currentThread().isInterrupted) {
          val n = rec.read(buf, 0, buf.size)
          if (n > 0) AppGraph.pipeline.accept(Source.PHONE_MIC, buf.copyOf(n))
          else if (n < 0) {
            AppGraph.log("phone mic read error $n")
            break
          }
        }
      } finally {
        rec.stop()
        rec.release()
        AppGraph.pipeline.sourceStopped(Source.PHONE_MIC)
        AppGraph.phoneMicOn.value = false
        AppGraph.log("phone mic off")
      }
    }, "phone-mic")
    micThread = t
    t.start()
  }

  private fun stopMic() {
    micThread?.let {
      it.interrupt()
      it.join(1000)
    }
    micThread = null
  }

  private fun notification(): Notification {
    val nm = getSystemService(NotificationManager::class.java)
    nm.createNotificationChannel(NotificationChannel(CHANNEL, "Translator running", NotificationManager.IMPORTANCE_LOW))
    val open = PendingIntent.getActivity(
      this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE,
    )
    return Notification.Builder(this, CHANNEL)
      .setContentTitle("G2 Translator running")
      .setContentText("Listening on 127.0.0.1:$PORT for the glasses")
      .setSmallIcon(android.R.drawable.ic_btn_speak_now)
      .setContentIntent(open)
      .setOngoing(true)
      .build()
  }

  companion object {
    private const val CHANNEL = "translator"
    private const val NOTIFICATION_ID = 1
    const val ACTION_MIC_ON = "mic_on"
    const val ACTION_MIC_OFF = "mic_off"
    const val ACTION_MIC_RESTART = "mic_restart"
    const val ACTION_STOP = "stop"

    fun send(ctx: Context, action: String?) {
      val i = Intent(ctx, TranslatorService::class.java).setAction(action)
      if (action == ACTION_STOP) ctx.startService(i) else ctx.startForegroundService(i)
    }
  }
}
