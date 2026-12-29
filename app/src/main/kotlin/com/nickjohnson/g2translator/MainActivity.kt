package com.nickjohnson.g2translator

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.ui.Modifier
import com.nickjohnson.g2translator.ui.main.MainScreen
import com.nickjohnson.g2translator.ui.theme.G2TranslatorTheme

class MainActivity : ComponentActivity() {
  private var afterGrant: (() -> Unit)? = null

  private val askPermissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { res ->
    if (res[Manifest.permission.RECORD_AUDIO] == true) afterGrant?.invoke()
    else AppGraph.log("microphone permission denied: the service can't start without it")
    afterGrant = null
  }

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    AppGraph.init(applicationContext)
    enableEdgeToEdge()
    setContent {
      G2TranslatorTheme {
        Surface(modifier = Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
          MainScreen(
            onStart = { withMicPermission { TranslatorService.send(this, null) } },
            onStop = { TranslatorService.send(this, TranslatorService.ACTION_STOP) },
            onPhoneMic = { on ->
              withMicPermission {
                TranslatorService.send(this, if (on) TranslatorService.ACTION_MIC_ON else TranslatorService.ACTION_MIC_OFF)
              }
            },
          )
        }
      }
    }
  }

  /** The service records audio, so Android requires RECORD_AUDIO before it starts (notifications are optional). */
  private fun withMicPermission(action: () -> Unit) {
    if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
      action()
      return
    }
    afterGrant = action
    askPermissions.launch(arrayOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.POST_NOTIFICATIONS))
  }
}
