import java.util.Properties

plugins {
  alias(libs.plugins.android.application)
  alias(libs.plugins.compose.compiler)
  alias(libs.plugins.kotlin.serialization)
}

val releaseKeys = rootProject.file("keystore.properties")
val releaseProps = Properties().also { props -> if (releaseKeys.exists()) releaseKeys.inputStream().use { props.load(it) } }

android {
  namespace = "com.nickjohnson.g2translator"
  compileSdk { version = release(37) { minorApiLevel = 2 } }
  defaultConfig {
    applicationId = "com.nickjohnson.g2translator"
    minSdk = 31
    targetSdk = 37
    versionCode = 25
    versionName = "0.6.2-beta"
    // Pixel = arm64 only; drops ~60 MB of x86/armv7 native code from the APK
    ndk { abiFilters += "arm64-v8a" }
  }

  signingConfigs {
    if (releaseKeys.exists()) create("release") {
      storeFile = rootProject.file(releaseProps.getProperty("storeFile"))
      storePassword = releaseProps.getProperty("storePassword")
      keyAlias = releaseProps.getProperty("keyAlias")
      keyPassword = releaseProps.getProperty("keyPassword")
    }
  }

  buildTypes {
    release {
      // Shrunk build for sideloading (the debug APK is ~33 MB). Signed with the release key when keystore.properties
      // exists (git-ignored: storeFile, storePassword, keyAlias, keyPassword), else with your debug key.
      isMinifyEnabled = true
      isShrinkResources = true
      signingConfig = if (releaseKeys.exists()) signingConfigs.getByName("release") else signingConfigs.getByName("debug")
      proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
    }
  }
  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }
  buildFeatures {
    compose = true
    aidl = false
    buildConfig = true
    shaders = false
  }

  packaging {
    // compress native libs in the APK (sideload size); they are extracted at install
    jniLibs {
      useLegacyPackaging = true
      // the static-link sherpa AAR still carries libonnxruntime.so for x86/x86_64/armv7, which clashes with
      // onnxruntime-android's; we only ship arm64 (abiFilters), and its arm64 part has no separate onnxruntime
      excludes += listOf("lib/x86/**", "lib/x86_64/**", "lib/armeabi-v7a/**")
    }
    resources {
      excludes += "/META-INF/{AL2.0,LGPL2.1}"
    }
  }
}

kotlin {
  jvmToolchain(17)
}

dependencies {
  val composeBom = platform(libs.androidx.compose.bom)
  implementation(composeBom)
  androidTestImplementation(composeBom)

  // Core Android dependencies
  implementation(libs.androidx.core.ktx)
  implementation(libs.androidx.lifecycle.runtime.ktx)
  implementation(libs.androidx.activity.compose)

  // Arch Components
  implementation(libs.androidx.lifecycle.runtime.compose)
  implementation(libs.androidx.lifecycle.viewmodel.compose)

  // Compose
  implementation(libs.androidx.compose.ui)
  implementation(libs.androidx.compose.ui.tooling.preview)
  implementation(libs.androidx.compose.material3)
  // Tooling
  debugImplementation(libs.androidx.compose.ui.tooling)
  // Instrumented tests
  androidTestImplementation(libs.androidx.compose.ui.test.junit4)
  debugImplementation(libs.androidx.compose.ui.test.manifest)

  // Local tests: jUnit, coroutines, Android runner
  testImplementation(libs.junit)
  testImplementation(libs.kotlinx.coroutines.test)

  // Instrumented tests: jUnit rules and runners
  androidTestImplementation(libs.androidx.test.core)
  androidTestImplementation(libs.androidx.test.ext.junit)
  androidTestImplementation(libs.androidx.test.runner)
  androidTestImplementation(libs.androidx.test.espresso.core)

  // Loopback WebSocket server for the Even Hub app + JSON protocol
  implementation(libs.java.websocket)
  implementation(libs.kotlinx.serialization.json)
  // sherpa-onnx v2.0.4 (VAD + offline STT). The STATIC-LINK build: onnxruntime is linked into sherpa's own .so, so it
  // can't clash with onnxruntime-android's libonnxruntime.so below. Fetched + verified by scripts/fetch-deps.sh.
  implementation(files("libs/sherpa-onnx-static-link-onnxruntime-2.0.4.aar"))
  // onnxruntime for translation (Opus-MT). Unit tests use the desktop build of the same version (same Java API) so the
  // real models run on the dev box; the Android one is excluded from the unit-test classpath.
  implementation(libs.onnxruntime.android)
  testImplementation(libs.onnxruntime.jvm)
}

configurations.matching { it.name.endsWith("UnitTestRuntimeClasspath") || it.name.endsWith("UnitTestCompileClasspath") }.configureEach {
  exclude(group = "com.microsoft.onnxruntime", module = "onnxruntime-android")
}
