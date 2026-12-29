# R8 rules for the shrunk sideload build.
# Java-WebSocket: keep it whole (small; avoids surprises in its handshake/draft classes). Its optional slf4j binding is absent.
-keep class org.java_websocket.** { *; }
-dontwarn org.slf4j.impl.**
# Our wire protocol: kotlinx-serialization ships rules for @Serializable, but keep names stable for readable crash logs.
-keep class com.nickjohnson.g2translator.core.** { *; }
# sherpa-onnx: the JNI code reads the Kotlin config objects field-by-field by NAME. Renaming/removing them breaks model
# loading at runtime (only on the shrunk build), so keep the whole package.
-keep class com.k2fsa.sherpa.onnx.** { *; }
# onnxruntime (translation): its JNI code looks up ai.onnxruntime classes/fields/methods by NAME.
-keep class ai.onnxruntime.** { *; }
