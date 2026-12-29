#!/usr/bin/env python3
"""A/B noise removal for G2 Translator: same audio through raw / GTCRN / DPDFNet2, then Parakeet v3.

Feeds audio to the denoiser in 50 ms chunks (like the app: streaming, one denoiser per mic), cuts with Silero VAD
(same settings as the app, plus the app's 8 s cap as a plain cut), decodes each piece and prints transcripts side
by side with timings. Use it on the app's "Record 30 s" WAVs:

  /opt/se-eval/bin/python tools/noise-ab/noise_ab.py recording.wav [more.wav ...]
Models: /root/se-models (gtcrn_simple.onnx, dpdfnet2.onnx, silero_vad.onnx), /root/stt-models/parakeet-v3.
"""
import sys, time
import numpy as np, soundfile as sf, sherpa_onnx as so

SE = "/root/se-models"
PK = "/root/stt-models/parakeet-v3"
SR = 16000


def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x[:, 0]
    if sr != SR:
        sys.exit(f"{path}: {sr} Hz, need 16 kHz")
    return x


def denoiser(kind):
    if kind == "raw":
        return None
    m = so.OfflineSpeechDenoiserModelConfig(num_threads=1)
    if kind == "gtcrn":
        m.gtcrn = so.OfflineSpeechDenoiserGtcrnModelConfig(model=f"{SE}/gtcrn_simple.onnx")
    else:
        m.dpdfnet = so.OfflineSpeechDenoiserDpdfNetModelConfig(model=f"{SE}/dpdfnet2.onnx")
    return so.OnlineSpeechDenoiser(so.OnlineSpeechDenoiserConfig(model=m))


def denoise(kind, x):
    d = denoiser(kind)
    if d is None:
        return x, 0.0
    out, t0 = [], time.perf_counter()
    for i in range(0, len(x), 800):  # 50 ms, like the glasses
        out.append(np.asarray(d.run(x[i:i + 800], SR).samples, dtype=np.float32))
    out.append(np.asarray(d.flush().samples, dtype=np.float32))
    return np.concatenate(out), time.perf_counter() - t0


def segments(x):
    c = so.VadModelConfig()
    c.silero_vad.model = f"{SE}/silero_vad.onnx"
    c.silero_vad.threshold, c.silero_vad.min_silence_duration = 0.5, 0.4
    c.silero_vad.min_speech_duration, c.silero_vad.max_speech_duration = 0.25, 8.0
    c.sample_rate = SR
    v = so.VoiceActivityDetector(c, buffer_size_in_seconds=120)
    segs = []
    for i in range(0, len(x) - 512 + 1, 512):
        v.accept_waveform(x[i:i + 512])
        while not v.empty():
            segs.append(np.asarray(v.front.samples, dtype=np.float32)); v.pop()
    v.flush()
    while not v.empty():
        segs.append(np.asarray(v.front.samples, dtype=np.float32)); v.pop()
    return segs


def main():
    rec = so.OfflineRecognizer.from_transducer(
        encoder=f"{PK}/encoder.int8.onnx", decoder=f"{PK}/decoder.int8.onnx", joiner=f"{PK}/joiner.int8.onnx",
        tokens=f"{PK}/tokens.txt", model_type="nemo_transducer", num_threads=4)
    for path in sys.argv[1:]:
        x = load(path)
        print(f"\n=== {path} ({len(x) / SR:.1f} s)")
        for kind in ("raw", "gtcrn", "dpdfnet"):
            y, dt = denoise(kind, x)
            segs = segments(y)
            t0, texts = time.perf_counter(), []
            for s in segs:
                st = rec.create_stream(); st.accept_waveform(SR, s); rec.decode_stream(st)
                if st.result.text.strip():
                    texts.append(st.result.text.strip())
            speech = sum(len(s) for s in segs) / SR
            print(f"--- {kind}: denoise {dt * 1000 / (len(x) / SR):.1f} ms per s of audio, "
                  f"{len(segs)} VAD pieces, {speech:.1f} s speech, decode {time.perf_counter() - t0:.1f} s")
            print("    " + " | ".join(texts))
            if len(sys.argv) > 2 or "--save" in sys.argv:
                pass
            sf.write(path.rsplit(".", 1)[0] + f".{kind}.wav", y, SR) if kind != "raw" else None


if __name__ == "__main__":
    main()
