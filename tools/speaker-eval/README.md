# speaker-eval: which voice model, which threshold (0.4.7, )

`speaker_eval.py` enrols each speaker from ~12 s of speech (like the app's "Record 15 s"), then scores 1.5 / 3 / 6 s
pieces of other utterances, clean and mixed with babble (4 other speakers) + noise at 5 dB SNR.

Data: Multilingual LibriSpeech **Portuguese** test split (CC BY 4.0), `facebook/multilingual_librispeech`
`portuguese/test-00000-of-00001.parquet` (59 MB). Read speech, so restaurant conversation will be harder.
Models: sherpa-onnx release `speaker-recongition-models` (sic), SHA-256 as in the release digests.

```
/opt/se-eval/bin/pip install pyarrow soundfile        # once (venv from tools/noise-ab)
cd /root/spk-eval && /opt/se-eval/bin/python -u /root/g2-translator/tools/speaker-eval/speaker_eval.py \
  --data mls-pt-test.parquet --speakers 10 --per-speaker 6 --models models/*.onnx
```

## Results 2026-12-28 (the dev box, 1 thread; 10 speakers, 180 segments)

| model | size | ms/embedding the dev box | EER clean 1.5/3/6 s | EER noisy 1.5/3/6 s | ident noisy 1.5/3/6 s |
|---|---|---|---|---|---|
| **3dspeaker CAM++ voxceleb (chosen, Apache-2.0)** | 30 MB | 63 | 0.2 / 1.7 / 0.0 % | 10.1 / 13.3 / 11.4 % | 90 / 80 / 92 % |
| wespeaker CAM++_LM voxceleb | 29 MB | 63 | 1.7 / 1.7 / 0.0 % | 8.3 / 13.4 / 6.7 % | 88 / 87 / 97 % |
| NeMo TitaNet small | 40 MB | 60 | 1.7 / 1.7 / 0.0 % | 5.2 / 10.1 / 8.4 % | 95 / 87 / 87 % |

Same-voice cosine (CAM++): 0.62-0.81 clean, 0.41-0.56 noisy; different voices 0.09-0.20. Threshold at equal error:
0.36-0.48 clean, 0.20-0.28 noisy. **App threshold 0.30** (`SpeakerTracker.DEFAULT_THRESHOLD`). The three models
are within noise of each other on this small set; CAM++ 3D-Speaker was kept for its clear Apache-2.0 license.
Phone cost estimate: 2-4x the dev box = ~150-250 ms per voiceprint (one per utterance + once per live line), on the
pipeline thread; check the `speaker ... in N ms` log lines.
