# Chunked GTCRN export (0.5.1)

`app/src/main/assets/gtcrn_t16.onnx` is GTCRN (MIT, github.com/Xiaobin-Rong/gtcrn, DNS3 checkpoint)
exported to take **16 STFT frames per call** instead of 1. Same weights and caches as the per-frame
`gtcrn_simple.onnx` that sherpa-onnx runs; outputs match to about 1e-5.

Why: per-frame inference calls ~415 tiny operators 62 times a second, so the time goes into call
overhead. On the dev box (1 thread, onnxruntime 1.32): per-frame 58 ms CPU per second of audio, 16 frames
14 ms, 32 frames 13 ms. 16 frames = 256 ms added delay. A fixed shape is also what a phone NPU needs.

The only change to upstream code: the streaming convolutions kept `cache = input[:, :, 1:]`, which
assumes one frame per call; `export.py` patches that to `input[:, :, T:]`.

```sh
git clone https://github.com/Xiaobin-Rong/gtcrn            # commit 502ebfa used
python -I export.py gtcrn/stream out/ noisy.wav gtcrn_simple.onnx   # needs torch, onnx, onnxsim, onnxruntime, einops, soundfile
python -I ref.py out/gtcrn_t16.onnx ../../app/src/test/resources/gtcrn_ref_t16.f32   # fixture for GtcrnDenoiserTest
```

**TFLite (for the TPU):** `python -I tflite.py gtcrn/stream out/gtcrn_t16.onnx out/gtcrn_t16.tflite` (litert-torch 0.12; transposed convs
rewritten as zero insertion + conv in `deconv_patch.py`, checked to 1e-5). Output matches the ONNX export to 6e-6.
