"""Get an int8 ONNX encoder + merged (KV-cache) decoder for one HF model, laid out like the Xenova exports the app uses.

  python export.py <model-key>      e.g. tc-bible-big-roa-en  (keys in models.py)

Prebuilt Xenova repos: download encoder_model_quantized.onnx + decoder_model_merged_quantized.onnx as-is.
"requant" keys: the repo's fp32 ONNX, quantized with our recipe. "fix" keys: + fix_lm_head.py (tied-embedding speed fix).
Others: optimum export (text2text-generation-with-past -> decoder_model_merged.onnx), then onnxruntime dynamic int8
quantization (QInt8 weights, per-tensor, the same recipe as transformers.js "quantized" files), then fix_lm_head.py.
"""
import glob, os, shutil, subprocess, sys
from huggingface_hub import hf_hub_download, snapshot_download
from models import MODELS, onnx_dir

key = sys.argv[1]  # a key from models.py
m = MODELS[key]
hf = m["hf"]
out = onnx_dir(m)
os.makedirs(out, exist_ok=True)
if os.path.exists(f"{out}/decoder_model_merged_quantized.onnx"):
    print("already done", out); sys.exit(0)

from onnxruntime.quantization import quantize_dynamic, QuantType


def quant(src, dst):
    quantize_dynamic(src, dst, weight_type=QuantType.QInt8, per_channel=False, reduce_range=False,
                     extra_options={"EnableSubgraph": True})  # merged decoder keeps its weights in If-branches


def fix_lm_head(path):
    """Tied-embedding speed fix (see fix_lm_head.py); prints 'rewrote 0' when there is nothing to fix."""
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fix_lm_head.py"),
                    path, path], check=True)


if m.get("prebuilt") or m.get("requant"):
    # also the fp32 ONNX files: for the fp32 quality column (Helsinki ROMANCE .bin is a legacy pickle torch won't load)
    if not m.get("fix"):  # (a "-fixed" variant has the same weights: its fp32 column would be identical)
        os.makedirs(f"{out}/fp32", exist_ok=True)
        for f in ["onnx/encoder_model.onnx", "onnx/decoder_model_merged.onnx"]:
            shutil.copy(hf_hub_download(hf, f), f"{out}/fp32/{os.path.basename(f)}")
    if m.get("requant"):
        for name in ["encoder_model", "decoder_model_merged"]:
            quant(f"{out}/fp32/{name}.onnx", f"{out}/{name}_quantized.onnx")
    for f in ["onnx/encoder_model_quantized.onnx", "onnx/decoder_model_merged_quantized.onnx", "source.spm",
              "target.spm", "vocab.json", "config.json", "tokenizer_config.json", "generation_config.json",
              "sentencepiece.bpe.model", "tokenizer.json", "special_tokens_map.json"]:
        if m.get("requant") and f.startswith("onnx/"):
            continue
        try:
            p = hf_hub_download(hf, f)
        except Exception:  # not every repo has every tokenizer file
            continue
        shutil.copy(p, f"{out}/{os.path.basename(f)}")
    if m.get("fix"):
        fix_lm_head(f"{out}/decoder_model_merged_quantized.onnx")
    sys.exit(0)

from optimum.exporters.onnx import main_export

from huggingface_hub import list_repo_files
weights = "model.safetensors" if "model.safetensors" in list_repo_files(hf) else "pytorch_model.bin"
src = snapshot_download(hf, allow_patterns=["*.json", "*.spm", "*.model", weights])
fp32 = f"{out}/fp32"
main_export(src, fp32, task="text2text-generation-with-past")
print(sorted(os.listdir(fp32)))
for name in ["encoder_model", "decoder_model_merged"]:
    quant(f"{fp32}/{name}.onnx", f"{out}/{name}_quantized.onnx")
for f in os.listdir(fp32):  # (tokenizer/config files)
    if not f.endswith(".onnx") and not f.endswith(".onnx_data"):
        shutil.copy(f"{fp32}/{f}", f"{out}/{f}")
shutil.rmtree(fp32)  # fp32 ONNX not needed afterwards (re-export to reproduce)
fix_lm_head(f"{out}/decoder_model_merged_quantized.onnx")  # always: no-op unless the lm_head is tied
print("done", out, sorted(os.listdir(out)))
