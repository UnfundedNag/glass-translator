"""fp32 PyTorch greedy reference (no ONNX, no int8) to show how much the int8 export costs. 4 threads, not timed.

  python run_torch.py <model-key> <input.txt> <output.txt>
"""
import sys, torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from models import MODELS

key, inp, outp = sys.argv[1:4]
m = MODELS[key]
hf = m["hf"].replace("Xenova/", "Helsinki-NLP/")  # Xenova repos are ONNX-only; same weights as Helsinki-NLP
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(hf)
model = AutoModelForSeq2SeqLM.from_pretrained(hf).eval()
kw = {}
if m["kind"] == "m2m":
    tok.src_lang = m["src"]
    kw["forced_bos_token_id"] = tok.get_lang_id(m["tgt"]) if hasattr(tok, "get_lang_id") else tok.convert_tokens_to_ids(m["tgt"])
lines = [l.rstrip("\n") for l in open(inp, encoding="utf-8") if l.strip()]
out = []
with torch.inference_mode():
    for line in lines:
        text = (m["tag"] + " " + line) if m.get("tag") else line
        x = tok(text, return_tensors="pt")
        n = x.input_ids.shape[1]
        y = model.generate(**x, num_beams=1, do_sample=False, max_new_tokens=min(256, 3 * n + 10), **kw)
        out.append(tok.decode(y[0], skip_special_tokens=True).strip())
open(outp, "w", encoding="utf-8").write("\n".join(out) + "\n")
print(key, "torch done", len(out))
