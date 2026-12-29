# mt-compare: is a better offline MT model worth it?

Compares the shipped Opus-MT ROMANCE models with bigger Marian models and NLLB / M2M100, for pt-BR <-> en, the way
the app runs them: **int8 ONNX encoder + merged KV-cache decoder, greedy decoding, max new tokens
`min(256, 3*len+10)`, pad never chosen** (= `core/mt/MarianTranslator.kt`). Tables and side-by-side outputs:
[results.md](results.md). Measured 2026-12-28 on the dev box.

No private data here: FLORES-200 is public, the casual sentences in `casual_*.tsv` were written for this test.

## Findings

1. **The shipped Opus-MT files are ~3x slower than they need to be.** The Xenova int8 decoders (byte-identical to the
   ones `Models.kt` downloads) have a tied output projection `MatMul(h, DequantizeLinear(Transpose(embedding)))`, so
   every decoding step dequantizes the whole 65001x512 embedding to fp32 and runs an fp32 MatMul (ORT profile: ~50% of
   decode time). `fix_lm_head.py` rewrites it to the int8 `DynamicQuantizeMatMul` the other layers already use:
   **pt->en 393 -> 120 ms/sentence (1 thread), en->pt 484 -> 146**, quality unchanged (chrF 69.8 / 69.8), +40 MB
   per direction. No app code change, but the fixed files must be hosted somewhere (no HF repo has them).
2. **Best quality, permissive, same code path: `Helsinki-NLP/opus-mt-tc-bible-big-roa-en` (pt->en, Apache-2.0)** and
   **`opus-mt-tc-bible-big-deu_eng_fra_por_spa-itc` with `>>por<<` (en->pt, Apache-2.0)**. FLORES chrF +2.5 / +4.0,
   BLEU +3.7 / +5.6 over the baseline; on the casual set the pt->en model fixes several real errors (ordered vs
   "asked", "order" vs "request", passion fruit juice instead of a "sweet, sweet, sweet..." loop, pass the salt).
   Still literal on slang ("bora" untranslated by some, "pinch something", "pudding" for pudim, "top"). Cost:
   ~350 MB per direction instead of 116 MB; ~240 / 285 ms per sentence on the dev box at 1 thread (2x the fixed baseline,
   faster than the shipped files today).
   Code change: `MarianTranslator` hardcodes the empty KV-cache shape `[1, 8, 0, 64]`; the big models have 16 heads.
   Read it from `decoder.inputInfo` instead. Everything else (source.spm + vocab.json, `<pad>` start token, tag
   handling) already works; tested here through the identical Python decoder.
3. `opus-mt-tc-big-en-pt` (CC-BY-4.0) scores like the tc-bible en->pt model on FLORES but writes **European**
   Portuguese (tua, casa de banho, "está a ficar") - its vocab only has `>>por<<`, `>>pob<<` is missing. Not useful.
4. **NLLB-200-distilled-600M is not better** here (pt->en chrF 71.3 vs 72.3 for tc-bible-roa-en; en->pt also
   European Portuguese), is 3-4x slower even after the same fix, ~1.2 GB, and **CC-BY-NC-4.0 (non-commercial)** -
   a problem for a public GitHub app. M2M100-418M (MIT) is clearly worse (chrF 65.9, "cardboard" for cardápio).
5. 4 intra-op threads were no faster than 1 on the dev box for these models (the app uses 4). Worth measuring 1/2/4 on the
   phone; on big.LITTLE extra threads can land on slow cores.
6. Greedy repetition: baseline pt->en looped once ("sweet, sweet, ...") on 31 casual sentences; none of the bigger
   models did. A cheap repeat guard in `translateIds` would be a good idea whatever model is used.

Phone estimate: a Pixel core is roughly 2-4x slower than an the dev box core, so ~0.25-0.5 s per short utterance for the
fixed baseline and ~0.5-1 s for tc-bible-big (not measured on a phone).

## Rerun (on the dev box)

```sh
python3 -m venv /opt/mt-eval
/opt/mt-eval/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
/opt/mt-eval/bin/pip install transformers sentencepiece sacrebleu onnxruntime onnx optimum-onnx accelerate protobuf sacremoses
# (tested: torch 2.16.0+cpu, transformers 4.57.6, onnxruntime 1.32.0, optimum-onnx 0.1.0, accelerate 1.16.0, sacrebleu 2.6.0)

mkdir -p /root/mt-work/data && cd /root/mt-work/data
curl -LO https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
tar xzf flores200_dataset.tar.gz --no-same-owner --wildcards '*/devtest/por_Latn.devtest' '*/devtest/eng_Latn.devtest'

cd /root/g2-translator/tools/mt-compare
/opt/mt-eval/bin/python prep_data.py              # data/flores.{pt,en} (every 5th devtest line, 200) + casual sets
for k in $(/opt/mt-eval/bin/python -c 'from models import MODELS; print(" ".join(MODELS))'); do
  /opt/mt-eval/bin/python export.py "$k"          # -> /root/mt-work/onnx/<model>/{encoder,decoder_model_merged}_quantized.onnx
done
./run_all.sh                                      # quality runs (all keys, or ./run_all.sh <key> ...)
./timing.sh                                       # speed: 3 interleaved 1-thread rounds + one 4-thread round
/opt/mt-eval/bin/python score.py                  # -> results.md
```

Speed numbers are wall-clock on a shared Proxmox host (load average 5-7 from other guests during the runs), which is
why `timing.sh` interleaves models and keeps the fastest round. Keep the dev box otherwise idle while it runs.
The 8 GB RAM limit matters: optimum's own export of NLLB/M2M100 got OOM-killed, so those use the Xenova ONNX files;
the NLLB fp32 quality column is missing for the same reason.

## Files

| file | what |
|---|---|
| `models.py` | candidate list: HF id, decoding tag, license, kind (`marian` / `m2m`), variants (`-requant`, `-fixed`) |
| `export.py <key>` | Xenova prebuilt int8 ONNX as-is (`-fixed`: + `fix_lm_head.py`); otherwise optimum export (`text2text-generation-with-past`) + onnxruntime dynamic int8 (QInt8, per-tensor, `EnableSubgraph` so the merged decoder's If-branches are quantized too: without it the tc-big decoder stays fp32, 863 MB) + `fix_lm_head.py` |
| `fix_lm_head.py` | the tied-embedding speed fix (see Findings 1); works on any int8 merged decoder |
| `profile_decoder.py <dir>` | per-op ORT profile of 12 decoder steps (how the problem was found) |
| `run_onnx.py` | greedy decoder over the ONNX files, per-sentence ms. Marian path = the Kotlin code (spm + vocab.json, `>>tag<<`); NLLB/M2M path = HF tokenizer + forced target-language token |
| `run_torch.py` | fp32 PyTorch greedy reference (to see what int8 costs); the Xenova repos use their fp32 ONNX instead |
| `run_all.sh`, `timing.sh`, `score.py` | quality runs, speed runs, scoring (sacrebleu chrF/BLEU) -> `results.md` |
| `casual_pt.tsv`, `casual_en.tsv` | hand-written casual sentences + one evaluator reference each |

Downloads/exports live in `/root/mt-work` (outside the repo). Kept after the run: data, outputs, and the int8
files of the recommended candidates (`onnx/Helsinki-NLP__opus-mt-tc-bible-big-roa-en`,
`onnx/Helsinki-NLP__opus-mt-tc-bible-big-deu_eng_fra_por_spa-itc`, `onnx/fixed__opus-mt-*`); everything else
(HF cache, NLLB/M2M, fp32 files) was deleted and is re-created by the commands above.
