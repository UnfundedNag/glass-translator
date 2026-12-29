"""Candidate models for the G2 Translator MT comparison. Each entry: key -> settings.

kind: marian = Opus-MT (spm + vocab.json, same path as MarianTranslator.kt); m2m = NLLB / M2M100 (HF tokenizer,
forced target-language token after the decoder start token).
NLLB/M2M100 use the Xenova (transformers.js) ONNX exports: optimum's own export of them gets OOM-killed on the dev box (8 GB),
and so does re-quantizing the NLLB fp32 ONNX (3.5 GB). "-fixed" = the Xenova int8 files + fix_lm_head.py.
"""
MODELS = {
    # ---- pt -> en ----
    "opus-ROMANCE-en": dict(dir="pt-en", hf="Xenova/opus-mt-ROMANCE-en", prebuilt=True, kind="marian", tag=None,
                            license="Apache-2.0 (Helsinki-NLP/opus-mt-ROMANCE-en)", base=True),
    "opus-ROMANCE-en-requant": dict(dir="pt-en", hf="Xenova/opus-mt-ROMANCE-en", requant=True, kind="marian", tag=None,
                                    license="Apache-2.0", dir_name="requant__opus-mt-ROMANCE-en",
                                    note="baseline weights (Xenova fp32 ONNX) + our int8 recipe: control"),
    "opus-ROMANCE-en-fixed": dict(dir="pt-en", hf="Xenova/opus-mt-ROMANCE-en", prebuilt=True, fix=True, kind="marian",
                                  tag=None, license="Apache-2.0", dir_name="fixed__opus-mt-ROMANCE-en",
                                  note="the shipped int8 files + fix_lm_head.py: speed fix for the current model"),
    "tc-bible-big-roa-en": dict(dir="pt-en", hf="Helsinki-NLP/opus-mt-tc-bible-big-roa-en", kind="marian", tag=None,
                                license="Apache-2.0"),
    "tc-bible-big-itc-5": dict(dir="pt-en", hf="Helsinki-NLP/opus-mt-tc-bible-big-itc-deu_eng_fra_por_spa",
                               kind="marian", tag=">>eng<<", license="Apache-2.0"),
    "nllb-600M:pt-en": dict(dir="pt-en", hf="Xenova/nllb-200-distilled-600M", prebuilt=True, kind="m2m", src="por_Latn",
                            tgt="eng_Latn", license="CC-BY-NC-4.0 (NON-COMMERCIAL, facebook/nllb-200-distilled-600M)"),
    "nllb-600M-fixed:pt-en": dict(dir="pt-en", hf="Xenova/nllb-200-distilled-600M", prebuilt=True, fix=True, kind="m2m",
                                  src="por_Latn", tgt="eng_Latn", dir_name="fixed__nllb-200-distilled-600M",
                                  license="CC-BY-NC-4.0 (NON-COMMERCIAL)", note="+ fix_lm_head.py"),
    "m2m100-418M:pt-en": dict(dir="pt-en", hf="Xenova/m2m100_418M", prebuilt=True, kind="m2m", src="pt", tgt="en", license="MIT (facebook/m2m100_418M)"),
    # ---- en -> pt ----
    "opus-en-ROMANCE": dict(dir="en-pt", hf="Xenova/opus-mt-en-ROMANCE", prebuilt=True, kind="marian",
                            tag=">>pt_br<<", license="Apache-2.0 (Helsinki-NLP/opus-mt-en-ROMANCE)", base=True),
    "opus-en-ROMANCE-fixed": dict(dir="en-pt", hf="Xenova/opus-mt-en-ROMANCE", prebuilt=True, fix=True, kind="marian",
                                  tag=">>pt_br<<", license="Apache-2.0", dir_name="fixed__opus-mt-en-ROMANCE",
                                  note="the shipped int8 files + fix_lm_head.py: speed fix for the current model"),
    "tc-big-en-pt": dict(dir="en-pt", hf="Helsinki-NLP/opus-mt-tc-big-en-pt", kind="marian", tag=">>por<<",
                         license="CC-BY-4.0 (attribution)"),
    "tc-bible-big-5-itc": dict(dir="en-pt", hf="Helsinki-NLP/opus-mt-tc-bible-big-deu_eng_fra_por_spa-itc",
                               kind="marian", tag=">>por<<", license="Apache-2.0"),
    "nllb-600M:en-pt": dict(dir="en-pt", hf="Xenova/nllb-200-distilled-600M", prebuilt=True, kind="m2m", src="eng_Latn",
                            tgt="por_Latn", license="CC-BY-NC-4.0 (NON-COMMERCIAL, facebook/nllb-200-distilled-600M)"),
    "nllb-600M-fixed:en-pt": dict(dir="en-pt", hf="Xenova/nllb-200-distilled-600M", prebuilt=True, fix=True, kind="m2m",
                                  src="eng_Latn", tgt="por_Latn", dir_name="fixed__nllb-200-distilled-600M",
                                  license="CC-BY-NC-4.0 (NON-COMMERCIAL)", note="+ fix_lm_head.py"),
    "m2m100-418M:en-pt": dict(dir="en-pt", hf="Xenova/m2m100_418M", prebuilt=True, kind="m2m", src="en", tgt="pt", license="MIT (facebook/m2m100_418M)"),
}

WORK = "/root/mt-work"


def onnx_dir(m):
    return f"{WORK}/onnx/{m.get('dir_name') or m['hf'].replace('/', '__')}"
