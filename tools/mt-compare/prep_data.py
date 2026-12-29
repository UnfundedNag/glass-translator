"""Build the eval inputs in data/: FLORES-200 devtest every 5th line (first 200) + the hand-written casual sets."""
import csv, os, sys
W = "/root/mt-work/data"
fl = f"{W}/flores200_dataset/devtest"
pt = open(f"{fl}/por_Latn.devtest", encoding="utf-8").read().splitlines()
en = open(f"{fl}/eng_Latn.devtest", encoding="utf-8").read().splitlines()
assert len(pt) == len(en) == 1012
idx = list(range(0, 1012, 5))[:200]
here = os.path.dirname(os.path.abspath(__file__))
def w(name, rows): open(f"{W}/{name}", "w", encoding="utf-8").write("\n".join(rows) + "\n")
w("flores.pt", [pt[i] for i in idx]); w("flores.en", [en[i] for i in idx])
for lang, other in [("pt", "en"), ("en", "pt")]:
    rows = [l.rstrip("\n").split("\t") for l in open(f"{here}/casual_{lang}.tsv", encoding="utf-8") if l.strip()]
    w(f"casual.{lang}", [r[0] for r in rows]); w(f"casual.{lang}.ref", [r[1] for r in rows])
print("ok", len(idx))
