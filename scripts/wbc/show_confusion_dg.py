#!/usr/bin/env python3
"""Summed confusion matrices (rows true, cols predicted) per recipe from an eval_dg.py JSON.
  python scripts/wbc/show_confusion_dg.py results_wbc/dg_step1.json --recipes base strong_mix_inorm"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from wbc.consts import CLASSES   # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("json"); ap.add_argument("--split", default="val")
ap.add_argument("--recipes", nargs="+", required=True)
a = ap.parse_args()
runs = json.load(open(a.json))["runs"]
for rec in a.recipes:
    cms = [np.array(r["src"][a.split]["confusion"]) for k, r in runs.items() if re.sub(r"_s\d+$", "", Path(k).name) == rec]
    if not cms:
        print(f"no runs for {rec}"); continue
    cm = sum(cms); short = [c[:4] for c in CLASSES]
    print(f"\n{rec} | {a.split} | src, summed over {len(cms)} seeds (rows true, cols predicted)")
    print("      " + " ".join(f"{s:>6s}" for s in short))
    for s, row in zip(short, cm):
        print(f"{s:6s}" + " ".join(f"{v:6d}" for v in row))
