#!/usr/bin/env python3
"""Print confusion matrices (rows = true, cols = predicted) stored in a derisk_bn.py JSON.
  python scripts/wbc/show_confusion.py results_wbc/derisk_geom_s0.json --split val --methods src site0_full adabn_all"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from wbc.consts import CLASSES   # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("json"); ap.add_argument("--split", default="val")
ap.add_argument("--methods", nargs="+", default=["src", "site0_full", "adabn_all"])
a = ap.parse_args()
r = json.load(open(a.json))["splits"][a.split]["metrics"]
short = [c[:4] for c in CLASSES]
for m in a.methods:
    print(f"\n{a.json} | {a.split} | {m}   (rows true, cols predicted)")
    print("      " + " ".join(f"{s:>6s}" for s in short))
    for s, row in zip(short, r[m]["confusion"]):
        print(f"{s:6s}" + " ".join(f"{v:6d}" for v in row))
