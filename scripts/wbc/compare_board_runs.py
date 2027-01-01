#!/usr/bin/env python3
"""UBUNTU LAPTOP: summarise board_stream_wbc.py runs side by side and check the board against the int8 emulation.
Reads only the .jsonl files you give it; writes nothing unless --out is set (and never overwrites).

  python scripts/wbc/compare_board_runs.py \
      src=runs_wbc_board/usb_src_2000.jsonl tta8+lame=runs_wbc_board/usb_tta8lame_2000.jsonl \
      --emulated src=runs_wbc_board/emu_src_2000.jsonl tta8+lame=runs_wbc_board/emu_tta8lame_2000.jsonl
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src")]
from wbc.consts import CLASSES  # noqa: E402


def load(p):
    R = [json.loads(l) for l in open(p) if l.strip()]
    return {r["cell"]: r for r in R}


def macro_f1(y, p, n=5):
    cm = np.zeros((n, n), int); np.add.at(cm, (y, p), 1); f = []
    for c in range(n):
        if cm[c].sum() == 0:
            continue
        tp = cm[c, c]; pr = tp / cm[:, c].sum() if cm[:, c].sum() else 0.0; rc = tp / cm[c].sum()
        f.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f)), cm


def pairs(items):
    out = {}
    for s in items:
        k, _, v = s.partition("=")
        if not v:
            sys.exit(f"expected method=path, got {s}")
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="method=board_run.jsonl")
    ap.add_argument("--emulated", nargs="*", default=[], help="method=emulated_run.jsonl (same --seed and --n)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    B, E = pairs(a.runs), pairs(a.emulated)
    rows = []
    print(f"{'method':10s} {'cells':>5s} {'acc':>6s} {'macroF1':>7s} {'calls':>5s} {'net ms':>7s} {'cell ms':>8s} "
          f"{'agree w/ emu':>12s}")
    for m, p in B.items():
        R = load(p); cells = sorted(R)
        y = np.array([R[c]["y"] for c in cells]); pr = np.array([R[c]["pred"] for c in cells])
        f1, cm = macro_f1(y, pr)
        row = {"method": m, "file": p, "cells": len(cells), "acc": float((y == pr).mean()), "macro_f1": f1,
               "calls": float(np.mean([R[c]["calls"] for c in cells])),
               "net_ms": float(np.mean([R[c]["net_ms"] for c in cells])),
               "cell_ms": float(np.median([R[c]["cell_ms"] for c in cells])), "confusion": cm.tolist()}
        agree = "-"
        if m in E:
            Q = load(E[m]); common = [c for c in cells if c in Q]
            if len(common) != len(cells):
                print(f"  note: {m}: only {len(common)}/{len(cells)} cells also in the emulated run")
            ag = float(np.mean([R[c]["pred"] == Q[c]["pred"] for c in common]))
            ye = np.array([Q[c]["y"] for c in common]); pe = np.array([Q[c]["pred"] for c in common])
            row.update(agree_emulated=ag, emulated_macro_f1=macro_f1(ye, pe)[0], emulated_file=E[m])
            agree = f"{ag:.4f}"
        rows.append(row)
        print(f"{m:10s} {len(cells):5d} {row['acc']:6.4f} {f1:7.4f} {row['calls']:5.1f} {row['net_ms']:7.2f} "
              f"{row['cell_ms']:8.1f} {agree:>12s}")
    if len(rows) >= 2:
        r0 = rows[0]
        for r in rows[1:]:
            print(f"{r['method']} vs {r0['method']}: macro-F1 {r['macro_f1'] - r0['macro_f1']:+.4f}, "
                  f"acc {r['acc'] - r0['acc']:+.4f}")
    for r in rows:
        print(f"\n{r['method']} confusion (rows = true, cols = predicted: {', '.join(c[:4] for c in CLASSES)})")
        for c, line in zip(CLASSES, r["confusion"]):
            print(f"  {c:10s} " + " ".join(f"{v:5d}" for v in line))
    if a.out:
        if Path(a.out).exists():
            sys.exit(f"REFUSING to overwrite {a.out}")
        json.dump(rows, open(a.out, "w"), indent=1); print(f"\nsaved {a.out}")


if __name__ == "__main__":
    main()
