#!/usr/bin/env python3
"""Save a PNG grid (rows = classes, 8 random cells each) for one prepared split, to check crops and colours by eye.
  python scripts/wbc/montage.py --data-root $WDATA --split val --out results_wbc/montage_val.png"""
import argparse, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from wbc.consts import CLASSES   # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--data-root", required=True); ap.add_argument("--split", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=8)
a = ap.parse_args()
x = np.load(Path(a.data_root) / f"{a.split}_x.npy", mmap_mode="r"); y = np.load(Path(a.data_root) / f"{a.split}_meta.npz")["y"]
S = x.shape[1]; rng = np.random.default_rng(0); grid = np.full((len(CLASSES) * S, a.k * S, 3), 255, np.uint8)
for c in range(len(CLASSES)):
    ids = np.nonzero(y == c)[0]
    for j, i in enumerate(rng.choice(ids, min(a.k, len(ids)), replace=False) if len(ids) else []):
        grid[c * S:(c + 1) * S, j * S:(j + 1) * S] = x[i]
Path(a.out).parent.mkdir(parents=True, exist_ok=True); Image.fromarray(grid).save(a.out)
print("rows:", ", ".join(CLASSES), "->", a.out)
