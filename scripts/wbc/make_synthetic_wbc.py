#!/usr/bin/env python3
"""Synthetic WBC-like image FOLDERS for smoke tests only: <out>/<domain>/<ClassName>/*.png.
Class = shape of a dark 'nucleus' (number of lobes); domain = colour tint and cell scale (the device shift)."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

NAMES = ["Neutrophil", "Lymphocyte", "Monocyte", "Eosinophil", "Basophil"]
DOM = {"src_train": ((1.0, 0.85, 0.95), 1.0), "src_test": ((1.0, 0.85, 0.95), 1.0), "tgt": ((0.80, 0.95, 1.10), 0.8)}


def cell(c, tint, scale, rng, S=96):
    yy, xx = np.mgrid[:S, :S].astype(np.float32); img = np.full((S, S, 3), 230.0)
    r = 30 * scale; m = (yy - S / 2) ** 2 + (xx - S / 2) ** 2 < r * r
    img[m] = (205, 160, 190) if c != 3 else (225, 140, 120)
    for k in range(c + 1 if c < 3 else 2):
        a = 2 * np.pi * k / (c + 1) + rng.uniform(0, 1); cy, cx = S / 2 + 10 * scale * np.sin(a), S / 2 + 10 * scale * np.cos(a)
        n = (yy - cy) ** 2 + (xx - cx) ** 2 < (7 + 3 * (c == 4)) ** 2 * scale ** 2
        img[n] = (90, 40, 120)
    img = img * np.array(tint) + rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args(); rng = np.random.default_rng(0)
    for d, (tint, scale) in DOM.items():
        for c, name in enumerate(NAMES):
            p = Path(a.out) / d / name; p.mkdir(parents=True, exist_ok=True)
            for i in range(a.n):
                Image.fromarray(cell(c, tint, scale, rng)).save(p / f"{d}_{name}_{i}.png")
        (Path(a.out) / d / "Platelet").mkdir(exist_ok=True)
        Image.fromarray(cell(0, tint, scale, rng)).save(Path(a.out) / d / "Platelet" / "skip_me.png")
    print("synthetic folders in", a.out)


if __name__ == "__main__":
    main()
