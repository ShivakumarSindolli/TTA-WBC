#!/usr/bin/env python3
"""Turn a folder of single-cell WBC images into the project's array format: {out}/{split}_x.npy (uint8 N,S,S,3)
and {out}/{split}_meta.npz (y, hospital = domain id, slide = domain id, md5, files).

The class of an image is the first ancestor folder whose name maps to one of the 5 classes (see wbc/consts.py);
everything else (immature cells, blasts, platelets, erythroblasts, atypical lymphocytes ...) is skipped and listed.
Each image: centre square crop (optionally only the central --crop-frac of it), resized to --size with PIL bilinear.

  python scripts/wbc/prepare_wbc.py --root ~/wbc_raw/Raabin/Train --domain raabin --split train --out $WDATA
  python scripts/wbc/prepare_wbc.py --root ~/wbc_raw/Raabin/TestA --domain raabin --split id_val --out $WDATA
  python scripts/wbc/prepare_wbc.py --root ~/wbc_raw/PBC_dataset_normal_DIB --domain pbc --split val --out $WDATA
Refuses to overwrite an existing split. Reports exact duplicate images shared with splits already in --out.
"""
import argparse, hashlib, sys
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from wbc.consts import CLASSES, DOMAINS, IMG_EXT, folder_class     # noqa: E402


def find_images(root):
    keep, skipped = [], Counter()
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXT:
            continue
        cls = None
        for parent in p.relative_to(root).parents:
            if str(parent) == ".":
                break
            cls = folder_class(parent.name)
            if cls is not None:
                break
        if cls is None:
            skipped[p.parent.name] += 1
        else:
            keep.append((p, cls))
    return keep, skipped


def load(path, size, crop_frac):
    im = Image.open(path).convert("RGB")
    w, h = im.size; s = min(w, h); c = int(round(s * crop_frac))
    l, t = (w - c) // 2, (h - c) // 2
    return np.asarray(im.crop((l, t, l + c, t + c)).resize((size, size), Image.BILINEAR), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--domain", required=True, choices=sorted(DOMAINS)); ap.add_argument("--split", required=True)
    ap.add_argument("--size", type=int, default=128); ap.add_argument("--crop-frac", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true", help="only count images per class")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / f"{a.split}_x.npy").exists() and not a.dry_run:
        sys.exit(f"REFUSING: {out}/{a.split}_x.npy exists. Pick another --split name or --out folder.")
    imgs, skipped = find_images(a.root)
    cnt = Counter(c for _, c in imgs)
    print(f"{a.domain} -> {a.split}: {len(imgs)} images | " + " ".join(f"{CLASSES[c]} {cnt.get(c, 0)}" for c in range(5)))
    if skipped:
        print("skipped folders (not one of the 5 classes):", dict(skipped.most_common(20)))
    if a.dry_run or not imgs:
        return
    x = np.zeros((len(imgs), a.size, a.size, 3), np.uint8); md5 = []
    for i, (p, _) in enumerate(imgs):
        x[i] = load(p, a.size, a.crop_frac); md5.append(hashlib.md5(p.read_bytes()).hexdigest())
        if i % 2000 == 0:
            print(f"  {i}/{len(imgs)}", flush=True)
    d = DOMAINS[a.domain]
    y = np.array([c for _, c in imgs], np.int64)
    np.save(out / f"{a.split}_x.npy", x)
    np.savez(out / f"{a.split}_meta.npz", y=y, hospital=np.full(len(y), d, np.int64), slide=np.full(len(y), d, np.int64),
             md5=np.array(md5), files=np.array([str(p.relative_to(a.root)) for p, _ in imgs]))
    mine = set(md5)
    for other in sorted(out.glob("*_meta.npz")):
        if other.name == f"{a.split}_meta.npz":
            continue
        dup = mine & set(np.load(other)["md5"].tolist()) if "md5" in np.load(other) else set()
        print(f"duplicates shared with {other.name.replace('_meta.npz', '')}: {len(dup)}")
    print(f"wrote {out}/{a.split}_x.npy {x.shape}; mean RGB {x.reshape(-1, 3).mean(0).round(1).tolist()}")


if __name__ == "__main__":
    main()
