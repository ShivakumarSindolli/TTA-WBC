#!/usr/bin/env python3
"""FINAL, ONE-TIME evaluation on the held-out Matek domain (split 'test'), protocol fixed in docs/WBC_BASO.md.

Models: the given run folders (3 seeds of the selected recipe + 3 base seeds for reference).
Methods: src and tta8+lame (src/wbc/tta2.py, hyper-parameters as in round 2). Orders: 3 shuffled + 1 class-block.
Writes MATEK_TEST_EVALUATED.lock next to --out first and refuses to run if it exists: run it once only.

  python scripts/wbc/final_test_wbc.py --runs runs_dg/strong_mix_inorm_s{0,1,2} runs_dg/base_s{0,1,2} \
      --data-root $WDATA --out results_wbc/final_matek.json --i-confirm-final-test
"""
import argparse, json, re, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "wbc")]
from train import PatchDS                               # noqa: E402
from train_wbc import load_wbc                          # noqa: E402
from tta_wbc import make_order                          # noqa: E402
from wbc.consts import CLASSES, DOMAINS                 # noqa: E402
from wbc.dg import make_prep                            # noqa: E402
from wbc.metrics import multiclass_metrics              # noqa: E402
from wbc.tta2 import run_round2                         # noqa: E402

DEFAULT_DG = {"aug": "geom", "mixstyle": 0.0, "inorm": False, "crop": 1.0}
METHODS = ("src", "tta8+lame")
ORDERS = ("shuffled:0", "shuffled:1", "shuffled:2", "blocks:0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--i-confirm-final-test", action="store_true")
    a = ap.parse_args()
    if not a.i_confirm_final_test:
        sys.exit("final test not confirmed: add --i-confirm-final-test only after agreeing to run it")
    lock = Path(a.out).parent / "MATEK_TEST_EVALUATED.lock"
    if lock.exists() or Path(a.out).exists():
        sys.exit(f"REFUSING: {lock} or {a.out} already exists. The Matek test has been used.")
    ds = PatchDS(a.data_root, "test")
    if set(ds.hospital.tolist()) != {DOMAINS["matek"]}:
        sys.exit(f"test split must be Matek only, found domains {sorted(set(ds.hospital.tolist()))}")
    for r in a.runs:
        if not (Path(r) / "DONE").exists():
            sys.exit(f"{r} is not a finished run")
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": a.runs, "out": a.out}))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = np.load(ds.path, mmap_mode="r")[ds.idx], ds.y
    print(f"Matek test: n={len(y)} | " + " ".join(f"{c} {int((y == i).sum())}" for i, c in enumerate(CLASSES)), flush=True)
    res, groups = {"runs": {}, "args": vars(a)}, defaultdict(lambda: defaultdict(list))
    print(f"{'run':24s} {'method':10s} {'shuffled':>9s} {'blocks':>7s} | recall " + " ".join(c[:4] for c in CLASSES))
    for run in a.runs:
        model, ck = load_wbc(Path(run) / "best.pt"); model.to(dev).eval()
        pf = make_prep(ck.get("dg", DEFAULT_DG), ck["args"]["img_size"]); prep = lambda xb, d: pf(xb, d, False)   # noqa: E731
        res["runs"][run] = {}
        for meth in METHODS:
            r = {}
            for o in ORDERS:
                kind, seed = o.split(":"); order = make_order(kind, int(seed), y, 250)
                r[o] = multiclass_metrics(y[order], run_round2(model, x, order, prep, dev, meth))
            sh = float(np.mean([r[o]["macro_f1"] for o in ORDERS if o.startswith("shuffled")]))
            res["runs"][run][meth] = {"orders": r, "macro_f1_shuffled": sh, "macro_f1_blocks": r["blocks:0"]["macro_f1"]}
            g = re.sub(r"_s\d+$", "", Path(run).name)
            groups[g][meth + "|shuffled"].append(sh); groups[g][meth + "|blocks"].append(r["blocks:0"]["macro_f1"])
            rec = r["shuffled:0"]["recall"]
            print(f"{Path(run).name:24s} {meth:10s} {sh:9.4f} {r['blocks:0']['macro_f1']:7.4f} | "
                  + " ".join(f"{rec.get(c, float('nan')):.2f}" for c in range(len(CLASSES))), flush=True)
    print("\nper recipe, Matek macro-F1 mean (sd) over seeds:")
    res["recipes"] = {}
    for g, d in groups.items():
        res["recipes"][g] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in d.items()}
        print(f"  {g:20s} " + "  ".join(f"{k} {np.mean(v):.4f} ({np.std(v):.4f})" for k, v in d.items()))
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out, "| lock:", lock)


if __name__ == "__main__":
    main()
