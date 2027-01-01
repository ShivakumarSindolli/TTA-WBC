#!/usr/bin/env python3
"""Step 1 evaluation: every run's source model (no adaptation) on id_val and val, with its own recipe's input
pipeline, plus oracle AdaBN (all BN layers re-estimated on the whole split) as the headroom reference.
Prints one line per run and a per-recipe summary (mean and sd over seeds; run dirs named <recipe>_s<seed>).
Development splits only (test refused). Refuses to overwrite --out.

  python scripts/wbc/eval_dg.py --runs runs_dg/* --data-root $WDATA --out results_wbc/dg_step1.json
"""
import argparse, copy, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "wbc")]
from train import PatchDS                               # noqa: E402
from train_wbc import load_wbc                          # noqa: E402
from wbc.dg import make_prep                            # noqa: E402
from wbc.metrics import multiclass_metrics              # noqa: E402

DEFAULT_DG = {"aug": "geom", "mixstyle": 0.0, "inorm": False, "crop": 1.0}


def batches(x_all, ids, bs):
    for s in range(0, len(ids), bs):
        yield ids[s:s + bs], torch.from_numpy(np.asarray(x_all[ids[s:s + bs]]))


@torch.no_grad()
def predict(model, x_all, prep, dev):
    model.eval(); ids = np.arange(len(x_all)); P = np.zeros((len(ids), 5))
    for i, xb in batches(x_all, ids, 256):
        P[i] = torch.softmax(model(prep(xb, dev)).float(), 1).cpu().numpy()
    return P


@torch.no_grad()
def adabn(model, x_all, prep, dev):
    m = copy.deepcopy(model); bns = [b for b in m.modules() if isinstance(b, nn.BatchNorm2d)]
    for b in bns:
        b.reset_running_stats(); b.momentum = None; b.train()
    for _, xb in batches(x_all, np.random.default_rng(0).permutation(len(x_all)), 128):
        m(prep(xb, dev))
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--splits", nargs="+", default=["id_val", "val"]); ap.add_argument("--out", required=True)
    ap.add_argument("--no-adabn", action="store_true")
    a = ap.parse_args()
    if "test" in a.splits:
        sys.exit("refusing the test domain: development splits only")
    if Path(a.out).exists():
        sys.exit(f"REFUSING to overwrite {a.out}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = {}
    for s in a.splits:
        ds = PatchDS(a.data_root, s); data[s] = (np.load(ds.path, mmap_mode="r")[ds.idx], ds.y)
    res, groups = {}, defaultdict(list)
    print(f"{'run':28s} " + " ".join(f"{s + ' src':>12s}" for s in a.splits)
          + ("" if a.no_adabn else " " + " ".join(f"{s + ' adabn':>12s}" for s in a.splits)) + "   (macro-F1)")
    for run in sorted(a.runs):
        ck_path = Path(run) / "best.pt"
        if not (Path(run) / "DONE").exists():
            print(f"{run}: not finished, skipped"); continue
        model, ck = load_wbc(ck_path); model.to(dev)
        prep_fn = make_prep(ck.get("dg", DEFAULT_DG), ck["args"]["img_size"])
        prep = lambda xb, d: prep_fn(xb, d, False)                                    # noqa: E731
        r = {"dg": ck.get("dg", DEFAULT_DG), "epoch": ck["epoch"], "src": {}, "adabn": {}}
        for s, (x, y) in data.items():
            r["src"][s] = multiclass_metrics(y, predict(model, x, prep, dev))
            if not a.no_adabn:
                r["adabn"][s] = multiclass_metrics(y, predict(adabn(model, x, prep, dev), x, prep, dev))
        res[run] = r
        groups[re.sub(r"_s\d+$", "", Path(run).name)].append(r)
        print(f"{Path(run).name:28s} " + " ".join(f"{r['src'][s]['macro_f1']:12.4f}" for s in a.splits)
              + ("" if a.no_adabn else " " + " ".join(f"{r['adabn'][s]['macro_f1']:12.4f}" for s in a.splits)), flush=True)
    print("\nper recipe, mean (sd) over seeds, macro-F1:")
    summ = {}
    for g, rs in sorted(groups.items()):
        line, summ[g] = f"{g:24s} n={len(rs)} ", {}
        for kind in (["src"] if a.no_adabn else ["src", "adabn"]):
            for s in a.splits:
                v = np.array([r[kind][s]["macro_f1"] for r in rs]); summ[g][f"{kind}_{s}"] = [float(v.mean()), float(v.std())]
                line += f" {kind}:{s} {v.mean():.4f} ({v.std():.4f})"
        print(line)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"runs": res, "recipes": summ, "args": vars(a)}, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
