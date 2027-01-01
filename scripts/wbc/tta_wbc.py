#!/usr/bin/env python3
"""Step 2: forward-only TTA methods on a step 1 model, streamed cell by cell (see src/wbc/tta.py).

Reports macro-F1 on val for 3 shuffled orders (mean) and a class-block order (label-shift stress test), the
cold start (first --cold cells), and the id_val (source device) do-no-harm change. Development splits only.

  python scripts/wbc/tta_wbc.py --ckpt runs_dg/strong_s0/best.pt --data-root $WDATA --out results_wbc/tta_strong_s0.json
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "wbc")]
from train import PatchDS                               # noqa: E402
from train_wbc import load_wbc                          # noqa: E402
from wbc.consts import CLASSES                          # noqa: E402
from wbc.dg import make_prep                            # noqa: E402
from wbc.metrics import multiclass_metrics              # noqa: E402
from wbc.tta import run_forward_only, run_tent, source_stats   # noqa: E402

DEFAULT_DG = {"aug": "geom", "mixstyle": 0.0, "inorm": False, "crop": 1.0}
METHODS = ["src", "inp", "s012", "prior", "t3a", "inp+prior", "inp+t3a", "s012+prior", "inp+s012+prior",
           "bnall", "bnall+prior", "tent"]
DEPLOYABLE = {"inp", "s012", "prior", "t3a", "inp+prior", "inp+t3a", "s012+prior", "inp+s012+prior"}


def make_order(kind, seed, y, block):
    rng = np.random.default_rng(seed)
    if kind == "shuffled":
        return rng.permutation(len(y))
    pools = {c: list(rng.permutation(np.flatnonzero(y == c))) for c in np.unique(y)}
    out = []
    while any(pools.values()):
        c = rng.choice([c for c, p in pools.items() if p]); out += pools[c][:block]; pools[c] = pools[c][block:]
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--orders", default="shuffled:0,shuffled:1,shuffled:2,blocks:0")
    ap.add_argument("--momentum", type=float, default=0.999); ap.add_argument("--m-prior", type=float, default=0.995)
    ap.add_argument("--t3a-m", type=int, default=50); ap.add_argument("--block", type=int, default=250)
    ap.add_argument("--cold", type=int, default=500); ap.add_argument("--n-src", type=int, default=2000)
    a = ap.parse_args()
    if Path(a.out).exists():
        sys.exit(f"REFUSING to overwrite {a.out}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_wbc(a.ckpt); model.to(dev).eval()
    pf = make_prep(ck.get("dg", DEFAULT_DG), ck["args"]["img_size"]); prep = lambda xb, d: pf(xb, d, False)   # noqa: E731
    tr = PatchDS(a.data_root, "train")
    src = source_stats(model, np.load(tr.path, mmap_mode="r")[tr.idx], prep, dev, a.n_src)
    data = {}
    for s in ("id_val", "val"):
        ds = PatchDS(a.data_root, s); data[s] = (np.load(ds.path, mmap_mode="r")[ds.idx], ds.y)
    orders = {"id_val": ["shuffled:0"], "val": a.orders.split(",")}
    res = {"ckpt": a.ckpt, "dg": ck.get("dg", DEFAULT_DG), "args": vars(a), "methods": {}}
    print(f"recipe {res['dg']}\n{'method':16s} {'idval':>7s} {'val shuf':>9s} {'(sd)':>7s} {'blocks':>7s} "
          f"{'cold':>7s} | val recall " + " ".join(c[:4] for c in CLASSES), flush=True)
    for meth in a.methods.split(","):
        t0, r = time.time(), {}
        for s, (x, y) in data.items():
            for o in orders[s]:
                kind, seed = o.split(":"); order = make_order(kind, int(seed), y, a.block)
                P = (run_tent(model, x, order, prep, dev) if meth == "tent" else
                     run_forward_only(model, x, order, prep, dev, meth, src, a.momentum, a.m_prior, a.t3a_m))
                r[f"{s}|{o}"] = {"all": multiclass_metrics(y[order], P), "cold": multiclass_metrics(y[order][:a.cold], P[:a.cold])}
        sh = [r[f"val|{o}"]["all"]["macro_f1"] for o in orders["val"] if o.startswith("shuffled")]
        bl = [r[f"val|{o}"]["all"]["macro_f1"] for o in orders["val"] if o.startswith("blocks")]
        cold = [r[f"val|{o}"]["cold"]["macro_f1"] for o in orders["val"] if o.startswith("shuffled")]
        rec = r[f"val|{orders['val'][0]}"]["all"]["recall"]
        summ = {"id_val": r["id_val|shuffled:0"]["all"]["macro_f1"], "val_shuffled": float(np.mean(sh)),
                "val_shuffled_sd": float(np.std(sh)), "val_blocks": float(np.mean(bl)) if bl else None,
                "val_cold": float(np.mean(cold)), "deployable": meth in DEPLOYABLE or meth == "src"}
        res["methods"][meth] = {"summary": summ, "runs": r}
        print(f"{meth:16s} {summ['id_val']:7.4f} {summ['val_shuffled']:9.4f} {summ['val_shuffled_sd']:7.4f} "
              f"{(summ['val_blocks'] or float('nan')):7.4f} {summ['val_cold']:7.4f} | "
              + " ".join(f"{rec.get(c, float('nan')):.2f}" for c in range(len(CLASSES)))
              + f"   [{time.time() - t0:.0f}s]", flush=True)
    s0 = res["methods"].get("src", {}).get("summary")
    if s0:
        print("\nchange vs src (macro-F1 points): val shuffled | id_val | blocks   (* = not deployable on N6)")
        for meth, v in res["methods"].items():
            q = v["summary"]
            if meth == "src":
                continue
            print(f"  {meth:16s}{'' if q['deployable'] else '*'} {100 * (q['val_shuffled'] - s0['val_shuffled']):+6.1f} | "
                  f"{100 * (q['id_val'] - s0['id_val']):+5.1f} | "
                  f"{100 * ((q['val_blocks'] or 0) - (s0['val_blocks'] or 0)):+6.1f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
