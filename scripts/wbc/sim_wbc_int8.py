#!/usr/bin/env python3
"""Host check before the board: float vs int8 graph (ONNX Runtime), exact board input path (uint8 after host
preprocessing), methods src / tta8 / tta8+lame, on a shuffled PBC (val) stream. Development split only.

  python scripts/wbc/sim_wbc_int8.py --model-dir models_wbc/smi_s0 --data-root $WDATA --n 2000 --out results_wbc/int8_smi_s0.json
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from train import PatchDS                                # noqa: E402
from wbc.consts import CLASSES                           # noqa: E402
from wbc.deploy import Classifier, OrtNet                # noqa: E402
from wbc.metrics import multiclass_metrics               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", default="src,tta8,tta8+lame")
    a = ap.parse_args()
    if a.split == "test":
        sys.exit("refusing the test domain (Matek is locked)")
    if Path(a.out).exists():
        sys.exit(f"REFUSING to overwrite {a.out}")
    md = Path(a.model_dir); dg = json.load(open(md / "meta.json"))["dg"]
    nets = {"float": OrtNet(md / "wbc.onnx"), "int8": OrtNet(md / "wbc_qdq.onnx")}
    ds = PatchDS(a.data_root, a.split); X = np.load(ds.path, mmap_mode="r")
    order = np.random.default_rng(a.seed).permutation(len(ds))[:a.n]; y = ds.y[order]
    res = {"args": vars(a), "dg": dg, "results": {}}
    print(f"{a.split}: n={len(order)} | {'method':10s} {'graph':6s} {'acc':>6s} {'mF1':>6s} | recall "
          + " ".join(c[:4] for c in CLASSES))
    for meth in a.methods.split(","):
        P = {}
        for g, net in nets.items():
            clf, t0 = Classifier(net, dg, meth), time.time()
            P[g] = np.stack([clf(np.asarray(X[ds.idx[i]])[None])[0] for i in order])
            m = multiclass_metrics(y, P[g]); res["results"][f"{meth}|{g}"] = m
            print(f"{'':{len(a.split) + 12}s}{meth:10s} {g:6s} {m['acc']:.4f} {m['macro_f1']:.4f} | "
                  + " ".join(f"{m['recall'].get(c, float('nan')):.2f}" for c in range(len(CLASSES)))
                  + f"   [{time.time() - t0:.0f}s]", flush=True)
        agree = float((P["float"].argmax(1) == P["int8"].argmax(1)).mean())
        res["results"][f"{meth}|agreement"] = agree
        print(f"{'':{len(a.split) + 12}s}{meth:10s} int8 vs float argmax agreement {agree:.4f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
