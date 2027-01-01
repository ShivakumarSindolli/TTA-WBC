#!/usr/bin/env python3
"""Stream WBC cells from the laptop to the STM32N6570-DK. Host: per-image colour normalisation (+ 8 views and LAME
for tta8+lame); BOARD: the int8 network (logits + feature). The class is decided from the board's outputs.
--emulate <wbc_qdq.onnx> runs the identical loop without a board. Development split only (Matek is locked).

  python scripts/wbc/board_stream_wbc.py --model-dir models_wbc/smi_s0 --data-root wbc_data_demo \
      --method src --n 500 --out runs_wbc_board/smi_s0_src.jsonl
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from train import PatchDS                                # noqa: E402
from wbc.consts import CLASSES                           # noqa: E402
from wbc.deploy import BoardNet, Classifier, OrtNet      # noqa: E402
from wbc.metrics import multiclass_metrics               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", default="serial:921600"); ap.add_argument("--emulate", default="")
    ap.add_argument("--model-dir", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="val"); ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", choices=["src", "tta8", "lame", "tta8+lame"], default="src")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.split == "test":
        sys.exit("refusing the test domain (Matek is locked)")
    if Path(a.out).exists():
        sys.exit(f"REFUSING to overwrite {a.out}")
    md = Path(a.model_dir); dg = json.load(open(md / "meta.json"))["dg"]
    net = OrtNet(a.emulate) if a.emulate else BoardNet(a.desc, json.load(open(md / "io_quant.json")))
    clf = Classifier(net, dg, a.method)
    ds = PatchDS(a.data_root, a.split); X = np.load(ds.path, mmap_mode="r")
    order = np.random.default_rng(a.seed).permutation(len(ds))[:a.n]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    f = open(a.out, "w"); P, npu, rtt, t_start = [], [], [], time.time()
    for j, i in enumerate(order):
        t0 = time.perf_counter()
        p, ms, calls = clf(np.asarray(X[ds.idx[i]])[None])
        rtt.append((time.perf_counter() - t0) * 1e3); npu.append(ms); P.append(p)
        rec = {"i": j, "cell": int(i), "y": int(ds.y[i]), "pred": int(p.argmax()), "class": CLASSES[int(p.argmax())],
               "conf": float(p.max()), "net_ms": ms, "calls": calls, "cell_ms": rtt[-1], "t": time.time() - t_start}
        f.write(json.dumps(rec) + "\n")
        if j % 50 == 0:
            f.flush()
            mf = multiclass_metrics(ds.y[order[:j + 1]], np.array(P))["macro_f1"]
            print(f"{j:5d}/{len(order)}  {rec['class']:10s} {rec['conf']:.2f} (true {CLASSES[rec['y']]:10s})  "
                  f"network {ms:.2f} ms x{calls}  per cell {rtt[-1]:.1f} ms  running macro-F1 {mf:.3f}", flush=True)
    f.close()
    m = multiclass_metrics(ds.y[order], np.array(P))
    summ = {"args": vars(a), "metrics": m, "net_ms_mean": float(np.mean(npu)), "cell_ms_mean": float(np.mean(rtt)),
            "board": not a.emulate}
    json.dump(summ, open(Path(a.out).with_suffix(".summary.json"), "w"), indent=1)
    print(f"done: {len(order)} cells, method {a.method}, {'board' if not a.emulate else 'emulated'}: acc {m['acc']:.4f}, "
          f"macro-F1 {m['macro_f1']:.4f}, network {np.mean(npu):.2f} ms/cell, end-to-end {np.mean(rtt):.1f} ms/cell")
    if hasattr(net, "close"):
        net.close()


if __name__ == "__main__":
    main()
