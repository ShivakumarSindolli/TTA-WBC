#!/usr/bin/env python3
"""UBUNTU LAPTOP (no board): does the board's C port of TTA8 + LAME (firmware/wbc_dash/wbc_tta.h) give the same
probabilities as the Python code used for the 2,000-cell benchmark (wbc.deploy.Classifier + wbc.tta2.lame)?

Both sides get the SAME int8 network outputs for each of the 8 views of each cell (ONNX Runtime int8 emulation of the
compiled graph, re-quantised with the board's output scales from io_quant.json). Python side: the unchanged
Classifier("tta8+lame") fed through a stand-in network that returns those outputs. C side: tests/wbc_tta_check.c.
Reports agreement of Source, TTA8 mean and TTA8+LAME classes and the largest probability difference.
Development split only. Writes only to /tmp.

  python scripts/wbc/dash/tta_port_check.py --model-dir models_wbc/smi_s0 --data-root wbc_data_demo --n 300
  python scripts/wbc/dash/tta_port_check.py --synthetic --n 300          # no model/data needed (logic only)
"""
import argparse, json, os, struct, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
NC, D = 5, 1280


def lame_numpy(probs, feats, k=5, iters=10):
    """numpy twin of wbc.tta2.lame (only used when torch is not installed)."""
    probs = probs.astype(np.float32); f = feats.astype(np.float32)
    f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    S = f @ f.T; np.fill_diagonal(S, -1.0); N = len(f)
    if N < 2:
        return probs
    kk = min(k, N - 1); idx = np.argsort(-S, axis=1, kind="stable")[:, :kk]
    W = np.zeros_like(S); np.put_along_axis(W, idx, 1.0, axis=1); W = 0.5 * (W + W.T)
    logp = np.log(np.maximum(probs, 1e-12)); z = probs.copy()
    for _ in range(iters):
        a = logp + W @ z; a = np.exp(a - a.max(1, keepdims=True)); z = a / a.sum(1, keepdims=True)
    return z


class Replay:
    """stand-in network: returns the recorded (dequantised) outputs of the next view"""
    def __init__(self, outs):
        self.outs, self.i = outs, 0

    def __call__(self, _x):
        lg, ft = self.outs[self.i]; self.i += 1
        return lg, ft, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir"); ap.add_argument("--data-root"); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    exe = Path(tempfile.gettempdir()) / "wbc_tta_check"
    subprocess.run(["gcc", "-O2", "-I", str(ROOT / "firmware/wbc_dash"), str(ROOT / "tests/wbc_tta_check.c"), "-lm",
                    "-o", str(exe)], check=True)
    rng = np.random.default_rng(a.seed)
    if a.synthetic:
        zpl, scl, zpf, scf = -47, 0.0822, -128, 0.05
        cent = rng.normal(0, 1, (NC, D)); Q = []
        for _ in range(a.n):
            c = rng.integers(NC); base = cent[c] * 2 + rng.normal(0, 1, D)
            views = []
            for _v in range(8):
                f = np.clip(np.rint((np.maximum(base + rng.normal(0, .3, D), 0)) / scf * 0.3 + zpf), -128, 127)
                l = np.clip(np.rint(rng.normal(0, 1.5, NC) / scl + zpl), -128, 127); l[c] += 25
                views.append((l.astype(np.int8), f.astype(np.int8)))
            Q.append(views)
        where = "synthetic int8 outputs"
    else:
        from train import PatchDS
        from wbc.deploy import OrtNet
        from wbc.hostprep import dihedral_views_nhwc
        from wbc.lcdref import fw_inorm_u8
        md = Path(a.model_dir); dg = json.load(open(md / "meta.json"))["dg"]
        io = json.load(open(md / "io_quant.json"))
        q = {int(np.prod(o["shape"])): (o["scale"], o["zero_point"]) for o in io["outputs"]}
        (scl, zpl), (scf, zpf) = q[NC], q[D]
        net = OrtNet(md / "wbc_qdq.onnx"); ds = PatchDS(a.data_root, "val"); X = np.load(ds.path, mmap_mode="r")
        order = np.random.default_rng(a.seed).permutation(len(ds))[:a.n]; Q = []
        for i in order:
            raw = np.asarray(X[ds.idx[i]])[None]
            x = fw_inorm_u8(raw, dg["inorm_mu"], dg["inorm_sd"]) if dg.get("inorm") else raw   # board-side path
            views = []
            for v in dihedral_views_nhwc(x):
                lg, ft, _ = net(v)
                views.append((np.clip(np.rint(lg / scl + zpl), -128, 127).astype(np.int8),
                              np.clip(np.rint(ft / scf + zpf), -128, 127).astype(np.int8)))
            Q.append(views)
        where = f"int8 emulation of {md / 'wbc_qdq.onnx'}, {a.n} development cells"
    # Python side: the unchanged Classifier when torch is available
    deq = [[((l.astype(np.float32) - zpl) * np.float32(scl), (f.astype(np.float32) - zpf) * np.float32(scf))
            for l, f in views] for views in Q]
    try:
        import torch  # noqa: F401
        from wbc.deploy import Classifier, softmax
        rep = Replay([o for views in deq for o in views]); clf = Classifier(rep, {"inorm": False}, "tta8+lame")
        py_lame = np.array([clf(np.zeros((1, 128, 128, 3), np.uint8))[0] for _ in Q]); ref = "wbc.deploy.Classifier (torch)"
    except ImportError:
        def softmax(z):
            z = np.asarray(z, np.float64); e = np.exp(z - z.max()); return e / e.sum()
        bp, bf, out = [], [], []
        for views in deq:
            p = np.mean([softmax(l) for l, _ in views], 0); f = np.mean([f for _, f in views], 0)
            bp.append(p); bf.append(f); bp, bf = bp[-65:], bf[-65:]
            out.append(lame_numpy(np.stack(bp), np.stack(bf))[-1])
        py_lame = np.array(out); ref = "numpy twin of wbc.tta2.lame (torch not installed)"
    py_src = np.array([softmax(views[0][0]) for views in deq])
    py_tta = np.array([np.mean([softmax(l) for l, _ in views], 0) for views in deq])
    fd, fin = tempfile.mkstemp(suffix=".bin"); os.close(fd); fout = fin + ".out"
    with open(fin, "wb") as fh:
        fh.write(struct.pack("<iifi", len(Q), int(zpl), float(scl), int(zpf)))
        for views in Q:
            for l, f in views:
                fh.write(l.tobytes()); fh.write(f.tobytes())
    subprocess.run([str(exe), fin, fout], check=True)
    c = np.fromfile(fout, np.float32).reshape(len(Q), 3, NC)
    print(f"data: {where}\nPython reference: {ref}")
    for name, py, cc in (("Source", py_src, c[:, 0]), ("TTA8 mean", py_tta, c[:, 1]), ("TTA8+LAME", py_lame, c[:, 2])):
        same = (py.argmax(1) == cc.argmax(1)).mean(); dmax = np.abs(py - cc).max()
        print(f"  {name:10s} same class {same * 100:6.2f} %   largest probability difference {dmax:.2e}")
    os.remove(fin); os.remove(fout)


if __name__ == "__main__":
    main()
