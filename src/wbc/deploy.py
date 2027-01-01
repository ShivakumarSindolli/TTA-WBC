"""Deployed WBC classifier loop, shared by the host simulation (ONNX Runtime, float or int8) and the board client.

Per cell: host preprocessing (per-image colour normalisation, uint8) -> network (1 call, or 8 dihedral views for tta8)
-> optional LAME over the last `window` cells' features. Same methods and settings as wbc/tta2.py (round 2).
"""
from __future__ import annotations
import time
import numpy as np
import onnxruntime as ort
import torch
from cam17.sim import u8_to_float_nchw
from wbc.hostprep import dihedral_views_nhwc, prep_u8
from wbc.tta2 import lame


def _split_outputs(outs, n_cls):
    """(logits, feature) from the raw outputs, by size (output order can differ after compilation)."""
    flat = [np.asarray(o, np.float32).reshape(-1) for o in outs]
    lg = next(o for o in flat if o.size == n_cls); ft = next(o for o in flat if o.size != n_cls)
    return lg, ft


class OrtNet:
    def __init__(self, path, n_cls=5):
        self.s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]); self.n_cls = n_cls

    def __call__(self, img_u8_nhwc):
        t0 = time.perf_counter(); outs = self.s.run(None, {"image": u8_to_float_nchw(img_u8_nhwc)})
        lg, ft = _split_outputs(outs, self.n_cls)
        return lg, ft, (time.perf_counter() - t0) * 1e3


class BoardNet:
    """AiRunner client via the existing BoardRunner (scripts/board_stream.py); the plain graph has no g/b inputs."""

    class _NoSites:
        def inputs_u8_nhwc(self):
            return []

    def __init__(self, desc, io, n_cls=5):
        from board_stream import BoardRunner
        self.r = BoardRunner(desc, io); self.n_cls = n_cls

    def __call__(self, img_u8_nhwc):
        lg, rest, ms = self.r.invoke(img_u8_nhwc, self._NoSites())
        lg, ft = _split_outputs([lg] + list(rest), self.n_cls)
        return lg, ft, ms

    def close(self):
        self.r.close()


def softmax(z):
    z = np.asarray(z, np.float64); z = z - z.max(); e = np.exp(z); return e / e.sum()


class Classifier:
    def __init__(self, net, dg, method="src", window=64, k=5):
        assert method in ("src", "tta8", "lame", "tta8+lame"), method
        self.net, self.dg, self.method, self.window, self.k = net, dg, method, window, k
        self.buf_p, self.buf_f = [], []

    def __call__(self, raw_u8_nhwc):
        """one cell (1,H,W,3) uint8 -> (probabilities, total network ms, number of network calls)"""
        x = prep_u8(raw_u8_nhwc, self.dg)
        views = dihedral_views_nhwc(x) if "tta8" in self.method else [x]
        ps, fs, ms = [], [], 0.0
        for v in views:
            lg, ft, t = self.net(v); ps.append(softmax(lg)); fs.append(ft); ms += t
        p, f = np.mean(ps, 0), np.mean(fs, 0)
        if "lame" in self.method:
            self.buf_p.append(p); self.buf_f.append(f)
            self.buf_p, self.buf_f = self.buf_p[-(self.window + 1):], self.buf_f[-(self.window + 1):]
            z = lame(torch.tensor(np.stack(self.buf_p), dtype=torch.float32),
                     torch.tensor(np.stack(self.buf_f), dtype=torch.float32), self.k)
            p = z[-1].numpy().astype(np.float64)
        return p, ms, len(views)
