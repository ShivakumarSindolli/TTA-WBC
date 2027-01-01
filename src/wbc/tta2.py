"""Step 2, round 2: forward-only methods that cannot drift, for a source model that is already style-robust.

Round 1 showed that every method which re-estimates statistics or class priors from the stream (input matching,
sites, AdaBN, prior EM, T3A, TENT) hurts the strong_mix_inorm model, because PBC differs from Raabin in class mix and
the model's own predictions are biased (basophils under-predicted). Round 2 therefore uses methods with no
running state that could drift:
  tta8   : average of the softmax over the 8 dihedral views of the cell (stateless; 8 NPU calls per cell)
  lame   : LAME (Boudiaf et al., CVPR 2022): Laplacian-regularised adjustment of the outputs over a sliding window of
           the last W cells' penultimate features (kNN affinity, k=5); it only re-weights the network's own
           probabilities, never the network, so it is safe under label shift (M55: W x 1280 features, a few iterations)
  tta8+lame
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from wbc.tta import fwd


def dihedral_views(x):
    out = []
    for t in (False, True):
        y = x.transpose(2, 3) if t else x
        for fh in (False, True):
            for fv in (False, True):
                z = y.flip(3) if fh else y
                out.append(z.flip(2) if fv else z)
    return out


def lame(probs, feats, k=5, iters=10):
    """probs (N,C) in (0,1], feats (N,D). Returns adjusted assignments (N,C)."""
    N = feats.shape[0]
    if N < 2:
        return probs
    f = F.normalize(feats.float(), dim=1); S = f @ f.T
    S.fill_diagonal_(-1.0)
    kk = min(k, N - 1)
    idx = S.topk(kk, dim=1).indices
    W = torch.zeros_like(S); W.scatter_(1, idx, 1.0)
    W = 0.5 * (W + W.T)                                          # symmetric kNN affinity
    logp = probs.clamp_min(1e-12).log(); z = probs.clone()
    for _ in range(iters):
        z = torch.softmax(logp + W @ z, dim=1)
    return z


@torch.no_grad()
def run_round2(model, x_u8, order, prep, dev, spec, window=64, k=5, chunk=8):
    parts = set(spec.split("+")) - {"src"}
    assert not parts - {"tta8", "lame"}, f"unknown stages {parts}"
    model.eval()
    C = model.fc.out_features; P = np.zeros((len(order), C))
    buf_p, buf_f = None, None
    for j in range(0, len(order), chunk):
        ids = order[j:j + chunk]
        x = prep(torch.from_numpy(np.asarray(x_u8[ids])), dev)
        if "tta8" in parts:
            outs = [fwd(model, v) for v in dihedral_views(x)]
            p = torch.stack([torch.softmax(o[0].float(), 1) for o in outs]).mean(0)
            f = torch.stack([o[1].float() for o in outs]).mean(0)
        else:
            lg, f, _ = fwd(model, x); p = torch.softmax(lg.float(), 1); f = f.float()
        if "lame" in parts:
            bp = p if buf_p is None else torch.cat([buf_p, p]); bf = f if buf_f is None else torch.cat([buf_f, f])
            z = lame(bp, bf, k)
            p_out = z[-len(ids):]
            buf_p, buf_f = bp[-window:], bf[-window:]
        else:
            p_out = p
        P[j:j + len(ids)] = p_out.cpu().numpy()
    return P
