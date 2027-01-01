"""Multi-class metrics (numpy only). Macro scores average over the classes PRESENT in y."""
from __future__ import annotations
import numpy as np


def multiclass_metrics(y, prob, n_cls=5):
    y = np.asarray(y).astype(int); prob = np.asarray(prob, dtype=np.float64)
    pred = prob.argmax(1)
    cm = np.zeros((n_cls, n_cls), int)
    np.add.at(cm, (y, pred), 1)
    present = [c for c in range(n_cls) if cm[c].sum() > 0]
    rec = {c: cm[c, c] / cm[c].sum() for c in present}
    f1 = {}
    for c in present:
        p_den = cm[:, c].sum(); prec = cm[c, c] / p_den if p_den else 0.0
        f1[c] = 2 * prec * rec[c] / (prec + rec[c]) if (prec + rec[c]) else 0.0
    conf = prob.max(1); correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, 11); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return {"n": int(len(y)), "acc": float(correct.mean()), "bal_acc": float(np.mean(list(rec.values()))),
            "macro_f1": float(np.mean(list(f1.values()))), "recall": {int(c): float(v) for c, v in rec.items()},
            "ece": float(ece), "confusion": cm.tolist()}
