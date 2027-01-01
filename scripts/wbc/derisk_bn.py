#!/usr/bin/env python3
"""De-risk check (float, no NPU): can feature-statistics adaptation recover accuracy on a new microscope/camera?

For each split (id_val = same device as training; val = new device; optional extra splits) it compares:
  src            plain model
  adabn_all      AdaBN: every BatchNorm re-estimated on the whole (unlabelled) split        -> float upper reference
  adabn_shallow  AdaBN only for features[0..4] (up to and including the site-0 block)       -> what a shallow fix can do
  bn_batch64     test-time batch statistics, shuffled batches of 64 (classic TTA-BN)
  site0_bias     the deployable rule, float, oracle statistics: b = mu_src - mu_tgt at site 0 only
  site0_full     same with g = sd_src / sd_tgt (clamped 0.5..1.99)
Target statistics use the whole split (no labels). Source statistics use --n-src training images.
Test split refused: this script is for development domains only.

  python scripts/wbc/derisk_bn.py --ckpt runs_wbc/mnv2_128_geom_s0/best.pt --data-root $WDATA --splits id_val val \
      --out results_wbc/derisk_geom_s0.json
"""
import argparse, copy, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "wbc")]
from cam17.consts import G_MAX, G_MIN                   # noqa: E402
from train import PatchDS                               # noqa: E402
from train_wbc import load_wbc, prep                    # noqa: E402
from wbc.consts import CLASSES                          # noqa: E402
from wbc.metrics import multiclass_metrics              # noqa: E402

METHODS = ["src", "adabn_all", "adabn_shallow", "bn_batch64", "site0_bias", "site0_full"]


def batches(ds, bs, order=None):
    order = np.arange(len(ds)) if order is None else order
    for s in range(0, len(order), bs):
        ids = order[s:s + bs]
        yield ids, torch.stack([ds[int(i)][0] for i in ids])


@torch.no_grad()
def predict(model, ds, size, dev, gb=None):
    model.eval(); P = np.zeros((len(ds), len(CLASSES)))
    for ids, xb in batches(ds, 256):
        out = model(prep(xb, size, dev), gb=gb) if gb is not None else model(prep(xb, size, dev))
        lg = out[0] if isinstance(out, tuple) else out
        P[ids] = torch.softmax(lg.float(), 1).cpu().numpy()
    return P


@torch.no_grad()
def adabn(model, ds, size, dev, shallow):
    m = copy.deepcopy(model)
    mods = m.features[:5].modules() if shallow else m.modules()
    bns = [b for b in mods if isinstance(b, nn.BatchNorm2d)]
    for b in bns:
        b.reset_running_stats(); b.momentum = None              # cumulative average over the whole split
    m.eval()
    for b in bns:
        b.train()
    for _, xb in batches(ds, 128, np.random.default_rng(0).permutation(len(ds))):
        m(prep(xb, size, dev))
    m.eval()
    return m


@torch.no_grad()
def bn_batch(model, ds, size, dev, bs=64):
    m = copy.deepcopy(model); m.eval()
    for b in m.modules():
        if isinstance(b, nn.BatchNorm2d):
            b.train(); b.momentum = 0.0                         # normalise with batch statistics, keep running stats
    P = np.zeros((len(ds), len(CLASSES)))
    for ids, xb in batches(ds, bs, np.random.default_rng(0).permutation(len(ds))):
        if len(ids) < 2:
            m.eval()
        P[ids] = torch.softmax(m(prep(xb, size, dev)).float(), 1).cpu().numpy()
    return P


@torch.no_grad()
def site0_stats(model, ds, size, dev, n=0):
    model.eval(); s1 = s2 = None; k = 0
    order = np.arange(len(ds)) if not n or n >= len(ds) else np.random.default_rng(1).choice(len(ds), n, replace=False)
    for _, xb in batches(ds, 256, order):
        _, taps = model(prep(xb, size, dev), return_taps=True)
        a, b = taps[0].double().sum(0), taps[1].double().sum(0)
        s1 = a if s1 is None else s1 + a; s2 = b if s2 is None else s2 + b; k += xb.shape[0]
    mu = s1 / k
    return mu, torch.sqrt(torch.clamp(s2 / k - mu ** 2, min=1e-6))


def site0_gb(model, mu_s, sd_s, mu_t, sd_t, full, dev):
    g = torch.clamp(sd_s / sd_t, G_MIN, G_MAX) if full else torch.ones_like(mu_s)
    b = mu_s - g * mu_t
    gb = [g.float().to(dev), b.float().to(dev)]
    for C in (model.features[i].conv[-1].num_features for i in model.site_idx[1:]):
        gb += [torch.ones(1, C, 1, 1, device=dev), torch.zeros(1, C, 1, 1, device=dev)]
    return gb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--splits", nargs="+", default=["id_val", "val"]); ap.add_argument("--n-src", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if "test" in a.splits:
        sys.exit("refusing the test domain: development splits only")
    if Path(a.out).exists():
        sys.exit(f"REFUSING to overwrite {a.out}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_wbc(a.ckpt); model.to(dev); size = ck["args"]["img_size"]
    mu_s, sd_s = site0_stats(model, PatchDS(a.data_root, "train"), size, dev, a.n_src)
    res = {"ckpt": a.ckpt, "args": ck["args"], "splits": {}}
    for split in a.splits:
        ds = PatchDS(a.data_root, split)
        mu_t, sd_t = site0_stats(model, ds, size, dev)
        P = {"src": predict(model, ds, size, dev),
             "adabn_all": predict(adabn(model, ds, size, dev, False), ds, size, dev),
             "adabn_shallow": predict(adabn(model, ds, size, dev, True), ds, size, dev),
             "bn_batch64": bn_batch(model, ds, size, dev),
             "site0_bias": predict(model, ds, size, dev, site0_gb(model, mu_s, sd_s, mu_t, sd_t, False, dev)),
             "site0_full": predict(model, ds, size, dev, site0_gb(model, mu_s, sd_s, mu_t, sd_t, True, dev))}
        shift = float(((mu_t - mu_s) ** 2 / sd_s ** 2).mean() + ((sd_t - sd_s) ** 2 / sd_s ** 2).mean())
        r = {m: multiclass_metrics(ds.y, P[m]) for m in METHODS}; res["splits"][split] = {"metrics": r, "site0_shift": shift}
        print(f"\n=== {split}: n={len(ds)} domains {sorted(set(ds.hospital.tolist()))} | site-0 shift score {shift:.3f}")
        print(f"{'method':14s} {'acc':>6s} {'bal':>6s} {'mF1':>6s} {'ece':>6s} | recall " + " ".join(c[:4] for c in CLASSES))
        for m in METHODS:
            q = r[m]
            print(f"{m:14s} {q['acc']:.4f} {q['bal_acc']:.4f} {q['macro_f1']:.4f} {q['ece']:.4f} | "
                  + " ".join(f"{q['recall'].get(c, float('nan')):.2f}" for c in range(len(CLASSES))), flush=True)
    if "val" in res["splits"] and "id_val" in res["splits"]:
        v, i = res["splits"]["val"]["metrics"], res["splits"]["id_val"]["metrics"]
        print("\npre-registered go/no-go (macro-F1 on val vs src; do-no-harm on id_val):")
        for m in ("site0_bias", "site0_full", "adabn_shallow", "adabn_all"):
            gain = 100 * (v[m]["macro_f1"] - v["src"]["macro_f1"]); harm = 100 * (i[m]["macro_f1"] - i["src"]["macro_f1"])
            ok = gain >= 3.0 and harm >= -0.5
            print(f"  {m:14s} val gain {gain:+.1f} pts | id_val change {harm:+.1f} pts -> {'GO' if ok else 'no'}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
