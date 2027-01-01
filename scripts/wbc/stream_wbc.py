#!/usr/bin/env python3
"""Deployable-rule check for WBC (float model, no oracle): one cell at a time, as the board would see them.

derisk_bn.py used ORACLE target statistics (the whole split at once). Here the statistics are learned on the fly
with the unchanged adapt.SiteAdapter (EMA, uint8 g/b encoding, |b| clamp), starting from source statistics, and
every cell is classified with the g/b computed from the cells BEFORE it (up to --chunk-1 cells of extra lag).

Methods (momentum m from --momenta):
  src            no adaptation
  s0bias_m*      site 0, bias only           (SiteAdapter mode 'bias')
  s0full_m*      site 0, scale + bias        (SiteAdapter mode 'full')
  inp_m*         input colour matching: per-channel EMA mean/std of the image, x' = mu_src + g (x - mu_run)
                 (runs on the M55, no NPU site needed: the competitor the NPU site has to beat)
Orders:
  shuffled:<seed>  one random order (a smear: classes mixed)
  blocks:<seed>    runs of --block cells of ONE class in random class order (label-shift stress test, the
                   Camelyon17 failure mode)
Scores: macro-F1 over the whole stream, and over the first --cold cells (cold start).
Development splits only (test refused). Refuses to overwrite --out.

  python scripts/wbc/stream_wbc.py --ckpt runs_wbc/mnv2_128_geom_s0/best.pt --data-root $WDATA \
      --out results_wbc/stream_geom_s0.json
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "wbc")]
from cam17.adapt import SiteAdapter, SiteCfg, decode_b, decode_g      # noqa: E402
from cam17.consts import G_MAX, G_MIN                                  # noqa: E402
from cam17.quant import b_ranges                                       # noqa: E402
from train import PatchDS                                              # noqa: E402
from train_wbc import load_wbc, prep                                   # noqa: E402
from wbc.consts import CLASSES                                         # noqa: E402
from wbc.metrics import multiclass_metrics                             # noqa: E402


def load_x(ds):
    return torch.from_numpy(np.load(ds.path, mmap_mode="r")[ds.idx])


@torch.no_grad()
def source_stats(model, x_u8, size, dev, n, seed=1):
    """Site-0 tap statistics and input-pixel statistics on n source training cells (same as derisk_bn)."""
    idx = np.random.default_rng(seed).choice(len(x_u8), min(n, len(x_u8)), replace=False)
    s = {k: 0.0 for k in ("t1", "t2", "i1", "i2")}; k = 0
    for j in range(0, len(idx), 256):
        x = prep(x_u8[idx[j:j + 256]], size, dev)
        _, taps = model(x, return_taps=True)
        s["t1"] = s["t1"] + taps[0].double().sum(0).flatten(); s["t2"] = s["t2"] + taps[1].double().sum(0).flatten()
        s["i1"] = s["i1"] + x.double().mean((2, 3)).sum(0); s["i2"] = s["i2"] + (x.double() ** 2).mean((2, 3)).sum(0)
        k += x.shape[0]
    out = {}
    for p in ("t", "i"):
        mu = (s[p + "1"] / k).cpu().numpy(); out[p] = (mu, np.sqrt(np.maximum((s[p + "2"] / k).cpu().numpy() - mu ** 2, 1e-6)))
    return out


class InputEMA:
    """Per-channel colour matching at the input, same EMA/clamp rule as SiteAdapter (float, no encoding)."""

    def __init__(self, mu_src, sd_src, momentum):
        self.mu_src, self.sd_src, self.m = mu_src, sd_src, momentum
        self.mu, self.e2 = mu_src.copy(), sd_src ** 2 + mu_src ** 2

    def observe(self, m1, m2):
        self.mu = self.m * self.mu + (1 - self.m) * m1; self.e2 = self.m * self.e2 + (1 - self.m) * m2

    def apply(self, x):
        sd = np.sqrt(np.maximum(self.e2 - self.mu ** 2, 1e-6))
        g = torch.tensor(np.clip(self.sd_src / sd, G_MIN, G_MAX), dtype=x.dtype, device=x.device)[None, :, None, None]
        mu = torch.tensor(self.mu, dtype=x.dtype, device=x.device)[None, :, None, None]
        mus = torch.tensor(self.mu_src, dtype=x.dtype, device=x.device)[None, :, None, None]
        return mus + g * (x - mu)


def make_order(kind, seed, y, block):
    rng = np.random.default_rng(seed)
    if kind == "shuffled":
        return rng.permutation(len(y))
    pools = {c: list(rng.permutation(np.flatnonzero(y == c))) for c in np.unique(y)}
    out = []
    while any(pools.values()):
        c = rng.choice([c for c, p in pools.items() if p])
        out += pools[c][:block]; pools[c] = pools[c][block:]
    return np.asarray(out)


@torch.no_grad()
def run(model, x_u8, order, size, dev, method, src, chunk, n_identity):
    P = np.zeros((len(order), len(CLASSES)))
    kind, m = (method, None) if method == "src" else (method.split("_m")[0], float("0." + method.split("_m")[1]))
    ad = None
    if kind in ("s0bias", "s0full"):
        mu, sd = src["t"]; R, bs = b_ranges([mu], [sd])
        ad = SiteAdapter(SiteCfg(len(mu), 1, 1, bs[0], R[0]), mu, sd, m, "bias" if kind == "s0bias" else "full")
    elif kind == "inp":
        ad = InputEMA(*src["i"], m)
    for j in range(0, len(order), chunk):
        ids = order[j:j + chunk]
        x = prep(x_u8[ids], size, dev)
        if kind == "inp":
            xi = x.double().mean((2, 3)).cpu().numpy(); xi2 = (x.double() ** 2).mean((2, 3)).cpu().numpy()
            x = ad.apply(x)
            lg = model(x)
            for i in range(len(ids)):
                ad.observe(xi[i], xi2[i])
        elif ad is not None:
            gb = [torch.tensor(decode_g(ad.gq), device=dev)[None, :, None, None],
                  torch.tensor(decode_b(ad.bq, ad.cfg.bscale), device=dev)[None, :, None, None]]
            for C in (model.features[i].conv[-1].num_features for i in model.site_idx[1:]):
                gb += [torch.ones(1, C, 1, 1, device=dev), torch.zeros(1, C, 1, 1, device=dev)]
            lg, taps = model(x, gb=gb)
            t1, t2 = taps[0].flatten(1).double().cpu().numpy(), taps[1].flatten(1).double().cpu().numpy()
            for i in range(len(ids)):
                ad.observe(t1[i], t2[i])
            if j + chunk >= n_identity:
                ad.refresh()
        else:
            lg = model(x)
        P[j:j + len(ids)] = torch.softmax(lg.float(), 1).cpu().numpy()
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--splits", nargs="+", default=["id_val", "val"])
    ap.add_argument("--momenta", default="0.99,0.999"); ap.add_argument("--orders", default="shuffled:0,shuffled:1,shuffled:2,blocks:0")
    ap.add_argument("--block", type=int, default=250); ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--cold", type=int, default=500); ap.add_argument("--n-src", type=int, default=2000)
    ap.add_argument("--n-identity", type=int, default=0, help="cells observed with identity g/b before the first refresh")
    ap.add_argument("--idval-orders", default="shuffled:0")
    a = ap.parse_args()
    if "test" in a.splits:
        sys.exit("refusing the test domain: development splits only")
    if Path(a.out).exists():
        sys.exit(f"REFUSING to overwrite {a.out}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_wbc(a.ckpt); model.to(dev).eval(); size = ck["args"]["img_size"]
    src = source_stats(model, load_x(PatchDS(a.data_root, "train")), size, dev, a.n_src)
    ms = [m.strip() for m in a.momenta.split(",")]
    methods = ["src"] + [f"{k}_m{m.split('.')[1]}" for m in ms for k in ("s0bias", "s0full", "inp")]
    res = {"ckpt": a.ckpt, "args": vars(a), "splits": {}}
    for split in a.splits:
        ds = PatchDS(a.data_root, split); x_u8 = load_x(ds); y = ds.y
        orders = (a.idval_orders if split == "id_val" else a.orders).split(",")
        res["splits"][split] = {}
        print(f"\n=== {split}: n={len(y)} | macro-F1 whole stream (first {a.cold} cells)", flush=True)
        print(f"{'method':13s} " + " ".join(f"{o:>17s}" for o in orders))
        for meth in methods:
            row, t0 = {}, time.time()
            for o in orders:
                kind, seed = o.split(":"); order = make_order(kind, int(seed), y, a.block)
                P = run(model, x_u8, order, size, dev, meth, src, a.chunk, a.n_identity)
                full, cold = multiclass_metrics(y[order], P), multiclass_metrics(y[order][:a.cold], P[:a.cold])
                row[o] = {"all": full, "cold": cold}
            res["splits"][split][meth] = row
            print(f"{meth:13s} " + " ".join(f"{row[o]['all']['macro_f1']:.4f} ({row[o]['cold']['macro_f1']:.4f})"
                                             for o in orders) + f"   [{time.time() - t0:.0f}s]", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
