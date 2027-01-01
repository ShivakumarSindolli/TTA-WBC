"""Step 2: forward-only, label-free test-time adaptation components for the WBC stream (float simulation).

A method is a '+'-joined spec of stages, applied cell by cell in stream order (chunks of a few cells, each chunk
classified with the state learned from the cells BEFORE it):
  input   : inp    streaming per-channel colour matching of the network input             (M55, 6+6 numbers)
  feature : s012   the 3 existing NPU sites (blocks 4/7/14), SiteAdapter 'full' with EMA      (NPU graph V2 + M55)
            bnall  every BatchNorm re-estimated by EMA (float reference: needs a site at every BN layer)
  output  : prior  online class-prior correction, p'(y|x) ~ p(y|x) pi_t(y)/pi_s(y) with an EMA of p'   (M55)
            t3a    prototype classifier on the 1280-d penultimate feature (T3A, Iwasawa & Matsuo 2021): class
                   centroids from the M most confident past cells per class, initialised with the fc weights (M55)
  tent             gradient reference only (entropy minimisation of BN affine, batches of 64). NOT forward-only.
Source statistics come from source training cells only.
"""
from __future__ import annotations
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from cam17.adapt import SiteAdapter, SiteCfg, decode_b, decode_g
from cam17.consts import G_MAX, G_MIN
from cam17.quant import b_ranges


def fwd(model, x, gb=None):
    """AdaptMobileNetV2 forward that also returns the penultimate feature and the site taps (eval mode)."""
    taps, k = [], 0
    for i, layer in enumerate(model.features):
        if i in model.site_idx:
            y = layer.conv(x)
            taps += [F.adaptive_avg_pool2d(y, 1).flatten(1), F.adaptive_avg_pool2d(y * y, 1).flatten(1)]
            if gb is not None:
                y = y * gb[2 * k] + gb[2 * k + 1]
            k += 1
            x = x + y if layer.use_res_connect else y
        else:
            x = layer(x)
    f = F.adaptive_avg_pool2d(x, 1).flatten(1)
    return model.fc(f), f, taps


@torch.no_grad()
def source_stats(model, x_u8, prep, dev, n=2000, seed=1):
    """Input-channel and site-tap mean/sd over n source cells (recipe preprocessing, no augmentation)."""
    model.eval()
    idx = np.sort(np.random.default_rng(seed).choice(len(x_u8), min(n, len(x_u8)), replace=False))
    acc = None; k = 0
    for j in range(0, len(idx), 256):
        x = prep(torch.from_numpy(np.asarray(x_u8[idx[j:j + 256]])), dev)
        _, _, taps = fwd(model, x)
        cur = [x.double().mean((2, 3)).sum(0), (x.double() ** 2).mean((2, 3)).sum(0)] + [t.double().sum(0) for t in taps]
        acc = cur if acc is None else [a + c for a, c in zip(acc, cur)]; k += x.shape[0]
    acc = [(a / k).cpu().numpy() for a in acc]
    sd = lambda m1, m2: np.sqrt(np.maximum(m2 - m1 ** 2, 1e-6))                     # noqa: E731
    return {"inp": (acc[0], sd(acc[0], acc[1])),
            "sites": [(acc[2 + 2 * s], sd(acc[2 + 2 * s], acc[3 + 2 * s])) for s in range(len(taps) // 2)]}


class InputEMA:
    def __init__(self, mu_src, sd_src, m):
        self.mu_src, self.sd_src, self.m = mu_src, sd_src, m
        self.mu, self.e2 = mu_src.copy(), sd_src ** 2 + mu_src ** 2

    def apply(self, x):
        sd = np.sqrt(np.maximum(self.e2 - self.mu ** 2, 1e-6)); g = np.clip(self.sd_src / sd, G_MIN, G_MAX)
        t = lambda v: torch.tensor(v, dtype=x.dtype, device=x.device)[None, :, None, None]   # noqa: E731
        return t(self.mu_src) + t(g) * (x - t(self.mu))

    def observe(self, x_raw):
        m1 = x_raw.double().mean((2, 3)).cpu().numpy(); m2 = (x_raw.double() ** 2).mean((2, 3)).cpu().numpy()
        for i in range(len(m1)):
            self.mu = self.m * self.mu + (1 - self.m) * m1[i]; self.e2 = self.m * self.e2 + (1 - self.m) * m2[i]


class Sites:
    """The 3 existing adaptation sites, unchanged SiteAdapter (full mode, uint8 g/b encoding, |b| clamp)."""

    def __init__(self, model, site_stats, m):
        R, bs = b_ranges([s[0] for s in site_stats], [s[1] for s in site_stats])
        self.ad = [SiteAdapter(SiteCfg(len(mu), 1, 1, bs[k], R[k]), mu, sd, m, "full")
                   for k, (mu, sd) in enumerate(site_stats)]

    def gb(self, dev):
        out = []
        for a in self.ad:
            out += [torch.tensor(decode_g(a.gq), device=dev)[None, :, None, None],
                    torch.tensor(decode_b(a.bq, a.cfg.bscale), device=dev)[None, :, None, None]]
        return out

    def observe(self, taps):
        t = [v.double().cpu().numpy() for v in taps]
        for i in range(t[0].shape[0]):
            for k, a in enumerate(self.ad):
                a.observe(t[2 * k][i], t[2 * k + 1][i])
        for a in self.ad:
            a.refresh()


class BNStream:
    """EMA re-estimation of every BatchNorm's statistics; the model stays in eval mode, so each chunk is
    normalised with the statistics of the previous cells."""

    def __init__(self, model, m):
        self.m, self.cache = m, {}
        self.bns = [b for b in model.modules() if isinstance(b, nn.BatchNorm2d)]
        self.e2 = {b: b.running_var.clone() + b.running_mean ** 2 for b in self.bns}
        for b in self.bns:
            b.register_forward_pre_hook(self._pre)

    def _pre(self, mod, inp):
        x = inp[0].float(); self.cache[mod] = (x.mean((0, 2, 3)), (x * x).mean((0, 2, 3)), x.shape[0])

    @torch.no_grad()
    def update(self):
        for b in self.bns:
            mu, e2, n = self.cache[b]; a = self.m ** n
            b.running_mean.mul_(a).add_((1 - a) * mu); self.e2[b].mul_(a).add_((1 - a) * e2)
            b.running_var.copy_((self.e2[b] - b.running_mean ** 2).clamp_min(1e-5))


class PriorEM:
    def __init__(self, n_cls, m):
        self.pi = np.full(n_cls, 1.0 / n_cls); self.pi_s = np.full(n_cls, 1.0 / n_cls); self.m = m

    def step(self, P):
        out = P * (self.pi / self.pi_s)[None]; out = out / out.sum(1, keepdims=True)
        for q in out:
            self.pi = self.m * self.pi + (1 - self.m) * q
        return out


class T3A:
    def __init__(self, fc, M=50, tau=0.1):
        W = fc.weight.detach().float()
        self.sup = F.normalize(W, dim=1); self.lab = torch.arange(W.shape[0], device=W.device)
        self.ent = self._ent(fc(W).detach()); self.M, self.tau, self.C = M, tau, W.shape[0]

    @staticmethod
    def _ent(lg):
        p = lg.softmax(1); return -(p * p.clamp_min(1e-12).log()).sum(1)

    def centroids(self):
        oh = F.one_hot(self.lab, self.C).float()
        return F.normalize(oh.T @ self.sup, dim=1)

    def logits(self, feat):
        return F.normalize(feat.float(), dim=1) @ self.centroids().T / self.tau

    def add(self, feat, logits):
        self.sup = torch.cat([self.sup, F.normalize(feat.float(), dim=1)])
        self.lab = torch.cat([self.lab, logits.argmax(1)]); self.ent = torch.cat([self.ent, self._ent(logits)])
        keep = []
        for c in range(self.C):
            idx = torch.nonzero(self.lab == c).flatten()
            keep.append(idx[torch.argsort(self.ent[idx])[:self.M]])
        keep = torch.cat(keep); self.sup, self.lab, self.ent = self.sup[keep], self.lab[keep], self.ent[keep]


@torch.no_grad()
def run_forward_only(model, x_u8, order, prep, dev, spec, src, m=0.999, m_prior=0.995, M=50, chunk=8):
    parts = set(spec.split("+")) - {"src"}
    bad = parts - {"inp", "s012", "bnall", "prior", "t3a"}
    assert not bad, f"unknown stages {bad}"
    mdl = copy.deepcopy(model).eval()
    inp = InputEMA(*src["inp"], m) if "inp" in parts else None
    sites = Sites(mdl, src["sites"], m) if "s012" in parts else None
    bn = BNStream(mdl, m) if "bnall" in parts else None
    prior = PriorEM(mdl.fc.out_features, m_prior) if "prior" in parts else None
    t3a = T3A(mdl.fc, M) if "t3a" in parts else None
    P = np.zeros((len(order), mdl.fc.out_features))
    for j in range(0, len(order), chunk):
        ids = order[j:j + chunk]
        x_raw = prep(torch.from_numpy(np.asarray(x_u8[ids])), dev); x = x_raw
        if inp:
            x = inp.apply(x_raw)
        lg, feat, taps = fwd(mdl, x, sites.gb(dev) if sites else None)
        if t3a:
            lg_t = t3a.logits(feat); t3a.add(feat, lg_t); lg = lg_t
        p = torch.softmax(lg.float(), 1).cpu().numpy()
        if prior:
            p = prior.step(p)
        P[j:j + len(ids)] = p
        if inp:
            inp.observe(x_raw)
        if sites:
            sites.observe(taps)
        if bn:
            bn.update()
    return P


def run_tent(model, x_u8, order, prep, dev, lr=1e-3, bs=64):
    """TENT (Wang et al., ICLR 2021) as a gradient-based float reference: BN in batch-statistics mode, only the BN
    affine parameters are updated by entropy minimisation, one Adam step per batch, predictions from that forward."""
    mdl = copy.deepcopy(model); mdl.eval(); mdl.requires_grad_(False); params = []
    for b in mdl.modules():
        if isinstance(b, nn.BatchNorm2d):
            b.train(); b.track_running_stats = False; b.running_mean = None; b.running_var = None
            b.weight.requires_grad_(True); b.bias.requires_grad_(True); params += [b.weight, b.bias]
    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))
    P = np.zeros((len(order), mdl.fc.out_features))
    for j in range(0, len(order), bs):
        ids = order[j:j + bs]
        if len(ids) < 2:
            continue
        x = prep(torch.from_numpy(np.asarray(x_u8[ids])), dev)
        lg = mdl(x); p = lg.softmax(1)
        loss = -(p * lg.log_softmax(1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        P[j:j + len(ids)] = p.detach().cpu().numpy()
    return P
