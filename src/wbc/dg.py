"""Domain-generalisation recipes for the WBC source model (step 1). Everything here is fixed a priori and uses
SOURCE data only. A recipe is a small dict saved in the checkpoint (ck["dg"]) so evaluation, TTA and export
apply exactly the same input pipeline.

  aug      : comma list from {geom, od, color, strong}   (geom = dihedral flips, always on)
  mixstyle : probability p of MixStyle at the outputs of feature blocks MIX_BLOCKS during training (0 = off)
  inorm    : per-image colour normalisation, train AND test: each cell's channel mean/std mapped to the source
             global mean/std (computed on the training set, stored in the recipe)
  crop     : centre crop fraction applied to the 128 px cell before resizing back (1.0 = off), train AND test
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from cam17.consts import INPUT_ZP
from cam17.preprocess import dihedral, od_jitter
from wbc.coloraug import color_jitter

MIX_BLOCKS = (2, 4, 7)          # early MobileNetV2 blocks (style lives in shallow features)


# ---------------------------------------------------------------- strong generic augmentation (x in [0,255])
def _gauss_blur(x, sigma):
    B, C, H, W = x.shape
    k = 7; r = torch.arange(k, device=x.device, dtype=x.dtype) - k // 2
    w = torch.exp(-(r[None] ** 2) / (2 * sigma[:, None] ** 2)); w = w / w.sum(1, keepdim=True)      # (B,k)
    w = w.repeat_interleave(C, 0)                                                                     # (B*C,k)
    y = x.reshape(1, B * C, H, W)
    y = F.conv2d(F.pad(y, (k // 2, k // 2, 0, 0), mode="reflect"), w[:, None, None, :], groups=B * C)
    y = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="reflect"), w[:, None, :, None], groups=B * C)
    return y.reshape(B, C, H, W)


def strong_aug(x):
    B, dev = x.shape[0], x.device
    x = od_jitter(x, scale=0.15, shift=0.10)                                   # stain-like (HED-type) jitter
    x = color_jitter(x, s=0.4, c=0.15)                                         # brightness/contrast/sat/white balance
    gam = torch.exp(torch.empty(B, 1, 1, 1, device=dev).uniform_(math.log(0.7), math.log(1.4)))
    x = 255.0 * (x / 255.0).clamp(0, 1) ** gam                                 # gamma (camera response)
    g = (torch.rand(B, 1, 1, 1, device=dev) < 0.1)
    grey = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x)
    x = torch.where(g, grey, x)                                                # random greyscale
    b = torch.rand(B, device=dev) < 0.3
    if b.any():
        sig = torch.empty(int(b.sum()), device=dev).uniform_(0.1, 1.5)
        x = x.clone(); x[b] = _gauss_blur(x[b], sig)                           # focus / optics
    n = (torch.rand(B, 1, 1, 1, device=dev) < 0.3).float() * torch.empty(B, 1, 1, 1, device=dev).uniform_(0, 8)
    x = x + n * torch.randn_like(x)                                            # sensor noise
    return x.clamp(0, 255)


# ---------------------------------------------------------------- per-image colour normalisation / crop
def inorm(x, mu_t, sd_t):
    mu = x.mean((2, 3), keepdim=True); sd = x.std((2, 3), keepdim=True).clamp_min(1.0)
    t_mu = torch.as_tensor(mu_t, dtype=x.dtype, device=x.device)[None, :, None, None]
    t_sd = torch.as_tensor(sd_t, dtype=x.dtype, device=x.device)[None, :, None, None]
    return ((x - mu) / sd * t_sd + t_mu).clamp(0, 255)


def center_crop(x, frac):
    if frac >= 1.0:
        return x
    S = x.shape[-1]; c = max(8, int(round(S * frac))); o = (S - c) // 2
    return F.interpolate(x[..., o:o + c, o:o + c], size=(S, S), mode="bilinear", align_corners=False)


def make_prep(dg, size):
    """Returns prep(xb_u8_nhwc, device, train) -> normalised float NCHW, honouring the recipe."""
    augs = set(dg.get("aug", "geom").split(","))

    def prep(xb_u8, device, train=False):
        x = xb_u8.to(device).permute(0, 3, 1, 2).float()
        x = center_crop(x, dg.get("crop", 1.0))
        if train:
            x = dihedral(x)
            if "od" in augs:
                x = od_jitter(x)
            if "color" in augs:
                x = color_jitter(x)
            if "strong" in augs:
                x = strong_aug(x)
            lo = dg.get("scale_lo", 0.8)
            if lo < 1.0:
                from train_wbc import scale_jitter
                x = scale_jitter(x, lo)
        if dg.get("inorm"):
            x = inorm(x, dg["inorm_mu"], dg["inorm_sd"])
        if x.shape[-1] != size:
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        return (x.round().clamp(0, 255) - INPUT_ZP) / 127.5
    return prep


# ---------------------------------------------------------------- MixStyle (Zhou et al., ICLR 2021)
class MixStyle:
    """Forward hook: with probability p (training only) re-styles each sample's feature map with a convex mix of
    its own channel mean/std and those of another sample in the batch. No effect at inference or export."""

    def __init__(self, p=0.5, alpha=0.1, eps=1e-6):
        self.p, self.beta, self.eps = p, torch.distributions.Beta(alpha, alpha), eps

    def __call__(self, module, inp, out):
        if not module.training or torch.rand(1).item() > self.p or out.shape[0] < 2:
            return out
        B = out.shape[0]
        mu = out.mean((2, 3), keepdim=True); sig = (out.var((2, 3), keepdim=True) + self.eps).sqrt()
        mu, sig = mu.detach(), sig.detach()
        lam = self.beta.sample((B, 1, 1, 1)).to(out.device, out.dtype)
        perm = torch.randperm(B, device=out.device)
        return (out - mu) / sig * (lam * sig + (1 - lam) * sig[perm]) + (lam * mu + (1 - lam) * mu[perm])


def add_mixstyle(model, p):
    return [model.features[i].register_forward_hook(MixStyle(p)) for i in MIX_BLOCKS] if p > 0 else []
