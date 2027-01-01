"""Host-side (laptop, later Cortex-M55) preprocessing for the deployed WBC model. Pure numpy, uint8 in -> uint8 out.

Reproduces the evaluation pipeline of src/wbc/dg.py exactly for a recipe without crop/resize:
  per-image colour normalisation  x' = (x - mean_img) / max(std_img, 1) * sd_src + mu_src   (per channel; std with
  Bessel correction, as torch.std), then round and clip to [0, 255]. The board receives this uint8 image.
Also the 8 dihedral views used by tta8 (same order as wbc.tta2.dihedral_views, NHWC instead of NCHW).
"""
from __future__ import annotations
import numpy as np


def inorm_u8(img_u8_nhwc, mu_src, sd_src):
    x = np.asarray(img_u8_nhwc, np.float32)
    mu = x.mean((1, 2), keepdims=True); sd = np.maximum(x.std((1, 2), ddof=1, keepdims=True), 1.0)
    y = (x - mu) / sd * np.asarray(sd_src, np.float32) + np.asarray(mu_src, np.float32)
    return np.clip(np.rint(y), 0, 255).astype(np.uint8)


def prep_u8(img_u8_nhwc, dg):
    if dg.get("crop", 1.0) < 1.0:
        raise ValueError("deployment pipeline supports crop = 1.0 only")
    return inorm_u8(img_u8_nhwc, dg["inorm_mu"], dg["inorm_sd"]) if dg.get("inorm") else np.asarray(img_u8_nhwc, np.uint8)


def dihedral_views_nhwc(x):
    """x (B,H,W,C). Order matches wbc.tta2.dihedral_views on NCHW: [transpose?][flip W?][flip H?]."""
    out = []
    for t in (False, True):
        y = x.transpose(0, 2, 1, 3) if t else x
        for fh in (False, True):
            for fv in (False, True):
                z = y[:, :, ::-1] if fh else y
                out.append(np.ascontiguousarray(z[:, ::-1] if fv else z))
    return out
