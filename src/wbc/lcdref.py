"""Python twin of the colour normalisation done on the Cortex-M55 by firmware/wbc_lcd/wbc_lcd.c (inorm_in_place).

Same maths as wbc.hostprep.inorm_u8, but with the firmware's arithmetic: exact integer sums -> mean / Bessel std in
double, rounded to float32, then a per-channel 256-entry lookup table computed in float32 and rounded half-to-even.
Used to check (without a board) that the firmware path gives the same network input as the host path.
"""
from __future__ import annotations
import math
import numpy as np


def fw_inorm_u8(img_u8_nhwc, mu_src, sd_src):
    x = np.asarray(img_u8_nhwc, np.uint8)
    out = np.empty_like(x)
    n = x.shape[1] * x.shape[2]
    lv = np.arange(256, dtype=np.float32)
    for b in range(x.shape[0]):
        for c in range(3):
            v = x[b, :, :, c].astype(np.uint64)
            s, ss = int(v.sum()), int((v * v).sum())
            mean = s / n
            var = (ss - s * mean) / (n - 1)
            mu = np.float32(mean)
            sd = max(np.float32(math.sqrt(max(var, 0.0))), np.float32(1.0))
            y = (lv - mu) / sd * np.float32(sd_src[c]) + np.float32(mu_src[c])
            lut = np.clip(np.rint(y), 0, 255).astype(np.uint8)
            out[b, :, :, c] = lut[x[b, :, :, c]]
    return out
