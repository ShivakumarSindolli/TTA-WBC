"""Generic colour augmentation for the WBC source model (fixed a priori, NOT tuned on any target domain).

Per sample, on x in [0,255] (B,3,H,W): brightness, contrast and saturation factors in [1-s, 1+s]
(torchvision ColorJitter(0.3, 0.3, 0.3) style) and a small per-channel gain in [1-c, 1+c] (white balance).
This is the strongest "no adaptation" baseline we owe a reviewer: if colour augmentation alone closes the
microscope gap, run-time adaptation is not needed.
"""
from __future__ import annotations
import torch


def color_jitter(x, s=0.3, c=0.1):
    B, dev = x.shape[0], x.device
    u = lambda *shape: (torch.rand(*shape, device=dev) * 2 - 1)        # noqa: E731
    x = x * (1 + s * u(B, 1, 1, 1))                                       # brightness
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * (1 + s * u(B, 1, 1, 1)) + m                             # contrast
    grey = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = (x - grey) * (1 + s * u(B, 1, 1, 1)) + grey                       # saturation
    x = x * (1 + c * u(B, 3, 1, 1))                                       # per-channel gain
    return x.clamp(0, 255)
