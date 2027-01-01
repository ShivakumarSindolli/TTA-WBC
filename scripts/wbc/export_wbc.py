#!/usr/bin/env python3
"""Export the deployed WBC model as a plain float ONNX graph: image -> (logits[5], feature[1280]), no adaptation sites.
The feature output feeds LAME on the host. Also writes the recipe (with the per-image normalisation constants).
Writes only into a new --out-dir.

  python scripts/wbc/export_wbc.py --ckpt runs_dg/strong_mix_inorm_s0/best.pt --out-dir models_wbc/smi_s0
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts" / "wbc")]
from train_wbc import load_wbc                          # noqa: E402
from wbc.consts import CLASSES                          # noqa: E402
from wbc.tta import fwd                                 # noqa: E402


class FeatNet(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        lg, f, _ = fwd(self.m, x)
        return lg, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"REFUSING to overwrite {out}: pick a new --out-dir")
    out.mkdir(parents=True, exist_ok=True)
    model, ck = load_wbc(a.ckpt); model.eval(); size = ck["args"]["img_size"]
    dg = ck.get("dg", {"aug": "geom", "inorm": False, "crop": 1.0})
    if dg.get("crop", 1.0) < 1.0:
        sys.exit("deployment supports crop = 1.0 only")
    net = FeatNet(model).eval(); p = str(out / "wbc.onnx"); x = torch.zeros(1, 3, size, size)
    kw = dict(input_names=["image"], output_names=["logits", "feature"], opset_version=13)
    try:
        torch.onnx.export(net, (x,), p, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(net, (x,), p, **kw)
    xr = torch.randn(4, 3, size, size).clamp(-1, 1)
    with torch.no_grad():
        rl, rf = net(xr)
    s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    o = [s.run(None, {"image": xr[i:i + 1].numpy()}) for i in range(4)]
    el = float(np.abs(rl.numpy() - np.concatenate([v[0] for v in o])).max())
    ef = float(np.abs(rf.numpy() - np.concatenate([v[1] for v in o])).max())
    print(f"max|torch - ORT| logits {el:.2e} feature {ef:.2e}")
    assert el < 1e-3 and ef < 1e-3, "export verification failed"
    json.dump({"ckpt": a.ckpt, "epoch": ck.get("epoch"), "id_val_macro_f1": ck.get("id_val", {}).get("macro_f1"),
               "dg": dg, "size": size, "classes": list(CLASSES), "outputs": ["logits", "feature"]},
              open(out / "meta.json", "w"), indent=1)
    print("wrote", p, "and meta.json | recipe", dg)


if __name__ == "__main__":
    main()
