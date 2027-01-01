#!/usr/bin/env python3
"""INT8 QDQ quantisation of the deployed WBC graph with the fixed image encoding of cam17/consts.py (u8, zero point
128, scale 1/127.5). Calibration: SOURCE training cells only (Raabin), passed through the same host preprocessing.

  python scripts/wbc/quantize_wbc.py --model-dir models_wbc/smi_s0 --data-root $WDATA
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from cam17 import quant                                  # noqa: E402
from cam17.consts import INPUT_SCALE                     # noqa: E402
from cam17.sim import u8_to_float_nchw                   # noqa: E402
from train import PatchDS                                # noqa: E402
from wbc.hostprep import prep_u8                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True); ap.add_argument("--data-root", required=True)
    ap.add_argument("--n-calib", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", choices=["minmax", "percentile", "entropy"], default="minmax")
    a = ap.parse_args()
    md = Path(a.model_dir); out = md / "wbc_qdq.onnx"
    if out.exists():
        sys.exit(f"REFUSING to overwrite {out}")
    dg = json.load(open(md / "meta.json"))["dg"]
    tr = PatchDS(a.data_root, "train"); x = np.load(tr.path, mmap_mode="r")
    print("calibration domain(s):", sorted(set(tr.hospital.tolist())), "| n", a.n_calib)
    idx = np.sort(np.random.default_rng(a.seed).choice(len(tr), min(a.n_calib, len(tr)), replace=False))
    feeds = ({"image": u8_to_float_nchw(prep_u8(np.asarray(x[tr.idx[i]])[None], dg))} for i in idx)
    ov = quant.make_overrides(0, [])
    from onnxruntime.quantization import quantize_static, QuantFormat, QuantType
    quantize_static(str(md / "wbc.onnx"), str(out), quant._Reader(feeds), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=quant._METHODS[a.method], extra_options={"TensorQuantOverrides": ov})
    rep = quant.input_quant_report(str(out))
    for k, v in rep.items():
        print(f"  input {k:6s} scale={v[0]:.8f} zp={v[1]}")
    sc, zp = rep["image"]
    assert abs(sc / INPUT_SCALE - 1) < 1e-3 and zp == 0, "image encoding is not (code-128)/127.5"
    print("quantised ->", out)


if __name__ == "__main__":
    main()
