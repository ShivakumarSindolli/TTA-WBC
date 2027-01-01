#!/usr/bin/env python3
"""I/O contract of the compiled WBC graph: 1 input u8 (zp 128, scale 1/127.5), 2 outputs (logits 5, feature 1280).
  python scripts/wbc/check_io_wbc.py build_wbc/wbc_smi_s0.log --out models_wbc/smi_s0/io_quant.json"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cam17.consts import INPUT_SCALE, INPUT_ZP           # noqa: E402
from cam17.parse_io import parse_log                     # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("log"); ap.add_argument("--out", required=True)
a = ap.parse_args()
ins, outs = parse_log(open(a.log, errors="ignore").read())
prob = []
if len(ins) != 1:
    prob.append(f"expected 1 input, found {len(ins)}")
else:
    im = ins[0]
    if im["dtype"] != "u8" or im["zero_point"] != INPUT_ZP or abs(im["scale"] / INPUT_SCALE - 1) > 2e-3:
        prob.append(f"image input should be u8 zp={INPUT_ZP} scale={INPUT_SCALE:.6f}, found {im}")
sizes = sorted(int(__import__("numpy").prod(o["shape"])) for o in outs)
if sizes != [5, 1280]:
    prob.append(f"expected outputs of size 5 and 1280, found {sizes}")
if Path(a.out).exists():
    sys.exit(f"REFUSING to overwrite {a.out}")
json.dump({"inputs": ins, "outputs": outs}, open(a.out, "w"), indent=1)
print(f"wrote {a.out}: {len(ins)} input(s), {len(outs)} output(s) {sizes}")
for p in prob:
    print("CONTRACT PROBLEM:", p)
sys.exit(1 if prob else 0)
