#!/usr/bin/env bash
# LCD demo checks that need NO board.
#   tests/wbc_smoke_lcd.sh                                     synthetic plumbing (any machine with the venv)
#   tests/wbc_smoke_lcd.sh models_wbc/smi_s0 wbc_data_demo build_wbc/wbc_smi_s0
#        real model + demo cells (Ubuntu laptop): firmware colour normalisation vs host, header generation,
#        emulated LCD demo vs emulated host-normalised run on the same cells.
set -euo pipefail
cd "$(dirname "$0")/.."
R=/tmp/wbc_smoke_lcd; rm -rf $R; mkdir -p $R
if [ $# -eq 0 ]; then
  python scripts/wbc/make_synthetic_wbc.py --out $R/raw --n 30
  python scripts/wbc/prepare_wbc.py --root $R/raw/src_train --domain raabin --split train --out $R/data
  python scripts/wbc/prepare_wbc.py --root $R/raw/tgt       --domain pbc    --split val   --out $R/data
  python scripts/wbc/train_dg.py --data-root $R/data --out $R/run --epochs 1 --bs 32 --workers 0 --no-pretrained \
      --aug geom,strong --mixstyle 0.5 --inorm
  python scripts/wbc/export_wbc.py --ckpt $R/run/best.pt --out-dir $R/model
  python scripts/wbc/quantize_wbc.py --model-dir $R/model --data-root $R/data --n-calib 40
  MD=$R/model; DATA=$R/data; BUILD=""
else
  MD=$1; DATA=$2; BUILD=${3:-}
fi

echo "--- 1. firmware colour normalisation (wbc.lcdref, twin of the C code) vs host (wbc.hostprep)"
python - "$MD" "$DATA" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np
sys.path[:0] = ["src", "scripts"]
from train import PatchDS
from wbc.hostprep import inorm_u8
from wbc.lcdref import fw_inorm_u8
dg = json.load(open(Path(sys.argv[1]) / "meta.json"))["dg"]
ds = PatchDS(sys.argv[2], "val"); X = np.load(ds.path, mmap_mode="r")
n = min(200, len(ds)); diff = tot = mx = 0
for i in range(n):
    x = np.asarray(X[ds.idx[i]])[None]
    a = inorm_u8(x, dg["inorm_mu"], dg["inorm_sd"]).astype(int); b = fw_inorm_u8(x, dg["inorm_mu"], dg["inorm_sd"]).astype(int)
    d = np.abs(a - b); diff += int((d > 0).sum()); tot += d.size; mx = max(mx, int(d.max()))
print(f"{n} cells: {diff} of {tot} pixel values differ ({diff / tot:.1e}), max difference {mx} grey level(s)")
assert mx <= 1, "firmware normalisation differs by more than 1 grey level"
EOF

if [ -n "$BUILD" ]; then
  echo "--- 2. header for the firmware from the existing model + build"
  python scripts/wbc/lcd/gen_lcd_params.py --model-dir "$MD" --build "$BUILD" --out $R/wbc_lcd_params.h
fi

echo "--- 3. emulated LCD demo (raw pixels -> firmware normalisation -> int8 graph) vs emulated host path"
python scripts/wbc/board_stream_wbc.py --emulate "$MD/wbc_qdq.onnx" --model-dir "$MD" --data-root "$DATA" \
    --method src --n 60 --out $R/host.jsonl > /dev/null
python scripts/wbc/lcd_demo_wbc.py --emulate "$MD/wbc_qdq.onnx" --model-dir "$MD" --data-root "$DATA" \
    --n 60 --delay 0 --compare $R/host.jsonl --out $R/lcd.jsonl | tail -3
echo "WBC LCD SMOKE TEST PASSED: outputs in $R"
