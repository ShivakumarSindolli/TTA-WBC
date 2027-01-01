#!/usr/bin/env bash
# WBC deployment smoke test (synthetic, plumbing only): export -> int8 -> float/int8 sim -> emulated board stream.
set -euo pipefail
cd "$(dirname "$0")/.."
R=/tmp/wbc_smoke_deploy; rm -rf $R; mkdir -p $R
python scripts/wbc/make_synthetic_wbc.py --out $R/raw --n 30
python scripts/wbc/prepare_wbc.py --root $R/raw/src_train --domain raabin --split train  --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/src_test  --domain raabin --split id_val --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/tgt       --domain pbc    --split val    --out $R/data
python scripts/wbc/train_dg.py --data-root $R/data --out $R/run --epochs 1 --bs 32 --workers 0 --no-pretrained \
    --aug geom,strong --mixstyle 0.5 --inorm
python scripts/wbc/export_wbc.py --ckpt $R/run/best.pt --out-dir $R/model
python scripts/wbc/quantize_wbc.py --model-dir $R/model --data-root $R/data --n-calib 40
python scripts/wbc/sim_wbc_int8.py --model-dir $R/model --data-root $R/data --n 60 --out $R/int8.json
python scripts/wbc/board_stream_wbc.py --emulate $R/model/wbc_qdq.onnx --model-dir $R/model --data-root $R/data \
    --method tta8+lame --n 60 --out $R/board/emul.jsonl
echo "WBC DEPLOY SMOKE TEST PASSED (plumbing only; accuracies are meaningless on synthetic data): outputs in $R"
