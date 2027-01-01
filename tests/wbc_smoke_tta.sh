#!/usr/bin/env bash
# Step 2 (forward-only TTA) smoke test on synthetic folders (plumbing only).
set -euo pipefail
cd "$(dirname "$0")/.."
R=/tmp/wbc_smoke_tta; rm -rf $R; mkdir -p $R
python scripts/wbc/make_synthetic_wbc.py --out $R/raw --n 40
python scripts/wbc/prepare_wbc.py --root $R/raw/src_train --domain raabin --split train  --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/src_test  --domain raabin --split id_val --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/tgt       --domain pbc    --split val    --out $R/data
python scripts/wbc/train_dg.py --data-root $R/data --out $R/run --epochs 1 --bs 32 --workers 0 --no-pretrained --aug geom,strong --inorm
python scripts/wbc/tta_wbc.py --ckpt $R/run/best.pt --data-root $R/data --out $R/tta.json --n-src 100 --cold 50 --block 20 \
    --orders shuffled:0,blocks:0
echo "WBC TTA SMOKE TEST PASSED (plumbing only; accuracies are meaningless on synthetic data): outputs in $R"
