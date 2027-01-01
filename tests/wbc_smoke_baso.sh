#!/usr/bin/env bash
# Basophil round smoke test (synthetic, plumbing only).
set -euo pipefail
cd "$(dirname "$0")/.."
R=/tmp/wbc_smoke_baso; rm -rf $R; mkdir -p $R
python scripts/wbc/make_synthetic_wbc.py --out $R/raw --n 40
python scripts/wbc/prepare_wbc.py --root $R/raw/src_train --domain raabin --split train  --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/src_test  --domain raabin --split id_val --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/tgt       --domain pbc    --split val    --out $R/data
T="python scripts/wbc/train_dg2.py --data-root $R/data --epochs 1 --bs 32 --workers 0 --no-pretrained --seed 0 --aug geom,strong --mixstyle 0.5 --inorm"
$T --out $R/runs/smi_bal_s0 --sampler balanced
$T --out $R/runs/smi_bal_mixup_s0 --sampler balanced --mixup 0.2
python scripts/wbc/eval_dg.py --runs $R/runs/* --data-root $R/data --out $R/dg.json --no-adabn
python scripts/wbc/tta2_wbc.py --ckpt $R/runs/smi_bal_s0/best.pt --data-root $R/data --out $R/tta2.json --methods src,tta8+lame \
    --cold 50 --block 20 --orders shuffled:0,blocks:0
echo "WBC BASOPHIL SMOKE TEST PASSED (plumbing only): outputs in $R"
