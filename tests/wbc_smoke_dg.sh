#!/usr/bin/env bash
# Step 1 (domain generalisation) smoke test on synthetic folders: every recipe trains 1 epoch, then eval_dg.
set -euo pipefail
cd "$(dirname "$0")/.."
R=/tmp/wbc_smoke_dg; rm -rf $R; mkdir -p $R
python scripts/wbc/make_synthetic_wbc.py --out $R/raw --n 40
python scripts/wbc/prepare_wbc.py --root $R/raw/src_train --domain raabin --split train  --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/src_test  --domain raabin --split id_val --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/tgt       --domain pbc    --split val    --out $R/data
T="python scripts/wbc/train_dg.py --data-root $R/data --epochs 1 --bs 32 --workers 0 --no-pretrained --seed 0"
$T --out $R/runs/base_s0 --aug geom
$T --out $R/runs/strong_s0 --aug geom,strong
$T --out $R/runs/strong_mix_inorm_s0 --aug geom,strong --mixstyle 0.5 --inorm
$T --out $R/runs/crop75_s0 --aug geom --crop 0.75
python scripts/wbc/eval_dg.py --runs $R/runs/* --data-root $R/data --out $R/dg.json
echo "WBC DG SMOKE TEST PASSED (plumbing only; accuracies are meaningless on synthetic data): outputs in $R"
