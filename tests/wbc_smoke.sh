#!/usr/bin/env bash
# WBC add-on smoke test on SYNTHETIC folders (CPU, a few minutes): prepare -> train (1 epoch, no pretrained) -> de-risk.
# Plumbing check only. The numbers it prints are meaningless: a from-scratch net after a few steps has BatchNorm
# running statistics that lag its weights, so eval-mode accuracy can sit at chance while AdaBN rows look better.
set -euo pipefail
cd "$(dirname "$0")/.."
R=/tmp/wbc_smoke; rm -rf $R; mkdir -p $R
python scripts/wbc/make_synthetic_wbc.py --out $R/raw --n 40
python scripts/wbc/prepare_wbc.py --root $R/raw/src_train --domain raabin --split train  --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/src_test  --domain raabin --split id_val --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/tgt       --domain pbc    --split val    --out $R/data
python scripts/wbc/montage.py --data-root $R/data --split val --out $R/montage_val.png
python scripts/wbc/train_wbc.py --data-root $R/data --out $R/run --epochs 1 --bs 32 --workers 0 --no-pretrained
python scripts/wbc/derisk_bn.py --ckpt $R/run/best.pt --data-root $R/data --splits id_val val --n-src 100 --out $R/derisk.json
echo "WBC SMOKE TEST PASSED (plumbing only; accuracies are meaningless on synthetic data): outputs in $R"
