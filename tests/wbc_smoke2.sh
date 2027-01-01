#!/usr/bin/env bash
# WBC overlay v2 smoke test (synthetic, plumbing only): colour-aug training, streaming check, confusion print.
set -euo pipefail
cd "$(dirname "$0")/.."
R=/tmp/wbc_smoke2; rm -rf $R; mkdir -p $R
python scripts/wbc/make_synthetic_wbc.py --out $R/raw --n 40
python scripts/wbc/prepare_wbc.py --root $R/raw/src_train --domain raabin --split train  --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/src_test  --domain raabin --split id_val --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/tgt       --domain pbc    --split val    --out $R/data
python scripts/wbc/train_wbc2.py --data-root $R/data --out $R/run --epochs 1 --bs 32 --workers 0 --no-pretrained --aug odcolor
python scripts/wbc/derisk_bn.py --ckpt $R/run/best.pt --data-root $R/data --n-src 100 --out $R/derisk.json > /dev/null
python scripts/wbc/show_confusion.py $R/derisk.json --split val --methods src site0_full
python scripts/wbc/stream_wbc.py --ckpt $R/run/best.pt --data-root $R/data --n-src 100 --cold 50 --block 20 \
    --orders shuffled:0,blocks:0 --out $R/stream.json
echo "WBC SMOKE TEST 2 PASSED (plumbing only; accuracies are meaningless on synthetic data): outputs in $R"
