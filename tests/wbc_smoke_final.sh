#!/usr/bin/env bash
# Final-test script smoke test on SYNTHETIC folders only (writes its lock under /tmp, never under results_wbc).
set -euo pipefail
cd "$(dirname "$0")/.."
R=/tmp/wbc_smoke_final; rm -rf $R; mkdir -p $R
python scripts/wbc/make_synthetic_wbc.py --out $R/raw --n 30
python scripts/wbc/prepare_wbc.py --root $R/raw/src_train --domain raabin --split train  --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/src_test  --domain raabin --split id_val --out $R/data
python scripts/wbc/prepare_wbc.py --root $R/raw/tgt       --domain matek  --split test   --out $R/data
python scripts/wbc/train_dg.py --data-root $R/data --out $R/runs/smi_s0 --epochs 1 --bs 32 --workers 0 --no-pretrained \
    --aug geom,strong --mixstyle 0.5 --inorm
python scripts/wbc/final_test_wbc.py --runs $R/runs/smi_s0 --data-root $R/data --out $R/res/final.json --i-confirm-final-test
if python scripts/wbc/final_test_wbc.py --runs $R/runs/smi_s0 --data-root $R/data --out $R/res/final2.json --i-confirm-final-test; then
  echo "lock did not stop a second run"; exit 1; fi
echo "WBC FINAL-TEST SMOKE TEST PASSED (synthetic only; lock works): outputs in $R"
