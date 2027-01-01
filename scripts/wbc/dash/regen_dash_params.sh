#!/usr/bin/env bash
# UBUNTU LAPTOP: rewrite wbc_dash_params.h inside the EXISTING fw_dash with the fixed generator (v20), keep the
# old header as wbc_dash_params.h.prev_<time>, then build with make and print any compiler errors (no board needed).
#   bash scripts/wbc/dash/regen_dash_params.sh build_wbc/wbc_smi_s0 models_wbc/smi_s0 runs_wbc_board/compare_2000.json
set -euo pipefail
B=${1:?build folder}; MD=${2:?model dir}; BENCH=${3:?runs_wbc_board/compare_2000.json}
DST=${WBC_DASH_FW:-fw_dash}
P=$DST/STEdgeAI/Projects/STM32N6570-DK/Applications/NPU_Validation
H=$P/WBC_DASH/wbc_dash_params.h
[ -d "$P/WBC_DASH" ] || { echo "no $P/WBC_DASH: run setup_dash_project.sh first"; exit 1; }
ts=$(date +%Y%m%d_%H%M%S); TMP=$(mktemp -d)
python3 scripts/wbc/dash/gen_dash_params_v20.py --model-dir "$MD" --build "$B" --bench "$BENCH" --out "$TMP/wbc_dash_params.h"
[ -f "$H" ] && mv "$H" "$H.prev_$ts" && echo "old header kept as $H.prev_$ts"
cp "$TMP/wbc_dash_params.h" "$H"; rm -rf "$TMP"
echo "--- benchmark rows now in the header:"; grep -A2 "WBC_BENCH\[2\]" "$H" | cut -c1-110
rm -f "$P"/armgcc/build/*/app/wbc_dash.o "$P"/armgcc/build/*/app/wbc_dash.d
bash scripts/wbc/dash/build_dash_errors.sh "$B"
