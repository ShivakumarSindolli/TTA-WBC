#!/usr/bin/env bash
# Compile the quantised WBC graph for the Neural-ART NPU into build_wbc/<name> and check its I/O contract.
# Same stedgeai call as scripts/compile_n6.sh; writes only new paths.
# usage: scripts/wbc/compile_wbc.sh models_wbc/smi_s0 [name=wbc_smi_s0]
set -euo pipefail
MD=${1:?model dir, e.g. models_wbc/smi_s0}; NAME=${2:-wbc_$(basename "$MD")}
ONNX="$MD/wbc_qdq.onnx"; OUT=build_wbc/$NAME
CORE=${STEDGEAI_CORE_DIR:-/opt/ST/STEdgeAI/4.1}; PROFILE=${N6_PROFILE:-n6-allmems-O3}
[ -e "$OUT" ] && { echo "REFUSING to overwrite $OUT"; exit 1; }
mkdir -p build_wbc
stedgeai generate -m "$ONNX" --target stm32n6 \
  --st-neural-art "$PROFILE@$CORE/Utilities/scripts/N6_scripts/user_neuralart.json" \
  --input-data-type uint8 --inputs-ch-position chlast \
  --output "$OUT" --workspace "${OUT}_ws" 2>&1 | tr '\r' '\n' > "$OUT.log"
grep -E "Total number of epochs|pure software|hybrid|pure hardware|weights \(ro\)|activations \(rw\)|INTERNAL ERROR|input [0-9]+/|output [0-9]+/" "$OUT.log" || true
python3 scripts/wbc/check_io_wbc.py "$OUT.log" --out "$MD/io_quant.json"
echo "compiled -> $OUT   (load with: scripts/board_load.sh $OUT)"
