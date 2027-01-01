#!/usr/bin/env bash
# UBUNTU LAPTOP, one time: create fw_dash/ = a copy of fw_lcd/ (the working v16 LCD project) and put the dashboard
# (v17) in the COPY. fw/ and fw_lcd/ are not modified. Same network.c and int8 weights as the build folder.
#   bash scripts/wbc/dash/setup_dash_project.sh build_wbc/wbc_smi_s0 models_wbc/smi_s0 runs_wbc_board/compare_2000.json
set -euo pipefail
B=${1:?build folder}; MD=${2:?model dir}; BENCH=${3:?runs_wbc_board/compare_2000.json}
SRC=${WBC_LCD_FW:-fw_lcd}; DST=${WBC_DASH_FW:-fw_dash}
CORE=${STEDGEAI_CORE_DIR:-/opt/ST/STEdgeAI/4.1}
APPS=STEdgeAI/Projects/STM32N6570-DK/Applications
[ -d "$SRC/$APPS/NPU_Validation/WBC_LCD/hal" ] || { echo "missing $SRC (the v16 LCD project)"; exit 1; }
[ -f "$B/network.c" ] && [ -f "$MD/meta.json" ] && [ -f "$BENCH" ] || { echo "missing $B/network.c, $MD/meta.json or $BENCH"; exit 1; }
[ -e "$DST" ] && { echo "REFUSING: $DST already exists (use scripts/wbc/dash/update_dash_project.sh)"; exit 1; }
echo "--- copying $SRC -> $DST"
cp -a "$SRC" "$DST"
P=$DST/$APPS/NPU_Validation
rm -rf "$P/armgcc/build"
mkdir -p "$P/WBC_DASH"
cp firmware/wbc_dash/{wbc_dash.c,wbc_dash_ui.h,wbc_tta.h,wbc_font.h,wbc_dash.mk} "$P/WBC_DASH/"
python3 scripts/wbc/dash/gen_dash_params.py --model-dir "$MD" --build "$B" --bench "$BENCH" --out "$P/WBC_DASH/wbc_dash_params.h"
# USB1 build needs ST's USBX sources next to the project (fw/ got them the same way)
MWD=$DST/STEdgeAI/Projects/Middlewares/ST
if [ ! -d "$MWD/usbx" ]; then mkdir -p "$MWD"; cp -r "$CORE/Projects/Middlewares/ST/usbx" "$MWD/"; echo "added USBX (copy only)"; fi
MK=$P/armgcc/mk/N6-DK.mk
grep -q "WBC_LCD/wbc_lcd.mk" "$MK" || { echo "STOP: $MK does not include the LCD demo"; exit 1; }
sed -i 's|^include ../WBC_LCD/wbc_lcd.mk|include ../WBC_DASH/wbc_dash.mk|' "$MK"
tail -2 "$MK"
echo "dashboard project ready: $P"
echo "next: bash scripts/wbc/dash/board_load_dash.sh $B"
