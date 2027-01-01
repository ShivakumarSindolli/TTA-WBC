#!/usr/bin/env bash
# UBUNTU LAPTOP, one time: create fw_lcd/ = a copy of fw/ and add the WBC LCD demo to the COPY's NPU_Validation.
# fw/ (the UART deployment used for the performance runs) is not modified. Nothing is retrained; the int8 network.c
# and the weights stay those of the build folder.
#   scripts/wbc/lcd/setup_lcd_project.sh build_wbc/wbc_smi_s0 models_wbc/smi_s0
set -euo pipefail
B=${1:?build folder, e.g. build_wbc/wbc_smi_s0}; MD=${2:?model dir, e.g. models_wbc/smi_s0}
SRC=fw; DST=${WBC_LCD_FW:-fw_lcd}
CORE=${STEDGEAI_CORE_DIR:-/opt/ST/STEdgeAI/4.1}
APPS=STEdgeAI/Projects/STM32N6570-DK/Applications
FB=0x91000000                                   # frame buffer in the xSPI1 PSRAM (same place as ST's own N6 demos)

[ -d "$SRC/$APPS/NPU_Validation" ] || { echo "missing $SRC/$APPS/NPU_Validation (scripts/setup_validation_project.sh)"; exit 1; }
[ -f "$B/network.c" ] && [ -f "$MD/meta.json" ] || { echo "missing $B/network.c or $MD/meta.json"; exit 1; }
[ -e "$DST" ] && { echo "REFUSING: $DST already exists (it is the LCD project; remove it yourself only if you want a fresh copy)"; exit 1; }

CUBE=""
for c in "${CUBE_N6:-}" "$HOME/STM32Cube/Repository/STM32Cube_FW_N6_V1.4.1" \
         "$HOME/work/STM32N6-GettingStarted-ImageClassification/STM32Cube_FW_N6"; do
  if [ -n "$c" ] && [ -f "$c/Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_ltdc.c" ] && [ -f "$c/Utilities/Fonts/font24.c" ]; then
    CUBE=$c; break; fi
done
[ -n "$CUBE" ] || { echo "STM32CubeN6 package not found; run again with CUBE_N6=/path/to/STM32Cube_FW_N6_x"; exit 1; }
echo "STM32CubeN6 drivers/fonts from: $CUBE"

echo "--- inference entry points in ST's validation code (the demo hooks stai_network_run / _run_continue):"
MW=$CORE/Middlewares/ST/AI/Validation/Src
grep -n "stai_network_run\|stai_ext_network_run_continue" "$MW/aiValidation_ATON_ST_AI.c" "$MW/ai_wrapper_ATON_ST_AI.c" \
  || { echo "STOP: the validation code does not call stai_network_run; send this output to Claude"; exit 1; }
grep -n "set_clk_sleep_mode" "$SRC/$APPS/NPU_Validation/Core/Src/main.c" \
  || { echo "STOP: main.c does not call set_clk_sleep_mode; send this output to Claude"; exit 1; }

echo "--- copying $SRC -> $DST"
cp -a "$SRC" "$DST"
P=$DST/$APPS/NPU_Validation
rm -rf "$P/armgcc/build"                         # build outputs of the COPY only (fw/ keeps its own)
mkdir -p "$P/WBC_LCD/hal" "$P/WBC_LCD/fonts"
cp firmware/wbc_lcd/wbc_lcd.c firmware/wbc_lcd/wbc_lcd_draw.h firmware/wbc_lcd/wbc_lcd.mk "$P/WBC_LCD/"
for m in ltdc dma2d; do
  cp "$CUBE/Drivers/STM32N6xx_HAL_Driver/Src/stm32n6xx_hal_$m.c" "$P/WBC_LCD/hal/"
  cp "$CUBE/Drivers/STM32N6xx_HAL_Driver/Inc/stm32n6xx_hal_$m.h" "$P/WBC_LCD/hal/"
done
cp "$CUBE"/Utilities/Fonts/{fonts.h,font12.c,font16.c,font20.c,font24.c} "$P/WBC_LCD/fonts/"
for f in rk050hr18/rk050hr18.h Common/lcd.h; do          # LCD panel/common headers the BSP LCD driver includes
  d=$DST/$APPS/Drivers/BSP/Components/$f
  [ -f "$d" ] || { mkdir -p "$(dirname "$d")"; cp "$CUBE/Drivers/BSP/Components/$f" "$d"; echo "added $f (copy only)"; }
done
python3 scripts/wbc/lcd/gen_lcd_params.py --model-dir "$MD" --build "$B" --fb-addr $FB --out "$P/WBC_LCD/wbc_lcd_params.h"

CONF=$P/Core/Inc/stm32n6570_discovery_conf.h
sed -i "s|^#define LCD_LAYER_0_ADDRESS .*|#define LCD_LAYER_0_ADDRESS                 ${FB}U /* WBC LCD demo: PSRAM frame buffer */|" "$CONF"
grep -n "LCD_LAYER_0_ADDRESS" "$CONF"
printf '\n# WBC LCD demo (this copy only)\ninclude ../WBC_LCD/wbc_lcd.mk\n' >> "$P/armgcc/mk/N6-DK.mk"
tail -2 "$P/armgcc/mk/N6-DK.mk"
echo "LCD project ready: $P"
echo "next: scripts/wbc/lcd/board_load_lcd.sh $B"
