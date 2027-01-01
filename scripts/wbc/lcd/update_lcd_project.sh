#!/usr/bin/env bash
# UBUNTU LAPTOP: refresh the LCD demo sources inside the fw_lcd COPY (fw/ is never touched).
# The previous versions are kept next to them as *.prev_<time>.
#   bash scripts/wbc/lcd/update_lcd_project.sh
set -euo pipefail
DST=${WBC_LCD_FW:-fw_lcd}
P=$DST/STEdgeAI/Projects/STM32N6570-DK/Applications/NPU_Validation
[ -d "$P/WBC_LCD" ] || { echo "no $P/WBC_LCD: run scripts/wbc/lcd/setup_lcd_project.sh first"; exit 1; }
ts=$(date +%Y%m%d_%H%M%S)
SRC=${WBC_LCD_SRC:-firmware/wbc_lcd_v10}
for f in wbc_lcd.c wbc_lcd_draw.h wbc_lcd.mk; do
  if ! cmp -s "$SRC/$f" "$P/WBC_LCD/$f"; then
    [ -f "$P/WBC_LCD/$f" ] && mv "$P/WBC_LCD/$f" "$P/WBC_LCD/$f.prev_$ts"
    cp "$SRC/$f" "$P/WBC_LCD/$f"; echo "updated $f"
  fi
done
rm -f "$P"/armgcc/build/*/app/wbc_lcd.o "$P"/armgcc/build/*/app/wbc_lcd.d    # force a recompile of the demo code
echo "fw_lcd sources are up to date"
