#!/usr/bin/env bash
# UBUNTU LAPTOP: build + load the LCD demo firmware at a given start-up stage, while recording the board's
# start-up messages from the ST-LINK serial port.
#   stage 0 = no LCD (hooks + colour normalisation on the M55), 1 = LCD with backlight OFF, 2 = full demo
#   bash scripts/wbc/lcd/board_load_lcd_stage.sh build_wbc/wbc_smi_s0 0
set -u
B=${1:?build folder, e.g. build_wbc/wbc_smi_s0}; STAGE=${2:?stage 0, 1 or 2}
case "$STAGE" in 0|1|2) ;; *) echo "stage must be 0, 1 or 2"; exit 1;; esac
DST=${WBC_LCD_FW:-fw_lcd}
P=$DST/STEdgeAI/Projects/STM32N6570-DK/Applications/NPU_Validation
grep -q "WBC_LCD_STAGE" "$P/WBC_LCD/wbc_lcd.mk" 2>/dev/null || { echo "run scripts/wbc/lcd/update_lcd_project.sh first"; exit 1; }
rm -f "$P"/armgcc/build/*/app/wbc_lcd.o                     # the stage is a compile-time switch
TTY=${WBC_TTY:-/dev/ttyACM0}
SER=$B/serial_stage${STAGE}_$(date +%Y%m%d_%H%M%S).txt
( stty -F "$TTY" 921600 raw -echo 2>/dev/null && timeout 120 cat "$TTY" > "$SER" ) &
CAT=$!
export WBC_LCD_STAGE=$STAGE
bash scripts/wbc/lcd/board_load_lcd.sh "$B"; RC=$?
sleep 2; kill $CAT 2>/dev/null; wait $CAT 2>/dev/null
echo "--- board start-up messages ($SER):"
tr -d '\000' < "$SER" | grep -a "wbc-lcd\|FAIL\|rror" | head -20 || true
D=$(ls -t "$B"/loader_lcd_*.detail.log 2>/dev/null | head -1)
if [ $RC -ne 0 ] && [ -n "$D" ]; then
  echo "--- debugger messages around the failure ($D):"
  grep -n -a -i -B2 -A6 "n6_commands.gdb:33" "$D" | head -40
fi
exit $RC
