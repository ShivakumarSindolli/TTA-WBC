#!/usr/bin/env bash
# UBUNTU LAPTOP: build + load the v11 LCD demo firmware (fw_lcd copy only) at a given start-up stage and record the
# board's start-up messages from the ST-LINK serial port.
#   stage 0 = no LCD, 1 = panel + LTDC on but backlight OFF, 2 = full demo (backlight soft start)
#   v11 brings the LCD up only AFTER n6_loader's debugger has detached, so the loader result and the LCD result
#   are reported separately.
#   bash scripts/wbc/lcd/board_load_lcd_v17.sh build_wbc/wbc_smi_s0 2
#   v17 = v11 with the serial reader stopped properly (the port is free for lcd_demo_wbc.py right after).
set -u
B=${1:?build folder, e.g. build_wbc/wbc_smi_s0}; STAGE=${2:?stage 0, 1 or 2}
case "$STAGE" in 0|1|2) ;; *) echo "stage must be 0, 1 or 2"; exit 1;; esac
DST=${WBC_LCD_FW:-fw_lcd}
P=$DST/STEdgeAI/Projects/STM32N6570-DK/Applications/NPU_Validation
grep -q "wrap=aiValidationInit" "$P/WBC_LCD/wbc_lcd.mk" 2>/dev/null || {
  echo "fw_lcd does not have the v11 sources yet. Run first:"
  echo "  WBC_LCD_SRC=firmware/wbc_lcd_v11 bash scripts/wbc/lcd/update_lcd_project.sh"; exit 1; }
# --wrap only redirects calls between object files: aiValidationInit must be defined outside main.c
if grep -rlq --include=*.c "aiValidationInit *( *void *)" "$DST/STEdgeAI" 2>/dev/null; then
  grep -rl --include=*.c "aiValidationInit *( *void *)" "$DST/STEdgeAI" | grep -v "/main.c$" | head -1 | sed 's/^/aiValidationInit defined in: /'
fi
rm -f "$P"/armgcc/build/*/app/wbc_lcd.o "$P"/armgcc/build/*/app/wbc_lcd.d     # the stage is a compile-time switch
TTY=${WBC_TTY:-/dev/ttyACM0}
TS=$(date +%Y%m%d_%H%M%S)
SER=$B/serial_v17_stage${STAGE}_$TS.txt
# v17: the reader is started directly in the background, so $CAT is the reader itself and stops with it
# (v11 killed only a wrapper shell, and the reader kept the port open for up to 3 minutes)
pkill -f "cat $TTY" 2>/dev/null
stty -F "$TTY" 921600 raw -echo 2>/dev/null
timeout 180 cat "$TTY" > "$SER" &
CAT=$!
export WBC_LCD_STAGE=$STAGE
bash scripts/wbc/lcd/board_load_lcd.sh "$B"; RC=$?
echo "--- loader exit code: $RC (0 = firmware loaded and the debugger detached)"
sleep 8                                                     # LCD start: 2 s wait after detach + ~1 s bring-up
kill $CAT 2>/dev/null; wait $CAT 2>/dev/null; echo $? > "$SER.rc"
pkill -f "cat $TTY" 2>/dev/null
pgrep -af "$TTY" >/dev/null && echo "--- WARNING: something still holds $TTY:" && pgrep -af "$TTY"
echo "--- board start-up messages ($SER):"
tr -d '\000' < "$SER" | grep -a "wbc-lcd\|FAIL\|rror" | head -30 || true
if [ -f "$SER.rc" ] && ! grep -qx "124\|143\|0" "$SER.rc"; then
  echo "--- NOTE: the serial port closed by itself (cat exit $(cat "$SER.rc")): the ST-LINK USB link dropped, which"
  echo "    points to the whole board resetting (power) rather than a firmware problem."
fi
[ -e "$TTY" ] && echo "--- $TTY present after the start-up" || echo "--- $TTY is GONE after the start-up (board/ST-LINK reset)"
lsusb 2>/dev/null | grep -i "0483:" | sed 's/^/--- USB: /'
if tr -d '\000' < "$SER" | grep -aq "H screen drawn, LCD ready"; then
  echo "=== LCD READY: run the demo now (scripts/wbc/lcd_demo_wbc.py)"
elif [ "$STAGE" = 0 ] && tr -d '\000' < "$SER" | grep -aq "LCD disabled"; then
  echo "=== stage 0 OK (no LCD)"
else
  echo "=== LCD did not report ready; the last [wbc-lcd] line above shows where it stopped"
fi
D=$(ls -t "$B"/loader_lcd_*.detail.log 2>/dev/null | head -1)
if [ $RC -ne 0 ] && [ -n "$D" ]; then
  echo "--- debugger messages around the failure ($D):"
  grep -n -a -i -B2 -A6 "n6_commands.gdb:33" "$D" | head -40
fi
exit $RC
