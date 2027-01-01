#!/usr/bin/env bash
# UBUNTU LAPTOP: build the LCD demo firmware (fw_lcd copy) with the SAME network.c / int8 weights and run it from RAM
# (Development mode, BOOT1 = H, UART over the ST-LINK USB cable, build config N6-DK).
# To return to the plain UART firmware later: scripts/board_load.sh build_wbc/wbc_smi_s0  (unchanged).
#   scripts/wbc/lcd/board_load_lcd.sh build_wbc/wbc_smi_s0
set -u
B=${1:?build folder, e.g. build_wbc/wbc_smi_s0}
CORE=${STEDGEAI_CORE_DIR:-/opt/ST/STEdgeAI/4.1}
DST=${WBC_LCD_FW:-fw_lcd}
PROJ=$PWD/$DST/STEdgeAI/Projects/STM32N6570-DK/Applications/NPU_Validation
H=$PROJ/WBC_LCD/wbc_lcd_params.h
[ -f "$H" ] || { echo "run scripts/wbc/lcd/setup_lcd_project.sh first"; exit 1; }
want=$(sha256sum "$B/network.c" | cut -d' ' -f1)
grep -q "WBC_NETWORK_SHA256 $want" "$H" || { echo "STOP: $H was generated for a different network.c than $B/network.c"; exit 1; }
if ! STM32_Programmer_CLI -l 2>&1 | grep -q "STM32N6570-DK"; then
  echo "PROBE NOT OK: unplug ALL cables, wait 30 s, replug, retry"; exit 1; fi
pkill -f ST-LINK_gdbserver 2>/dev/null
LOG=$B/loader_lcd_$(date +%Y%m%d_%H%M%S).log
python3 "$CORE/Utilities/scripts/N6_scripts/n6_loader.py" --config configs/config.json \
  --project-path "$PROJ" --build-config N6-DK --network-file "$B/network.c" > "$LOG" 2>&1
[ -f n6_loader.log ] && cp n6_loader.log "${LOG%.log}.detail.log"    # n6_loader's own DEBUG log (build output)
tail -4 "$LOG"
if ! grep -q "Start operation achieved successfully" "$LOG"; then
  echo "LOAD FAILED. First errors (full logs: $LOG and ${LOG%.log}.detail.log):"
  grep -h -n -i "error\|undefined reference\|No such file\|STOP" "$LOG" "${LOG%.log}.detail.log" 2>/dev/null | head -25
  exit 1
fi
echo "loaded LCD demo firmware. The LCD should show 'Waiting for a cell'. Do not power-cycle: it runs from RAM."
