#!/usr/bin/env bash
# UBUNTU LAPTOP: build fw_dash (default USB1 build, both cables in) with the SAME network.c / int8 weights, run it
# from RAM (Development mode, BOOT1 = H) and show the board's start-up lines from the ST-LINK UART.
#   bash scripts/wbc/dash/board_load_dash.sh build_wbc/wbc_smi_s0          (WBC_DASH_CONF=N6-DK for UART only)
set -u
B=${1:?build folder, e.g. build_wbc/wbc_smi_s0}
CORE=${STEDGEAI_CORE_DIR:-/opt/ST/STEdgeAI/4.1}
DST=${WBC_DASH_FW:-fw_dash}; CONF=${WBC_DASH_CONF:-N6-DK-USB}
PROJ=$PWD/$DST/STEdgeAI/Projects/STM32N6570-DK/Applications/NPU_Validation
H=$PROJ/WBC_DASH/wbc_dash_params.h
[ -f "$H" ] || { echo "run scripts/wbc/dash/setup_dash_project.sh first"; exit 1; }
want=$(sha256sum "$B/network.c" | cut -d' ' -f1)
grep -q "WBC_NETWORK_SHA256 $want" "$H" || { echo "STOP: $H was generated for a different network.c"; exit 1; }
if ! STM32_Programmer_CLI -l 2>&1 | grep -q "STM32N6570-DK"; then
  echo "PROBE NOT OK: unplug ALL cables, wait 30 s, replug, retry"; exit 1; fi
pkill -f ST-LINK_gdbserver 2>/dev/null
TTY=${WBC_TTY:-/dev/ttyACM0}
pkill -f "cat $TTY" 2>/dev/null
TS=$(date +%Y%m%d_%H%M%S); SER=$B/serial_dash_$TS.txt; LOG=$B/loader_dash_$TS.log
stty -F "$TTY" 921600 raw -echo 2>/dev/null
timeout 300 cat "$TTY" > "$SER" &
CAT=$!
python3 "$CORE/Utilities/scripts/N6_scripts/n6_loader.py" --config configs/config.json \
  --project-path "$PROJ" --build-config "$CONF" --network-file "$B/network.c" > "$LOG" 2>&1
[ -f n6_loader.log ] && cp n6_loader.log "${LOG%.log}.detail.log"
tail -3 "$LOG"
RC=0; grep -q "Start operation achieved successfully" "$LOG" || RC=1
if [ $RC -ne 0 ]; then
  echo "LOAD FAILED. First errors (full logs: $LOG, ${LOG%.log}.detail.log):"
  grep -h -n -i "error\|undefined reference\|No such file\|overflow" "$LOG" "${LOG%.log}.detail.log" 2>/dev/null | head -25
fi
ELF=$(ls -t "$PROJ"/armgcc/build/"$CONF"/*.elf 2>/dev/null | head -1)
[ -n "$ELF" ] && arm-none-eabi-size "$ELF" 2>/dev/null | sed 's/^/--- size: /'
sleep 10                                                      # 2 s wait after detach + LCD + touch probe
kill $CAT 2>/dev/null; wait $CAT 2>/dev/null
pkill -f "cat $TTY" 2>/dev/null
echo "--- board start-up messages ($SER):"
tr -d '\000' < "$SER" | grep -a "wbc-dash\|wbc-lcd\] [AH]\|FAULT\|FAIL" | head -20
if tr -d '\000' < "$SER" | grep -aq "wbc-dash\] ready"; then
  echo "=== DASHBOARD READY. USB1 port: $(ls /dev/serial/by-id/ 2>/dev/null | grep -i Virtual_ComPort | head -1)"
else
  echo "=== the dashboard did not report ready; the last line above shows where it stopped"
fi
exit $RC
