#!/usr/bin/env bash
# UBUNTU LAPTOP: build fw_dash with make directly (no board needed) and print the compiler's first errors and the
# memory use. Use it when board_load_dash.sh says "Compilation failed !" (n6_loader does not show make's output).
# Changes nothing outside fw_dash/.../armgcc/build/<conf>; writes a new log in the build folder.
#   bash scripts/wbc/dash/build_dash_errors.sh build_wbc/wbc_smi_s0        (WBC_DASH_CONF=N6-DK for the UART build)
set -u
B=${1:?build folder, e.g. build_wbc/wbc_smi_s0}
DST=${WBC_DASH_FW:-fw_dash}; CONF=${WBC_DASH_CONF:-N6-DK-USB}
CFG=${WBC_LOADER_CFG:-configs/config.json}
PROJ=$PWD/$DST/STEdgeAI/Projects/STM32N6570-DK/Applications/NPU_Validation
[ -d "$PROJ/armgcc" ] || { echo "missing $PROJ (run setup_dash_project.sh first)"; exit 1; }
GCCP=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['gcc_binary_path'].rstrip('/'))" "$CFG") || exit 1
[ -x "$GCCP/arm-none-eabi-gcc" ] || { echo "no arm-none-eabi-gcc in $GCCP (gcc_binary_path in $CFG)"; exit 1; }
MAKE=$(command -v make)
if [ -z "$MAKE" ]; then
  IDE=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('cubeide_path',''))" "$CFG")
  MAKE=$(find "$IDE/plugins" -type f -name make -path "*make*" 2>/dev/null | head -1)
fi
[ -n "$MAKE" ] || { echo "make not found (sudo apt install make, or check cubeide_path in $CFG)"; exit 1; }
# the project needs the same network.c as the build folder (n6_loader copies it in before building)
for f in $(find "$PROJ" -name network.c -not -path "*/build/*" 2>/dev/null); do
  cmp -s "$f" "$B/network.c" && echo "network.c in project matches $B: $f" || echo "NOTE: $f differs from $B/network.c"
done
TS=$(date +%Y%m%d_%H%M%S); LOG=$PWD/$B/make_dash_${CONF}_$TS.log
echo "--- make BUILD_CONF=$CONF (compiler $("$GCCP/arm-none-eabi-gcc" -dumpversion), make $MAKE)"
( cd "$PROJ/armgcc" && "$MAKE" -j"$(nproc)" BUILD_CONF="$CONF" GCC_PATH="$GCCP" ) > "$LOG" 2>&1
RC=$?
echo "--- make exit code $RC, full output: $LOG"
grep -n -i -E "error|\*\*\*|undefined reference|No rule to make|No such file|overflow|multiple definition" "$LOG" \
  | grep -v -F "arm-none-eabi-gcc " | grep -v -E "^[0-9]+:--- |error_handler\.(c|o)" | head -30
grep -E "AXISRAM1_S:|FLASH:|PSRAM" "$LOG" | sed 's/^/--- memory: /'
ELF=$(ls -t "$PROJ"/armgcc/build/"$CONF"/*.elf 2>/dev/null | head -1)
[ $RC -eq 0 ] && [ -n "$ELF" ] && "$GCCP/arm-none-eabi-size" "$ELF" | sed 's/^/--- size: /'
[ $RC -eq 0 ] && echo "=== BUILD OK. Now: bash scripts/wbc/dash/board_load_dash.sh $B" || echo "=== BUILD FAILED (lines above)"
exit $RC
