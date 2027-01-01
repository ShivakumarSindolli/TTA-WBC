#!/usr/bin/env bash
# UBUNTU LAPTOP, READ-ONLY: when the LCD firmware is stuck, halt the Cortex-M55 through the ST-LINK (hot plug, no
# reset, nothing written) and show where it stopped: core registers, fault status, stacked PC/LR, function names.
#   bash scripts/wbc/lcd/board_halt_read.sh build_wbc/wbc_smi_s0
set -u
B=${1:-build_wbc/wbc_smi_s0}
DST=${WBC_LCD_FW:-fw_lcd}
ELF=$DST/STEdgeAI/Projects/STM32N6570-DK/Applications/NPU_Validation/armgcc/build/N6-DK/Project.elf
CLI=$(command -v STM32_Programmer_CLI || find /opt ~ -name STM32_Programmer_CLI -type f 2>/dev/null | head -1)
A2L=$(command -v arm-none-eabi-addr2line || find /opt ~ -name arm-none-eabi-addr2line -type f 2>/dev/null | head -1)
[ -x "$CLI" ] || { echo "STM32_Programmer_CLI not found"; exit 1; }
AP=${WBC_AP:-1}
OUT=$B/halt_$(date +%Y%m%d_%H%M%S).txt
"$CLI" -c port=SWD mode=HOTPLUG ap=$AP -halt -coreReg -r32 0xE000ED04 4 -r32 0xE000ED08 4 \
       -r32 0xE000ED28 20 -r32 0xE000EDE4 8 > "$OUT" 2>&1
reg() { grep -E "^ *$1 *= *0x" "$OUT" | head -1 | grep -Eo '0x[0-9A-Fa-f]+'; }
mem() { grep -E "^ *$1 *:" "$OUT" | head -1 | sed 's/.*: *//' | awk -v i="$2" '{print "0x"$i}'; }
PC=$(reg PC); LR=$(reg LR); SP=$(reg SP); XPSR=$(reg XPSR)
[ -n "$PC" ] || { echo "could not read the core (see $OUT)"; tail -20 "$OUT"; exit 1; }
"$CLI" -c port=SWD mode=HOTPLUG ap=$AP -r32 "$SP" 32 > "$OUT.stack" 2>&1
W=($(grep -E "^ *0x[0-9A-Fa-f]+ *:" "$OUT.stack" | sed 's/.*: *//' | tr -s ' ' '\n' | grep -E '^[0-9A-Fa-f]{8}$'))
echo "PC=$PC LR=$LR SP=$SP XPSR=$XPSR (exception number $((XPSR & 0x1FF)): 0 = normal code, 3 = HardFault)"
echo "ICSR=$(mem 0xE000ED04 1) VTOR=$(mem 0xE000ED08 1)"
echo "CFSR=$(mem 0xE000ED28 1) HFSR=$(mem 0xE000ED28 2) MMFAR=$(mem 0xE000ED28 4) BFAR=$(mem 0xE000ED38 1) SFSR=$(mem 0xE000EDE4 1)"
[ "$PC" = "0xEFFFFFFE" ] && echo "NOTE: PC=0xEFFFFFFE means the core is in LOCKUP (a fault inside the fault handler)"
SLR=${W[5]:-}; SPC=${W[6]:-}
echo "stacked LR=0x$SLR stacked PC=0x$SPC (meaningful only when the exception number is not 0)"
if [ -x "$A2L" ] && [ -f "$ELF" ]; then
  for a in "$PC" "$LR" "0x$SPC" "0x$SLR"; do
    case "$a" in 0x34*|0x34*) printf '%s -> ' "$a"; "$A2L" -f -p -e "$ELF" "$a";; esac
  done
fi
echo "full output: $OUT and $OUT.stack (the core stays halted; reload the firmware to continue)"
