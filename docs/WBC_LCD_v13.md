# WBC LCD demo: v12 test result and v13 (append to docs/WBC_LCD_v12.md)

## v12 result (2026-12-16, board run by the user)
* Loader OK, debugger detached, ST-LINK and /dev/ttyACM0 stayed up.
* UART stopped right after `[wbc-lcd] fault reporter on, old VTOR=0x34000000`.
* Read-only halt through the ST-LINK (STM32CubeProgrammer 2.22, hot plug):
  PC=0xEFFFFFFE (LOCKUP), LR=0xFFFFFFF1, XPSR=3 (HardFault active), VTOR=0x3402D400 (the new RAM table),
  ICSR=0x0440F003 (SysTick pending), CFSR=0x00000100 (IBUSERR, instruction fetch bus error), HFSR=0x40000000
  (FORCED), SFSR=0.
* Diagnosis: a bug in the v12 diagnostic code, not in the LCD path. The RAM vector table was written through the
  data cache and not cleaned; the core fetches vectors from memory, so the next SysTick (1 ms) jumped to an
  invalid vector -> instruction bus fault -> HardFault vector also invalid -> lockup. v12 never reached the LCD.

## v13 = v12 + one line
* `SCB_CleanDCache_by_Addr(vt_ram, sizeof vt_ram)` before switching VTOR, so the fault reporter works.
* Purpose: re-run the v11 path (LTDC init) with a working fault reporter and the RIFSC clock enabled, to find the
  exact failing point (`[wbc-lcd] FAULT ...` line, or the last D0-D5 step if the bus stalls without a fault).
* New read-only helper `scripts/wbc/lcd/board_halt_read.sh`: halts the stuck core and prints PC/LR, fault status
  and the function names (addr2line on fw_lcd's Project.elf).

Unchanged: model, weights, int8 network, NPU code, UART protocol, fw/, stage 0.
