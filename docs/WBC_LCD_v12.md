# WBC LCD demo, v12 (diagnostic build, Ubuntu laptop, fw_lcd copy only)

v11 result (2026-12-16): loader OK, debugger detached, USB/ST-LINK stayed up (so no power reset), but the start-up
stopped silently after "[wbc-lcd] D LTDC init" (first access to the LTDC registers, inside MX_LTDC_Init /
MX_LTDC_ConfigLayer). The stock fault handlers of NPU_Validation are silent while(1) loops.

v12 = v11 plus:
* `__HAL_RCC_RIFSC_CLK_ENABLE()` before the RIF settings (ST's LCD application does this; the UART build of
  NPU_Validation only enables RIFSC in the USB build, so the v9-v11 RIF writes may have had no effect).
* Fault reporter: the vector table is copied to RAM and HardFault/MemManage/BusFault/UsageFault/SecureFault print
  `[wbc-lcd] FAULT IPSR CFSR HFSR BFAR MMFAR SFSR SFAR EXC PC LR` on the UART.
* Illegal-access controller (IAC) reporting during the LCD bring-up only (`[wbc-lcd] ILLEGAL ACCESS ...`).
* Finer steps D0-D5 (RCC LTDC clock state, first LTDC register read, HAL_LTDC_Init, layer config).

Run: `WBC_LCD_SRC=firmware/wbc_lcd_v12 bash scripts/wbc/lcd/update_lcd_project.sh` then
`bash scripts/wbc/lcd/board_load_lcd_v11.sh build_wbc/wbc_smi_s0 2` (same loader script as v11).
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
# WBC LCD demo: v13 test result and v14 (append to docs/WBC_LCD_v12.md)

## v13 result (2026-12-16)
* UART: ... `D0 RCC APB5ENR=0x00000002 IC16CFGR=0x001f0000 DIVENR=0x0000842f`, `D1 read LTDC registers`, then nothing.
  LTDC peripheral clock on (APB5ENR.LTDCEN), IC16 = PLL1/32 = 25 MHz and enabled (DIVENR bit 15).
  No FAULT line and no ILLEGAL ACCESS line: the first LTDC register read (LTDC->GCR) never completed normally.
* Earlier illegal-access flag found at start: IAC ISR4 = 0x00000080 (before any LCD code; not investigated yet).
* Halt read afterwards: VTOR=0x18000000 (boot ROM), CFSR=0, core registers not readable, RCC reads empty, debugger
  write refused -> the chip had left the application: it was reset (or held) after the stuck LTDC access.
  This also explains v9/v10 ("Remote connection closed" in gdb right inside BSP_LCD_Init).

## v14 = v13 + APB5 bus enable
* Before the first LTDC access: `RCC->BUSENSR = RCC_BUSENR_APB5EN` (LL_BUS_EnableClock(LL_APB5)). The LTDC is on
  APB5; on the STM32N6 that bus has its own enable bit, which `__HAL_RCC_LTDC_CLK_ENABLE()` does not set (only
  `__HAL_RCC_VENC_CLK_ENABLE()` does in the HAL). NPU_Validation uses nothing on APB5.
* New UART values: reset cause (RCC_RSR) at start; BUSENR before/after the enable; BUSENR, APB5RSTR, CCIPR4 at D0.
* No change to pins, clock frequencies, model, weights, NPU code, UART protocol, fw/ or stage 0.
# WBC LCD demo: v14 test result and v15 (append to docs/WBC_LCD_v12.md)

## v14 result (2026-12-16)
* `B1 BUSENR before=0x0000197b`: APB5 bus (bit 12) was already enabled -> the APB5 hypothesis is ruled out.
* D0: APB5ENR=0x2 (LTDC clock on), IC16 = PLL1/32 enabled, CCIPR4=0x02000000 (LTDC kernel clock = IC16).
* Board still stopped at the first LTDC register read (D1). UART capture was partly garbled this time.
* Stage 0 (v14 sources): loads and runs; reset cause RCC_RSR=0x01e00000.
* Debugger probe on the running stage-0 board: secure RCC/RIFSC/LTDC addresses cannot be read or written through
  STM32CubeProgrammer hot-plug (empty reads, "Failed to download data"), so this route gives no information.

## Common factor of v9-v14
Every version applied the RIF settings for the WHOLE LTDC (RISC LTDC, LTDCL1, LTDCL2 secure+privileged, RIMC LTDC1/2,
DMA2D) BEFORE the first LTDC register access, and every version stopped at that first access.
ST's STM32CubeN6 example `Projects/STM32N6570-DK/Examples/LTDC/LTDC_Horizontal_Mirroring` does it the other way round:
clock config -> LTDC clock enable -> HAL_LTDC_Init -> HAL_LTDC_ConfigLayer -> and only then RIMC LTDC1 + RISC LTDCL1.

## v15
* LTDC clock config + clock enable, pins, LTDC register set-up (D1-D5) with NO RIF changes.
* Then (D6) RIF exactly as ST's example: RIMC LTDC1 = CID1 secure+privileged, RISC LTDCL1 secure+privileged.
  RISC for the global LTDC registers, LTDC2, LTDCL2 and DMA2D are no longer touched.
* LTDC force-reset removed (ST's example does not do it). APB5 bus write removed (already on).
* Illegal-access (IAC) reporting removed; fault reporter kept (vector table cleaned to memory).
* Unchanged: pins, clock frequencies (IC16 = PLL1/32 = 25 MHz), sequencing, model, weights, NPU code, UART protocol,
  fw/, stage 0.
# WBC LCD demo: v15 test result and v16 (append to docs/WBC_LCD_v12.md)

## v15 result (2026-12-16)
* RIF applied only after the LTDC set-up (as ST's example) -> still stopped at D1 (first LTDC register read).
* D0: BUSENR=0x0000097b (APB5EN bit 12 OFF; v14's garbled line was "before=0x097b ... after=0x197b"),
  APB5RSTR=0 (LTDC not in reset), APB5ENR=0x2, IC16CFGR=0x001f0000, DIVENR bit 15 set, CCIPR4=0x02000000.
* Tested so far: {APB5 on, RIF first} (v14) and {APB5 off, RIF after} (v15): both stop at D1.
  Note BUSENR.APB2EN is also 0 while USART1 (APB2) works, so BUSENR alone probably does not gate register access.

## v16
* APB5 bus enable restored (from v14) + RIF after set-up (from v15): the one combination not yet tested.
* LTDC pixel clock now built exactly like ST's STM32CubeN6 LTDC example: PLL4 from HSI (M=1, N=25, P1=P2=1),
  IC16 = PLL4/64 = 25 MHz (same 25 MHz pixel clock as before; PLL4 is unused by NPU_Validation, PLL1-3 untouched).
  Build-time switch WBC_LCD_CLK: 1 = PLL4 (default), 0 = PLL1/32 (v9-v15), 2 = PCLK5 (diagnosis only).
* D0 additionally prints PLL4CFGR1.
