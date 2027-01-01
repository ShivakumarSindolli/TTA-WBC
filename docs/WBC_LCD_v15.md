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
