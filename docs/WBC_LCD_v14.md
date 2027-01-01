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
