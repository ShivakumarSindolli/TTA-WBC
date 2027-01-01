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
