# WBC LCD demo, v11 start-up (Ubuntu laptop, fw_lcd copy only)

## Why v11
The v10 stage test showed: stage 0 (no LCD) loads and runs; stages 1 and 2 stop inside `BSP_LCD_Init`
("[wbc-lcd] 3 BSP_LCD_Init", then gdb "Remote connection closed"). In v9/v10 the LCD was started from
`set_clk_sleep_mode()` (main.c:132), i.e. while n6_loader's gdb was still attached (it detaches at main.c:134,
the call of `aiValidationInit`). `BSP_LCD_Init` also switches panel power, display enable and 100 % backlight on
at the same instant (in `LTDC_MspInit`).

## What v11 changes (wbc_lcd.c only; model, weights, NPU code and UART protocol unchanged)
* `set_clk_sleep_mode` hook: only a start-up message.
* New hook `aiValidationInit` (`-Wl,--wrap=aiValidationInit`): runs after gdb has detached, waits 2 s, then
  brings the LCD up and calls the original `aiValidationInit`.
* Own bring-up with the BSP's pins, AF14, LTDC timings and layer (MX_LTDC_Init / MX_LTDC_ConfigLayer), but
  sequenced: backlight, panel power and DE held low -> LTDC running -> panel on (50 ms) -> DE on (50 ms) ->
  backlight 1 kHz soft start over 600 ms. The start screen is drawn before the panel lights up.
* Stage 1 now really keeps the backlight off (v10 switched it on inside BSP_LCD_Init and off afterwards).
* DWT cycle counter re-enabled after the detach and before every inference (the debugger may clear it).

## How to read the result (board_load_lcd_v11.sh)
* `[wbc-lcd] H screen drawn, LCD ready` -> run `scripts/wbc/lcd_demo_wbc.py`.
* Messages stop and the serial port / ST-LINK disappears -> the whole board reset: power (use a USB-C power source
  that offers more current, or the USB1 port; see UM3300 power options).
* Messages stop but the ST-LINK stays -> firmware hang at the last step shown.
