# Live WBC demo on the STM32N6570-DK LCD (overlay v9)

Goal: show live classification on the board's 5" LCD (input cell, predicted class, confidence, inference time)
while reusing the existing INT8 model, NPU pipeline and UART link. No retraining, no weight change, and the
existing UART deployment (`fw/`, `scripts/board_load.sh`, `board_stream_wbc.py`) stays exactly as it is.

## What was inspected (Ubuntu laptop, ST Edge AI Core 4.1)

| Item | Finding | Consequence |
|---|---|---|
| Firmware | ST `NPU_Validation` (aiValidation over USART1 at 921,600), runs from AXISRAM1 `0x34000000` (1 MB) in development mode | the LCD code must not use AXISRAM1 |
| LCD support | No LCD code in NPU_Validation. The BSP driver `stm32n6570_discovery_lcd.c` is shipped in `Applications/Drivers/BSP/STM32N6570-DK`, but HAL LTDC/DMA2D sources are not in Edge AI | take `stm32n6xx_hal_ltdc.c/.h`, `stm32n6xx_hal_dma2d.c/.h` and the fonts from STM32CubeN6 1.4.1 (already on the laptop) |
| Default LCD buffer | the BSP's default is `0x34000000` (template) and `0xD0000000` (NPU_Validation conf) | both wrong here, so the frame buffer goes to PSRAM `0x91000000` |
| Memory used by the compiled model | only npuRAM3–6 (`0x342...`–`0x343...`) and the weights in xSPI2 flash; AXISRAM2 and the PSRAM are free | PSRAM `0x91000000` (800×480×2 = 750 KB) is safe; `gen_lcd_params.py` re-checks this for every build |
| Clocks | CPU 800 MHz from PLL1; PLL4 is off | LTDC pixel clock = PLL1 / 32 = 25 MHz on IC16, no PLL change |
| Input / outputs | input u8 1×128×128×3 at `0x342e0000`; logits int8 [5] scale 0.0822 zp −47; feature int8 [1280] | read the logits on the M55, softmax, draw |

## Design

```
laptop (lcd_demo_wbc.py)                         board (fw_lcd firmware = NPU_Validation + wbc_lcd.c)
raw 128x128 RGB cell  --UART/AiRunner-->  input buffer
                                          1. draw the cell 3x (384x384) on the LCD   (original colours)
                                          2. colour normalisation in place on the Cortex-M55 (same maths as host)
                                          3. int8 network on the NPU (unchanged network.c and weights)
                                          4. softmax of the logits; draw class, confidence, 5 bars, NPU time
logits + feature  <--UART--               (protocol unchanged)
```

* Hooks are linker `--wrap` symbols (`set_clk_sleep_mode`, `stai_network_run`, `stai_ext_network_run_continue`), so
  no ST source file is edited. Only the copy's `Core/Inc/stm32n6570_discovery_conf.h` (frame-buffer address) and
  `armgcc/mk/N6-DK.mk` (one `include` line) change, and only inside `fw_lcd/`.
* The NPU time on the LCD is measured on the board with the cycle counter, around the NPU run only.
  The time printed on the laptop also includes the M55 drawing and normalisation (a few ms) and the UART transfer.
  **Performance figures still come only from `board_stream_wbc.py` on the unchanged `fw/` firmware.**
* Board-side colour normalisation vs host: `wbc/lcdref.py` is a Python twin of the C code; on synthetic cells
  2.4e-4 of the pixel values differ by 1 grey level (float32 rounding), never more.

## Files (new only)

| File | Role |
|---|---|
| `firmware/wbc_lcd/wbc_lcd.c` | LCD init, M55 colour normalisation, softmax, hooks |
| `firmware/wbc_lcd/wbc_lcd_draw.h` | screen layout and drawing, shared by the firmware and the laptop preview |
| `firmware/wbc_lcd/preview/lcd_preview.c` | laptop preview of the LCD screen from the same drawing code (`docs/wbc_lcd_preview.png`) |
| `firmware/wbc_lcd/wbc_lcd.mk` | extra sources, defines and `--wrap` flags for the copy's Makefile |
| `scripts/wbc/lcd/gen_lcd_params.py` | `wbc_lcd_params.h` from `meta.json` + `network.c/.h` (constants, class names, sha256, PSRAM check) |
| `scripts/wbc/lcd/setup_lcd_project.sh` | one time: `fw/` → `fw_lcd/`, add the demo to the copy |
| `scripts/wbc/lcd/board_load_lcd.sh` | build + load the LCD firmware with the same `network.c` |
| `scripts/wbc/lcd_demo_wbc.py` | laptop client: sends raw cells, prints board prediction vs true class; `--compare`, `--emulate` |
| `src/wbc/lcdref.py` | Python twin of the firmware normalisation |
| `tests/wbc_smoke_lcd.sh` | no-board checks (synthetic, or the real model and demo cells) |

## Checks done before the board

* `wbc_lcd.c`, the BSP LCD driver and the CubeN6 LTDC/DMA2D/font sources compile with arm-none-eabi-gcc 13.2
  (`-mcpu=cortex-m55 -std=c11 -Wall -Wextra`, no warnings); a link test with stand-in network functions confirms that
  the three `--wrap` hooks are taken and no symbol is missing. The real build uses ST's toolchain on the laptop.
* The screen layout was rendered on the laptop from the same drawing code (`docs/wbc_lcd_preview.png`, synthetic cell,
  illustrative numbers).
* Host demo script tested end to end with an emulated board.

## Commands (all on the Ubuntu laptop, in `~/work/wbc_deploy/work`, venv active)

```bash
tests/wbc_smoke_lcd.sh models_wbc/smi_s0 wbc_data_demo build_wbc/wbc_smi_s0   # no board needed
scripts/wbc/lcd/setup_lcd_project.sh build_wbc/wbc_smi_s0 models_wbc/smi_s0   # once
scripts/wbc/lcd/board_load_lcd.sh build_wbc/wbc_smi_s0                         # LCD shows "Waiting for a cell"
python scripts/wbc/lcd_demo_wbc.py --model-dir models_wbc/smi_s0 --data-root wbc_data_demo --n 30 --delay 2
```

Back to the plain UART firmware (for the USB / 2,000-cell performance work): `scripts/board_load.sh build_wbc/wbc_smi_s0`.

## Postponed, not skipped

USB1 latency optimisation (`N6_BUILD_CONFIG=N6-DK-USB`) and the complete 2,000-cell Source vs TTA8+LAME board
comparison resume when the USB-C to USB-C cable is available. They use `fw/`, which this overlay does not touch.
