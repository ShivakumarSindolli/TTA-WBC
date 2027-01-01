# WBC dashboard on the STM32N6570-DK (v17): six screens, Source + TTA8+LAME computed on the board

Status: built and compile-checked off the board; screens previewed with the firmware's own drawing code
(tests/dash_preview.c). Board test and the 2,000-cell parity run are still to do. Nothing here is a result yet.

## What runs where
| Step per cell | Where | Code |
|---|---|---|
| send the raw 128x128 cell | laptop, USB1 (AiRunner, unchanged protocol) | scripts/wbc/dash/dash_stream_wbc.py |
| colour normalisation | M55 | v16 inorm_in_place (= hostprep.inorm_u8) |
| identity view = Source | NPU | unchanged int8 network.c / weights |
| 7 more dihedral views | M55 makes them, NPU runs them | wbc_tta.h wbc_view (= hostprep.dihedral_views_nhwc, checked equal) |
| TTA8 mean + LAME (65-cell window, k=5, 10 iterations) | M55 | wbc_tta.h (port of deploy.Classifier + tta2.lame) |
| screens, touch, button | M55 + LTDC | wbc_dash_ui.h, wbc_dash.c |
The laptop still receives exactly the Source outputs (the identity outputs are put back), so existing scripts work.
Per-cell results go to the ST-LINK UART (USB build only) for the parity check.

## Restrictions kept
No change to weights, architecture, network.c, preprocessing or the AiRunner protocol; no new model. fw/ and fw_lcd/
are untouched (fw_dash is a copy). Benchmark screens read runs_wbc_board/compare_2000.json at build time
(gen_dash_params.py); live screens show only board measurements (DWT cycle counter, counters, linker symbols).
Values the board cannot measure are not shown (no CPU % from an OS, no temperature).

## Port check (no board)
tta_port_check.py feeds the same int8 outputs of 8 views per cell to the Python Classifier and to the C code.
On synthetic data here: Source / TTA8 mean / TTA8+LAME 100 % same class, largest probability difference 1.2e-7
(numpy twin of lame; the laptop run uses the real torch code).

## Files (all new)
firmware/wbc_dash/{wbc_dash.c, wbc_dash_ui.h, wbc_tta.h, wbc_font.h (Inter, SIL OFL), wbc_dash.mk}
scripts/wbc/dash/{gen_dash_font.py, gen_dash_params.py, setup_dash_project.sh, update_dash_project.sh,
board_load_dash.sh, dash_stream_wbc.py, tta_port_check.py}; tests/{wbc_tta_check.c, dash_preview.c}

## Known limits
* Touch: GT911 polled over bit-banged I2C every 30 ms. If taps land in the wrong place, rebuild with
  WBC_TOUCH_SWAP=1..7 (bit0 swap x/y, bit1 mirror x, bit2 mirror y). USER1 button always moves to the next screen.
* Per-cell UART lines only in the USB1 build (in the UART build that UART carries the AiRunner protocol).
* LAME history starts empty at load; reload before a parity run so it matches the benchmark order.
* Drawing a screen takes a few tens of ms; it is shown on the Hardware screen.

## Results
(fill in from the board runs)
