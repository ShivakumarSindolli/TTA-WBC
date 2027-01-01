# WBC on the board: USB1 latency and the 2,000-cell Source vs TTA8+LAME run (overlay v17)

All steps run on the UBUNTU LAPTOP in `~/work/wbc_deploy/work` with the venv active and
`PYTHONPATH=/opt/ST/STEdgeAI/4.1/Utilities/scripts/ai_runner`. Nothing here needs the GPU server.
Cells: the 2,000 development PBC cells in `wbc_data_demo` (split `val`). Matek (test) stays locked.
Model: `models_wbc/smi_s0`, unchanged int8 weights. Firmware: the unchanged `fw/` NPU_Validation project
(no LCD code); only the build configuration changes between UART (`N6-DK`) and USB (`N6-DK-USB`).

## New in v17
* `scripts/wbc/lcd/board_load_lcd_v17.sh`: v11 loader with the serial reader stopped properly. v11 killed only a
  wrapper shell, so a leftover `cat /dev/ttyACM0` held the port for up to 3 minutes; that caused the empty-output
  IndexError and the stage-0 EIO. v11 is kept unchanged.
* `scripts/wbc/compare_board_runs.py`: side-by-side table of runs (acc, macro-F1, calls/cell, NPU ms, ms/cell),
  agreement with the int8 emulation, confusion matrices. Read-only; `--out` never overwrites.

## Steps
1. UART baseline (200 cells, Source) on the stock firmware.
2. Same 200 cells over USB1 (`N6-DK-USB`, C-C cable on the board's USB1 port). Compare ms/cell.
3. 2,000 cells Source and 2,000 cells TTA8+LAME on the faster link.
4. The same two runs emulated on the laptop (ONNX Runtime, same seed) for the board-vs-simulation agreement.
5. `compare_board_runs.py` for the final table.

## Results
(fill in from the logs; nothing here is claimed until the runs are done)
