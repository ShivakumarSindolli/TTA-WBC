# Dashboard firmware v20 + per-cell parity check (28 Dec 2026)

v19 on the board: TTA8+LAME ran (ok=1, 8 views 87.6 ms on the NPU, about 129 ms per cell on the board), but for the
second probe cell the USB1 reply decoded to neutrophil while the board's own Source result was monocyte (94.8 %).
In v19 the 8th view's outputs were overwritten by the CPU with the saved identity outputs before the reply; that
reply path is not how the application normally gets its data (normally the NPU writes the outputs).

v20 change (only this): after the 7 extra views the identity image is put back and run ONCE MORE on the NPU, in the
application's own mode, so the reply carries NPU-written identity outputs exactly as in the original pipeline.
The board checks that the re-run bytes equal the first run (`same=1` on its line) and falls back to the v19 CPU copy,
with a message, if not. Cost: one extra NPU run per cell (about 13 ms); it is not counted in "8 NPU runs".
The per-cell line gains `rerun=<us> same=<0|1>` at the end (older scripts still parse it).

scripts/wbc/dash/dash_parity.py checks every cell: USB1 reply class and probabilities vs the board's Source result,
same=1, board Source and TTA8+LAME classes vs the recorded benchmark, accuracy and macro-F1, NPU/board/round-trip
times. It stops early if the USB1 reply disagrees with the board, and refuses to start on a board that has already
classified cells (LAME history).
