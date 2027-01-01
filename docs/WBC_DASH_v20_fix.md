# Dashboard build fix (v20, 28 Dec 2026)

Problem: the first N6-DK-USB build of fw_dash stopped at
`wbc_dash_params.h:31:31: error: invalid suffix "f" on integer constant` (gcc 14.3.1).
Cause: scripts/wbc/dash/gen_dash_params.py (v19) wrote whole-number values such as the 1 and 8 network calls per
cell as `1f` / `8f`, which is not valid C. Values that are not whole numbers (accuracy, times) were fine.

Fix (new files only, nothing overwritten):
- scripts/wbc/dash/gen_dash_params_v20.py: same output, every float written as a valid literal (`1.0f`, `8.0f`,
  `0.0f`), and it refuses to write a header that still contains an integer with an `f` suffix.
- scripts/wbc/dash/regen_dash_params.sh: regenerates the header inside the existing fw_dash (old one kept as
  `.prev_<time>`), then runs build_dash_errors.sh.
- scripts/wbc/dash/build_dash_errors.sh (v20 overlay): make with the compiler from configs/config.json, prints errors.

No model, weight, preprocessing or benchmark value changes. For a fresh setup in future, run
setup_dash_project.sh and then regen_dash_params.sh (setup still calls the v19 generator).
