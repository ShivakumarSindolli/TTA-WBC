# Dashboard firmware v18 (28 Dec 2026): NPU diagnostics

Board result with v17 (USB1 build): the Source result reached the laptop, but every cell printed
`[wbc-dash] NPU run failed` on the ST-LINK UART, so the 8 views and LAME never ran. That message comes from the
check right after the application's own (identity) run: either the run's return code was not SUCCESS/DONE, or
reading the output buffers failed. The code alone does not say which.

v18 = v17 plus, and nothing else:
- the return-code check accepts every code below STAI_ERROR_GENERIC (stai.h: those are not errors);
- a failed run prints rc, async flag, run status, the output query's return code, the output count and addresses;
- a failed view prints the view number and the same values;
- the application's own calls into the runtime are traced for the first 2 cells (at most 24 lines, `[wbc-trace]`),
  USB build only.
Model, weights, preprocessing, TTA8 and LAME code are unchanged. v17 sources stay in firmware/wbc_dash;
update_dash_project.sh keeps the replaced files in fw_dash as *.prev_<time>.
