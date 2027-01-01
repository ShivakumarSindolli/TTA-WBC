# Dashboard firmware v19 (28 Dec 2026): output-count fix

v18 diagnostics on the board (2 cells, identical):
  [wbc-trace] cell 1 run mode=2 rc=0x000011 ...         application starts an asynchronous run
  [wbc-trace] cell 1 continue, last of calls=178 rc=0x000012   run DONE after 178 continue calls
  [wbc-dash] NPU run failed: rc=0x000012 async=1 status=0x000012 outs_rc=0x000000 n=1 o0=0x342e0500 o1=0x342e1400

Cause (confirmed in the project sources): the NPU_Validation project's X-CUBE-AI/App/stai_network.h is a template
with `#define STAI_NETWORK_OUT_NUM (1)`, while the generated network.h has `LL_ATON_NETWORK_OUT_NUM (2)`.
stai_network_get_outputs() fills in every output buffer of the network (both addresses were valid) but reports
n = STAI_NETWORK_OUT_NUM = 1. The dashboard rejected n < 2. The run itself was fine (rc DONE).

v19 = v18 with: the output check uses the two addresses and the return code, not n; a compile-time check that
network.h has exactly 2 outputs; the trace counts the application's runs (v18 always said "cell 1").
No change to model, weights, preprocessing, TTA8 or LAME code.
