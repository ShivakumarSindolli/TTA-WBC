# WBC step 2, round 2 (new files only)

Round 1 result (strong_mix_inorm, 3 seeds): no forward-only method passed the gate. Mean val change:
inp -0.2, s012 -1.7, prior -2.0, s012+prior -4.8, t3a -4.9 (id_val -19), bnall -12.5, TENT -21.8 points.
Methods that learn statistics or priors from the stream drift: PBC has a different class mix and the model's
own predictions under-call basophils, so self-estimated statistics reinforce the bias.

Round 2 uses methods without drifting state (src/wbc/tta2.py, scripts/wbc/tta2_wbc.py):
  tta8       mean softmax over the 8 dihedral views
  lame       LAME output adjustment over a sliding window of 64 cells (kNN k=5, 10 iterations)
  tta8+lame
Hyper-parameters fixed before any real result. Same gate as docs/WBC_TTA.md.
