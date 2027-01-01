# WBC step 2: forward-only, label-free TTA on top of the step 1 model (new files only)

    src/wbc/tta.py              stages: inp (input colour matching), s012 (the 3 existing NPU sites, SiteAdapter),
                                prior (online class-prior correction), t3a (prototype classifier on the 1280-d feature),
                                bnall (all-BN EMA, float reference), tent (gradient reference)
    scripts/wbc/tta_wbc.py      streams id_val and val cell by cell (chunks of 8), 3 shuffled orders + 1 class-block order
    tests/wbc_smoke_tta.sh      synthetic plumbing test

Checked on a toy model with an artificial colour shift (200 cells): inp +54.5, s012 +55.1, TENT +60.8 macro-F1 points;
prior and t3a neutral there (balanced classes); bnall needs long windows (momentum 0.999 or higher), as expected.

## Hyper-parameters, fixed before any real result
EMA momentum 0.999 (inp, s012, bnall), prior momentum 0.995, T3A M = 50 per class, tau 0.1; TENT Adam 1e-3, batch 64.

## Step 2 gate (fixed now)
On the step 1 recipe, 3 seeds. A deployable method (inp, s012, prior, t3a and their combinations) is accepted if
  1. mean val (shuffled) macro-F1 gain over src >= 3.0 points, and the gain is positive on every seed;
  2. mean id_val change >= -0.5 points;
  3. class-block order not worse than src by more than 1.0 point (mean).
Among accepted methods the largest mean gain wins; a simpler method within 1.0 point of it is preferred.
bnall and tent are references only. Matek (test) is evaluated once, at the end, with the chosen recipe + method.
