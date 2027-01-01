# WBC add-on (second application): white blood cells across microscopes/cameras

New files only. Nothing in the Camelyon17 code is changed.

    src/wbc/{__init__,consts,metrics}.py
    scripts/wbc/prepare_wbc.py     image folders -> {split}_x.npy + {split}_meta.npz (same format as cam17 patches)
    scripts/wbc/montage.py         5x8 PNG grid per split, to eyeball crop/scale/colour before training
    scripts/wbc/train_wbc.py       5-class MobileNetV2 (same AdaptMobileNetV2 with the 3 sites), select on id_val macro-F1
    scripts/wbc/derisk_bn.py       float de-risk: src vs AdaBN vs batch-BN vs site-0 bias/full (oracle stats)
    scripts/wbc/make_synthetic_wbc.py, tests/wbc_smoke.sh   plumbing test on synthetic folders

Classes: neutrophil, lymphocyte, monocyte, eosinophil, basophil. Everything else is skipped and listed.

## Splits (fixed before any result)

| split  | domain | data | role |
|--------|--------|------|------|
| train  | raabin | Raabin-WBC Train | source training |
| id_val | raabin | Raabin-WBC Test-A (same devices) | model selection, do-no-harm check |
| val    | pbc    | PBC (CellaVision DM96, Barcelona), 5 normal classes | target for development / tuning |
| test   | matek  | AML-Cytomorphology_LMU, 5 normal classes only | target, used ONCE at the very end |

Optional extra dev splits later: Raabin Test-B (lymph/neut only), LISC.

## Pre-registered go/no-go (printed by derisk_bn.py)

GO for the int8 site-0 build only if site0_bias or site0_full gains >= 3.0 macro-F1 points on `val` over `src`
AND changes id_val macro-F1 by >= -0.5 points, for the geom model, and the sign holds on 3 seeds.
adabn_all is a float upper reference, not a deployable method. If only adabn_all passes, a site-0-only design
cannot capture the shift and that is reported as such.
