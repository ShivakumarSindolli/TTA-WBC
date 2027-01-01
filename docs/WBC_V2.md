# WBC overlay v2 (new files only; v1 files unchanged)

    src/wbc/coloraug.py          generic colour jitter (brightness/contrast/saturation 0.3, channel gain 0.1), fixed a priori
    scripts/wbc/train_wbc2.py    train_wbc.py + --aug color | odcolor
    scripts/wbc/stream_wbc.py    deployable-rule check: unchanged adapt.SiteAdapter (EMA, uint8 g/b, |b| clamp) at site 0,
                                 cell by cell (chunk 8), vs input colour matching on the M55 (inp_m*), shuffled and
                                 class-block orders, whole-stream and cold-start (first 500 cells) macro-F1
    scripts/wbc/show_confusion.py   confusion matrices from a derisk JSON
    tests/wbc_smoke2.sh          synthetic plumbing test

Checked here on a toy model with an artificial colour shift: streaming s0full (m 0.9) reached 0.82 macro-F1 vs 0.86
for the oracle site0_full and 0.29 for src, so the streaming path really adapts.

## Second gate (fixed before the streaming runs): build the int8 site-0 version only if, for the best source recipe
(geom or color, judged by src macro-F1 on val), on 3 seeds:
  1. streaming s0full (m = 0.99 or 0.999, one value for all seeds) gains >= 3.0 macro-F1 points over src, shuffled order;
  2. id_val streaming change >= -0.5 points;
  3. it beats input colour matching (inp, same momentum) by >= 1.0 point on the 3-seed mean.
If inp is as good, the NPU site adds nothing over a few lines of M55 preprocessing: report that instead.
The class-block order is reported as a stress test, not gated.
