# WBC step 1b: basophil round, then the final Matek test (new files only)

Raabin Train has 212 basophils (2%); on PBC the step 1 model finds 16-64% of them and no TTA method helps.

    scripts/wbc/train_dg2.py        train_dg.py + --sampler balanced, --mixup A (stored in ck["dg"])
    scripts/wbc/baso_sweep.sh       smi_bal, smi_mixup (A=0.2), smi_bal_mixup on top of strong_mix_inorm, 3 seeds each
    scripts/wbc/show_confusion_dg.py  summed confusion matrices per recipe from eval_dg.py output
    tests/wbc_smoke_baso.sh

## Selection (fixed now)
Candidates: strong_mix_inorm, smi_bal, smi_mixup, smi_bal_mixup. Highest mean PBC macro-F1 over 3 seeds wins;
strong_mix_inorm (the simplest) is kept if it is within one seed-sd of the best. TTA method carried forward: tta8+lame
(round 2), re-checked on the winner with tta2_wbc.py --methods src,tta8+lame.

## Final test protocol (fixed now, run once after explicit agreement)
Matek AML-Cytomorphology_LMU, normal classes only: NGS+NGB -> neutrophil, LYT, MON, EOS, BAS (other folders skipped),
prepared with exactly the same settings as Raabin and PBC (centre crop, crop-frac 1.0, 128 px). Models: the 3 seeds of
the winning recipe and, for reference, the 3 base (geom) seeds. Methods: src and tta8+lame. Orders: 3 shuffled + 1
class-block. Reported: macro-F1 mean (sd), per-class recall, id_val unchanged. No change of any setting after the run.
