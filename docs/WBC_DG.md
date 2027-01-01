# WBC step 1: better source model for an unseen microscope (new files only)

    src/wbc/dg.py               recipes: strong generic augmentation, MixStyle (blocks 2/4/7, training only),
                                per-image colour normalisation (train and test), centre crop (train and test)
    scripts/wbc/train_dg.py     training with a recipe; recipe stored in the checkpoint (ck["dg"])
    scripts/wbc/eval_dg.py      src and oracle AdaBN macro-F1 on id_val / val per run, plus per-recipe mean (sd)
    scripts/wbc/dg_sweep.sh     7 recipes x 3 seeds over the GPUs (skips existing run folders)
    tests/wbc_smoke_dg.sh       synthetic plumbing test

Recipes: base (geom), strong, mix, inorm, crop75, strong_mix, strong_mix_inorm.
All recipe settings are fixed before seeing any result. Training uses Raabin Train only; epoch selection on
Raabin Test-A (id_val).

## Selection (fixed now)
PBC (val) is the development target. The step 1 recipe is the one with the highest mean val macro-F1 over
3 seeds; if a simpler recipe is within one seed-sd of it, the simpler one is taken. Matek (test) is not touched
until the final, agreed evaluation. Step 2 (forward-only TTA) is developed on top of the selected recipe.
