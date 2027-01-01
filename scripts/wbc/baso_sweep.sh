#!/usr/bin/env bash
# Basophil round: 3 recipes x 3 seeds on top of strong_mix_inorm, spread over the GPUs. Skips existing run folders.
# usage: scripts/wbc/baso_sweep.sh   (needs WDATA)
set -u
cd "$(dirname "$0")/../.."
: "${WDATA:?export WDATA=\$HOME/wbc_data first}"
NGPU=${NGPU:-3}
BASE="--aug geom,strong --mixstyle 0.5 --inorm"
declare -A R=(
  [smi_bal]="$BASE --sampler balanced"
  [smi_mixup]="$BASE --mixup 0.2"
  [smi_bal_mixup]="$BASE --sampler balanced --mixup 0.2"
)
mkdir -p runs_dg logs_wbc
i=0; declare -a Q
for name in smi_bal smi_mixup smi_bal_mixup; do
  for s in 0 1 2; do
    out=runs_dg/${name}_s$s
    [ -e "$out" ] && { echo "skip existing $out"; continue; }
    g=$((i % NGPU)); i=$((i + 1))
    Q[$g]+="python -u scripts/wbc/train_dg2.py --data-root $WDATA --out $out ${R[$name]} --seed $s --amp > logs_wbc/dg_${name}_s$s.log 2>&1; "
  done
done
for g in "${!Q[@]}"; do
  CUDA_VISIBLE_DEVICES=$g nohup setsid bash -c "${Q[$g]}" > logs_wbc/baso_queue_gpu$g.log 2>&1 < /dev/null &
  echo "GPU $g queue started (pid $!)"
done
