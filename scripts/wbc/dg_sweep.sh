#!/usr/bin/env bash
# Step 1 sweep: 7 recipes x 3 seeds, spread over the GPUs (one queue per GPU, runs in sequence inside a queue).
# usage: scripts/wbc/dg_sweep.sh            (needs WDATA; writes runs_dg/<recipe>_s<seed>, logs_wbc/dg_*.log)
# Existing run folders are skipped, never overwritten.
set -u
cd "$(dirname "$0")/../.."
: "${WDATA:?export WDATA=\$HOME/wbc_data first}"
NGPU=${NGPU:-3}
declare -A R=(
  [base]="--aug geom"
  [strong]="--aug geom,strong"
  [mix]="--aug geom --mixstyle 0.5"
  [inorm]="--aug geom --inorm"
  [crop75]="--aug geom --crop 0.75"
  [strong_mix]="--aug geom,strong --mixstyle 0.5"
  [strong_mix_inorm]="--aug geom,strong --mixstyle 0.5 --inorm"
)
mkdir -p runs_dg logs_wbc
jobs_for_gpu() { :; }
i=0; declare -a Q
for name in base strong mix inorm crop75 strong_mix strong_mix_inorm; do
  for s in 0 1 2; do
    out=runs_dg/${name}_s$s
    [ -e "$out" ] && { echo "skip existing $out"; continue; }
    g=$((i % NGPU)); i=$((i + 1))
    Q[$g]+="python -u scripts/wbc/train_dg.py --data-root $WDATA --out $out ${R[$name]} --seed $s --amp > logs_wbc/dg_${name}_s$s.log 2>&1; "
  done
done
for g in "${!Q[@]}"; do
  CUDA_VISIBLE_DEVICES=$g nohup setsid bash -c "${Q[$g]}" > logs_wbc/dg_queue_gpu$g.log 2>&1 < /dev/null &
  echo "GPU $g queue started (pid $!)"
done
