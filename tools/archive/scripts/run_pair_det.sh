#!/usr/bin/env bash
# Seed-0 paired comparison under a pinned reduction order.
# Two identical launches now reproduce the same trajectory, so before the first applied
# update the two arms are identical by construction, not by luck.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/kyle/anaconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
common="--arms tree --rounds 6 --candidates 8 --max-candidates 8 --max-total 48 \
        --control fixed --temperature 0.9 --seed 0"
on="--inloop-grpo --inloop-lr 2e-4 --inloop-epochs 1"
for t in Chen2011Big_11112 ChenFig6_444 ChenFig5_77; do
  for arm in off on; do
    out="runs/lab/d_${arm}_${t}_s0"
    [ -f "${out}/rounds_tree_s0.json" ] && { echo "skip $out"; continue; }
    extra=""; [ "$arm" = "on" ] && extra="$on"
    echo "=== start $arm $t"
    $PY tools/lab_rounds.py $common --instances "$t" $extra --out "$out" > "${out}.log" 2>&1 &
    while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  done
done
wait
echo "=== determinism pair sweep complete"
