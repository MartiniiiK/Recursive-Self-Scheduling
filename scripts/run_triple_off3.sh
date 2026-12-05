#!/usr/bin/env bash
# Acceptance step 1: frozen weights, same budget, old proposals vs 起点×改动×续写.
# Control: runs/lab/c_off_*_s0 (six-item table, edit without continuation choice).
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/kyle/anaconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
common="--arms tree --rounds 6 --candidates 8 --max-candidates 8 --max-total 48 \
        --control fixed --temperature 0.9 --seed 0"
for t in Chen2011Big_11112 ChenFig6_444 ChenFig5_77; do
  out="runs/lab/t3_off_${t}_s0"
  [ -f "${out}/rounds_tree_s0.json" ] && { echo "skip $out"; continue; }
  echo "=== start $t"
  $PY tools/lab_rounds.py $common --instances "$t" --out "$out" > "${out}.log" 2>&1 &
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
done
wait
echo "=== triple off sweep 3 complete"
