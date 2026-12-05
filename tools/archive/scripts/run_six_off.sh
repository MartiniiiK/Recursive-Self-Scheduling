#!/usr/bin/env bash
# Frozen weights, same budget: does better candidate generation alone move the number?
# Control is runs/lab/d_off_*_s0 (11112=44, 444=84, 777=159), produced by the previous
# table.  Deterministic arithmetic is pinned in tools/lab_rounds.py, so a pair differs
# only in the operator set.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/kyle/anaconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
common="--arms tree --rounds 6 --candidates 8 --max-candidates 8 --max-total 48 \
        --control fixed --temperature 0.9 --seed 0"
for t in Chen2011Big_11112 ChenFig6_444 ChenFig5_77; do
  out="runs/lab/c_off_${t}_s0"
  [ -f "${out}/rounds_tree_s0.json" ] && { echo "skip $out"; continue; }
  echo "=== start $t"
  $PY tools/lab_rounds.py $common --instances "$t" --out "$out" > "${out}.log" 2>&1 &
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
done
wait
echo "=== six-item off sweep complete"
