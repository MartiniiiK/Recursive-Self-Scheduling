#!/usr/bin/env bash
# Seed-0 paired test of the intra-group makespan credit (q = new credit).
# Control arm is the existing p_off_*_s0 runs: the search code is unchanged, the
# advantage only affects a run with learning on, so those runs stay valid controls.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/kyle/anaconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
common="--arms tree --rounds 6 --candidates 8 --max-candidates 8 --max-total 48 \
        --control fixed --temperature 0.9 --seed 0 \
        --inloop-grpo --inloop-lr 2e-4 --inloop-epochs 1"
for t in Chen2011Big_11112 ChenFig6_444 ChenFig5_77; do
  out="runs/lab/q_on_${t}_s0"
  [ -f "${out}/rounds_tree_s0.json" ] && { echo "skip $out"; continue; }
  echo "=== start $t"
  $PY tools/lab_rounds.py $common --instances "$t" --out "$out" > "${out}.log" 2>&1 &
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
done
wait
echo "=== ingg arm complete"
