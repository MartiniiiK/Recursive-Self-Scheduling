#!/usr/bin/env bash
# Acceptance step 2: the proposal table and the tree are fixed, only the policy
# is allowed to learn.  Paired against t5_off_*_s0 (same mechanism, frozen
# weights) so any difference is attributable to the update, not to the search.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/kyle/anaconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
common="--arms tree --rounds 6 --candidates 8 --max-candidates 8 --max-total 48 \
        --control fixed --temperature 0.9 --seed 0 \
        --inloop-grpo --inloop-lr 5e-5 --inloop-epochs 1"
for t in Chen2011Big_11112 ChenFig6_444 ChenFig5_77; do
  out="runs/lab/t5_on_${t}_s0"
  [ -f "${out}/rounds_tree_s0.json" ] && { echo "skip $out"; continue; }
  echo "=== start $t"
  $PY tools/lab_rounds.py $common --instances "$t" --out "$out" > "${out}.log" 2>&1 &
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
done
wait
echo "=== triple on sweep complete"
