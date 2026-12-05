#!/usr/bin/env bash
# Proposal-selection GRPO vs no learning, one process per task.
#
# The redesign has two consequences for the harness that this script encodes.
#
# 1. One task per process.  The design gives every PN x lot size its own parameters
#    and its own optimizer, initialized from the same sft.pt and carried from round to
#    round.  Two tasks in one process would share one adapter, which is exactly the
#    cross-task contamination the per-task rule exists to remove.
# 2. The control is "same search, no learning".  The proposal table changes the search
#    itself (the four operators become rows the policy samples), so the only clean
#    control is the same table with the weights frozen after SFT.  Comparing against
#    runs made with the old operator priority would confound the objective with the
#    operator allocation.
#
# 3 seeds x 3 tasks x 2 arms, 6 rounds x 8 candidates = 48 candidates per task, which
# is the same budget as every earlier run, so the numbers stay comparable.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/kyle/anaconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TASKS="Chen2011Big_11112 ChenFig6_444 ChenFig5_77"
common="--arms tree --rounds 6 --candidates 8 --max-candidates 8 --max-total 48 \
        --control fixed --temperature 0.9"

run() {  # task seed arm
  local t="$1" s="$2" arm="$3" out="runs/lab/p_${arm}_${t}_s${s}" extra=""
  [ -f "${out}/rounds_tree_s0.json" ] && { echo "skip $out (done)"; return; }
  [ "$arm" = "on" ] && extra="--inloop-grpo --inloop-lr 2e-4 --inloop-epochs 1"
  echo "=== start $arm $t s$s"
  $PY tools/lab_rounds.py $common --instances "$t" --seed "$s" $extra \
      --out "$out" > "${out}.log" 2>&1
  echo "=== done  $arm $t s$s rc=$?"
}

for s in 0 1 2; do
  for t in $TASKS; do
    for arm in off on; do
      run "$t" "$s" "$arm" &
      while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
    done
  done
done
wait
echo "=== proposal sweep complete"
