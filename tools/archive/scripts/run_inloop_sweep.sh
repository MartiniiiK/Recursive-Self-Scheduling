#!/usr/bin/env bash
# Decisive test for in-loop GRPO: does updating weights between rounds change the search?
#
# Factor under test: update strength.  The per-task pilot showed mean KL of 1e-4..4e-3
# against the frozen post-SFT anchor, i.e. the action distribution moved by at most a
# few percent, which cannot explain the observed makespan gains.  So the first question
# is not "does it help" but "is the update strong enough to matter at all".
#
#   off     : no in-loop update (identical loop, weights frozen after SFT)
#   weak    : current default (lr 5e-5, 1 epoch)
#   strong  : lr 3e-4, 2 epochs   (12x the update of `weak`)
#
# 3 seeds x 3 instances x 48 candidates each, tree arm, fixed control, temperature 0.9,
# exactly the budget of runs/lab/rounds_s0_three so the off arm is directly comparable.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/kyle/anaconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
INST="Chen2011Big_11112 ChenFig6_444 ChenFig5_77"
common="--arms tree --instances $INST --rounds 6 --max-candidates 8 --max-total 48 \
        --control fixed --temperature 0.9"

run() {  # level seed
  local lvl="$1" s="$2" out="runs/lab/sweep_${lvl}_s${s}" extra=""
  [ -d "$out" ] && { echo "skip $out (exists)"; return; }
  case "$lvl" in
    weak)   extra="--inloop-grpo --inloop-lr 5e-5 --inloop-epochs 1" ;;
    strong) extra="--inloop-grpo --inloop-lr 3e-4 --inloop-epochs 2" ;;
  esac
  echo "=== start $lvl s$s -> $out"
  $PY tools/lab_rounds.py $common --seed "$s" $extra --out "$out" \
      > "${out}.log" 2>&1
  echo "=== done  $lvl s$s rc=$?"
}

mkdir -p runs/lab
for s in 0 1 2; do
  for lvl in off weak strong; do
    run "$lvl" "$s" &
    while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  done
done
wait
echo "=== sweep complete"
grep -h "\[rounds\] arm=" runs/lab/sweep_*.log | head -20
