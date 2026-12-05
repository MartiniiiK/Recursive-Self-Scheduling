#!/usr/bin/env bash
# Corrected in-loop GRPO sweep.
#
# The first sweep (run_inloop_sweep.sh) omitted --candidates, so the fixed control
# fell back to its default of 2 candidates per round instead of 8; those runs are a
# 2-sample-per-group pilot, not the intended setting.  This script waits for that
# sweep to finish, then runs the real thing: 8 candidates per round, 6 rounds,
# 48 candidates per instance, tree arm, fixed control, three update strengths.
#
#   off    : weights frozen after SFT (identical loop, only memory changes)
#   weak   : lr 5e-5, 1 epoch        (the current default)
#   strong : lr 3e-4, 2 epochs       (12x the update of weak)
#
# All levels share the same batching, instance order and seed, so before the first
# applied update their trajectories are identical by construction; the analysis
# script checks that instead of assuming it.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/kyle/anaconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
INST="Chen2011Big_11112 ChenFig6_444 ChenFig5_77"
common="--arms tree --instances $INST --rounds 6 --candidates 8 --max-candidates 8 \
        --max-total 48 --control fixed --temperature 0.9"

# wait for the first sweep so the two never compete for the 24 GB card
while pgrep -f "run_inloop_sweep.sh" > /dev/null; do sleep 20; done
echo "=== previous sweep finished, starting s2"

run() {  # level seed
  local lvl="$1" s="$2" out="runs/lab/s2_${lvl}_s${s}" extra=""
  [ -f "${out}/rounds_tree_s0.json" ] && { echo "skip $out (done)"; return; }
  case "$lvl" in
    weak)   extra="--inloop-grpo --inloop-lr 5e-5 --inloop-epochs 1" ;;
    strong) extra="--inloop-grpo --inloop-lr 3e-4 --inloop-epochs 2" ;;
  esac
  echo "=== start $lvl s$s -> $out"
  $PY tools/lab_rounds.py $common --seed "$s" $extra --out "$out" \
      > "${out}.log" 2>&1
  echo "=== done  $lvl s$s rc=$?"
}

for s in 0 1 2; do
  for lvl in off weak strong; do
    run "$lvl" "$s" &
    while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  done
done
wait
echo "=== s2 sweep complete"
grep -h "\[rounds\] arm=" runs/lab/s2_*.log | head -20
