#!/usr/bin/env bash
# Third arm: the leave-one-out credit plus an intra-group utility comparison.
#
# Why it exists.  On Chen2011Big_11112 the proposal-table arm produced rounds with six
# distinct makespans among seven successes and still got a makespan credit of exactly
# zero, because none of them beat the protected best of 46.  The marginal term
# B(S) - B(S \ {i}) against u0 is identically zero on any round that fails to refresh
# the record, so on a mature task the makespan part of the reward never fires and the
# policy is trained only to finish.  The specified second term is "feasible vs not",
# which cannot separate two finished schedules either.
#
# This arm keeps the marginal term exactly as specified and replaces only the second
# term: instead of f_i - mean(f_{j != i}) it uses u_i - mean(u_{j != i}), where u is
# the same bounded utility (0 for a failure).  That keeps the finish signal, restores
# the ordering between finished schedules, and still divides by nothing.
#
# It runs after the current sweep so the card is not oversubscribed.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/kyle/anaconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TASKS="Chen2011Big_11112 ChenFig6_444 ChenFig5_77"
common="--arms tree --rounds 6 --candidates 8 --max-candidates 8 --max-total 48 \
        --control fixed --temperature 0.9"

while pgrep -f "run_proposal_sweep.sh" > /dev/null; do sleep 20; done
echo "=== previous sweep finished, starting utility-credit arm"

for s in 0 1 2; do
  for t in $TASKS; do
    out="runs/lab/p_util_${t}_s${s}"
    if [ -f "${out}/rounds_tree_s0.json" ]; then echo "skip $out"; continue; fi
    echo "=== start util $t s$s"
    $PY tools/lab_rounds.py $common --instances "$t" --seed "$s" \
        --inloop-grpo --inloop-lr 2e-4 --inloop-epochs 1 --inloop-credit2 utility \
        --out "$out" > "${out}.log" 2>&1 &
    while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  done
done
wait
echo "=== utility arm complete"
