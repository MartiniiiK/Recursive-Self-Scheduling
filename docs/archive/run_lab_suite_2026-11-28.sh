#!/usr/bin/env bash
# The 2026-11-28 experiment suite.
#
# One RTX 4090 (24 GB), shared with whatever else is on the box.  Every GPU job
# waits for ~9.5 GB of free memory and holds a single slot lock, so two 4B models
# can never be loaded at once and OOM the card.  Sequential rather than parallel
# is a hardware constraint here, not a scheduling preference: 2 x 10 GB of
# weights plus other work does not fit in 24 GB.
#
#   nohup bash run_lab_suite.sh > runs/lab/suite.log 2>&1 &
#
# Results land in runs/lab/.  Each run writes its own .log, train_log.jsonl,
# result JSON and report.md.
set -u

cd /home/kyle/RSS
PY=/home/kyle/anaconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
mkdir -p runs/lab

INST="Chen2011Big_11112 Chen2011Big_33333 ChenFig6_444 new4x3_2222"
SEEDS="${SEEDS:-0 1 2}"
AB_ITERS="${AB_ITERS:-2}"
AB_INST="${AB_INST:-4}"
AB_GROUP="${AB_GROUP:-4}"
AB_EVAL="${AB_EVAL:-2}"
RD_ROUNDS="${RD_ROUNDS:-6}"
RD_CAND="${RD_CAND:-4}"

stamp() { date '+%F %T'; }

gpu_free() {
  nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits \
    | awk -F', ' '{print $1-$2}'
}

wait_for_gpu() {
  local need=${1:-9500}
  while [ "$(gpu_free)" -lt "$need" ]; do sleep 20; done
}

# one slot for every GPU job in this suite
exec 9> runs/lab/gpu_slot.lock

run_gpu() {           # run_gpu <logfile> <command...>
  local log=$1; shift
  wait_for_gpu 9500
  flock -x 9
  "$@" > "$log" 2>&1
  local rc=$?
  flock -u 9
  return $rc
}

# ------------------------------------------------------------------ offline A*
# A* is an offline diagnostic only: it is never run by the suite, never shown to
# the agent, and never used as a stop rule.  Run tools/lab_astar.py separately
# when a report needs a "how much room is left" reference.

# --------------------------------------------------- 1. round-level arms
for s in $SEEDS; do
  if [ -f "runs/lab/rounds_s$s/rounds_tree_s$s.json" ]; then
    echo "[$(stamp)] skip rounds seed $s (done)"
    continue
  fi
  echo "[$(stamp)] rounds seed $s start"
  run_gpu "runs/lab/rounds_s$s.log" $PY tools/lab_rounds.py \
      --arms none,frozen,tree --instances $INST --rounds "$RD_ROUNDS" \
      --candidates "$RD_CAND" --full 2 --seed "$s" --out "runs/lab/rounds_s$s"
  echo "[$(stamp)] rounds seed $s done (exit $?)"
done

# --------------------------------------------------- 2. mechanism ablations
for s in $SEEDS; do
  for spec in h1:epochs1 h1:epochs4 h2:temp0.9 h2:temp1.3 h3:broadcast h3:branch; do
    axis=${spec%%:*}
    variant=${spec##*:}
    out="runs/lab/ab_${axis}_${variant}_s${s}"
    if [ -f "$out/result.json" ]; then
      echo "[$(stamp)] skip $out (done)"
      continue
    fi
    echo "[$(stamp)] ablation $axis/$variant seed $s start"
    run_gpu "runs/lab/ab_${axis}_${variant}_s${s}.log" \
      $PY tools/lab_ablation.py --axis "$axis" --variant "$variant" --seed "$s" \
        --iters "$AB_ITERS" --instances-per-iter "$AB_INST" --group "$AB_GROUP" \
        --eval-k "$AB_EVAL" --branch-states 6 --eval-every 2 \
        --evidence none --out "$out"
    echo "[$(stamp)] ablation $axis/$variant seed $s done (exit $?)"
  done
done
echo "[$(stamp)] suite complete"
