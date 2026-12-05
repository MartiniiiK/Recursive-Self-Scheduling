#!/usr/bin/env bash
# Three tasks, one process at a time.
#
# The base model is 4B but the rollout batch is 64 episodes deep, and two
# concurrent processes sit around 11.8 GiB each on a 24 GiB card -- a third one
# OOMs.  So this loop is deliberately serial: task n+1 starts only after task n
# has written rounds.json.
#
# One random seed per task, drawn here and echoed, so the launch can be replayed
# with --seed.  No multi-seed runs.
set -u
cd "$(dirname "$0")/.." || exit 1

PY=/home/kyle/anaconda3/bin/python
MODEL=${MODEL:-/home/kyle/models/Qwen3-4B-Instruct-2507}
INIT=${INIT:-runs/lm_v2/sft.pt}
SEEDLIB=${SEEDLIB:-runs/full/seed_library.json}
OUT_ROOT=${OUT_ROOT:-runs/trajectory_rsi}
ROUNDS=${ROUNDS:-6}
EPS=${EPS:-256}
GROUP=${GROUP:-32}
BATCH=${BATCH:-64}
TEMP=${TEMP:-0.9}
EPSILON=${EPSILON:-0.10}
EPOCHS=${EPOCHS:-1}

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f /home/kyle/anaconda3/lib/libstdc++.so.6 ] && \
  export LD_PRELOAD=/home/kyle/anaconda3/lib/libstdc++.so.6
mkdir -p "${OUT_ROOT}/logs"

for t in Chen2011Big_11112 ChenFig6_444 ChenFig5_77; do
  out="${OUT_ROOT}/${t}"
  if [ -f "${out}/rounds.json" ]; then
    echo "=== skip ${t}: ${out}/rounds.json already exists"
    continue
  fi
  seed=$(( (RANDOM * 32768 + RANDOM) % 100000 ))
  echo "=== ${t} seed=${seed} rounds=${ROUNDS} episodes=${EPS} group=${GROUP} batch=${BATCH}"
  "${PY}" tools/lab_trajectory.py \
      --instance "${t}" \
      --model "${MODEL}" --init-ckpt "${INIT}" --seed-lib "${SEEDLIB}" \
      --rounds "${ROUNDS}" --episodes-per-round "${EPS}" \
      --group-size "${GROUP}" --rollout-batch "${BATCH}" \
      --temperature "${TEMP}" --explore-epsilon "${EPSILON}" \
      --grpo-epochs "${EPOCHS}" --seed "${seed}" \
      --out "${out}" \
      > "${OUT_ROOT}/logs/${t}.log" 2>&1
  status=$?
  echo "=== ${t} exit=${status}"
  tail -n 6 "${OUT_ROOT}/logs/${t}.log" | sed 's/^/    /'
done
echo "=== trajectory trio complete"
