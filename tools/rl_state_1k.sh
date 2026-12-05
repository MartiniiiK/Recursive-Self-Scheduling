#!/bin/bash
# Train PPO and DQN on every RSS instance for 1000 episodes, 40 jobs.
#
# Same observation S = (M, R), same reward (per-step -tau with the reference
# terminal terms, x0.01), same network and learning rates as
# tools/rl_state_20k.sh; only the episode budget changes.  The per-iteration
# batch is reduced from 200 to 50 so that 1000 episodes still give 20 PPO
# updates and 20 DQN update rounds instead of 5, which is what makes the
# short-budget number comparable rather than merely truncated.
#
# Every run writes runs/rl_state_1k/<instance>/<algo>/summary.json with the
# terminal-window mean / min / max / valid count and the full timing split;
# tools/rl_state_csv.py turns those into runs/rl_state_1k/results.csv, which this
# script writes automatically when the sweep ends.
set -u

cd /home/kyle/RSS || exit 1
PY=/home/kyle/anaconda3/bin/python
OUT=runs/rl_state_1k
LOG=$OUT/fleet.log
PARALLEL=${PARALLEL:-16}
EPISODES=${EPISODES:-1000}
EPI_PER_ITER=${EPI_PER_ITER:-50}
WARMUP=${WARMUP:-16}
mkdir -p "$OUT"

INSTANCES=(
    ChenFig5_11 ChenFig5_22 ChenFig5_33 ChenFig5_44 ChenFig5_55
    ChenFig6_111 ChenFig6_222 ChenFig6_333 ChenFig6_444
    Chen2011Big_11112 Chen2011Big_22222
    new4x3_1111 new4x3_2111 new4x3_2211 new4x3_2221 new4x3_2222
    xiong98_1111 xiong98_1212 xiong98_2121 xiong98_2222
)

say() { echo "[rl1k] $(date -Is) $*" | tee -a "$LOG"; }

run_one() {                       # run_one <instance> <algo>
    local inst=$1 algo=$2
    local dir=$OUT/$inst/$algo
    if [ -f "$dir/summary.json" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "[rl1k] skip $inst/$algo (done)"
        return 0
    fi
    mkdir -p "$dir"
    timeout 3600 "$PY" tools/train_rl_state.py \
        --instance "$inst" --algo "$algo" \
        --episodes "$EPISODES" --episodes-per-iter "$EPI_PER_ITER" \
        --warmup "$WARMUP" --reward raw \
        --seed 0 --device cpu --threads 1 --eval-greedy 4 \
        --out "$dir" >"$OUT/$inst/$algo.log" 2>&1
    echo "[rl1k] $(date -Is) $inst/$algo rc=$?"
}

say "start: ${#INSTANCES[@]} instances x 2 algorithms, $EPISODES episodes, parallel=$PARALLEL"

for inst in "${INSTANCES[@]}"; do
    for algo in ppo dqn; do
        while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do
            wait -n 2>/dev/null || sleep 2
        done
        run_one "$inst" "$algo" &
    done
done
wait
say "writing $OUT/results.csv"
"$PY" tools/rl_state_csv.py --root "$OUT" --tex >>"$LOG" 2>&1 || true
say "ALL DONE"
