#!/bin/bash
# Train PPO and DQN on every RSS instance, 5000 episodes each, 40 jobs.
#
# The two algorithms share the episode loop, the features, the network and the
# reward; only the update rule differs (tools/train_rl_state.py --algo).  One process
# per (instance, algorithm): a per-instance agent is what the paper's table
# needs, and it also makes "episodes to reach the reported makespan" comparable
# with RSS's "proposals to reach it".
#
# Runs are single-threaded on purpose: the simulator, not the network, is the
# bottleneck, so throughput comes from running many instances at once rather
# than from more threads inside one run.  The GPU is benchmarked separately.
set -u

cd /home/kyle/RSS || exit 1
PY=/home/kyle/anaconda3/bin/python
OUT=runs/rl_state_20k
LOG=$OUT/fleet.log
PARALLEL=${PARALLEL:-16}
EPISODES=${EPISODES:-20000}
mkdir -p "$OUT"

INSTANCES=(
    ChenFig5_11 ChenFig5_22 ChenFig5_33 ChenFig5_44 ChenFig5_55
    ChenFig6_111 ChenFig6_222 ChenFig6_333 ChenFig6_444
    Chen2011Big_11112 Chen2011Big_22222
    new4x3_1111 new4x3_2111 new4x3_2211 new4x3_2221 new4x3_2222
    xiong98_1111 xiong98_1212 xiong98_2121 xiong98_2222
)

say() { echo "[rl20k] $(date -Is) $*" | tee -a "$LOG"; }

run_one() {                       # run_one <instance> <algo>
    local inst=$1 algo=$2
    local dir=$OUT/$inst/$algo
    if [ -f "$dir/summary.json" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "[rl20k] skip $inst/$algo (done)"
        return 0
    fi
    mkdir -p "$dir"
    timeout 10800 "$PY" tools/train_rl_state.py \
        --instance "$inst" --algo "$algo" \
        --episodes "$EPISODES" --episodes-per-iter 200 --warmup 64 --reward raw \
        --seed 0 --device cpu --threads 1 --eval-greedy 4 \
        --out "$dir" >"$OUT/$inst/$algo.log" 2>&1
    echo "[rl20k] $(date -Is) $inst/$algo rc=$?"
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
