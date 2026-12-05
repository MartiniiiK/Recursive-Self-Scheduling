#!/bin/bash
# 48-round production run on the xiong98 lot-size family (2,2,2,2) (3,3,3,3) (4,4,4,4).
#
# Same protocol as tools/fleet_2026_12_04_main.sh, which is the validated
# production run: tree replay, intention on, one on-policy gradient per 8-round
# block with a post-step forward-KL gate at 0.03 nats/token, real bootstrap SFT
# (384 pool -> dedupe -> faster half, 3 epochs), seed 1.
#
# (1,1,1,1) and (2,2,2,2) were already run with this exact protocol in the
# 2026-12-04 campaign (runs/fleet_2026_12_04/main/xiong98_1111, xiong98_2222),
# so only the two new lot sizes are launched here.  The index cap must exceed the
# true reachable-marking count or the shielding guarantee is void; the counts
# measured by tools/index_size.py are 4,032,000 for (3,3,3,3) and ~4e7 for
# (4,4,4,4).
set -u

cd /home/kyle/RSS || exit 1
PY=/home/kyle/anaconda3/bin/python
MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
CKPT=runs/multi5/Chen2011Big_11112/sft.pt
OUT=runs/fleet_2026_12_05_xiong98
MASTER=$OUT/fleet.log
mkdir -p "$OUT"

say() { echo "[prod] $(date -Is) $*" | tee -a "$MASTER"; }

run() {                       # run <instance> <index-cap>
    local inst=$1 cap=$2
    local dir=$OUT/$inst
    local log=$OUT/$inst.log
    if grep -q '^\[rss\] done:' "$log" 2>/dev/null; then
        say "skip $inst (already finished)"
        return 0
    fi
    say "start $inst cap=$cap"
    mkdir -p "$dir"
    "$PY" rss/cli/run_rss.py \
        --instance "$inst" --out "$dir" \
        --model "$MODEL" --init-ckpt "$CKPT" \
        --seed 1 --rounds 48 --slots 16 \
        --replay tree --intention on \
        --update-mode pg --target-kl 0.03 --lr 5e-5 --max-shrinks 2 \
        --bootstrap-pool 384 --bootstrap-keep 48 --bootstrap-epochs 3 \
        --index-cap "$cap" >>"$log" 2>&1
    say "end   $inst rc=$?"
}

run xiong98_3333 20000000
run xiong98_4444 60000000

say "ALL DONE"
