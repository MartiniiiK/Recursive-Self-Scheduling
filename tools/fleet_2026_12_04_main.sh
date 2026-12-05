#!/bin/bash
# Full 48-round production run over the paper's instance set, with the new4x3 family
# replaced by (1,1,1,1) (2,2,2,2) (3,3,3,3) (4,4,4,4).
#
# Protocol is the one the production run validated: tree replay, intention on, one
# on-policy gradient per block with a post-step forward-KL gate at 0.03 nats/token, real
# bootstrap SFT (384 pool -> dedupe by realised order -> faster half, 3 epochs).
#
# new4x3 runs first because those are the rows the table changes.  The lot-size variants
# have very different reachable-marking counts (1,696 / 157,360 / 4,032,000 / tens of
# millions), so the index cap is set per instance; a truncated enumeration would void the
# shielding guarantee, so the cap must exceed the true count.
set -u

cd /home/kyle/RSS || exit 1
PY=/home/kyle/anaconda3/bin/python
MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
CKPT=runs/multi5/Chen2011Big_11112/sft.pt
OUT=runs/fleet_2026_12_04/main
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

# --- the rows the table changes: lot-size family, smallest first
run new4x3_1111 2000000
run new4x3_2222 20000000
run new4x3_3333 20000000
run new4x3_4444 60000000

# --- the rest of the paper's instance set, unchanged
for i in ChenFig5_11 ChenFig5_22 ChenFig5_33 ChenFig5_44 ChenFig5_55; do run "$i" 2000000; done
for i in ChenFig6_111 ChenFig6_222 ChenFig6_333 ChenFig6_444; do run "$i" 2000000; done
for i in xiong98_1111 xiong98_1212 xiong98_2121 xiong98_2222; do run "$i" 2000000; done
run Chen2011Big_11112 2000000
run Chen2011Big_22222 20000000

say "ALL DONE"
