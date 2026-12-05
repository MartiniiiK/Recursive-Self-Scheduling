#!/bin/bash
# Full 48-round run of the intention arm on the two Chen2011Big instances.
#
# Same protocol as the shipped fleet (seed 1, 48 rounds, 16 slots, bootstrap 384/48/3,
# kl_mode sample_corrected, SFT adapter trained on Chen2011Big_11112), with one change:
# ``--intention on``.  Outputs land in the fleet directory under the arm suffix, so the
# published ``off`` directories are never touched and the two can be compared pair by pair.
#
# Chen2011Big_22222 needs the larger marking-graph cap: the instance has more than two
# million reachable markings, and a truncated enumeration voids the shielding guarantee.
set -u

cd /home/kyle/RSS || exit 1
PY=/home/kyle/anaconda3/bin/python
MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
CKPT=runs/multi5/Chen2011Big_11112/sft.pt
OUT=runs/fleet_2026_12_01
ARM=intention_on
MASTER=$OUT/intention_on.log
mkdir -p "$OUT"

say() { echo "[i2e] $(date -Is) $*" | tee -a "$MASTER"; }

run() {                       # run <instance> <index-cap>
    local inst=$1 cap=$2
    local dir=$OUT/${inst}__${ARM}
    local log=$OUT/${inst}__${ARM}.log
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
        --replay routes --intention on \
        --bootstrap-pool 384 --bootstrap-keep 48 --bootstrap-epochs 3 \
        --index-cap "$cap" >>"$log" 2>&1
    say "end   $inst rc=$?"
}

run Chen2011Big_11112 2000000
run Chen2011Big_22222 20000000
say "ALL DONE"
