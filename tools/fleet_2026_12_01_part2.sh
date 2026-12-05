#!/bin/bash
# Second wave of the 2026-12-01 fleet: Chen2011Big_22222, which the first wave
# skips because its marking graph is 12,234,789 states -- six times the default
# 2M cap of build_index.  Measured with tools/index_size.py: 386 s and a peak
# RSS of about 42 GB, so it is runnable on this machine but must not overlap
# with another memory-heavy job.
#
# This script waits for the first wave to write "ALL DONE" into its master log,
# then runs the instance with --index-cap 20000000.  Everything else is the same
# protocol: seed 1, 48 rounds, 16 slots, kl 0.02.
set -u

cd /home/kyle/RSS || exit 1
PY=/home/kyle/anaconda3/bin/python
MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
CKPT=runs/multi5/Chen2011Big_11112/sft.pt
OUT=runs/fleet_2026_12_01
REPLAY=${REPLAY:-routes}
INTENTION=${INTENTION:-off}
ARM_TAG=""
[ "$REPLAY" != "routes" ] && ARM_TAG="__$REPLAY"
[ "$INTENTION" != "off" ] && ARM_TAG="${ARM_TAG}__intention_$INTENTION"
MASTER=$OUT/fleet.log

say() { echo "[fleet2] $(date -Is) $*" | tee -a "$MASTER"; }

say "waiting for the first wave to finish"
while ! grep -q 'ALL DONE' "$MASTER" 2>/dev/null; do
    sleep 60
done
say "first wave finished, starting Chen2011Big_22222 replay=$REPLAY"

inst=Chen2011Big_22222
dir=$OUT/${inst}${ARM_TAG}
log=$OUT/${inst}${ARM_TAG}.log
mkdir -p "$dir"
"$PY" rss/cli/run_rss.py \
    --instance "$inst" --out "$dir" \
    --model "$MODEL" --init-ckpt "$CKPT" \
    --seed 1 --rounds 48 --slots 16 --replay "$REPLAY" \
    --intention "$INTENTION" \
    --index-cap 20000000 >>"$log" 2>&1
say "end   $inst$ARM_TAG rc=$?"
say "ALL DONE (wave 2)"
