#!/bin/bash
# Fleet run of the RSS loop (agent_proposal/v2.2) over the requested instance list.
#
# One run per instance, strictly serial (the 4090 cannot hold two 4B policies at
# once).  The protocol is identical for every instance: seed 1, 48 rounds, 16
# slots, bootstrap pool 384 / keep 48 / 3 SFT epochs, kl_mode sample_corrected,
# and the SFT adapter trained on Chen2011Big_11112 as the frozen anchor.
#
# Besides the main arm (--kl 0.02, the published value) three instances are also
# run with --kl 0.005.  Reason for the second arm: in the archived run02 the KL
# term contributed a gradient norm of ~21 against the policy term's ~1.9 at
# round 16 (beta * KL = 0.02 * 74 = 1.48 versus pg = 0.017), and the gradient is
# clipped to 1.0, so at the published beta the update direction is ~99% KL
# ascent back towards the anchor.  The 0.005 arm keeps the anchor while leaving
# the policy term in charge of the direction.
#
# Replay ablation: the default arm is --replay routes (the mechanism that produced
# the published numbers).  ``REPLAY=tree ./tools/fleet_2026_12_01.sh`` runs the same
# protocol with the addressable prefix-tree retrieval and model-chosen suffix reuse,
# and ``REPLAY=none`` runs it with no history at all.  Nothing else changes, so the
# three arms are comparable; a non-default arm writes to <instance>__<arm> so the
# default outputs are never touched.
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
mkdir -p "$OUT"

say() { echo "[fleet] $(date -Is) $*" | tee -a "$MASTER"; }

run() {                       # run <instance> <tag> [extra args...]
    local inst=$1 tag=$2; shift 2
    local dir=$OUT/${inst}${tag}${ARM_TAG}
    local log=$OUT/${inst}${tag}${ARM_TAG}.log
    if grep -q '^\[rss\] done:' "$log" 2>/dev/null; then
        say "skip $inst$tag$ARM_TAG (already finished)"
        return 0
    fi
    say "start $inst$tag$ARM_TAG args=$* replay=$REPLAY intention=$INTENTION"
    mkdir -p "$dir"
    "$PY" rss/cli/run_rss.py \
        --instance "$inst" --out "$dir" \
        --model "$MODEL" --init-ckpt "$CKPT" \
        --seed 1 --rounds 48 --slots 16 --replay "$REPLAY" \
        --intention "$INTENTION" "$@" >>"$log" 2>&1
    local rc=$?
    say "end   $inst$tag$ARM_TAG rc=$rc"
    return $rc
}

# ---------------------------------------------------------------- main arm
MAIN=(
    ChenFig5_11 ChenFig5_22 ChenFig5_33 ChenFig5_44 ChenFig5_55
    ChenFig6_111 ChenFig6_222 ChenFig6_333 ChenFig6_444
    new4x3_1111 new4x3_2111 new4x3_2211 new4x3_2221 new4x3_2222
    xiong98_1111 xiong98_1212 xiong98_2121 xiong98_2222
    Chen2011Big_11112
)
for inst in "${MAIN[@]}"; do
    run "$inst" ""
done

# ------------------------------------------------------- anchor ablation arm
run ChenFig5_11       __kl005 --kl 0.005
run new4x3_2221       __kl005 --kl 0.005
run Chen2011Big_11112 __kl005 --kl 0.005

say "ALL DONE"
