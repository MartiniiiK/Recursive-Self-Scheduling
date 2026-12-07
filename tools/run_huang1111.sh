#!/usr/bin/env bash
# Run from the RSS-V2 checkout on the 4090. Optional argument: fresh output directory.
set -euo pipefail
cd "$(dirname "$0")/.."
export RSS_PN_ROOT="${RSS_PN_ROOT:-/home/kyle/PN_SPIRAL_ext/PN_SPIRAL}"
model=${RSS_MODEL:-/home/kyle/models/Qwen3-4B-Instruct-2507}
out=${1:-runs/huang1111_coordination_s1}
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"
# The CLI requires an empty output directory at startup. Preserve logs even on failure.
log=$(mktemp "${out}.log.XXXXXX")
trap 'mv -- "$log" "$out/terminal.log"' EXIT
python -u -m rss --search-policy evolve --instance Huang2012Fig1Revised_1111 \
    --index-mode none --model "$model" --rounds 48 --slots 16 --seed 1 \
    --update-every 1 --sample-batch 4 --micro-batch 4 \
    --checkpoint-every 8 --save-final-adapter --out "$out" 2>&1 | tee "$log"
