#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash tools/start_experiment_handoff.sh EXISTING_HUANG_RUN [WORK_DIR]" >&2
  exit 2
fi
huang_run=$(realpath "$1")
work=$(realpath -m "${2:-runs/target_handoff}")
case "$work/" in "$huang_run/"*) echo "Choose a work directory outside the existing Huang run" >&2; exit 2;; esac
cd "$(dirname "$0")/.."
export RSS_PN_ROOT="${RSS_PN_ROOT:-/home/kyle/PN_SPIRAL_ext/PN_SPIRAL}"
export RSS_MODEL="${RSS_MODEL:-/home/kyle/models/Qwen3-4B-Instruct-2507}"
export RSS_GITHUB="${RSS_GITHUB:-$HOME/RSS_github}"
# These restrictions apply only to computation. Publishing runs in a separate process.
export GIT_ALLOW_PROTOCOL=file GIT_NO_LAZY_FETCH=1 GIT_TERMINAL_PROMPT=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline
exec python -u tools/experiment_handoff.py --huang-run "$huang_run" --work "$work"
