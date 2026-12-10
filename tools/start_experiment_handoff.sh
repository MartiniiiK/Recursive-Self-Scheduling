#!/usr/bin/env bash
# Run in a separate RSS-V2 checkout with the existing simulator and CUDA environment.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: bash tools/start_experiment_handoff.sh EXISTING_HUANG_RUN [WORK_DIR]" >&2
  exit 2
fi
huang_run=$(realpath "$1")
work=$(realpath -m "${2:-runs/target_handoff}")
case "$work/" in "$huang_run/"*) echo "Choose a work directory outside the existing Huang run" >&2; exit 2;; esac
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export RSS_PN_ROOT="${RSS_PN_ROOT:-/home/kyle/PN_SPIRAL_ext/PN_SPIRAL}"
export RSS_MODEL="${RSS_MODEL:-/home/kyle/models/Qwen3-4B-Instruct-2507}"
export P3O_CHECKPOINT="${P3O_CHECKPOINT:-/home/kyle/PNC-GAPPO/Training_result/Models/model_ep5000.pth}"
[[ -f "$P3O_CHECKPOINT" ]] || { echo "Missing archived GAT/gen_pool P3O checkpoint: $P3O_CHECKPOINT" >&2; exit 1; }
deps="$work/deps"
mkdir -p "$deps"

checkout() {
  local url=$1 rev=$2 dest=$3
  if [[ ! -e "$dest" ]]; then
    git init -q "$dest"
    git -C "$dest" fetch -q --depth 1 "$url" "$rev"
    git -C "$dest" checkout -q --detach FETCH_HEAD
  fi
  [[ "$(git -C "$dest" rev-parse HEAD)" == "$rev" ]] || {
    echo "Expected $rev in $dest" >&2
    return 1
  }
}

checkout https://github.com/MartiniiiK/Recursive-Self-Scheduling.git \
  9d5676ce397a6415d4cd59f8b0334a128b565fa6 "$deps/reproduction"
checkout https://github.com/MartiniiiK/PNC-GAPPO.git \
  62f07a092d5821f0b3a52dd3cb993794e537947c "$deps/p3o"
export RACE_REPRO="$deps/reproduction/race_sched_reproduction"
export P3O_ROOT="$deps/p3o"
export RSS_UPSTREAM_DAN="$deps/dan" RSS_UPSTREAM_BENCH="$deps/bench" RSS_UPSTREAM_RACE="$deps/race"
checkout https://github.com/wrqccc/FJSP-DRL.git \
  2cf81b13f5044451e78cf780f8fb3e7eeac054c1 "$RSS_UPSTREAM_DAN"
checkout https://github.com/dsbx7/DynaSchedBench.git \
  08975bf4a0473c5dff9177393bc6743db9ddc946 "$RSS_UPSTREAM_BENCH"
checkout https://github.com/cls1277/RACE-Sched.git \
  e44c3aa92f29d93208c3942d6d704216c1d06e62 "$RSS_UPSTREAM_RACE"
exec python -u tools/experiment_handoff.py --huang-run "$huang_run" --work "$work"
