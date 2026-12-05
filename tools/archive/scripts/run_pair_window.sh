#!/usr/bin/env bash
# One paired launch per instance: base arm vs window arm, frozen weights.
#
# Both arms run inside the same process per instance, in this order, with the same
# drawn seed and the same SFT snapshot; each arm loads a fresh adapter, so "the
# only difference is the mechanism" is true rather than assumed.
#
# Concurrency is one instance at a time.  Two concurrent processes each hold about
# 11.8 GiB of the 24 GiB card, and a third one OOMs; the first attempt at this
# sweep lost two instances that way.
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/home/kyle/anaconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
common="--rounds 6 --candidates 8 --max-candidates 8 --max-total 48 \
        --control fixed --temperature 0.9 --pair"
for t in Chen2011Big_11112 ChenFig6_444 ChenFig5_77; do
  out="runs/lab/pair_${t}"
  if compgen -G "${out}/rounds_window_s*.json" > /dev/null; then
    echo "skip $t (done)"
    continue
  fi
  echo "=== start $t"
  $PY tools/lab_rounds.py $common --instances "$t" --out "$out" > "${out}.log" 2>&1
  echo "=== done $t rc=$?"
done
echo "=== pair sweep complete"
grep -h "drawn seed" runs/lab/pair_*.log
