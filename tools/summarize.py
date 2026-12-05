"""Summarise a completed run of the round loop into one comparison table.

Two metrics are reported together on purpose.  ``success`` is the fraction of
sampling attempts that reach the goal marking, and it is the honest measure of
coverage.  ``best_of_k`` is reported per instance rather than averaged, because
its average *rises* when a previously unsolvable instance starts being solved:
that instance contributes a large makespan where before it contributed nothing.
Averaging hides exactly the improvement that matters.
"""

from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict


def load_runs(root: str):
    out = {}
    for path in sorted(glob.glob(os.path.join(root, "*", "history.json"))):
        arm = os.path.basename(os.path.dirname(path))
        with open(path) as fh:
            out[arm] = json.load(fh)
    return out


def main(root="runs/full"):
    runs = load_runs(root)
    if not runs:
        print(f"no history.json under {root}")
        return

    print("=" * 78)
    print("Coverage and cost per round")
    print("=" * 78)
    print(f"{'arm':22s} {'rnd':>3s} {'succ':>6s} {'solved':>6s} "
          f"{'agentSucc':>9s} {'lib':>5s} {'calls':>6s}")
    for arm, hist in runs.items():
        for rec in hist:
            ag = rec.get("agent") or {}
            print(f"{arm:22s} {rec['round']:3d} "
                  f"{rec['eval_pre']['success_rate']:6.3f} "
                  f"{rec['eval_pre']['solved']:6d} "
                  f"{ag.get('succ') if ag else float('nan'):9.3f} "
                  f"{rec['library']['total']:5d} "
                  f"{ag.get('llm_calls', 0):6d}")
        print("-" * 78)

    print("\n" + "=" * 78)
    print("Per-instance best-of-8 makespan (held-out)")
    print("=" * 78)
    insts = sorted({i for h in runs.values() for rec in h
                    for i in rec["eval_pre_detail"]})
    header = f"{'instance':26s}" + "".join(f"{a.split('_')[0]:>10s}" for a in runs)
    print(header)
    for i in insts:
        row = f"{i:26s}"
        for arm in runs:
            vals = [rec["eval_pre_detail"][i]["best_of_k"] for rec in runs[arm]
                    if i in rec["eval_pre_detail"]]
            got = [v for v in vals if v is not None]
            row += f"{(min(got) if got else 0):10.0f}" if got else f"{'--':>10s}"
        print(row)

    print("\n" + "=" * 78)
    print("Edit operator: how many positions the Agent changed, and whether it helped")
    print("=" * 78)
    for arm, hist in runs.items():
        tot_n = tot_imp = 0
        props, gained, calls = [], [], 0
        for rec in hist:
            e = rec.get("edit")
            if not e:
                continue
            tot_n += e["n"]
            tot_imp += e["improved"]
            props.append(e["proposed_mean"])
            if e.get("mean_gain"):
                gained.append(e["mean_gain"])
            calls += e["calls"]
        if not tot_n:
            print(f"{arm:22s} no edit rounds")
            continue
        print(f"{arm:22s} pairs={tot_n:4d} improved={tot_imp:4d} "
              f"({tot_imp / tot_n:5.1%}) mean_edits={sum(props) / len(props):5.2f} "
              f"mean_gain={sum(gained) / len(gained) if gained else 0:6.2f} "
              f"calls={calls}")

    print("\n" + "=" * 78)
    print("Efficiency: makespan reduction per 1000 Agent calls (held-out, best-of-8)")
    print("=" * 78)
    for arm, hist in runs.items():
        first = hist[0]["eval_pre_detail"]
        last = hist[-1]["eval_pre_detail"]
        calls = sum((rec.get("agent") or {}).get("llm_calls", 0) for rec in hist)
        drops, base = 0.0, 0.0
        for i in first:
            a, b = first[i]["best_of_k"], last[i]["best_of_k"]
            if a is not None and b is not None:
                drops += max(0.0, a - b)
                base += a
        per_k = (drops / calls * 1000) if calls else 0.0
        print(f"{arm:22s} calls={calls:6d} total_drop={drops:7.1f} "
              f"relative={(drops / base if base else 0):6.1%} "
              f"drop_per_1k_calls={per_k:6.2f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/full")
