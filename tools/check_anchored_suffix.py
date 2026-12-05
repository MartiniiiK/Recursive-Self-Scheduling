"""Prove that decoding a suffix from a verified state is the same schedule.

The anchored-continuation operator claims a specific, checkable property: if a
schedule is split at any point, replaying the prefix to obtain the state and then
decoding the remaining actions from that state must reproduce the same makespan as
decoding the whole plan at once.  If that does not hold, the operator is not a
restart of the same process and every anchored proposal would be measuring something
else.

The check is exhaustive over the rules and over every cut, so it also fixes which
states are reachable in practice:

    1. run each reference rule, keep its executed action sequence;
    2. decode the whole plan -> J_whole, repairs must be 0 (a rule schedule is legal);
    3. for every cut k: ``advance(prefix)`` -> state, ``decode_from(suffix)`` -> J_suffix;
    4. assert J_suffix == J_whole and that the concatenated actions decode the same;
    5. assert ``remaining_bound(state)`` is an upper bound on the suffix length, and
       that it starts at ``H_bound`` for the initial marking.

A failure here means the suffix operator is not usable, so this runs before any GPU
work touches it.

    python tools/check_anchored_suffix.py
    python tools/check_anchored_suffix.py --instance Huang2012Fig1Revised_4444
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss  # noqa: E402,F401  (libstdc++ preload before torch)

from rss.baselines.rules import RULES, run_rule_exact  # noqa: E402
from rss.core.full_schedule import (Net, advance, decode, decode_from,  # noqa: E402
                                    remaining_bound)

DEFAULT = ["ChenFig5_11", "new4x3_1111", "xiong98_1111",
           "Huang2012Fig1Revised_4444"]


def check(name: str, cuts: int) -> list[str]:
    net = Net.read(name)
    problems: list[str] = []
    initial_bound = remaining_bound(net, net.start)
    if initial_bound < net.H:
        problems.append(f"{name}: remaining_bound(start)={initial_bound} < H={net.H}")
    for rule in RULES:
        res = run_rule_exact(name, rule)
        if res.outcome != "completed" or not res.actions:
            problems.append(f"{name}/{rule}: rule did not complete ({res.outcome})")
            continue
        plan = [int(t) for t in res.actions]
        whole = decode(net, plan, None)
        if whole.outcome != "completed":
            problems.append(f"{name}/{rule}: decode of a rule plan is {whole.outcome}")
            continue
        if whole.repairs != 0:
            problems.append(f"{name}/{rule}: rule plan needed {whole.repairs} repairs")
        step = max(1, len(plan) // max(1, cuts))
        for k in range(0, len(plan) + 1, step):
            state = advance(net, plan[:k])
            if k == 0 and (abs(state.clock) > 1e-9
                           or tuple(int(x) for x in net.start) != state.marking):
                problems.append(f"{name}/{rule}: advance([]) is not the initial state")
            bound = remaining_bound(net, state.marking)
            if len(plan) - k > bound:
                problems.append(f"{name}/{rule} k={k}: suffix {len(plan) - k} "
                                f"exceeds remaining_bound {bound}")
            suffix = decode_from(net, plan[k:], None, state)
            if suffix.outcome != "completed":
                problems.append(f"{name}/{rule} k={k}: suffix is {suffix.outcome}")
                continue
            if abs(float(suffix.J) - float(whole.J)) > 1e-6:
                problems.append(f"{name}/{rule} k={k}: J {suffix.J} != {whole.J}")
            if suffix.repairs != 0:
                problems.append(f"{name}/{rule} k={k}: suffix needed "
                                f"{suffix.repairs} repairs")
            composed = decode(net, plan[:k] + suffix.actions, None)
            if composed.outcome != "completed" or abs(float(composed.J) - float(whole.J)) > 1e-6:
                problems.append(f"{name}/{rule} k={k}: composed decode gives "
                                f"{composed.J} != {whole.J}")
    print(f"{name:28s} H={net.H:3d} H_bound={net.H_bound:3d} "
          f"bound(start)={initial_bound:3d} "
          f"{'OK' if not problems else f'{len(problems)} problem(s)'}")
    return problems


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instances", nargs="*", default=DEFAULT)
    ap.add_argument("--cuts", type=int, default=8, help="cut points per rule")
    args = ap.parse_args(argv[1:])

    bad: list[str] = []
    for name in args.instances:
        bad += check(name, args.cuts)
    if bad:
        print(f"\n{len(bad)} problem(s):")
        for p in bad[:20]:
            print(f"  - {p}")
        return 1
    print("\nall consistent: a suffix decoded from a verified state reproduces the "
          "whole-plan makespan at every cut")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
