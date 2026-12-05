"""Where does the makespan get decided: the prefix or the suffix?

The question this answers
------------------------
A proposal is a full firing sequence, and the measured complaint is that the policy
is far from competitive while insertions are rare, so the loss has to come from the
*order*.  Before spending a training run on "generate only the suffix after a
verified prefix", it is worth knowing whether a prefix fixes the outcome.  If it
does, suffix generation is the right operator and the cut has to be early; if it
does not, editing the tail is pointless and the whole plan has to be regenerated.

The probe
---------
Take the action sequences of the five reference dispatching rules.  All of them are
legal, complete, and cheap.  For an ordered pair ``(a, b)`` and a cut ``k``, build

    plan = a[:k] + b[k:]

and decode it with the production decoder.  Decoding is the honest map from a plan
to a schedule: the decoder fires until the goal, so a plan that disagrees with the
state still yields a complete candidate.  Sweeping ``k`` gives a curve ``J(k)``.

Three hypotheses, one sweep
---------------------------
H1 *the prefix decides.*  ``J(k)`` stays near the two endpoints for every ``k`` and
   every pair, so the only way to change the outcome is to change an early decision
   and a tail edit cannot recover it.
H2 *the suffix has leverage.*  Some ``k`` yields a plan clearly better than both
   endpoints, so a prefix of one rule and a suffix of another is a real operator.
H3 *recombination is capped.*  No hybrid beats the best single rule.  That is what
   the earlier composition measurement (ceiling gap 0) predicts, and it would mean
   rule material cannot be recombined into new records -- only new orderings of the
   same material.

Whatever the outcome, the sweep also produces a free baseline: the best hybrid plan
over rules is a legal schedule with no model call at all, and any learned method has
to beat it.

    python tools/probe_prefix_sensitivity.py --instance Huang2012Fig1Revised_4444
    python tools/probe_prefix_sensitivity.py --instance new4x3_1111 --step 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss  # noqa: E402,F401  (libstdc++ preload before torch)

from rss.baselines.rules import RULES, run_rule_exact  # noqa: E402
from rss.core.full_schedule import Net, decode  # noqa: E402


def rule_plans(name: str, rules: list[str]) -> dict[str, dict]:
    """The action sequence each reference rule actually executes.

    The rules come from ``rss.baselines.rules``, not from the dispatch programs in
    ``rss.core.agent``: those are two different implementations, and only this one
    produces the PDR row of the paper's table.  Using the other one gave 3002 for
    LRPT on Huang 4444 against the 1325 the table reports for LPT, which would have
    made every anchor comparison in this probe meaningless.
    """
    out = {}
    for rule in rules:
        res = run_rule_exact(name, rule)
        out[rule] = {"plan": [int(t) for t in res.actions],
                     "makespan": res.makespan, "outcome": res.outcome}
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", default="Huang2012Fig1Revised_4444")
    ap.add_argument("--rules", nargs="*", default=None,
                    help=f"default: {RULES}")
    ap.add_argument("--step", type=int, default=0,
                    help="cut granularity (default: max(1, H // 16))")
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv[1:])

    rules = [r.upper() for r in (args.rules or list(RULES))]
    net = Net.read(args.instance)
    plans = rule_plans(args.instance, rules)

    print(f"instance {net.name}  H={net.H}  H_bound={net.H_bound}  "
          f"flexible={net.flexible}")
    print(f"\n{'rule':6s} {'len':>4s} {'makespan':>9s} {'decode':>7s} {'repairs':>7s}")
    base: dict[str, float] = {}
    for rule in rules:
        rec = plans[rule]
        dec = decode(net, rec["plan"], None)
        base[rule] = float(dec.J) if dec.J is not None else float("inf")
        print(f"{rule:6s} {len(rec['plan']):4d} "
              f"{(rec['makespan'] if rec['makespan'] is not None else float('nan')):9.1f} "
              f"{(dec.J if dec.J is not None else float('nan')):7.1f} "
              f"{dec.repairs:7d}")
        if rec["makespan"] is not None and dec.J is not None \
                and abs(rec["makespan"] - dec.J) > 1e-6:
            print(f"  ! decode disagrees with the rollout on {rule}: "
                  f"{dec.J} vs {rec['makespan']}")

    lengths = {r: len(plans[r]["plan"]) for r in rules}
    cut_max = max(lengths.values())
    step = args.step or max(1, cut_max // 16)
    cuts = sorted(set(list(range(0, cut_max + 1, step)) + [cut_max]))

    rows = []
    for a in rules:
        for b in rules:
            pa, pb = plans[a]["plan"], plans[b]["plan"]
            for k in cuts:
                if k > len(pa):
                    continue
                head = pa[:k]
                tail = pb[min(k, len(pb)):]
                plan = head + tail
                dec = decode(net, plan, None)
                j = dec.J if dec.J is not None else None
                rows.append({"a": a, "b": b, "k": int(k), "J": (None if j is None else float(j)),
                             "repairs": int(dec.repairs), "steps": int(len(dec.actions))})

    print(f"\n{'cut k':>5s} {'best J':>8s} {'pair':>12s} {'repairs':>7s}  "
          f"(median over pairs)")
    best_by_cut: dict[int, dict] = {}
    for k in cuts:
        at_k = [r for r in rows if r["k"] == k and r["J"] is not None]
        if not at_k:
            continue
        best = min(at_k, key=lambda r: r["J"])
        best_by_cut[k] = best
        vals = sorted(r["J"] for r in at_k)
        med = vals[len(vals) // 2]
        print(f"{k:5d} {best['J']:8.1f} {best['a'] + '->' + best['b']:>12s} "
              f"{best['repairs']:7d}  {med:8.1f}")

    best_rule = min(base, key=base.get)
    overall = min((r for r in rows if r["J"] is not None), key=lambda r: r["J"])
    print(f"\nbest single rule : {best_rule} {base[best_rule]:.1f} "
          f"(len {lengths[best_rule]})")
    print(f"best hybrid      : {overall['a']}[:{overall['k']}] + "
          f"{overall['b']}[{overall['k']}:] = {overall['J']:.1f} "
          f"(repairs {overall['repairs']})")

    # How much of the outcome the prefix already fixes: at a cut, how wide is the
    # spread over completions, relative to the spread at cut 0?
    spread = {}
    for k in cuts:
        vals = [r["J"] for r in rows if r["k"] == k and r["J"] is not None]
        if vals:
            spread[k] = (max(vals) - min(vals), min(vals), max(vals))
    if 0 in spread:
        base_spread = spread[0][0]
        print(f"\nprefix leverage (spread over completions, cut 0 spread = "
              f"{base_spread:.1f}):")
        for k in cuts:
            if k in spread:
                s, lo, hi = spread[k]
                print(f"  k={k:4d}  spread {s:7.1f}  range [{lo:.0f}, {hi:.0f}]")

    verdict = ("H2: the suffix has leverage" if overall["J"] < base[best_rule] - 1e-9
               else "H3: no hybrid beats the best single rule")
    print(f"\n{verdict}")
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"instance": net.name, "H": int(net.H), "rules": base,
             "lengths": lengths, "rows": rows,
             "best_rule": best_rule, "best_hybrid": overall, "verdict": verdict},
            indent=1), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
