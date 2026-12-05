"""A provable lower bound on the makespan of one instance, and its self-check.

Why this exists
---------------
Every table in this repository compares a method against another method, and the
only "optimum" column comes from an exhaustive search that runs out of budget on
most instances.  That leaves no way to say how far a schedule is from *any*
achievable one.  This tool computes a bound that is valid by construction and
therefore cheap to trust:

* **chain bound.**  One lot cannot finish before the sum of the processing times
  of its own operations has elapsed, so the makespan is at least the largest
  per-lot workload.
* **machine bound.**  A resource place holds one token, so the operations that
  need that resource execute one after another; the makespan is at least the
  total processing time booked on the busiest resource.

Both are standard job-shop bounds.  On a timed Petri net the quantities are read
off the net rather than assumed: the processing time of an operation is
``op_time`` at the operation place, and a transition books the resource it
consumes.  Only one thing is assumed, and the tool checks it: that the clock
advance of a firing equals the remaining processing time of the operation place
it consumes, which is what ``PNFeatures._raw`` charges as ``delta``.

The check
---------
A bound that exceeds a *known* optimum is not a bound, it is a bug.  So the tool
compares itself with every instance whose optimum is certified exact in
``runs/paper/table_optimum.md`` and fails loudly on a violation.  That is the
whole reason to trust the numbers it prints for the instances where no optimum is
known.

    python tools/lower_bound.py                       # the default instance list
    python tools/lower_bound.py Huang2012Fig1Revised_4444 new4x3_4444
    python tools/lower_bound.py --all                 # every instance in PNfiles
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss  # noqa: E402,F401  (libstdc++ preload before torch)

import numpy as np  # noqa: E402

from rss.core.features import PNFeatures  # noqa: E402
from rss.core.full_schedule import Net  # noqa: E402
from rss.core.sim import PNF, Sim  # noqa: E402

OPTIMA = ROOT / "runs" / "paper" / "table_optimum.md"


def known_optima(path: Path = OPTIMA) -> dict[str, float]:
    """Instances whose optimum the exhaustive search certified as exact."""
    out: dict[str, float] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3 or cells[1] != "exact":
            continue
        try:
            out[cells[0]] = float(cells[2])
        except ValueError:
            continue
    return out


def instance_names() -> list[str]:
    """Instance names the simulator can actually load.

    ``PNfiles`` also holds the per-variant files ``*_init.txt`` and ``*_matrix.txt``,
    whose stems are not instance names (the loader appends the variant itself), so
    they are filtered out instead of being reported as load errors.
    """
    out = []
    for p in sorted(Path(PNF).glob("*.txt")):
        if p.stem.endswith(("_init", "_matrix")):
            continue
        out.append(p.stem)
    return out


def chain_times(pf: PNFeatures) -> list[float]:
    """Shortest processing time one token still needs, per job place.

    Two decisions here were both forced by a failed self-check.

    *Walk, do not sum.*  Summing the operation places assigned to a job charges a
    shared place to every job that can reach it, and the first version of this tool
    therefore reported 25 for ``ChenFig6_111`` against a certified optimum of 21.

    *Minimum over routes, not maximum.*  ``ChenFig5`` lets the token at place 1
    continue to place 2 (2 time units) or place 3 (4), so a lot can finish either
    way.  A lower bound on the makespan has to take the *fastest* route, because a
    schedule is free to choose it; taking the longest route would claim more time
    than any schedule needs.
    """
    n_t = pf.n_t
    memo: dict[int, float] = {}

    def value(p: int, path: frozenset) -> float:
        if p in memo:
            return memo[p]
        if p in path:
            raise RuntimeError(f"cycle in the job flow at place {p}")
        best = math.inf
        for t in range(n_t):
            if int(pf.lminus[p, t]) <= 0:              # p is not consumed by t
                continue
            nxt = [q for q in pf.post_places[t] if not pf.is_res[q]]
            after = min([value(q, path | {p}) for q in nxt] or [0.0])
            best = min(best, float(pf.op_times[p]) + after)
        memo[p] = 0.0 if best is math.inf else best
        return memo[p]

    return [value(p, frozenset()) for p in range(pf.n_p)]


def machines_of_place(pf: PNFeatures) -> dict[int, set[int]]:
    """For each operation place, the resource a token holds while it is there.

    The machine is acquired by the transition that *produces* the operation place,
    not by the one that consumes it: ``ChenFig5`` t0 takes the resource p17 and
    produces p1, and t1 then takes p1 together with p14 to produce p2 and give p17
    back, so the resource held during p1 is p17 while p14 belongs to p2.
    ``new4x3`` reads the same way (t0 takes p28 and produces p1; t1 gives p28 back
    while taking p2's resource p29).  Reading it off the consuming transition
    instead assigns every operation to the machine of the *next* one, which is how
    this tool first produced 40 for ``ChenFig5_22`` against a certified 35.
    """
    out: dict[int, set[int]] = {}
    for p in range(pf.n_p):
        if pf.op_times[p] <= 0 or pf.is_res[p]:
            continue
        got: set[int] = set()
        for t in range(pf.n_t):
            if int(pf.lplus[p, t]) <= 0:               # t does not produce p
                continue
            for r in range(pf.n_p):
                if pf.is_res[r] and int(pf.lminus[r, t]) > 0:
                    got.add(r)
        out[p] = got
    return out


def job_flow(pf: PNFeatures) -> dict[int, list[int]]:
    """Adjacency over job places: p -> every place a token of p can move to."""
    flow: dict[int, list[int]] = {}
    for p in range(pf.n_p):
        if pf.is_res[p]:
            continue
        out: list[int] = []
        for t in range(pf.n_t):
            if int(pf.lminus[p, t]) <= 0:
                continue
            for q in pf.post_places[t]:
                if not pf.is_res[q] and int(q) != p:
                    out.append(int(q))
        flow[p] = sorted(set(out))
    return flow


def mandatory_starts(pf: PNFeatures, flow: dict[int, list[int]],
                     place: int) -> list[int]:
    """Start places every route from which must pass through ``place``.

    A place that an alternative route can avoid is not certainly visited, and
    charging its processing time to a machine would claim more occupancy than the
    net forces.  This is exactly the mistake that produced 1612 for
    ``Huang2012Fig1Revised_4444`` while a dispatching rule already reaches 1325.
    """
    goals = {p for p in range(pf.n_p)
             if not pf.is_res[p] and int(pf.pn.GoalM[p]) > 0}
    out: list[int] = []
    for s in range(pf.n_p):
        if int(pf.pn.StartM[s]) <= 0 or int(pf.pn.GoalM[s]) != 0 or pf.is_res[s]:
            continue
        # can the token still finish without stepping on `place`?
        seen = {s} if s != place else set()
        if not seen:
            out.append(s)                            # the start itself
            continue
        stack, escapes = list(seen), False
        while stack and not escapes:
            u = stack.pop()
            for q in flow.get(u, ()):
                if q == place or q in seen:
                    continue
                if q in goals:
                    escapes = True
                    break
                seen.add(q)
                stack.append(q)
        if not escapes:
            out.append(s)
    return out


def bound(name: str) -> dict:
    """The chain bound, the machine bound, and the ingredients behind them."""
    pn = Sim(name).pn
    pf = PNFeatures(pn)

    per_place = chain_times(pf)
    chain: dict[int, float] = {}
    for p in range(pf.n_p):
        if int(pf.pn.StartM[p]) <= 0 or int(pf.pn.GoalM[p]) != 0:
            continue                                   # only real start places
        chain[int(pf.job_of_place[p])] = max(
            chain.get(int(pf.job_of_place[p]), 0.0), per_place[p])
    chain_bound = max(chain.values()) if chain else 0.0

    flow = job_flow(pf)
    servers = machines_of_place(pf)
    capacity: dict[int, float] = {}
    load: dict[int, float] = {}
    booked, skippable = 0, 0
    for p, machines in sorted(servers.items()):
        starts = mandatory_starts(pf, flow, p)
        if len(machines) != 1 or not starts:
            skippable += 1
            continue
        r = next(iter(machines))
        booked += 1
        capacity[r] = max(1.0, float(pn.StartM[r]))
        reps = sum(int(pn.StartM[s]) for s in starts)
        load[r] = load.get(r, 0.0) + float(pf.op_times[p]) * reps

    machine = {r: load[r] / capacity[r] for r in load}
    machine_bound = max(machine.values()) if machine else None
    return {
        "instance": name,
        "n_p": int(pf.n_p), "n_t": int(pf.n_t),
        "chain_by_job": {k: float(v) for k, v in sorted(chain.items())},
        "chain_bound": float(chain_bound),
        "machine_bound": (float(machine_bound) if machine_bound is not None else None),
        "lower_bound": float(chain_bound if machine_bound is None
                             else max(chain_bound, machine_bound)),
        "booked_operations": int(booked),
        "skipped_operations": int(skippable),
        "busiest_resource": (max(machine, key=machine.get) if machine else None),
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instances", nargs="*",
                    default=["ChenFig5_11", "ChenFig5_22", "ChenFig6_111",
                             "new4x3_1111", "new4x3_2222", "xiong98_1111",
                             "Huang2012Fig1Revised_4444"])
    ap.add_argument("--all", action="store_true", help="every instance in PNfiles")
    ap.add_argument("--json", default="", help="write the full records here")
    ap.add_argument("--optima", default=str(OPTIMA))
    args = ap.parse_args(argv[1:])

    names = instance_names() if args.all else list(dict.fromkeys(args.instances))
    optima = known_optima(Path(args.optima))
    rows, bad = [], 0
    print(f"{'instance':30s} {'n_t':>4s} {'H':>4s} {'chain':>8s} {'machine':>8s} "
          f"{'LB':>8s} {'opt':>7s}  check")
    for name in names:
        try:
            rec = bound(name)
        except Exception as exc:                       # noqa: BLE001 - report, never crash
            print(f"{name:30s}  !! {type(exc).__name__}: {exc}")
            bad += 1
            continue
        net_like = Net.read(name)
        rec["H"] = int(net_like.H)
        rec["H_bound"] = int(net_like.H_bound)
        rec["flexible"] = bool(net_like.flexible)
        opt = optima.get(name)
        if opt is None:
            verdict = "-"
        elif rec["lower_bound"] <= opt + 1e-9:
            verdict = f"ok (slack {opt - rec['lower_bound']:.1f})"
        else:
            verdict = "VIOLATION"
            bad += 1
        rows.append({**rec, "optimum": opt, "verdict": verdict})
        mach = rec["machine_bound"]
        print(f"{name:30s} {rec['n_t']:4d} {rec['H']:4d} {rec['chain_bound']:8.1f} "
              f"{(f'{mach:8.1f}' if mach is not None else '     n/a')} "
              f"{rec['lower_bound']:8.1f} "
              f"{(opt if opt is not None else float('nan')):7.1f}  {verdict}")

    checked = sum(1 for r in rows if r["optimum"] is not None)
    print(f"\n{len(rows)} instance(s), {checked} checked against a certified optimum, "
          f"{bad} violation(s)")
    if bad:
        print("A violation means the mapping from op_time to machine occupancy is "
              "wrong; do not use these bounds until it is fixed.", file=sys.stderr)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(f"wrote {args.json}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
