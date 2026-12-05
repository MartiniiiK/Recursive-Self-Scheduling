"""Check that the pipeline handles a job with alternative routes.

On a fixed-route net every plan has the same length.  On a flexible net, such as
Huang2012Fig1, a job may reach its completion place through a short route or a
long one, so a schedule's firing count depends on the assignment and the plan
length is no longer ``net.H``.

This tool builds two complete plans by hand, one that takes the short route for
every job and one that takes the long route where a choice exists, decodes both,
and asserts that each is executed exactly as proposed with no inserted
transition.  It also checks that the decoded firing count matches the route
length, so a plan of length ``H`` and one of length ``H_bound`` are both
admissible.

    python tools/check_flexible.py Huang2012Fig1Revised_1111
"""

from __future__ import annotations

import sys
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss # noqa: E402,F401
import numpy as np  # noqa: E402

from rss.core.full_schedule import Net, decode  # noqa: E402
from rss.core.rollout import Roller  # noqa: E402


def routes(net, src: int, dst: int, res: set[int], limit: int = 16):
    """All simple routes from job place ``src`` to job place ``dst``."""
    mi, pl = net.minus, net.plus
    out = []

    def walk(place, path, visited):
        if len(path) > limit:
            return
        for t in np.nonzero(mi[place, :])[0]:
            t = int(t)
            if t in visited:
                continue
            ins = [int(p) for p in np.nonzero(mi[:, t])[0] if int(p) not in res]
            outs = [int(p) for p in np.nonzero(pl[:, t])[0] if int(p) not in res]
            if place not in ins or len(outs) != 1:
                continue
            nxt = outs[0]
            if nxt == dst:
                out.append(path + [t])
            else:
                walk(nxt, path + [t], visited | {t})

    walk(src, [], set())
    return out


def main(argv: list[str]) -> int:
    name = argv[1] if len(argv) > 1 else "Huang2012Fig1Revised_1111"
    net = Net.read(name)
    if not net.flexible:
        print(f"{name}: not flexible (H={net.H}); nothing to check")
        return 0
    roller = Roller(name)
    res = set(net.resource_places)
    sources = [p for p in net.job_places
               if net.start[p] > 0
               and not any(net.delta[p, t] > 0 for t in range(net.n_t))]
    sinks = [p for p in net.job_places if net.goal[p] > 0 and net.start[p] == 0]
    # match every source to a sink it can actually reach
    chosen_pairs = []
    for s in sources:
        cands = [k for k in sinks if routes(net, s, k, res)]
        if cands:
            chosen_pairs.append((s, cands[0]))
    print(f"{name}: H={net.H} H_bound={net.H_bound} flexible={net.flexible} "
          f"lots={net.lots if hasattr(net, 'lots') else net.n_lots}")

    ok = True
    for label, pick in (("shortest", min), ("longest", max)):
        plan: list[int] = []
        for s, k in chosen_pairs:
            rs = routes(net, s, k, res)
            best = pick(rs, key=len)
            plan.extend(int(t) for t in best * int(net.start[s]))
        dec = decode(net, plan, None, roller=roller)
        same = Counter(dec.actions) == Counter(plan)
        good = dec.outcome == "completed" and dec.repairs == 0 and same
        ok &= good
        print(f"  {label:8s} plan_len={len(plan):3d} fired={len(dec.actions):3d} "
              f"J={dec.J} repairs={dec.repairs} outcome={dec.outcome} "
              f"multiset_kept={same} -> {'OK' if good else 'FAIL'}")
    print("flexible decode OK" if ok else "flexible decode FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
