"""Check that the backward live-set index covers the forward compile exactly.

``build_index`` enumerates every marking reachable from the start, then keeps the
ones that can still reach the goal.  ``build_live_index`` enumerates backwards
from the goal, so it returns exactly the *co-reachable* markings.

Those two sets are not equal by definition, and they must not be compared as if
they were.  Co-reachability does not require reachability from the start, so the
backward set is always a superset: it can contain a marking the start can never
produce, but from which the goal is still reachable.  The invariant that matters
for shielding is the one asserted below:

* every live-and-reachable marking is in the backward set, and
* the two sets agree on every marking in the forward universe,

so the backward set may exceed the forward one only by markings the decoder can
never visit.  ``ChenFig5_11`` is the one published instance with such a marking,
which is why a plain set equality fails there while the shielding answer does not
change.

    python tools/check_live_index.py xiong98_1111 xiong98_2222 xiong98_3333
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss # noqa: E402,F401

from rss.core.full_schedule import Net, build_index, build_live_index  # noqa: E402


def main(argv: list[str]) -> int:
    names = argv[1:] or ["xiong98_1111", "xiong98_2222", "xiong98_3333",
                         "new4x3_1111", "new4x3_2222", "ChenFig5_11"]
    bad = 0
    for name in names:
        net = Net.read(name)
        t0 = time.time()
        fwd = build_index(net, cap=60_000_000)
        t1 = time.time()
        bwd = build_live_index(net, cap=400_000_000, every_s=1e9)
        t2 = time.time()
        a = {tuple(int(x) for x in M) for M in fwd.live}
        b = {tuple(M) for M in bwd.live}
        universe = set(fwd.succ)
        missing = a - b                  # live and reachable but absent: a real bug
        reachable_extra = (b - a) & universe  # agrees nowhere: also a real bug
        harmless = (b - a) - universe    # co-reachable but start-unreachable
        same = not missing and not reachable_extra
        print(f"{name:16s} forward markings={fwd.stats['markings']:>12,} "
              f"live={fwd.stats['live']:>12,} ({t1 - t0:.1f}s) | "
              f"backward live={bwd.stats['live']:>12,} ({t2 - t1:.1f}s) | "
              f"{len(harmless)} unreachable-but-live | "
              f"{'OK' if same else 'MISMATCH'}", flush=True)
        if not same:
            bad += 1
            print(f"    missing from backward: {len(missing)}, "
                  f"disagreeing and reachable: {len(reachable_extra)}")
            for M in list(missing)[:3]:
                print("      fwd only", M)
            for M in list(reachable_extra)[:3]:
                print("      bwd only", M)
        assert bwd.stats["truncated"] is False
    print("all consistent" if not bad else f"{bad} inconsistent")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
