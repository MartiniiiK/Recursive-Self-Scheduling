"""Check that the backward live-set index matches the forward compile.

``build_index`` enumerates every marking reachable from the start, then keeps the
ones that can still reach the goal.  ``build_live_index`` enumerates backwards
from the goal and keeps only the live set, packed one byte per place.  Both must
return the same live set on every instance small enough for the forward version.

That equivalence is the whole justification for using the backward index on the
instances whose forward graph does not fit in memory, so it is asserted here
rather than argued.

    python tools/check_live_index.py xiong98_1111 xiong98_2222 xiong98_3333
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lab  # noqa: E402,F401

from lab.full_schedule import Net, build_index, build_live_index  # noqa: E402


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
        same = a == b
        print(f"{name:16s} forward markings={fwd.stats['markings']:>12,} "
              f"live={fwd.stats['live']:>12,} ({t1 - t0:.1f}s) | "
              f"backward live={bwd.stats['live']:>12,} ({t2 - t1:.1f}s) | "
              f"{'OK' if same else 'MISMATCH'}", flush=True)
        if not same:
            bad += 1
            print(f"    only forward: {len(a - b)}, only backward: {len(b - a)}")
            for M in list(a - b)[:3]:
                print("      fwd", M)
            for M in list(b - a)[:3]:
                print("      bwd", M)
        assert bwd.stats["truncated"] is False
    print("all match" if not bad else f"{bad} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
