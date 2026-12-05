"""Count reachable markings without materialising the marking graph.

``lab.full_schedule.build_index`` keeps every marking as a Python tuple, plus
the successor list and the edge list, which costs well over a kilobyte per
marking.  That is fine up to tens of millions of markings and impossible above
roughly 1e8 on a 125 GB machine.  This tool answers the only question needed to
choose an index cap -- how many markings are reachable -- using a set of 64-bit
digests instead, which costs about 50 bytes per marking.

It is a measurement, not a certificate: no successor lists are stored, so the
shielding guarantee still has to be earned by ``build_index`` inside the run.

    python tools/count_markings.py xiong98_4444 --cap 300000000

Progress is printed every ``--every`` seconds so a long count can be watched.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss # noqa: E402,F401
import numpy as np  # noqa: E402

from rss.core.full_schedule import Net  # noqa: E402


def digest(m) -> int:
    """64-bit digest of a marking.  Collision risk at 1e8 markings is ~3e-4."""
    h = 1469598103934665603
    for v in m:
        h ^= int(v) + 0x9E3779B97F4A7C15
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 29
    return h


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("--cap", type=int, default=300_000_000)
    ap.add_argument("--every", type=float, default=30.0)
    args = ap.parse_args(argv[1:])

    net = Net.read(args.instance)
    start = tuple(int(x) for x in net.start)
    seen = {digest(start)}
    order = [start]
    head = 0
    edges = 0
    t0 = last = time.time()
    while head < len(order):
        M = order[head]
        head += 1
        for t in np.nonzero(net.enabled(M))[0]:
            M2 = net.fire(M, int(t))
            edges += 1
            h = digest(M2)
            if h not in seen:
                seen.add(h)
                order.append(M2)
        if time.time() - last > args.every:
            last = time.time()
            print(f"[count] {len(order):,} markings {edges:,} edges "
                  f"{last - t0:.0f}s", flush=True)
        if len(seen) > args.cap:
            print(f"[count] {args.instance}: exceeded cap={args.cap:,}, "
                  f"still growing after {time.time() - t0:.0f}s", flush=True)
            return 2
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[count] {args.instance}: markings={len(order):,} edges={edges:,} "
          f"H={net.H} {time.time() - t0:.0f}s peakRSS={rss:.1f}GB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
