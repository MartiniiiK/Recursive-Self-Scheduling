#!/usr/bin/env python3
"""Measure the marking-graph size of one instance without truncating early.

Usage: python tools/index_size.py <instance> <cap>

Prints the number of markings, the live subset, and the peak RSS.  Written for
the two Chen2011Big variants whose graph does not fit in the default cap of
``build_index``: the answer decides whether the instance is runnable at all, and
the peak memory decides whether it is runnable on this machine.
"""
from __future__ import annotations

import resource
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str]) -> int:
    name = argv[1] if len(argv) > 1 else "Chen2011Big_22222"
    cap = int(argv[2]) if len(argv) > 2 else 20_000_000
    sys.path.insert(0, str(ROOT))
    import rss                                                  # noqa: F401
    from rss.core.full_schedule import Net, StructureError, build_index

    net = Net.read(name)
    t0 = time.time()
    try:
        idx = build_index(net, cap=cap)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(f"{name} cap={cap:,} markings={idx.stats['markings']:,} "
              f"live={idx.stats['live']:,} H={idx.stats['H']} "
              f"truncated={idx.stats['truncated']} {time.time() - t0:.0f}s "
              f"peakRSS={rss:.1f}GB", flush=True)
        return 0
    except StructureError as exc:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(f"{name} cap={cap:,} FAILED {time.time() - t0:.0f}s "
              f"peakRSS={rss:.1f}GB: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
