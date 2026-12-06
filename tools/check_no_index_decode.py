"""Show that the compiled live set never changes a decoded plan.

The paper's shielding claim is that ``decode`` only ever fires into markings from
which the goal is still reachable.  That is a *safety* filter: it can only change
an outcome if some legal successor of some reached marking is dead, i.e. cannot
reach the goal.  On these instances the measured number of such markings is zero,
so the filter should be a no-op -- but "should" is not a measurement.

This tool re-decodes every plan recorded in a finished run twice, once with the
compiled index and once with ``index=None``, and asserts that the outcomes are
identical step by step.  If they are, the method does not need the reachable
graph on that instance, and the memory cost of compiling it is pure overhead.

    python tools/check_no_index_decode.py xiong98_1111 xiong98_2222 xiong98_3333
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss # noqa: E402,F401

from rss.core.full_schedule import Net, build_index, decode  # noqa: E402
from rss.core.rollout import Roller  # noqa: E402


def plans_of(path: Path, limit: int | None):
    seen, out = set(), []
    for line in open(path):
        rec = json.loads(line)
        plan = tuple(int(t) for t in rec.get("plan") or ())
        if not plan or plan in seen:
            continue
        seen.add(plan)
        out.append(plan)
        if limit and len(out) >= limit:
            break
    return out


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("--")]
    limit = None
    for a in argv[1:]:
        if a.startswith("--limit="):
            limit = int(a.split("=")[1])
    runs = {
        "xiong98_1111": "runs/fleet_2026_12_04/main/xiong98_1111",
        "xiong98_2222": "runs/fleet_2026_12_04/main/xiong98_2222",
        "xiong98_3333": "runs/fleet_2026_12_05_xiong98/xiong98_3333",
        "new4x3_1111": "runs/fleet_2026_12_04/main/new4x3_1111",
        "new4x3_2222": "runs/fleet_2026_12_04/main/new4x3_2222",
    }
    bad = 0
    ran = 0
    for name in (args or ["xiong98_1111", "xiong98_2222", "xiong98_3333"]):
        path = Path(runs[name]) / "proposals.jsonl"
        if not path.exists():
            # The comparison needs archived proposals from an earlier run.  They are not
            # part of this repository, so say so instead of raising FileNotFoundError.
            print(f"[skip] {name}: no archived proposals at {path}")
            continue
        ran += 1
        net = Net.read(name)
        roller = Roller(name)
        t0 = time.time()
        index = build_index(net, cap=60_000_000)
        dead = index.stats["markings"] - index.stats["live"]
        plans = plans_of(path, limit)
        diff = same = 0
        for plan in plans:
            a = decode(net, plan, index, roller=roller)
            b = decode(net, plan, None, roller=roller)
            ka = (a.J, a.outcome, a.repairs, tuple(a.actions))
            kb = (b.J, b.outcome, b.repairs, tuple(b.actions))
            if ka == kb:
                same += 1
            else:
                diff += 1
                if diff <= 3:
                    print(f"    DIFF plan len {len(plan)}: "
                          f"index J={a.J} repairs={a.repairs} "
                          f"| none J={b.J} repairs={b.repairs}")
        print(f"{name:14s} markings={index.stats['markings']:>10,} "
              f"dead={dead:>6,} plans={len(plans):>5} identical={same:>5} "
              f"differing={diff:>3} ({time.time() - t0:.0f}s)", flush=True)
        if diff:
            bad += 1
    if not ran:
        print("[skip] no archived proposals found; nothing to compare")
        return 0
    print("no-index decode reproduces every plan" if not bad
          else f"{bad} instances differ")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
