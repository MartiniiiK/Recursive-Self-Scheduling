"""The exact-execution gate: a plan that ran unchanged is trainable, a rewritten one is not.

The update trains on the token sequence the model wrote.  If the decoder had to reorder or
insert a firing, the makespan belongs to a schedule the policy did not write, so the row
must be excluded from the advantage.  This check pins both directions on a real instance.

Run: ``python tools/check_exact.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss  # noqa: E402,F401  (must precede torch)

from rss.baselines.rules import run_rule_exact  # noqa: E402
from rss.core.full_schedule import Net, decode  # noqa: E402
from rss.core.rollout import Roller  # noqa: E402


def exact_of(dec, plan) -> bool:
    """The predicate ``runner._evaluate_plan`` uses."""
    return (list(dec.actions) == list(plan) and not dec.repairs and not dec.reordered)


def main() -> int:
    net = Net.read("ChenFig5_11")
    roller = Roller(net.name)
    res = run_rule_exact(net.name, "SPT", net=net, roller=roller)
    plan = [int(t) for t in res.actions]
    dec = decode(net, plan, None, roller=roller)
    assert dec.J is not None, "SPT did not complete"
    assert exact_of(dec, plan), ("a verified rule schedule was not followed exactly: "
                                 f"repairs={dec.repairs} reordered={dec.reordered}")

    # Reversing the firing order is job-flow illegal at the very first step, so the decoder
    # must choose a different transition.  Its actions then differ from the plan, which is
    # exactly the case the gate has to reject.
    bad = list(reversed(plan))
    dec2 = decode(net, bad, None, roller=roller)
    assert not exact_of(dec2, bad), "a rewritten plan was accepted as exact"
    assert list(dec2.actions) != bad
    print(f"check_exact OK: followed {len(plan)} firings (J={dec.J:g}); "
          f"reversed -> reordered {dec2.reordered} positions, exact=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
