"""Rule seeding: the search must start from the best verified schedule, not the model's.

The magnitude bug this check pins down: on Huang 4444 the model's best sample was 2304
while LPT is 1325.  If only model samples enter the archive, every edit starts from a
schedule that is already 2.5x worse than a one-line rule.  Seeding the rules makes the
parent the fastest verified schedule, while the RSS formal best stays separate.

Run: ``python tools/check_rule_seed.py``
"""

from __future__ import annotations

import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss  # noqa: E402,F401  (must precede torch)

from rss.core.full_schedule import Net  # noqa: E402
from rss.evolve.runner import AgentProposalV2Config, AgentProposalV2Runner  # noqa: E402
from rss.policy.scripted import ScriptedPolicy  # noqa: E402


def main() -> int:
    net = Net.read("ChenFig5_11")
    with tempfile.TemporaryDirectory(prefix="rss_rule_seed_") as tmp, ExitStack() as resources:
        cfg = AgentProposalV2Config(instance=net.name, rounds=1, slots=4,
                                    plans_per_round=4, seed=1, out_dir=tmp,
                                    seed_rules=True, register_seed_library="")
        runner = AgentProposalV2Runner(ScriptedPolicy(seed=1), net, None, cfg)
        resources.callback(runner.store.con.close)
        info = runner._seed_rules()
        assert int(info.get("added") or 0) >= 1, f"no rule route inserted: {info}"
        assert info.get("best"), f"no best rule recorded: {info}"

        rules = dict(info["rules"])
        best_id, best_J = info["best"]
        name = best_id.split(":", 1)[1]
        assert abs(float(rules[name]) - float(best_J)) < 1e-9, \
            f"best rule J {best_J} does not match the rule table {rules[name]}"
        assert abs(float(runner.ledger.best_J) - float(best_J)) < 1e-9, \
            "the ledger was not initialised to the best rule"
        assert str(runner.ledger.best_source).startswith("rule:"), \
            f"the initial incumbent is not a rule: {runner.ledger.best_source}"

        route_J = [r.J for r in runner.view.routes.values()
                   if str(r.origin).startswith("rule:")]
        assert route_J, "no rule origin in the route view"
        assert min(route_J) <= float(best_J) + 1e-9, "a faster rule is missing"

        inc = runner._incumbent_actions()
        assert inc is not None, "the position operator has no parent"
        actions, J, source = inc
        assert abs(float(J) - float(best_J)) < 1e-9, \
            f"incumbent {J} is not the fastest verified rule {best_J}"
        assert str(source).startswith(("rule:", "route:")), source
        assert len(actions) >= 3

        # The rules are legal schedules, so the timed state of every prefix must exist.
        # If it did not, position scoring would silently have nothing to cut.
        print(f"check_rule_seed OK: {len(rules)} rules, best {best_id} J={best_J:g}, "
              f"{len(actions)} firings, source={source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
