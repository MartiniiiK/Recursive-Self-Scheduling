"""Multi-cycle recombination: a junction in the middle, spliced from two routes.

The operator this replaces only rewrites the last 8 firings of the incumbent, so every
change it can make sits in the tail.  A recombination cuts the schedule in the middle and
joins the front of one recorded route to the back of another, which is a structural change
spanning several resource cycles.  What this check pins down:

1. the junction is inside the mid band, not at the ends;
2. the composed firing order is complete, executable and verified;
3. it is a genuine splice: the order differs from both parents' full orders;
4. each menu choice is persisted with its own prompt and log-probability;
5. several menu choices of one proposal share one advantage (``unit``), so a three-step
   proposal cannot outvote a one-step plan.

Run: ``python tools/check_recombine.py``
"""

from __future__ import annotations

import sys
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rss  # noqa: E402,F401  (must precede torch)

from rss.core.full_schedule import Net  # noqa: E402
from rss.distill.schedule_grpo import build_plan_block, plan_block_step  # noqa: E402
from rss.evolve.runner import (AgentProposalV2Config,  # noqa: E402
                               AgentProposalV2Runner, RECOMBINE, SEGMENT_CHOICES)
from rss.policy.scripted import ScriptedPolicy  # noqa: E402


@contextmanager
def _runner(**kw):
    with tempfile.TemporaryDirectory(prefix="rss_recombine_") as tmp:
        net = Net.read("ChenFig5_11")
        cfg = AgentProposalV2Config(instance=net.name, rounds=2, slots=8, plans_per_round=8,
                                   seed=3, out_dir=tmp, seed_rules=True,
                                   register_seed_library="", **kw)
        runner = AgentProposalV2Runner(ScriptedPolicy(seed=3), net, None, cfg)
        with closing(runner.store.con):
            runner._seed_rules()
            yield runner


def check_operator() -> None:
    with _runner(recombine="random", pivot_fraction=0.25) as runner:
        H = int(runner.net.H)
        rows = runner._run_recombine(1, [0, 1], "", {})
        assert rows, "the recombination channel produced no proposal"
        ok = [r for r in rows if r.get("J") is not None]
        assert ok, f"no recombination could be executed: {[r.get('fail_reason') for r in rows]}"
        lo = int(0.25 * H)
        for row in ok:
            assert row["mode"] == RECOMBINE and row["lane"] == RECOMBINE
            assert len(row["actual"]) == H, "the composed order is not a complete schedule"
            assert row.get("replay_ok") and row.get("exact"), row.get("fail_reason")
            assert lo - 1 <= int(row["position"]) <= H - lo + 1, \
                f"junction depth {row['position']} is outside the mid band for H={H}"
        # A splice must be a new order, not one parent copied end to end.
        parents = [runner.view.routes.get(seg["route_id"])
                   for row in ok for seg in row["compose"]["segments"]]
        assert all(p is not None for p in parents), "a named segment is not a route"
        spliced = [row for row in ok
                   if all(list(row["actual"]) != list(p.actions) for p in parents)]
        assert spliced, "every recombination reproduced a parent order exactly"

        # Every menu step is recorded under the draw, with its own prompt.
        draw = ok[0]["draw_id"]
        steps = list(runner.store.con.execute(
            "select step, prompt_sha, label, menu_size, logq from choice_step "
            "where draw_id=? order by step", (draw,)))
        assert steps, f"no menu step recorded for {draw}"
        for step, sha, label, menu, logq in steps:
            assert int(label) in runner.labels[:int(menu)], \
                f"label {label} is not one of the {menu} offered labels"
            assert runner.store.prompt_ids(sha), f"step {step} lost its prompt"
            assert float(logq) <= 0.0, f"step {step} has a positive log-probability"
        print(f"check_recombine operator OK: {len(ok)} executed, best "
              f"{min(r['J'] for r in ok):g}, depths "
              f"{sorted({int(r['position']) for r in ok})}, {len(steps)} menu steps")


def check_unit_advantage() -> None:
    """Three menu tokens of one proposal must share one advantage."""
    samples = []
    for draw, J, steps in (("a", 90.0, 3), ("b", 120.0, 1)):
        for k in range(steps):
            samples.append({"draw_id": f"{draw}#{k}", "unit": draw,
                            "prompt_ids": [1, 2], "label_ids": [0], "plan": [0],
                            "temperature": 1.0, "logq_old": -1.0, "J": J,
                            "outcome": "completed", "repairs": 0,
                            "parent_J": 100.0, "token_mask": [1.0],
                            "training_protocol": SEGMENT_CHOICES,
                            "update_key": (1, SEGMENT_CHOICES)})
    blk = build_plan_block(samples, 1.0, group_key=lambda s: s["update_key"],
                           variant="v2")
    adv = {}
    for row in blk.rows:
        adv.setdefault(row.unit, set()).add(round(row.advantage, 6))
    assert adv["a"] == {max(adv["a"])} and len(adv["a"]) == 1, \
        f"the steps of one proposal disagree: {adv}"
    assert len(adv["b"]) == 1, f"the one-step proposal disagrees with itself: {adv}"
    a, b = next(iter(adv["a"])), next(iter(adv["b"]))
    assert a > b, f"the faster proposal must have the higher advantage: {a} vs {b}"
    assert blk.info["units"] == 2, f"unit count is wrong: {blk.info}"
    print(f"check_recombine units OK: 2 units / {len(blk.rows)} rows, "
          f"advantage {a:+.3f} vs {b:+.3f}")


def check_training_path() -> None:
    """The menu choices must reach the update, one row per step, with their own prompts."""
    with _runner(recombine="llm", pivot_fraction=0.25) as runner:
        rows = runner._run_recombine(1, [0, 1], "", {})
        assert rows, "the LLM arm produced no proposal"
        for row in rows:
            runner._commit_draw(row, 1)
        runner.store.con.commit()
        stats = runner._update_block(1)
        n_steps = sum(len(r.get("steps") or []) for r in rows)
        n = int(stats.get("recombine_samples") or 0)
        assert n == n_steps and n >= 1, \
            f"{n} training rows for {n_steps} menu steps: {stats}"

        # One unit per proposal: give the two proposals different makespans and check that
        # the shared advantage is really differentiable through the menu prompts.
        rec = [d for d in runner.store.draws()
               if d.get("training_protocol") == SEGMENT_CHOICES]
        samples = runner._recombine_samples(rec)
        assert samples, "no training row was built from the recorded choices"
        for s in samples:
            s["J"] = 20.0 if str(s["unit"]).endswith("-0") else 25.0
            s["parent_J"] = 30.0
        blk = build_plan_block(samples, runner.sigma,
                               group_key=lambda s: s["update_key"], variant="v2")
        out = plan_block_step(runner.policy, blk, runner.allowed, runner.net.n_t,
                             clip=1.0, kl_coef=0.0, batch_size=1, lr=0.1,
                             label_ids=runner.labels)
        assert out.get("updated"), f"the menu rows produced no step: {out}"
        print(f"check_recombine training OK: {n} menu-token rows over "
              f"{len({str(s['unit']) for s in samples})} units, block updated="
              f"{stats.get('updated')}")


def main() -> int:
    check_operator()
    check_unit_advantage()
    check_training_path()
    print("check_recombine OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
