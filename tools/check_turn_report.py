"""Audit reports with mixed outcomes, multi-round blocks, rejected steps and RSS-77 logs."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rss.report.report import write_agent_report_v2  # noqa: E402


def render(rounds, draws):
    with TemporaryDirectory() as out:
        cfg = SimpleNamespace(search_policy="evolve", out_dir=out, seed=1, slots=3,
                              update_every=2, kl_mode="on_policy")
        runner = SimpleNamespace(cfg=cfg, net=SimpleNamespace(name="example", H=3, n_t=4),
                                 summary=lambda: {"B0": 20, "final_J": 19},
                                 store=SimpleNamespace(rounds=lambda: rounds, draws=lambda: draws))
        write_agent_report_v2(runner)
        rows = (Path(out) / "rounds.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(r)["update"] for r in rows] == [r["update"] for r in rounds]
        return (Path(out) / "report.md").read_text(encoding="utf-8")


def main():
    draws, rounds, credits, summaries = [], [], [], []
    for r in (1, 2):
        quality = dict(training=21, evaluation=22, completed=1, proposals=1,
                       completion_rate=1., hit_rate=1., median=19, p25=19)
        metrics = dict(system=dict(fresh_quality=quality, feasibility_selected=1), n_plans=3)
        if r == 1:
            metrics["records"] = [dict(draw_id="a1", source="system", old_J=20, new_J=19)]
        rounds.append(dict(round=r, published_through=r, seconds=1, incumbent_before=21-r,
                           incumbent_after=19, update=None, metrics=metrics))
        summaries.append({"round_id": r, "B_before": 21-r, "B_after": 19, "delta": 2-r,
                          "absolute_return": -19, "scale": 1., "lambda": 2-r})
        for slot, name in enumerate(("a", "b", "c")):
            root = slot == 0
            ident = f"{name}{r}"
            system = dict(root=root, opportunity_target=20, segments=[], archive_cases=[],
                          start_group=0, wave=1, lineage="one", parent_draw=None,
                          proposal_mode="executable_fresh" if root else "replay")
            complete = name != "b"
            cost = 19 if complete else None
            outcome = "completed" if complete else "physical_deadlock"
            draws.append(dict(round=r, slot=slot, draw_id=ident, lane="system", actual=[1, 2],
                              plan=[1, 2], anchor=dict(system=system, prefix=[]), J=cost, exact=complete,
                              terminal=outcome, rss_proposed=complete, training_protocol="system_tokens",
                              replay_ok=complete, duplicate_of=None))
            # Both winners split one time unit, even though a1 contains two turns.
            gain = 0.5 if r == 1 and complete else 0.
            values = {"a": [1., 1.], "b": [-0.25], "c": [1.]}[name] if r == 1 else [0.]
            credits.append(dict(round_id=r, draw_id=ident, J=cost, outcome=outcome,
                                delivery_gain=gain,
                                turns=[dict(active=1, advantage=v) for v in values]))

    rounds[-1]["update"] = dict(turn_rounds=summaries, turn_credit=credits, updated=True,
                                policy_version="before", policy_version_after="after",
                                audit=dict(median_abs_delta=0.001), pg_loss=0.2,
                                post_kl_per_token=0.003, target_kl_per_token=0.01)
    report = render(rounds, draws)
    assert "| 2 | before | after | 0.001000 | 0.20000 | 0.003000 | 0.010000 |" in report
    assert "训练参照" not in report and "整轨工期优势" not in report
    assert "完工对照动作获正信用" not in report
    assert "fresh 共 1 条提案和 2 个段" in report and "replay 共 2 条提案和 2 个段" in report
    assert "| a1 | 19 | 0 / 0 / 0 | 2 |" in report
    assert "| 1 | 20 | 19 | -19 | 1 | 1 | 1.0000 | 1.0000 | 2/3 | 3/0/1 | 0/0/1 | 2 接受 |" in report
    assert "| 2 | 19 | 19 | -19 | 0 | 0 | 1.0000 | 0.0000 | 2/3 | 0/3/0 | 0/1/0 | 2 接受 |" in report

    rounds[-1]["update"].update(updated=False, reason="KL gate")
    rejected = render(rounds, draws)
    assert "fresh 共 0 条提案和 0 个段" in rejected and "2 未更新 KL gate" in rejected
    assert "| a1 | 19 | 0 / 0 / 0 | — |" in rejected

    rounds[-1]["update"] = dict(system_record_credit={"a1": {}}, updated=True,
                                fresh_credit=[dict(draw="a1", advantage=0.1)])
    legacy = render(rounds, draws)
    assert "训练参照" in legacy and "1 条以非零整轨工期优势" in legacy
    assert "| a1 | 19 | 0 / 0 / 0 | 2 |" in legacy and "分段策略更新" not in legacy
    print("Turn report checks passed")


if __name__ == "__main__":
    main()
