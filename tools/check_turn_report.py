"""Audit reports with mixed outcomes, multi-round blocks, rejected steps and RSS-77 logs."""

import csv
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rss.report.report import write_agent_report_v2  # noqa: E402


def render(rounds, draws, absorption_rows=None):
    with TemporaryDirectory() as out:
        cfg = SimpleNamespace(search_policy="evolve", out_dir=out, seed=1, slots=3,
                              update_every=2, kl_mode="on_policy")
        runner = SimpleNamespace(cfg=cfg, net=SimpleNamespace(name="example", H=3, n_t=4),
                                 summary=lambda: {"B0": 20, "final_J": 19},
                                 store=SimpleNamespace(rounds=lambda: rounds, draws=lambda: draws))
        write_agent_report_v2(runner)
        rows = (Path(out) / "rounds.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(r)["update"] for r in rows] == [r["update"] for r in rounds]
        table = Path(out) / "turn_absorption.csv"
        if absorption_rows is None:
            assert not table.exists()
        else:
            with table.open(encoding="utf-8", newline="") as f:
                absorption_rows.extend(csv.DictReader(f))
        return (Path(out) / "report.md").read_text(encoding="utf-8")


def check_absorption(rounds, draws):
    # Two generation rounds share a single optimizer step. The last three
    # Turns have zero advantage but their conditional probabilities can move.
    block = rounds[-1]["update"]
    for item in block["turn_rounds"]:
        item.update(utility_mode="min_of_two_with_replacement")
    block["block"] = 1
    block["turn_absorption"] = dict(status="accepted", pg_divisor=2, M_PG=.078125,
                                    M_G=.03125, M_U=.046875, free_kl=.02,
                                    M_positive=.0625, M_negative=.015625, deadlock_delta_logp=-.625,
                                    aligned=2, opposed=1, unchanged=1, neutral=3)
    changes = iter([.25, -.125, -.125, 0., .125, -.5, 0.])
    for draw in block["turn_credit"]:
        gain = draw["delivery_gain"]
        draw.update(root=draw["draw_id"].startswith("a"), utility=1. if draw["J"] else 0.)
        for i, turn in enumerate(draw["turns"]):
            delta, adv = next(changes), turn["advantage"]
            direction = ("neutral" if not adv else "unchanged" if not delta else
                         "aligned" if adv*delta > 0 else "opposed")
            turn.update(index=i, start=i, prompt_sha=f"sha-{i}", action_indices=[i],
                        baseline=0., residual=draw["utility"])
            turn["absorption"] = dict(status="accepted", direction=direction,
                                      logp_before=-1., logp_after=-1.+delta,
                                      delta_logp=delta, mean_delta_logp=delta, likelihood_ratio=math.exp(delta),
                                      advantage_G=gain, advantage_U=adv-gain,
                                      M_PG=adv*delta, M_G=gain*delta, M_U=(adv-gain)*delta,
                                      free_kl=.02)
    rows = []
    report = render(rounds, draws, rows)
    assert "有放回" in report and "[逐段明细](turn_absorption.csv)" in report
    assert ("| 2 | accepted | 2/1/1/3 | 0.078125 | 0.03125 | 0.046875 | "
            "0.0625 | 0.015625 | -0.625 | 0.02 |") in report
    assert len(rows) == 7 and {r["update_round"] for r in rows} == {"2"}
    assert [r["round"] for r in rows] == ["1"]*4 + ["2"]*3
    assert rows[1]["draw_id"] == "a1" and rows[1]["turn_index"] == "1"
    assert json.loads(rows[1]["action_indices"]) == [1] and rows[1]["prompt_sha"] == "sha-1"
    assert rows[2]["J"] == "" and rows[2]["outcome"] == "physical_deadlock"
    assert rows[2]["direction"] == "aligned" and float(rows[2]["delta_logp"]) < 0
    assert float(rows[2]["likelihood_ratio"]) < 1
    assert rows[4]["direction"] == "neutral" and float(rows[4]["delta_logp"]) > 0
    for key in ("M_PG", "M_G", "M_U"):
        assert math.isclose(sum(float(r[key])/float(r["pg_divisor"]) for r in rows),
                            block["turn_absorption"][key])
    for status in ("rolled_back", "skipped", "unavailable"):
        restored = status == "rolled_back"
        # A policy without KL probes can update without measuring absorption.
        updated = status == "unavailable"
        block.update(updated=updated, policy_version_after="after" if updated else "before")
        value = 0. if restored else None
        block["turn_absorption"].update(status=status, M_PG=value, M_G=value, M_U=value,
                                        M_positive=value, M_negative=value, deadlock_delta_logp=value,
                                        free_kl=value, aligned=0, opposed=0,
                                        unchanged=4 if restored else 0, neutral=3 if restored else 0)
        for draw in block["turn_credit"]:
            for turn in draw["turns"]:
                direction = "unchanged" if turn["advantage"] else "neutral"
                turn["absorption"].update(status=status, direction=direction if restored else "unmeasured",
                                          logp_before=-1. if restored else None,
                                          logp_after=-1. if restored else None,
                                          likelihood_ratio=1. if restored else None,
                                          delta_logp=value, mean_delta_logp=value,
                                          M_PG=value, M_G=value, M_U=value, free_kl=value)
        rows = []
        report = render(rounds, draws, rows)
        assert f"| 2 | {status} |" in report
        assert len(rows) == 7 and all(r["accepted"] == str(updated) for r in rows)
        assert all(r["status"] == status and r["policy_version_after"] == block["policy_version_after"]
                   for r in rows)
        assert all((float(r["delta_logp"]) == 0 if restored else r["delta_logp"] == "") for r in rows)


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

    rounds[-1]["update"].update(updated=True)
    check_absorption(rounds, draws)
    rounds[-1]["update"] = dict(system_record_credit={"a1": {}}, updated=True,
                                fresh_credit=[dict(draw="a1", advantage=0.1)])
    legacy = render(rounds, draws)
    assert "训练参照" in legacy and "1 条以非零整轨工期优势" in legacy
    assert "| a1 | 19 | 0 / 0 / 0 | 2 |" in legacy and "分段策略更新" not in legacy
    print("Turn report checks passed")


if __name__ == "__main__":
    main()
