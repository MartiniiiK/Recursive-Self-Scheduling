"""Check that continuing a copied checkpoint reproduces the uninterrupted CPU path."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from collections import defaultdict
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    subprocess.run([sys.executable, "-m", "rss", *map(str, args)], cwd=ROOT, check=True,
                   env=dict(os.environ, PYTHONUTF8="1"))


def trajectory(path: Path, *, dispatch: bool, evolve: bool = False):
    with closing(sqlite3.connect(path / "record.sqlite")) as db:
        draws = list(db.execute("select round_id, slot, draw_id, lane, policy_id, context_sha, "
                                "parent_j, J, plan_json, actual_json, replay_ok, exact, anchor_json "
                                "from draw order by round_id, slot"))
        records = list(db.execute("select round_id, draw_id, old_J, new_J, source, actions_json "
                                  "from record order by seq"))
        decisions = list(db.execute(
            "select draw_id, step, prompt_sha, label, menu_size, logq from choice_step "
            "order by draw_id, step"))
        experience = list(db.execute(
            "select * from dispatch_outcome order by round_id, draw_id")) if dispatch else []
        if evolve:
            experience = list(db.execute("select * from system_outcome order by round_id, draw_id"))
            experience += list(db.execute("select * from system_lesson order by round_id, state_key, slower, faster"))
            experience += list(db.execute("select * from system_opening order by opening"))
            experience += list(db.execute("select * from system_evidence order by draw_id, cut"))
            experience += list(db.execute("select * from system_state_witness order by state_key, action"))
            experience += list(db.execute("select * from system_focus order by state_key"))
            experience += list(db.execute("select * from system_feas_visit order by draw,cut"))
            experience += list(db.execute("select * from system_feas_pair order by failure"))
            experience += list(db.execute("select * from system_free_choice order by draw,cut"))
            experience += list(db.execute("select * from system_retained_interval order by draw_id,cut"))
            experience += list(db.execute("select * from system_replay_loss order by draw_id,cut"))
            experience += list(db.execute("select json_extract(metrics_json,'$.system.fresh_quality') "
                                          "from round order by round_id"))
            experience += list(db.execute("select * from system_resource_contrast order by round_id,state_key"))
            experience += list(db.execute("select * from system_resource_proposal order by draw_id"))
            experience += list(db.execute("select * from system_resource_use order by draw_id,cut"))
            experience += list(db.execute("select * from system_coordination order by round_id,draw_id,cut,rival,rival_cut"))
            experience += list(db.execute("select * from system_coordination_support order by round_id,guard,state_key"))
            experience += list(db.execute("select * from system_coordination_junction order by round_id,draw_id,rival"))
        return draws, records, decisions, experience


def check_resume(out: Path, *flags: str, dispatch: bool = False, evolve: bool = False):
    continued = out.with_name(f"{out.name}_continued")
    cli("--instance", "ChenFig5_11", "--no-model", "--index-mode", "none",
        "--rounds", 4, "--checkpoint-every", 2, "--live-plot", "off", "--out", out, *flags)
    snapshot = out / "checkpoints" / "round-0002"
    saved = trajectory(snapshot, dispatch=dispatch, evolve=evolve)
    cli("--resume-from", snapshot, "--out", continued, "--checkpoint-every", 0)
    full = trajectory(out, dispatch=dispatch, evolve=evolve)
    assert full == trajectory(continued, dispatch=dispatch, evolve=evolve), "post-resume data diverged"
    assert trajectory(snapshot, dispatch=dispatch, evolve=evolve) == saved, "source checkpoint changed"
    assert (continued / "best_trace.json").is_file(), "the completed run has no best witness"
    if dispatch:
        report = (continued / "report.md").read_text(encoding="utf-8")
        assert "资源决策与在线更新" in report and "菜单决策" not in report
        assert full[2] and full[3] and len(full[3]) > len(saved[3]), "dispatch never ran"
        with closing(sqlite3.connect(continued / "record.sqlite")) as db:
            updates = [json.loads(raw) for raw, in db.execute(
                "select update_json from round where round_id > 2 and update_json is not null")]
        assert any(row["updated"] and row.get("dispatch_proposals") for row in updates), (
            "resumed dispatch choices never entered an accepted update")
    if evolve:
        cfg = json.loads((continued / "record_config.json").read_text(encoding="utf-8"))
        assert not (cfg["init_ckpt"] or cfg["seed_rules"] or cfg["bootstrap_pool"]
                    or cfg["register_seed_library"] or cfg["prefix_rollouts"])
        with closing(sqlite3.connect(continued / "record.sqlite")) as db:
            assert db.execute("select count(*) from draw where round_id=0").fetchone() == (0,)
            for raw, in db.execute("select metrics_json from round order by round_id"):
                metrics = json.loads(raw)["system"]
                assert metrics["root_slots"] >= 4
                assert metrics["coverage_slots"] == metrics["root_slots"] // 2
                assert metrics["early_contention_selected"] <= metrics["early_contention_requested"]
            assert db.execute("select count(*) from system_lesson").fetchone()[0] > 0
            segments = db.execute(
                "select json_extract(d.anchor_json,'$.system.wave'), p.text from draw d, "
                "json_each(d.anchor_json,'$.system.segments') s join prompt p "
                "on p.sha=json_extract(s.value,'$.prompt_sha')")
            waves = set()
            for wave, prompt in segments:
                waves.add(wave)
                assert "Offered first choices" in prompt or "Offered:" in prompt
                if wave == 1:
                    assert "First wave this round" not in prompt
                    assert ", this round):" not in prompt
            assert waves == {1, 2}
            siblings = defaultdict(list)
            for r, raw in db.execute("select round_id, anchor_json from draw"):
                anchor = json.loads(raw)
                system = anchor["system"]
                if not system["root"]:
                    assert system["reference_draw"], "missing same-state witness"
                    siblings[r, system["branch_group"]].append((anchor, system))
            assert siblings, "the replay archive never supplied a branching state"
            distinct = early = 0
            for group in siblings.values():
                assert 2 <= len(group) <= 3
                assert all(x[0]["prefix"] == group[0][0]["prefix"] for x in group)
                assert all(x[1]["state_key"] == group[0][1]["state_key"] for x in group)
                starts = [x[1]["segments"][0]["prompt_sha"] for x in group if x[1]["segments"]]
                assert len(set(starts)) <= 1, "siblings must observe the same state and prompt"
                paths = {tuple(x[1]["branch_actions"]) for x in group if x[1]["branch_actions"]}
                distinct += len(paths) >= 2
                if group[0][1]["replay_kind"] == "early_contention":
                    choices = set(group[0][1]["contention_actions"])
                    assert len(choices) >= 2 and all(path[0] in choices for path in paths)
                    if len(paths) >= 2:
                        assert len({path[0] for path in paths}) >= 2
                        early += 1
            assert distinct, "no distinct model-written decisions at a replayed state"
            assert early, "no early contention was explored with distinct first actions"
            updates = [json.loads(raw) for raw, in db.execute(
                "select update_json from round where round_id > 2 and update_json is not null")]
        assert any(row["updated"] and row.get("system_proposals") for row in updates)


def main():
    with tempfile.TemporaryDirectory(prefix="rss_checkpoint_") as tmp:
        check_resume(Path(tmp) / "legacy", "--seed", "11", "--slots", "6",
                     "--anchor-mode", "both", "--edit-window", "0", "--intention", "on",
                     "--seed-rules", "off", "--replay", "tree", "--own-fork-slots", "2",
                     "--compose-slots", "0", "--replay-slots", "0")
        check_resume(Path(tmp) / "dispatch", "--seed", "1", "--slots", "8",
                     "--search-policy", "dispatch", dispatch=True)
        check_resume(Path(tmp) / "evolve", "--seed", "2", "--slots", "8",
                     "--search-policy", "evolve", evolve=True)
    print("check_checkpoint OK: uninterrupted and resumed decisions and records match")


if __name__ == "__main__":
    main()
