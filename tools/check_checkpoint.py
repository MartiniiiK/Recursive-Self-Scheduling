"""Check that continuing a copied checkpoint reproduces the uninterrupted CPU path."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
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
            experience += list(db.execute("select * from system_opening order by opening"))
            experience += list(db.execute("select * from system_evidence order by draw_id, cut"))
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
            for raw, in db.execute("select metrics_json from round"):
                metrics = json.loads(raw)["system"]
                assert metrics["root_slots"] >= 4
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
