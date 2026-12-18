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
            # Compare the complete causal Turn ledger across the restart.
            # Timing measurements are intentionally excluded.
            turns = list(db.execute(
                "select round_id,json_extract(update_json,'$.turn_rounds'),"
                "json_extract(update_json,'$.turn_credit'),json_extract(update_json,'$.updated') "
                "from round order by round_id"))
            experience = list(db.execute("select * from system_outcome order by round_id, draw_id"))
            experience += turns
            experience += list(db.execute("select * from system_lesson order by round_id, state_key, slower, faster"))
            experience += list(db.execute("select * from system_opening order by opening"))
            experience += list(db.execute("select * from system_evidence order by draw_id, cut"))
            experience += list(db.execute("select * from system_state_witness order by state_key, action"))
            experience += list(db.execute("select * from system_focus order by state_key"))
            experience += list(db.execute("select * from system_feas_visit order by draw,cut"))
            experience += list(db.execute("select * from system_feas_pair order by failure"))
            experience += list(db.execute("select * from system_free_choice order by draw,cut"))
            experience += list(db.execute("select * from system_retained_interval order by draw_id,cut"))
            experience += list(db.execute("select * from system_revision_interval order by draw_id,cut,rival,rival_cut"))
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
        assert not (cfg["init_ckpt"] or cfg["seed_rules"] or cfg["bootstrap_rules"]
                    or cfg["register_seed_library"] or cfg["prefix_rollouts"])
        with closing(sqlite3.connect(continued / "record.sqlite")) as db:
            boot = json.loads((continued / "bootstrap.json").read_text())
            assert (continued / "bootstrap.json").read_bytes() == (out / "bootstrap.json").read_bytes()
            n, = db.execute("select count(*) from draw where round_id=0").fetchone()
            if cfg["bootstrap_pool"]:
                batch = boot["registered"][-1]
                assert batch["requested"] == cfg["bootstrap_pool"] and batch["mask"] == "job_flow"
                assert n == batch["registered_orders"] > 0 and boot["B0"] is not None
                assert batch["sft"]["epochs"] == 3 and batch["sft"]["history"][-1]["steps"] > 0
                assert batch["sft"]["optimizer"]["lr"] == cfg["lr"]
                assert batch["rule_examples"] == 0 and "post_sft_probe" not in batch
                for target in batch["sft_targets"]:
                    row = db.execute("select d.J from draw d join system_outcome o using(draw_id) "
                                     "where d.draw_id=? and d.round_id=0 and o.exact and d.replay_ok "
                                     "and d.training_protocol='self_distillation' and not d.rss_proposed",
                                     (target["draw"],)).fetchone()
                    assert row == (target["J"],) and target["label_ids"]
                assert db.execute("select 1 from system_feas_visit where rr=0 and completed").fetchone()
                assert db.execute("select 1 from system_free_choice where rr=0").fetchone() is None
                assert db.execute("select 1 from record where round_id=0").fetchone() is None
                assert db.execute("select incumbent_before from round where round_id=1").fetchone() == (boot["B0"],)
                assert all(new < old <= boot["B0"] for old, new in db.execute("select old_J,new_J from record"))
                online, = db.execute("select min(J) from draw where round_id>0 and rss_proposed").fetchone()
                delivered = json.loads((continued / "best_trace.json").read_text())
                assert delivered["J"] == min(j for j in (boot["B0"], online) if j is not None)
                assert db.execute("select 1 from prompt where text like '%Read incumbent boot-pool%'").fetchone()
            else:
                assert n == 0
            for raw, in db.execute("select metrics_json from round order by round_id"):
                metrics = json.loads(raw)["system"]
                assert metrics["root_slots"] + metrics["repair_slots"] == 8
                assert metrics["coverage_slots"] == 0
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
            for r, raw in db.execute("select round_id, anchor_json from draw where round_id>0"):
                anchor = json.loads(raw)
                system = anchor["system"]
                cases = system["archive_cases"]
                assert len(set(cases)) == len(cases) <= 2
                for case in cases:
                    before, = db.execute("select round_id from draw where draw_id=?", (case,)).fetchone()
                    assert 0 <= before < r
                for decision in system["archive_choices"]:
                    text, = db.execute("select text from prompt where sha=?", (decision["prompt_sha"],)).fetchone()
                    assert "Choose one letter" in text
                    if decision.get("kind") == "start":
                        idx = decision["choice"]
                        assert decision["options"][idx] == (
                            "root" if system["root"] else f"{system['parent_draw']}@{len(anchor['prefix'])}")
                        assert decision["logq"] <= 0 and decision["version"]
                        assert ("First wave this round:" in text) == (system["wave"] == 2)
                assert (system["wave"] == 1) == (system["start_group"] < 4)
                if system["root"]:
                    assert not anchor["prefix"] and system["proposal_mode"] == "executable_fresh"
                    assert not system["scheduling_plan"] and "plan_choice" not in system
                    if system["segments"]:
                        first = system["segments"][0]
                        text, = db.execute("select text from prompt where sha=?", (first["prompt_sha"],)).fetchone()
                        assert "Propose a resource allocation" in text and first["start"] == 0
                        assert len(first["step_logps"]) == first["stop"]
                        assert abs(sum(first["step_logps"]) - first["logq"]) < 1e-6
                else:
                    assert system["parent_draw"] in cases and system["replay_kind"] == "agent_selected"
                    assert (system["baseline"] is None) == (system["reference_draw"] is None)
                    siblings[r, system["branch_group"]].append((anchor, system))
                for seg in system["segments"]:
                    assert not (seg["first_actions"] or seg.get("branch_blocks"))
            assert siblings, "the test policy never chose an archived decision"
            for group in siblings.values():
                assert len(group) == 2
                assert all(x[0]["prefix"] == group[0][0]["prefix"] for x in group)
                assert all(x[1]["archive_cases"] == group[0][1]["archive_cases"] for x in group)
                starts = [x[1]["segments"][0]["prompt_sha"] for x in group if x[1]["segments"]]
                assert len(set(starts)) <= 1, "siblings must observe the same state and prompt"
            updates = [json.loads(raw) for raw, in db.execute(
                "select update_json from round where round_id > 2 and update_json is not null")]
        assert updates and all(row["system_proposals"] for row in updates)
        for row in updates:
            assert len(row["turn_credit"]) == cfg["slots"]
            signal = any(abs(t["advantage"]) >= 1e-12 for d in row["turn_credit"] for t in d["turns"])
            assert row["updated"] == signal, row.get("reason")
            if not signal:
                assert row["reason"] == "every advantage is zero in this block"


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
        check_resume(Path(tmp) / "warm", "--seed", "2", "--slots", "8",
                     "--search-policy", "evolve", "--bootstrap-pool", "8", evolve=True)
    print("check_checkpoint OK: uninterrupted and resumed decisions and records match")


if __name__ == "__main__":
    main()
