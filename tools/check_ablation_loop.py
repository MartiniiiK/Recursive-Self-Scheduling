"""Exercise all six production paths with the CPU scripted policy and a temporary archive."""
from __future__ import annotations

from contextlib import closing
import csv
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

from run_ablations import ARMS, ROOT, command


def run(arm, dest):
    cmd = command("ChenFig6_444", 1, arm, "", dest, checkpoint_every=0)
    # This check never runs the expensive queue or calls Qwen.
    for key, value in (("--rounds", "4"), ("--bootstrap-pool", "48")):
        cmd[cmd.index(key)+1] = value
    result = subprocess.run(cmd + ["--no-model"], cwd=ROOT, env=dict(os.environ, PYTHONUTF8="1"),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
    if result.returncode or (dest/"report_error.txt").exists():
        raise RuntimeError(result.stdout[-4000:])
    assert (dest/"live.png").exists() and (dest/"report.md").exists()
    boot = json.loads((dest/"bootstrap.json").read_text(encoding="utf-8"))
    pool = boot["registered"][-1]
    assert pool["sft"]["epochs"] == (0 if arm == "no_sd" else 5)
    with (dest/"turn_absorption.csv").open(encoding="utf-8", newline="") as f:
        turns = list(csv.DictReader(f))
    with closing(sqlite3.connect(dest/"record.sqlite")) as db:
        blocks = [json.loads(s) for s, in db.execute("select stats_json from block order by block_id")]
        prompts = [json.loads(s)["system"] for s, in db.execute(
            "select anchor_json from draw where round_id>0 order by round_id,slot")]
        metrics = [json.loads(s) for s, in db.execute("select metrics_json from round where round_id>0")]
    assert len(blocks) == len(metrics) == 4 and len(prompts) == 64 and turns
    assert all(m["proposal_cost"]["generated_tokens"] > 0 for m in metrics)
    assert all(len(b["turn_credit"]) == 16 for b in blocks)
    assert len(turns) == sum(b["system_segments"] for b in blocks)
    if arm == "no_online":
        assert all(b["shadow_only"] and not b["updated"] and b.get("pg_loss") is None
                   and b["policy_version_after"] == blocks[0]["policy_version"] for b in blocks)
        assert all(not t["delta_logp"] for t in turns)
    else:
        assert any(b["updated"] for b in blocks), arm
    if arm == "no_replay":
        assert all(p["root"] and not p["archive_choices"] and not p.get("revision") for p in prompts)
    elif arm == "rss":
        assert any(not p["root"] for p in prompts)
    if arm == "trajectory":
        assert any(float(t["advantage"]) != float(t["raw_turn_advantage"]) for t in turns)
        for b in blocks:
            for c in b["turn_credit"]:
                assert len({t["advantage"] for t in c["turns"]}) <= 1
                assert math.isclose(sum(t["advantage"]*t["active"] for t in c["turns"]),
                                    sum(t["raw_turn_advantage"]*t["active"] for t in c["turns"]),
                                    abs_tol=1e-10)
    if arm == "grpo":
        for left, right in zip(prompts[::2], prompts[1::2]):
            for key in ("start_group", "wave", "initial_prompt_sha", "parent_draw", "state_key"):
                assert left[key] == right[key], key
        for b in blocks:
            assert b["turn_rounds"][0]["grpo"]["groups"] == 8
            assert not b["updated"] or b["update_mode"] == "grpo"
            assert all(c["delivery_gain"] is None for c in b["turn_credit"])
    print(arm, "verified", len(turns), "turns", flush=True)
    return (pool["pool_sha256"], pool["sft_targets"], boot["B0"]), prompts[:16]


if __name__ == "__main__":
    with TemporaryDirectory(prefix="rss-arm-check-") as tmp:
        startup = first = None
        arms = sys.argv[1:] or ARMS
        for arm in arms:
            pool, prompts = run(arm, Path(tmp)/arm)
            if startup is not None:
                assert pool == startup
            startup = pool
            if arm == "rss":
                first = prompts
            elif first and arm in ("trajectory", "no_online"):
                assert [x["initial_prompt_sha"] for x in prompts] == [x["initial_prompt_sha"] for x in first]
        from tools.ablation_metrics import analyze_runs
        from tools.ablation_plots import plot_runs
        manifest = dict(runs=[dict(instance="ChenFig6_444", seed=1, arm=a, run_dir=str(Path(tmp)/a))
                              for a in arms])
        audit = analyze_runs(manifest, Path(tmp), rounds=4, pool_size=48)
        assert audit["valid"], audit["errors"]
        assert audit["complete"] == (set(arms) == set(ARMS))
        plot_runs(Path(tmp))
        assert list((Path(tmp)/"figures").glob("*.png"))
        print("Paired metrics, audit and figures verified")
