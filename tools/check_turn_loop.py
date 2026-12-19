"""Smoke-test the production path, including live publishing, on the scripted CPU policy."""
from __future__ import annotations

import csv
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from run_chenfig_ablations import ROOT, command


def main():
    instance = "ChenFig6_444"
    rounds = 4
    with TemporaryDirectory(prefix="rss_turn_check_") as tmp:
        run = Path(tmp) / "run"
        args = command(instance, 1, "full", "", run, rounds=rounds)
        args.extend(["--no-model", "--live-plot", "on"])
        with subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              env=dict(os.environ, PYTHONUTF8="1"), text=True, encoding="utf-8") as proc:
            log = list(proc.stdout)
        if proc.returncode != 0:
            raise AssertionError("".join(log[-32:]))
        plots = [line for line in log if line.startswith("[plot]")]
        assert len(plots) == rounds + 1 and all(f"(r{i}," in line for i, line in enumerate(plots)), plots
        assert (run / "live.png").read_bytes().startswith(b"\x89PNG")
        assert "live.png" in (run / "live.html").read_text(encoding="utf8")
        live = json.loads((run / "live.json").read_text(encoding="utf8"))
        assert live["rounds"] == live["total_rounds"] == rounds
        assert (run / "report.md").is_file() and not (run / "report_error.txt").exists()
        with (run / "turn_absorption.csv").open(encoding="utf-8", newline="") as f:
            exported = list(csv.DictReader(f))
        with closing(sqlite3.connect(run / "record.sqlite")) as db:
            logs = list(db.execute("select r.round_id, r.update_json, b.stats_json, b.status, "
                                   "r.incumbent_before, r.incumbent_after from round r join block b "
                                   "on r.round_id=b.block_id order by r.round_id"))
            assert len(logs) == rounds
            accepted = 0
            for (r, raw, block, status, before, after), progress in zip(logs, live["series"]):
                data = json.loads(raw)
                assert data == json.loads(block)
                assert status == ("done" if data["updated"] else "skipped")
                assert len(data["turn_credit"]) == progress["proposals"] == 16
                assert progress["round"] == r and progress["incumbent"] == after
                (summary,) = data["turn_rounds"]
                assert summary["B_before"] == before and summary["B_after"] == after
                assert summary["history_proposals"] == (r-1)*16
                assert summary["lambda"] == (rounds-r)/(rounds-1)
                assert not any(k in data for k in ("fresh_credit", "feasibility_credit", "start_credit"))
                assert data["system_segments"] == sum(len(d["turns"]) for d in data["turn_credit"])
                assert summary["utility_mode"] == "min_of_two_with_replacement"
                observed = data["turn_absorption"]
                # The scripted policy has no KL probe. Never invent a probability change.
                assert observed["status"] == ("unavailable" if data["updated"] else "skipped")
                assert observed["measured_turns"] == 0 and observed["M_PG"] is None
                turns = [x for x in exported if int(x["round"]) == r]
                assert len(turns) == observed["turns"] == data["system_segments"]
                assert all(x["status"] == observed["status"] and not x["delta_logp"] for x in turns)
                print(r, status, data.get("reason"), data["system_segments"], "Turns", len(data["skipped"]),
                      "excluded proposals", data.get("audit", {}).get("max_abs_delta"))
                assert not data["skipped"], data["skipped"]
                if data["updated"]:
                    assert data["audit"]["ok"] and data["pg_divisor"] == 1
                    accepted += 1
                else:
                    assert not any(t["advantage"] for d in data["turn_credit"] for t in d["turns"])
            assert accepted > 0
        print("CPU evolution, updates and per-round plots passed. No Qwen performance measured.")


if __name__ == "__main__":
    main()
