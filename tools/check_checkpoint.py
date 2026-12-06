"""Check that continuing a copied checkpoint reproduces the uninterrupted CPU path."""

from __future__ import annotations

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


def trajectory(path: Path):
    with closing(sqlite3.connect(path / "record.sqlite")) as db:
        draws = list(db.execute("select round_id, slot, draw_id, lane, policy_id, context_sha, "
                                "parent_j, J, plan_json, actual_json, replay_ok, exact "
                                "from draw order by round_id, slot"))
        records = list(db.execute("select round_id, draw_id, old_J, new_J, source, actions_json "
                                  "from record order by seq"))
        return draws, records


def main():
    with tempfile.TemporaryDirectory(prefix="rss_checkpoint_") as tmp:
        out, continued = (Path(tmp) / name for name in ("full", "continued"))
        cli("--instance", "ChenFig5_11", "--no-model", "--index-mode", "none", "--seed", 11,
            "--slots", 6, "--rounds", 4, "--checkpoint-every", 2, "--live-plot", "off",
            "--anchor-mode", "both", "--edit-window", 0, "--intention", "on",
            "--seed-rules", "off", "--replay", "tree", "--own-fork-slots", 2,
            "--compose-slots", 0, "--replay-slots", 0, "--out", out)
        snapshot = out / "checkpoints" / "round-0002"
        saved = trajectory(snapshot)
        cli("--resume-from", snapshot, "--out", continued, "--checkpoint-every", 0)
        assert trajectory(out) == trajectory(continued), "post-resume draws or records diverged"
        assert trajectory(snapshot) == saved, "resuming modified the source checkpoint"
        assert list(continued.glob("best_trace.json")), "the completed run has no best witness"
    print("check_checkpoint OK: uninterrupted and resumed proposals and records match")


if __name__ == "__main__":
    main()
