"""Run with python -m unittest discover -s tools -p test_live_turns.py."""
from contextlib import closing, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import run_sys2
from rss.report import live


class LiveEvolution(TestCase):
    def test_committed_snapshots(self):
        with tempfile.TemporaryDirectory() as td, closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                create table round(round_id primary key, incumbent_before, incumbent_after);
                create table draw(round_id, lane, terminal, exact, replay_ok, rss_proposed, J);
                create table record(seq primary key, round_id, new_J);
                insert into draw values(0, 'bootstrap', 'completed', 1, 1, 0, 25);
            """)
            out = Path(td)
            runner = SimpleNamespace(
                store=SimpleNamespace(con=db), net=SimpleNamespace(name="example"),
                cfg=SimpleNamespace(out_dir=out, rounds=3, search_policy="evolve"),
                ledger=SimpleNamespace(best_J=25, rss_best_J=None))
            frames = []

            def snapshot(r, best, after):
                db.commit()
                runner.ledger.best_J = after
                live.refresh_live(runner, r)
                png = (out / "live.png").read_bytes()
                self.assertTrue(png.startswith(b"\x89PNG"))
                self.assertNotIn(png, frames)
                frames.append(png)
                data = json.loads((out / "live.json").read_text())
                self.assertEqual((data["B0"], data["rounds"], data["round_best"], data["incumbent"]),
                                 (25, r, best, after))
                self.assertEqual(len(data["series"]), r)
                return data

            self.assertEqual(snapshot(0, None, 25)["series"], [])
            self.assertIn("live.png", (out / "live.html").read_text())
            db.executescript("""
                insert into round values(1,25,25);
                insert into draw values(1,'system','deadlock',1,1,1,2),
                    (1,'system','completed',0,1,1,3), (1,'system','completed',1,0,1,4),
                    (1,'system','completed',1,1,0,5), (1,'offline','completed',1,1,1,6),
                    (2,'system','completed',1,1,1,18);
            """)
            s = snapshot(1, None, 25)["series"][0]
            self.assertEqual((s["completed"], s["proposals"]), (0, 4))
            db.executescript("""
                insert into round values(2,25,18);
                insert into record values(1,2,18);
            """)
            runner.ledger.rss_best_J = 18
            self.assertEqual(snapshot(2, 18, 18)["records"], [[2, 18]])
            db.executescript("""
                insert into round values(3,18,18);
                insert into draw values(3,'system','completed',1,1,1,24);
            """)
            s = snapshot(3, 24, 18)["series"]
            self.assertEqual([item["round_best"] for item in s], [None, 18, 24])
            self.assertEqual([item["incumbent"] for item in s], [25, 18, 18])
            with patch.object(live.os, "replace", side_effect=OSError("busy")):
                with self.assertRaises(OSError):
                    live.write_live(runner)
            self.assertEqual((out / "live.png").read_bytes(), frames[-1])
            self.assertEqual({p.name for p in out.iterdir()}, {"live.json", "live.png", "live.html"})

    def test_single_isolated_launch(self):
        with tempfile.TemporaryDirectory() as td, redirect_stdout(io.StringIO()) as out:
            dest = Path(td) / "isolated"
            args = ["--out", str(dest), "--dry-run"]
            with patch.object(run_sys2.subprocess, "Popen") as launch:
                run_sys2.main(args)
                command = out.getvalue()
                for part in ("--instance ChenFig6_444", "--seed 1", "--slots 16", "--rounds 48",
                             "--search-policy evolve", "--update-every 1", "--trajectory-reuse on",
                             "--bootstrap-pool 384", "--bootstrap-epochs 3", "--live-plot on"):
                    self.assertIn(part, command)
                self.assertNotIn("--resume-from", command)
                self.assertNotIn("--init-ckpt", command)
                self.assertFalse(dest.exists())
                run_sys2.main(args + ["--rounds", "7"])
                self.assertIn("--rounds 7", out.getvalue())
                launch.assert_not_called()
            dest.mkdir()
            (dest / "old").write_bytes(b"untouched")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_sys2.main(["--out", str(dest)])
            self.assertEqual((dest / "old").read_bytes(), b"untouched")
