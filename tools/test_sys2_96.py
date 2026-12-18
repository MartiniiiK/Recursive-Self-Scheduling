"""Exercise the Sys2 launcher without allocating a GPU or running the model."""
from contextlib import closing, redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import run_sys2 as queue
import run_sys2_96 as legacy


class Sys2Launcher(unittest.TestCase):
    def test_dry_run_default_queue_and_single_instance(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(queue, "ROOT", Path(tmp)), \
                patch.dict(os.environ), redirect_stdout(io.StringIO()) as output:
            queue.main(["--dry-run"])
            lines = output.getvalue().splitlines()
            self.assertEqual(len(lines), 4)
            for name, line in zip(queue.INSTANCES, lines):
                self.assertIn(f"--instance {name} ", line)
                self.assertIn("--rounds 48 ", line)
                self.assertIn("--checkpoint-every 24 ", line)
                self.assertIn("sys2_48_s1", line)
            queue.main(["--dry-run", "--only", "ChenFig6_444", "--from-scratch"])
            self.assertEqual(len(output.getvalue().splitlines()), 5)
            self.assertIn("--instance ChenFig6_444 ", output.getvalue().splitlines()[-1])
            self.assertFalse(any(Path(tmp).iterdir()))

    def test_legacy_and_explicit_96(self):
        with patch.dict(os.environ), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            args = ["--only", "ChenFig6_444", "--dry-run"]
            legacy.main(args)
            queue.main(args + ["--rounds", "96"])
            legacy_line, explicit = out.getvalue().splitlines()
            self.assertEqual(legacy_line, explicit)
            self.assertIn("--rounds 96 ", explicit)
            self.assertIn("--checkpoint-every 48 ", explicit)
            self.assertIn("sys2_96_s1", explicit)

    def test_new_runs_and_explicit_resume(self):
        name = "ChenFig6_444"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "LlamawithLora").mkdir()
            (root / "PNfiles").mkdir()
            for kind in ("init", "matrix"):
                (root / "PNfiles" / f"{name}_{kind}.txt").touch()
            old = root / "runs/sys2_96_s1" / name / "attempt-old/checkpoints/round-0048/checkpoint.json"
            old.parent.mkdir(parents=True)
            old.write_text("old")
            env = {"RSS_MODEL": tmp, "RSS_PN_ROOT": tmp}
            with patch.object(queue, "ROOT", root), patch.dict(os.environ, env), \
                    patch.object(queue.subprocess, "check_output", return_value="test-tree"), \
                    patch.object(queue.subprocess, "Popen") as start, \
                    patch.object(queue, "summarize", return_value=(
                        dict(best_24=85, best_48=84, saved=1), [dict(instance=name)])), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                start.return_value.__enter__.return_value.returncode = 0
                args = ["--only", name, "--from-scratch"]
                queue.main(args)
                queue.main(args)
                self.assertEqual(start.call_count, 2)
                paths = set()
                for call in start.call_args_list:
                    cmd = call.args[0]
                    for flag, value in (("--instance", name), ("--seed", "1"), ("--rounds", "48"),
                                        ("--checkpoint-every", "24"),
                                        ("--slots", "16"), ("--bootstrap-pool", "384"),
                                        ("--bootstrap-epochs", "3"), ("--search-policy", "evolve")):
                        self.assertEqual(cmd[cmd.index(flag) + 1], value)
                    self.assertNotIn("--init-ckpt", cmd)
                    self.assertNotIn("--resume-from", cmd)
                    run = Path(cmd[cmd.index("--out") + 1])
                    self.assertEqual(run.parent.name, name)
                    out = run.parents[1]
                    paths.add(out)
                    protocol = queue.read(out / "protocol.json")
                    self.assertEqual(protocol["rounds"], 48)
                    self.assertEqual(protocol["order"], [name])
                    self.assertEqual(list(protocol["inputs"]), [name])
                self.assertEqual(len(paths), 2)
                with self.assertRaises(SystemExit):
                    queue.main(args + ["--out", str(root / "runs/sys2_96_s1")])
                self.assertEqual(start.call_count, 2)
                self.assertEqual(old.read_text(), "old")
                # Changing a campaign's budget must never pick up its existing checkpoints.
                with self.assertRaises(ValueError):
                    queue.main(["--only", name, "--rounds", "96", "--out", str(out)])
                self.assertEqual(start.call_count, 2)
                checkpoint = run / "checkpoints/round-0024"
                checkpoint.mkdir(parents=True)
                (checkpoint / "checkpoint.json").touch()
                resume = ["--only", name, "--out", str(out)]
                queue.main(resume)
                self.assertEqual(start.call_count, 3)
                cmd = start.call_args.args[0]
                self.assertEqual(Path(cmd[cmd.index("--resume-from") + 1]), checkpoint)
                self.assertNotEqual(Path(cmd[cmd.index("--out") + 1]), run)
                final = run / "checkpoints/round-0048"
                final.mkdir()
                (final / "checkpoint.json").touch()
                queue.main(resume)
                self.assertEqual(start.call_count, 3)

    def test_both_halves_in_one_ledger(self):
        name = "ChenFig6_444"
        for total in (48, 96):
            with self.subTest(total=total), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp).resolve()
                half = total // 2
                queue.dump(path / "bootstrap.json", dict(B0=125))
                queue.dump(path / "record_config.json", dict(instance=name, rounds=total,
                           seed=1, slots=16, search_policy="evolve", bootstrap_pool=384,
                           bootstrap_epochs=3, trajectory_reuse=True, update_every=1))
                with closing(sqlite3.connect(path / "record.sqlite")) as con:
                    con.executescript("""
                        create table draw(round_id,slot,draw_id,anchor_json,terminal,exact,replay_ok,
                                          rss_proposed,J,lane);
                        create table round(round_id,incumbent_after,seconds);
                        create table block(block_id,status);
                    """)
                    for r in range(1, total + 1):
                        best = 110 if r < half else 100 if r == half else 90
                        con.execute("insert into round values(?,?,?)", (r, best, 1 if r <= half else 2))
                        con.execute("insert into block values(?, 'done')", (r,))
                        for i in range(16):
                            cost = best if i == 0 else 120
                            con.execute("""insert into draw values(?,?,?,?, 'completed',1,1,1,?,'system')""",
                                        (r, i, f"r{r}-{i}", '{"system":{"root":%d}}' % (i % 2), cost))
                    con.commit()
                result, windows = queue.summarize(path, name)
                self.assertEqual(result[f"best_{half}"], 100)
                self.assertEqual(result[f"best_{total}"], 90)
                self.assertEqual(result["first_online_best_round"], half + 1)
                self.assertEqual(result["first_online_best_source"], "replay")
                self.assertEqual(result["first_half_round_seconds"], half)
                self.assertEqual(result["second_half_round_seconds"], total)
                self.assertEqual(result["saved_pct"], 10)
                self.assertEqual(sum(w["proposals"] for w in windows), total * 16)
                self.assertEqual([w[f"at_or_below_{half}"] for w in windows], [0, 1, 0, half])


if __name__ == "__main__":
    unittest.main()
