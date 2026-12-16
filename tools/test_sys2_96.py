"""Exercise the Sys2 launcher without allocating a GPU or running the model."""
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_sys2_96 as queue


class Sys2Launcher(unittest.TestCase):
    def test_dry_run_default_queue_and_single_instance(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(queue, "ROOT", Path(tmp)), \
                patch.dict(os.environ), redirect_stdout(io.StringIO()) as output:
            queue.main(["--dry-run"])
            lines = output.getvalue().splitlines()
            self.assertEqual(len(lines), 4)
            for name, line in zip(queue.INSTANCES, lines):
                self.assertIn(f"--instance {name} ", line)
            queue.main(["--dry-run", "--only", "ChenFig6_444", "--from-scratch"])
            self.assertEqual(len(output.getvalue().splitlines()), 5)
            self.assertIn("--instance ChenFig6_444 ", output.getvalue().splitlines()[-1])
            self.assertFalse(any(Path(tmp).iterdir()))

    def test_only_new_runs_and_no_resume(self):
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
                        dict(best_48=85, best_96=84, saved=1), [dict(instance=name)])), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                start.return_value.__enter__.return_value.returncode = 0
                args = ["--only", name, "--from-scratch"]
                queue.main(args)
                queue.main(args)
                self.assertEqual(start.call_count, 2)
                paths = set()
                for call in start.call_args_list:
                    cmd = call.args[0]
                    for flag, value in (("--instance", name), ("--seed", "1"), ("--rounds", "96"),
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
                    self.assertEqual(protocol["order"], [name])
                    self.assertEqual(list(protocol["inputs"]), [name])
                self.assertEqual(len(paths), 2)
                with self.assertRaises(SystemExit):
                    queue.main(args + ["--out", str(root / "runs/sys2_96_s1")])
                self.assertEqual(start.call_count, 2)
                self.assertEqual(old.read_text(), "old")


if __name__ == "__main__":
    unittest.main()
