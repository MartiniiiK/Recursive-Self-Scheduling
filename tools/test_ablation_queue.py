"""Exercise the queue without a model, training or writes outside temporary directories."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import run_ablations as q


class AblationQueue(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.out = self.root / "campaign"
        self.name = "ChenFig6_444"
        self.model = self.root / "model"
        self.model.mkdir()
        (self.root / "LlamawithLora").mkdir()
        (self.root / "PNfiles").mkdir()
        for kind in ("matrix", "init"):
            (self.root / "PNfiles" / f"{self.name}_{kind}.txt").write_text(kind)
        env = patch.dict(os.environ, RSS_MODEL=str(self.model), RSS_PN_ROOT=str(self.root))
        env.start()
        self.addCleanup(env.stop)
        self.args = ["--instances", self.name, "--arms", "no_sd"]

    def queue(self, *args):
        with redirect_stdout(io.StringIO()) as output:
            q.main(["--out", str(self.out), *args])
        return output.getvalue()

    def test_matrix_and_protocol(self):
        lines = self.queue("--dry-run").splitlines()
        self.assertEqual(len(lines), 80)
        self.assertFalse(self.out.exists())
        for instance in q.INSTANCES:
            for arm in q.ARMS[1:]:
                selected = [line for line in lines if f"--instance {instance} --ablation {arm} " in line]
                self.assertEqual(len(selected), 1)
                self.assertIn("--rounds 96 --slots 16 --seed 1", selected[0])
                self.assertIn(f"--bootstrap-epochs {0 if arm == 'no_sd' else 5} --update-every 1",
                              selected[0])
        self.assertEqual(len(self.queue("--dry-run", *self.args, "--seeds", "7", "8").splitlines()), 2)

    def test_refuse_other_work_and_log_only_to_our_directory(self):
        self.out.mkdir()
        (self.out / "unrelated").touch()
        with self.assertRaisesRegex(ValueError, "new --out"):
            self.queue(*self.args)
        self.assertEqual([p.name for p in self.out.iterdir()], ["unrelated"])
        run = self.root / "new" / "run"
        script = "import pathlib,sys; pathlib.Path(sys.argv[1]).mkdir(); print('new run')"
        with redirect_stdout(io.StringIO()):
            q._launch([sys.executable, "-c", script, str(run)], run, None)
        self.assertEqual((run / "terminal.log").read_text().strip(), "new run")

    @staticmethod
    def _finished(cmd, run, fd):
        run.mkdir(parents=True)
        (run / "ok").touch()

    @staticmethod
    def _issues(path, *key):
        return [] if (path / "ok").exists() else ["unverified"]

    @patch.object(q, "collect")
    def test_import_validate_and_resume(self, collect):
        ref = self.root / "archive" / "source"
        ref.mkdir(parents=True)
        cfg = dict(q.PAIRED_DEFAULTS, instance=self.name, seed=1, model=str(self.model))
        config = json.dumps(cfg)
        (ref / "record_config.json").write_text(config)
        (ref / "ok").touch()
        with patch.object(q, "_check", self._issues), patch.object(q, "_launch",
                                                                  side_effect=self._finished) as launch:
            self.queue(*self.args)
            self.queue("--collect-only", "--rss-root", str(ref.parent))
            self.queue("--resume")
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(collect.call_count, 3)
            rows = q._read(self.out / "manifest.json")["runs"]
            self.assertEqual([r["arm"] for r in rows], ["no_sd", "rss"])
            self.assertEqual(rows[1]["source"], "external")
            self.assertEqual(rows[1]["run_dir"], str(ref))
            self.assertEqual(len(list(ref.iterdir())), 2)
            (ref / "record_config.json").write_text(json.dumps(dict(cfg, micro_batch=7)))
            with self.assertRaisesRegex(ValueError, "micro_batch=7"):
                self.queue("--resume", "--arms", "no_online")
            launch.assert_called_once()
            (ref / "record_config.json").write_text(config)
            with self.assertRaisesRegex(ValueError, "new --out"):
                self.queue(*self.args)
            duplicate = ref.parent / "duplicate"
            duplicate.mkdir()
            (duplicate / "record_config.json").write_text(config)
            (duplicate / "ok").touch()
            with self.assertRaisesRegex(ValueError, "exactly one"):
                self.queue("--collect-only", "--rss-root", str(ref.parent))
            (Path(rows[0]["run_dir"]) / "ok").unlink()
            with self.assertRaisesRegex(ValueError, "failed validation"):
                self.queue("--resume")
            self.assertEqual(launch.call_count, 1)

    def _interrupt(self, cmd, run, fd):
        directory = run / "checkpoints" / "round-0048"
        directory.mkdir(parents=True)
        (directory / "training.pt").touch()
        db = sqlite3.connect(directory / "record.sqlite")
        try:
            db.executescript("create table round(round_id); insert into round values(48);"
                             "create table block(status); insert into block values('done');")
        finally:
            db.close()
        cfg = dict(instance=self.name, seed=1, ablation="no_sd", rounds=96, slots=16,
                   model=str(self.model), search_policy="evolve", bootstrap_epochs=0,
                   bootstrap_pool=384, bootstrap_keep=48, bootstrap_fraction=0.5,
                   trajectory_reuse=True, update_every=1)
        meta = dict(format=1, round=48, config=cfg, index_mode="none", no_model=False)
        (directory / "checkpoint.json").write_text(json.dumps(meta))
        raise InterruptedError

    @patch.object(q, "collect")
    def test_continue_from_committed_round_into_new_directory(self, collect):
        with patch.object(q, "_launch", self._interrupt), self.assertRaises(InterruptedError):
            self.queue(*self.args)
        origin = self.out / self.name / "s1" / "no_sd"
        snapshot = origin / "checkpoints" / "round-0048"
        meta = q._read(snapshot / "checkpoint.json")
        with patch.object(q, "_check", self._issues), patch.object(q, "_launch",
                                                                  side_effect=self._finished) as launch:
            for arm in ("rss", "no_sd"):
                meta["config"]["ablation"] = arm
                (snapshot / "checkpoint.json").write_text(json.dumps(meta))
                if arm == "rss":
                    with self.assertRaisesRegex(ValueError, "Incompatible checkpoint"):
                        self.queue("--resume")
                    launch.assert_not_called()
                else:
                    self.queue("--resume")
            cmd, destination, _ = launch.call_args.args
            self.assertEqual(cmd[-2:], ["--resume-from", str(snapshot)])
            self.assertNotEqual(origin, destination)
            self.assertTrue((snapshot / "training.pt").is_file())
            self.assertEqual(q._read(self.out / "manifest.json")["runs"][0]["run_dir"], str(destination))
            collect.assert_called_once()
            (self.root / "PNfiles" / f"{self.name}_matrix.txt").write_text("other")
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                self.queue("--resume")


if __name__ == "__main__":
    unittest.main()
