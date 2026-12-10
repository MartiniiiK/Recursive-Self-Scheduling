"""Offline deployment regression tests. Run with python tools/test_offline_handoff.py."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import handoff_sources
import publish_handoff as pub
from handoff_tables import STAGES, snapshot
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class OfflineHandoff(unittest.TestCase):
    def test_weights_require_matching_target_and_enabled_mask(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required for checkpoint-format tests")
        expected = dict(instance="ChenFig6_111", method="iddqn", seed=42, episodes=5000,
                        action_mask="enabled", initialization="random", train_mode="single_instance",
                        pn_sha256={"init":"a", "matrix":"b"})
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp)
            path = weights/"iddqn.pt"
            for wrong in ({},dict(expected, action_mask="live"),dict(expected, instance="ChenFig6_222")):
                torch.save(dict(meta=wrong, weights={}),path)
                self.assertIsNone(handoff_sources.archived_checkpoint([weights],expected))
            torch.save(dict(meta=expected,weights={}),path)
            self.assertEqual(handoff_sources.archived_checkpoint([weights],expected),path)

    def test_publish_after_disconnect_and_concurrent_push(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code, remote, work = (root/n for n in ("code", "remote.git", "work"))
            code.mkdir()
            work.mkdir()
            with patch.object(pub, "ROOT", code), patch.dict(os.environ, {
                    "GIT_AUTHOR_NAME":"Test", "GIT_AUTHOR_EMAIL":"test@example.invalid",
                    "GIT_COMMITTER_NAME":"Test", "GIT_COMMITTER_EMAIL":"test@example.invalid"}):
                pub.git(code,"init","-b","RSS-V2")
                pub.git(code,"commit","--allow-empty","-m","code")
                initial = pub.git(code,"rev-parse","HEAD")
                pub.git(root,"clone","--bare",code,remote)
                stage = STAGES[0]
                source = work/"outbox"/stage
                source.mkdir(parents=True)
                (source/"table.csv").write_text("row\n")
                with self.assertRaises(subprocess.CalledProcessError):
                    pub.publish(work,stage,str(root/"unreachable.git"))
                self.assertFalse((work/"published").exists())
                self.assertTrue((source/"table.csv").exists())
                pub.git(root,"clone",remote,root/"peer")
                pub.git(root/"peer","commit","--allow-empty","-m","concurrent result")
                pub.git(root/"peer","push","origin","RSS-V2")
                peer = pub.git(root/"peer","rev-parse","HEAD")
                pub.publish(work,stage,str(remote))
                sha = pub.git(remote,"rev-parse","RSS-V2")
                self.assertEqual(json.loads((work/"published"/(stage+".json")).read_text())["commit"],sha)
                self.assertEqual(pub.git(remote,"rev-parse","RSS-V2^"),peer)
                self.assertEqual(pub.git(code,"rev-parse","HEAD"),initial)
                pub.publish(work,stage,str(remote))
                self.assertEqual(sha,pub.git(remote,"rev-parse","RSS-V2"))
                self.assertEqual(pub.git(remote,"show",f"RSS-V2:{pub.DEST.as_posix()}/{stage}/table.csv"),"row")

    def test_huang_stage_uses_actual_configs_and_instance_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            huang = work/"huang"
            names = ["Huang2012Fig1RevisedBlocking_"+str(n)*4 for n in range(1,5)]
            for n in names:
                run = huang/n
                run.mkdir(parents=True)
                (run/"record_config.json").write_text(json.dumps(dict(instance=n, rounds=48, slots=16, bootstrap_pool=384)))
            (work/"protocol.json").write_text('{"rss_revision":"abc"}')
            (work/"existing_huang.json").write_text(json.dumps([{"instance":n,"rss_best":100} for n in names]))
            snapshot(work,STAGES[0],names,huang)
            snapshot(work,STAGES[0],names,huang)
            dest = work/"outbox"/STAGES[0]
            self.assertEqual(json.loads((dest/"instances.json").read_text()),names)
            self.assertEqual(len(json.loads((dest/"configs.json").read_text())),4)
            (huang/names[0]/"record_config.json").write_text("{}")
            with self.assertRaises(KeyError):
                snapshot(work,STAGES[0],names,huang)

    def test_resolve_local_adapter_and_both_weight_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)/"RSS_github"
            repro = cache/"benchmarks/race_sched_reproduction"
            repro.mkdir(parents=True)
            for name in ("upstream.py","run_pn.py","learning.py","pn_env.py"):
                (repro/name).touch()
            dirs = [cache/"runs"/n for n in ("race_weights","race_weights_live")]
            for path in dirs:
                path.mkdir(parents=True)
            with patch.dict(os.environ,{"RSS_GITHUB":str(cache),"HOME":tmp,"USERPROFILE":tmp},clear=True):
                self.assertEqual(handoff_sources.configure("iddqn",cache/"runs/work"),dirs)
                self.assertEqual(Path(os.environ["RACE_REPRO"]),repro)

    def test_chen_export_requires_all_36_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            names = (["ChenFig5_"+str(n)*2 for n in range(1,6)]
                     + ["ChenFig6_"+str(n)*3 for n in range(1,5)]
                     + ["Chen2011Big_"+n for n in ("11112","22222","33333")])
            summary = []
            for name in names:
                for method in ("dan","iddqn","ppo-oc"):
                    run = work/name/method
                    run.mkdir(parents=True)
                    row = dict(instance=name,method=method,makespan=None,outcome="deadlock",replay_verified=True)
                    (run/"result.json").write_text(json.dumps(row))
                    summary.append(dict(instance=name,method=method,makespan=None,status="deadlock",directory=str(run)))
            (work/"protocol.json").write_text('{"rss_revision":"abc"}')
            (work/"baseline_results.json").write_text(json.dumps(summary[:-1]))
            with self.assertRaises(KeyError):
                snapshot(work,STAGES[3],names,work)
            dest = work/"outbox"/STAGES[3]
            self.assertFalse(dest.exists())
            (work/"baseline_results.json").write_text(json.dumps(summary))
            snapshot(work,STAGES[3],names,work)
            self.assertEqual(len((dest/"table.csv").read_text().splitlines()),13)
            self.assertEqual(len(json.loads((dest/"configs.json").read_text())),36)


if __name__ == "__main__":
    unittest.main()
