"""Linux integration tests for the running 5c57d41 queue. Only the expensive numerical stages are fixtures."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import chen_cpu as cpu

# Inject at the scientific subprocess boundary, preserving the real legacy parent,
# filesystem, registration hook, cell locks, subprocess inheritance, and resume logic.
STAGE = """
import hashlib, json, os, sys, time
from pathlib import Path
stage, method, name, path = sys.argv[1:5]
out = Path(path)
work = out.parents[3]
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
with (work/'calls').open('a') as log:
    print(stage,file=log)
ckpt = out/'model_ep5000.pth'
if stage == 'train':
    for _ in range(1500):
        if (work/'release').exists():
            break
        time.sleep(.01)
    else:
        raise RuntimeError('test training timed out')
    (out/'training.jsonl').write_text('fixture')
    ckpt.write_bytes(b'weights')
else:
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    pn = Path(os.environ['RSS_PN_ROOT'])/'PNfiles'
    result = dict(instance=name,method=method,seed=42,episodes=5000,replay_verified=True,
                  train_mode='single_instance',initialization='random',action_mask='enabled',
                  makespan=None,outcome='deadlock',checkpoint_sha256=sha(ckpt),
                  pn_sha256={k:sha(pn/f'{name}_{k}.txt') for k in ('init','matrix')})
    (out/('greedy.json' if stage=='eval' else 'result.json')).write_text(json.dumps(result))
"""


def wait_for(condition):
    until = time.monotonic()+10
    while not condition():
        if time.monotonic() > until:
            raise AssertionError("Fixture did not reach its synchronization point")
        time.sleep(.02)


@unittest.skipUnless(sys.platform.startswith("linux"),"requires Linux flock and descriptor inheritance")
class HandoffRace(unittest.TestCase):
    def test_install_only_updates_entry_in_live_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            work, live, side = (base/n for n in ("work","live","side"))
            (work/"outbox"/cpu.STAGES[0]).mkdir(parents=True)
            tools = live/"tools"
            tools.mkdir(parents=True)
            cpu.git(live,"init","-q")
            child = tools/"experiment_handoff.py"
            child.write_text("import fcntl,sys,time\nfrom pathlib import Path\nw=Path(sys.argv[2])\n"
                             "f=(w/'queue.lock').open('a'); fcntl.flock(f,fcntl.LOCK_EX)\n"
                             "(w/'ready').touch(); time.sleep(20)\n")
            dst = tools/"target_baseline.py"
            dst.write_text("original\n")
            cpu.git(live,"add","tools")
            identity = ("-c","user.name=Test","-c","user.email=test@example.invalid")
            cpu.git(live,*identity,"commit","-qm","base")
            rev = cpu.git(live,"rev-parse","HEAD").decode().strip()
            (work/"protocol.json").write_text(json.dumps(dict(rss_revision=rev)))
            cpu.git(base,"clone","-q",live,side)
            (side/"tools/target_baseline.py").write_text("updated\n")
            cpu.git(side,*identity,"commit","-qam","add hook")
            env = dict(os.environ,RACE_REPRO="/example/repro")
            with subprocess.Popen([sys.executable,str(child),"--work",str(work)],env=env) as parent:
                try:
                    wait_for(lambda:(work/"ready").exists())
                    self.assertEqual(cpu.active_queue(live)[1],work)
                    with patch.object(cpu,"BASE",rev), patch.object(cpu,"ROOT",side):
                        dst.write_text("local edit\n")
                        with self.assertRaisesRegex(ValueError,"local changes"):
                            cpu.install(work,live)
                        dst.write_text("original\n")
                        cpu.install(work,live)
                        cpu.install(work,live)
                        self.assertEqual(dst.read_text(),"updated\n")
                        self.assertEqual(cpu.git(live,"rev-parse","HEAD").decode().strip(),rev)
                        self.assertEqual(cpu.read(work/"chen_cpu/coordinator.json")["sources"]["RACE_REPRO"],"/example/repro")
                        self.assertIsNone(parent.poll())
                finally:
                    parent.terminate()

    def exercise(self, kill_supervisor=False, all_cells=False):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            work, live, side = (base/n for n in ("work","live","side"))
            for repo in (live,side):
                tools = repo/"tools"
                tools.mkdir(parents=True)
                for f in ("chen_cpu","experiment_handoff","target_baseline","handoff_tables","handoff_sources","main_table_classical"):
                    shutil.copy(cpu.ROOT/"tools"/(f+".py"),tools)
            legacy = cpu.git(cpu.ROOT,"show",cpu.BASE+":tools/experiment_handoff.py")
            (live/"tools/experiment_handoff.py").write_bytes(legacy)
            side_runner = side/"tools/experiment_handoff.py"
            side_runner.write_text(side_runner.read_text().replace('str(ROOT / "tools/target_baseline.py")',
                                                                    'str(ROOT / "tools/fixture_stage.py")'))
            (side/"tools/fixture_stage.py").write_text(STAGE)
            entry = side/"tools/chen_cpu.py"
            state = work/"chen_cpu"
            state.mkdir(parents=True)
            (state/"coordinator.json").write_text(json.dumps(dict(entry=str(entry),queue_code=str(live))))
            (work/"outbox"/cpu.STAGES[0]).mkdir(parents=True)
            pn = base/"PNfiles"
            pn.mkdir()
            name, method = cpu.PILOT
            for instance in cpu.NAMES:
                for k in ("init","matrix"):
                    (pn/f"{instance}_{k}.txt").touch()
            repro = base/"repro"
            repro.mkdir()
            for f in ("upstream.py","learning.py","run_pn.py","pn_env.py"):
                (repro/f).touch()
            dan = repro/".sources/dan/model"
            dan.mkdir(parents=True)
            (dan/"PPO.py").touch()
            # Fixture stages do not import numerical libraries.
            stubs = base/"stubs"
            stubs.mkdir()
            for mod in ("torch","numpy"):
                (stubs/(mod+".py")).touch()
            env = dict(os.environ, PYTHONPATH=str(stubs),RSS_PN_ROOT=str(base),RACE_REPRO=str(repro),
                       RSS_UPSTREAM_DAN=str(dan.parent),RSS_GITHUB=str(base))
            for key in ("RACE_WEIGHTS_DIR","RACE_WEIGHTS_LIVE_DIR"):
                env.pop(key,None)
            cell = work/"baselines"/name/method
            cmd = [sys.executable,str(entry),"run","--work",str(work),"--pilot-only"]
            if all_cells:
                (work/"release").touch()
                subprocess.run(cmd,env=env,check=True,stdout=subprocess.DEVNULL,timeout=20)
                subprocess.run(cmd[:-1]+["--workers","3"],env=env,check=True,stdout=subprocess.DEVNULL,timeout=60)
                calls = (work/"calls").read_text().splitlines()
                for stage in ("train","eval","verify"):
                    self.assertEqual(calls.count(stage),36)
                for instance in cpu.NAMES:
                    for model in cpu.METHODS:
                        self.assertTrue((state/f"{instance}.{model}.json").is_file())
                return
            with subprocess.Popen(cmd,env=env) as worker:
                try:
                    wait_for(lambda:(work/"calls").exists())
                    (work/"outbox"/cpu.STAGES[1]).mkdir()
                    if kill_supervisor:
                        worker.kill()
                        worker.wait(timeout=5)
                    # Let the real legacy learned() see an empty cell and request train.
                    code = "from tools.experiment_handoff import learned; from pathlib import Path; import sys; learned(*sys.argv[1:3],Path(sys.argv[3]))"
                    with subprocess.Popen([sys.executable,"-c",code,name,method,str(work)],cwd=live,env=env) as main:
                        wait_for(lambda:len(list(cell.glob("attempt-*/process.log"))) == 2)
                        (work/"release").touch()
                        self.assertEqual(main.wait(timeout=15),0)
                    if not kill_supervisor:
                        self.assertEqual(worker.wait(timeout=15),0)
                finally:
                    (work/"release").touch()
            self.assertEqual((work/"calls").read_text().splitlines(),["train","eval","verify"])
            self.assertTrue((state/f"{name}.{method}.json").exists())
            subprocess.run(cmd,env=env,check=True)
            self.assertEqual(len((work/"calls").read_text().splitlines()),3)
            # Original parent can now skip all subprocess stages entirely.
            subprocess.run([sys.executable,"-c",code,name,method,str(work)],cwd=live,env=env,check=True)
            self.assertEqual(len((work/"calls").read_text().splitlines()),3)

    def test_live_queue_arrives_during_cpu_training(self):
        self.exercise()

    def test_three_workers_fill_36_cells_including_official_pilot(self):
        self.exercise(all_cells=True)

    def test_orphan_trainer_retains_lock_until_checkpoint(self):
        self.exercise(True)


if __name__ == "__main__":
    unittest.main()
