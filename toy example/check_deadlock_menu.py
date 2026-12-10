"""Regression: an enabled action leading directly to deadlock must still be offered."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/"runtime/env"))
from Config import Config
from PN import PN


def check():
    with tempfile.TemporaryDirectory() as directory:
        run = Path(directory)/"run"
        subprocess.run([sys.executable, str(HERE/"run_throughput.py"), "--method", "spt",
                        "--scenario", "reentrant", "--out", str(run)], check=True)
        record = json.loads((run/"throughput.json").read_text(encoding="utf-8"))
        Config.PN_FILES_DIR = str(run/"nets")
        pn = PN("FixtureBase")
        m,r = pn.get_initial_state()
        steps = [step for step in record["firings"] if step["phase"] == "FixtureBase"]
        for step in steps:
            enabled = pn.get_enabled_transitions(m).nonzero()[0].tolist()
            assert enabled == step["offered"] == step["feasible"]
            assert step["transition"] in enabled
            m,r,_ = pn.step(m,r,step["transition"])
        assert steps[-1]["transition"] == 9 and steps[-1]["offered"] == [9,11]
        assert not pn.is_goal(m,r) and not pn.get_enabled_transitions(m).any()
        print("PASS: offered [9, 11]; executing T9 reached a physical deadlock.")


if __name__ == "__main__":
    check()
