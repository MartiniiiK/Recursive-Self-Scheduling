"""Run all adapters on the shipped ChenFig5_22 case and check replay plus checkpoint reload."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from upstream import ROOT


def main():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        common = ["--checkpoint-dir", str(target / "ckpt"), *sys.argv[1:]]
        def run(method, folder, *options):
            subprocess.run([sys.executable, str(ROOT / "run_pn.py"), method, *common, *options,
                            "--output", str(target / folder)], check=True)

        run("all", "first", "--fixture")
        checksums = set()
        from run_pn import METHODS
        for method in METHODS:
            result = json.loads((target / "first" / (method + ".json")).read_text())
            checksums.add(tuple(sorted(result["pn_sha256"].items())))
            assert result["instance"] == "ChenFig5_22" and result["action_mask"] == "live"
            assert result["replay_verified"] and result["outcome"] == "completed"
            assert len(result["transitions"]) == len(result["deltas"]) == 24
            assert result["makespan"] == sum(result["deltas"])
            if method == "race":
                assert result["candidates_evaluated"] >= 1 and result["model_calls"] >= 3
                assert result["generated_rule_decisions"] > 0 and result["updates"][0]["accepted"]
                assert any(event["submitted_at_decision"] > 0 for event in result["updates"])
            if method in ("iddqn", "ppo-oc", "hmpsac"):
                run(method, method, "--train-episodes", "0")
                again = json.loads((target / method / (method + ".json")).read_text())
                assert again["transitions"] == result["transitions"] and again["replay_verified"]
        assert len(checksums) == 1
        print("PASS: all eight methods, one Petri net, native RSS replay, three checkpoint round trips.")


if __name__ == "__main__":
    main()
