"""Verify eight complete dispatch episodes, including checkpoint round trips."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from upstream import ROOT


def call(method, args, directory):
    path = directory / (method + ".json")
    subprocess.run([sys.executable, str(ROOT / "run.py"), method, *map(str, args), "--output", str(path)],
                   cwd=ROOT, check=True, timeout=240)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not math.isfinite(data["makespan"]) or data["makespan"] <= 0 or data["decisions"] < 1:
        raise ValueError(data)
    return data


def main():
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for name in ("gp", "dan", "iddqn", "ppo-oc", "hmpsac", "llm-direct", "reflecsched", "race"):
            args = []
            learned = name in ("iddqn", "ppo-oc", "hmpsac")
            if learned:
                args = ["--checkpoint", directory / (name + ".pt")]
            if name in ("race", "llm-direct", "reflecsched"):
                args = ["--fixture", "--repository", directory / "rules.json"]
            record = call(name, args + (["--train-episodes", "1"] if learned else []), directory)
            if learned and call(name, args, directory)["makespan"] != record["makespan"]:
                raise ValueError(f"{name}: saved weights did not reproduce greedy evaluation")
            if name == "reflecsched" and record["reflection_events"] < 1:
                raise ValueError("No reflection observed")
            if name == "race" and record["model_calls"] < 3:
                raise ValueError("Missing generation or validation path")
            if name == "race":
                events = record["agent_stats"]["force_sync_trajectory"]
                if not any(c.get("eval", {}).get("episodes_used", 0) >= 2
                           for event in events for c in event.get("candidates", [])):
                    raise ValueError("No candidate evaluated on paired sandbox instances")
                async_record = call(name, args + ["--interval", "0"], directory)
                if async_record["agent_stats"]["worker"]["num_eval_calls"] < 1:
                    raise ValueError("The asynchronous worker did not evaluate a candidate")
            print(f"PASS {name}", flush=True)


if __name__ == "__main__":
    main()
