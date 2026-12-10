"""Replay the database winner against the saved physical net and executed prefix."""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent/"runtime/env"))
from Config import Config
from PN import PN


def audit(run, phase):
    log = json.loads((run/"throughput.json").read_text(encoding="utf-8"))
    event = log["event"]["time"]
    base = phase == "FixtureBase"
    db_path = (run/phase/"record.sqlite").resolve()
    db = sqlite3.connect(db_path.as_uri()+"?mode=ro", uri=True)
    try:
        row = db.execute("select draw_id,J,actual_json from draw where terminal='completed' "
                         "and replay_ok=1 and J is not null order by J,round_id,slot limit 1").fetchone()
    finally:
        db.close()
    if row is None:
        raise ValueError(f"No verified completed draw in {db_path}")
    draw, score, raw = row
    Config.PN_FILES_DIR = str((run/"nets").resolve())
    pn = PN(phase)
    m,r = pn.get_initial_state()
    clock = 0 if base else event
    prefix = []
    actions = json.loads(raw)
    print(f"{phase} database winner={draw}, J={score}, actions={len(actions)}", flush=True)
    for i, action in enumerate(actions):
        if not pn.get_enabled_transitions(m)[action]:
            raise ValueError(f"Stored T{action} disabled at index {i}, t={clock}, marking={m.tolist()}")
        m,r,dt = pn.step(m,r,action)
        clock += int(dt)
        if not base or clock < event:
            prefix.append((action,clock))
    if not pn.is_goal(m,r) or clock-(0 if base else event) != score:
        raise ValueError(f"Database winner failed physical replay: final clock={clock}, goal={pn.is_goal(m,r)}")
    observed = [(e["transition"],e["time"]) for e in log["firings"] if e["phase"] == phase]
    for i in range(max(len(prefix),len(observed))):
        want = prefix[i] if i < len(prefix) else None
        got = observed[i] if i < len(observed) else None
        if want != got:
            raise ValueError(f"Verified plan vs executed prefix: first difference at index {i}, "
                             f"expected (transition,time)={want}, logged={got}")
    print(f"Goal and J reproduced; all {len(observed)} committed firings match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="RSS method directory containing throughput.json and nets/")
    parser.add_argument("--phase", choices=("FixtureBase","FixtureShift"), default="FixtureBase")
    args = parser.parse_args()
    audit(args.run,args.phase)
