"""Run and collect the four paired RSS variants on all 16 current main-table instances."""
import argparse
from contextlib import closing
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

from main_table_classical import BLOCKING_HUANG, INSTANCES
from run_chenfig_ablations import ARMS, ROOT, ROUNDS, SLOTS, command
from collect_results import atomic, dump, read

HANDOFF = ROOT / "docs/results/target_handoff"
PILOT = "ChenFig6_111"
SEED = 1
PILOT_STAGE = HANDOFF / "02-chenfig6-ablation"
BUDGET = ROUNDS * SLOTS


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def finite(value):
    if value is None:
        return None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid makespan: {value}")
    return value


def checked_rounds(draws):
    slots = {}
    for rnd, slot, cost in draws:
        if not (1 <= rnd <= ROUNDS and 0 <= slot < SLOTS) or (rnd, slot) in slots:
            raise ValueError(f"Invalid or duplicate round/slot {rnd}/{slot}")
        slots[rnd, slot] = finite(cost)
    if len(slots) != BUDGET:
        raise ValueError(f"Incomplete online record: {len(slots)}/{BUDGET}")
    rows = []
    best = None
    for rnd in range(1, ROUNDS+1):
        costs = [slots[rnd,s] for s in range(SLOTS) if slots[rnd,s] is not None]
        if costs:
            best = min(costs) if best is None else min(best,min(costs))
        rows.append(dict(round=rnd, proposals=SLOTS, completed=len(costs),
                         round_best=min(costs,default=None), online_best_so_far=best))
    return rows


def load_rounds(path):
    if path.name == "record.sqlite":
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
            return checked_rounds(db.execute("""
                SELECT round_id,slot,CASE WHEN terminal='completed' AND exact=1 AND
                  replay_ok=1 AND rss_proposed=1 THEN J END FROM draw
                WHERE round_id>0 AND lane='system'"""))
    with gzip.open(path, "rt", encoding="utf-8") as f:
        records = (json.loads(line) for line in f)
        return checked_rounds((r["round"],r["slot"],r["J"] if r["replay_ok"] and
                              r["outcome"]=="completed" else None)
                              for r in records if r["round"]>0 and r["mode"]=="system")


def inspect_run(run, name, arm, template, source, archive=False, legacy=False):
    cfg = read(run/"record_config.json")
    actual = dict(cfg)
    actual.pop("out_dir", None)
    if legacy and arm == "full":
        actual.setdefault("trajectory_reuse", True)  # Original Full always used trajectory reuse.
    expected = dict(template, instance=name)
    expected.pop("arm")
    if actual != expected:
        diff = [k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k)]
        raise ValueError(f"{run}: incompatible configuration fields {sorted(diff)}")
    rounds = load_rounds(run/("proposals.jsonl.gz" if archive else "record.sqlite"))
    best = rounds[-1]["online_best_so_far"]
    live = read(run/"live.json")
    if live["rounds"] != ROUNDS or live["rss_best"] != best:
        raise ValueError(f"{run}: final RSS record and proposal minimum disagree")
    completed = sum(r["completed"] for r in rounds)
    summary = dict(instance=name, arm=arm, seed=SEED, B0=finite(read(run/"bootstrap.json")["B0"]),
                   online_best=best, completed=completed, online_proposals=BUDGET,
                   feasible_rate=completed/BUDGET,
                   first_round_at_final_best=next((r["round"] for r in rounds
                                                  if best is not None and r["round_best"]==best),None))
    return dict(summary=summary, rounds=rounds, config=actual, source=source)


def expected_inputs():
    hashes = {}
    for stage in ("03-huang-baselines","04-chen-baselines"):
        for row in read(HANDOFF/stage/"configs.json"):
            h = row["pn_sha256"]
            if hashes.setdefault(row["instance"],h) != h:
                raise ValueError("Inconsistent archived PN hashes")
    if set(hashes) != set(INSTANCES):
        raise ValueError("Missing archived input hashes")
    return hashes


def prior_source(name, arm, pilot, huang):
    if name == PILOT and arm in pilot:
        return Path(pilot[arm]["run_dir"]), "stage02", False
    if arm != "full":
        return None
    if name in BLOCKING_HUANG:
        return (huang/name, "stage01", False) if huang else None
    family, lot = name.rsplit("_", 1)
    return ROOT/"docs/results/run_records/RSS"/family/lot, "archived-full", True


def check_pilot(cell, published):
    s = cell["summary"]
    row = published[s["arm"]]
    for k in ("seed","B0","online_best","completed","online_proposals","feasible_rate"):
        if s[k] != (float(row[k]) if row[k] else None):
            raise ValueError(f"Pilot source disagrees with published {s['arm']} {k}")


def validate_cell(cell, name, arm, template):
    s = cell["summary"]
    rounds = cell["rounds"]
    expected = dict(template, instance=name)
    expected.pop("arm")
    if cell["config"] != expected or (s["instance"],s["arm"],s["seed"]) != (name,arm,SEED):
        raise ValueError(f"Incompatible cell: {name} {arm}")
    if [r["round"] for r in rounds] != list(range(1,ROUNDS+1)):
        raise ValueError(f"Incomplete rounds: {name} {arm}")
    best = None
    for r in rounds:
        score = finite(r["round_best"])
        if (r["proposals"]!=SLOTS or not 0<=r["completed"]<=SLOTS
                or (score is None)!=(r["completed"]==0)):
            raise ValueError(f"Invalid round: {name} {arm} {r['round']}")
        if score is not None:
            best = score if best is None else min(score,best)
        if best != r["online_best_so_far"]:
            raise ValueError(f"Invalid incumbent: {name} {arm}")
    completed = sum(r["completed"] for r in rounds)
    first = next((r["round"] for r in rounds if best is not None and r["round_best"]==best),None)
    if (s["online_best"],s["completed"],s["online_proposals"],s["feasible_rate"],s["first_round_at_final_best"]) != (
            best,completed,BUDGET,completed/BUDGET,first):
        raise ValueError(f"Round totals disagree with summary: {name} {arm}")


def emit_csv(path, rows):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic(path,buf.getvalue())


def publish(cells, dest, signature):
    if set(cells) != {(n,a) for n in INSTANCES for a in ARMS}:
        raise ValueError("Cannot export an incomplete ablation matrix")
    summaries, rounds, configs = [], [], []
    table = [r"\begin{table*}[t]",r"\centering\small",
             r"\caption{RSS component ablations on all benchmark instances. Each entry reports the best online makespan and the percentage of feasible online proposals. Bold marks the lowest makespan in each row, including ties. A dash indicates that no online proposal completed.}",
             r"\label{tab:rss_all_ablations}",r"\begin{tabular}{lcccc}",r"\toprule",
             "Instance & Full RSS & w/o Self-Distillation & w/o Trajectory Reuse & w/o Policy Update "+chr(92)*2,
             r"\midrule"]
    for name in INSTANCES:
        family, lot = name.rsplit("_",1)
        label = "Huang (blocking)" if name in BLOCKING_HUANG else family
        line = [f"{label} ({', '.join(lot)})"]
        best = min((s for a in ARMS if (s:=cells[name,a]["summary"]["online_best"]) is not None),default=None)
        for arm in ARMS:
            cell = cells[name,arm]
            row = cell["summary"]
            summaries.append(row)
            for r in cell["rounds"]:
                costs = [v for v in (row["B0"],r["online_best_so_far"]) if v is not None]
                rounds.append(dict(instance=name,arm=arm,**r,incumbent_with_bootstrap=min(costs,default=None)))
            configs.append(dict(instance=name,arm=arm,source=cell["source"],pn_sha256=signature["inputs"][name],
                                config=cell["config"]))
            score = row["online_best"]
            value = r"\textemdash" if score is None else f"{score:g}"
            if score is not None and score == best:
                value = r"\textbf{"+value+"}"
            line.append(f"{value} / {100*row['feasible_rate']:.1f}")
        table.append(" & ".join(line)+" "+chr(92)*2)
    table.extend([r"\bottomrule",r"\end{tabular}",r"\end{table*}",""])
    dest.mkdir(parents=True,exist_ok=True)
    emit_csv(dest/"summary.csv",summaries)
    emit_csv(dest/"rounds.csv",rounds)
    dump(dest/"configs.json",dict(protocol=signature,cells=configs))
    atomic(dest/"Ablation.tex","\n".join(table))


def campaign(args):
    work = args.handoff_work.resolve()
    model = os.environ.get("RSS_MODEL","/home/kyle/models/Qwen3-4B-Instruct-2507")
    sim = Path(os.environ.get("RSS_PN_ROOT","/home/kyle/PN_SPIRAL_ext/PN_SPIRAL"))
    templates = {d["arm"]:dict(d,model=model) for d in read(PILOT_STAGE/"configs.json")}
    hashes = expected_inputs()
    for name, pair in hashes.items():
        for suffix, sha in pair.items():
            if hashlib.sha256((sim/"PNfiles"/f"{name}_{suffix}.txt").read_bytes()).hexdigest()!=sha:
                raise ValueError(f"PN input differs from the published benchmark: {name} {suffix}")
    pilot_csv = work/"pilot/comparison.csv"
    pilot = {r["arm"]:r for r in csv_rows(pilot_csv) if r["instance"]==PILOT and int(r["seed"])==SEED}
    if set(pilot) != set(ARMS):
        raise ValueError("Point --handoff-work at the completed stage 02 workspace")
    published = {r["arm"]:r for r in csv_rows(PILOT_STAGE/"table.csv")}
    huang = Path(read(work/"protocol.json")["huang_run"])
    huang_best = {r["instance"]:float(r["rss_best"]) if r["rss_best"] else None
                  for r in csv_rows(HANDOFF/"01-huang-rss/table.csv")}
    tree = subprocess.check_output(["git","rev-parse","HEAD:rss"],cwd=ROOT,text=True).strip()
    # rss/ tree of the verified pilot commit 4760960; also works in a shallow offline checkout.
    reference_tree = "c637a33cba9476eecad3c67d0f140b895eb66b5e"
    if tree != reference_tree:
        raise ValueError("RSS code differs from stage 02; use the campaign revision")
    signature = dict(rss_tree=tree,inputs=hashes,templates=templates)
    manifest = args.work/"protocol.json"
    if manifest.exists() and read(manifest)!=signature:
        raise ValueError("Working directory belongs to a different protocol")
    dump(manifest,signature)
    cells = {}
    for name in [PILOT, *(n for n in INSTANCES if n != PILOT)]:
        for arm in ARMS:
            area = args.work/name/arm
            area.mkdir(parents=True,exist_ok=True)
            receipt = area/"verified.json"
            if receipt.exists():
                cell = read(receipt)
            else:
                cell = None
                prior = prior_source(name,arm,pilot,huang)
                if prior:
                    run, kind, archived = prior
                    try:
                        cell = inspect_run(run,name,arm,templates[arm],kind,archive=archived,legacy=kind!="stage02")
                        if kind == "stage02":
                            check_pilot(cell,published)
                        if kind == "stage01" and cell["summary"]["online_best"]!=huang_best[name]:
                            raise ValueError("Huang RSS score differs from stage 01")
                    except (FileNotFoundError, ValueError,sqlite3.Error) as err:
                        if kind == "stage02":
                            raise ValueError(f"Restore the verified pilot run at {run}: {err}") from err
                        print(f"Cannot reuse {name}: {err}",flush=True)
                        cell = None
                if cell is None:
                    # Recover a completed attempt after a supervisor interruption.
                    for run in sorted(area.glob("attempt-*")):
                        try:
                            cell = inspect_run(run,name,arm,templates[arm],"campaign")
                            break
                        except (FileNotFoundError,ValueError,sqlite3.Error):
                            continue
                if cell is None:
                    run = Path(tempfile.mkdtemp(prefix="attempt-",dir=area))
                    print(f"Running {name} {arm}: {run}",flush=True)
                    # The rss entry refuses a non-empty output directory, so the log
                    # lives beside the attempt instead of inside it.
                    logs = area/"logs"
                    logs.mkdir(parents=True,exist_ok=True)
                    with (logs/(run.name+".log")).open("ab") as log:
                        subprocess.run(command(name,SEED,arm,model,run),cwd=ROOT,check=True,stdout=log,
                                       stderr=subprocess.STDOUT,pass_fds=(args.lock_fd,))
                    cell = inspect_run(run,name,arm,templates[arm],"campaign")
                cell["source"] = dict(kind=cell["source"],run=str(run))
                dump(receipt,cell)
            s = cell["summary"]
            validate_cell(cell,name,arm,templates[arm])
            cells[name,arm] = cell
            print(f"{len(cells)}/64 {name} {arm}: {s['online_best']}, {s['completed']}/{BUDGET}",flush=True)
    revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    publish(cells,ROOT/"result/ablation",dict(signature,collector_commit=revision))
    print(f"Verified {len(cells)} cells; results ready in {ROOT/'result/ablation'}",flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--handoff-work",required=True,type=Path,help="previous complete four-stage workspace")
    ap.add_argument("--work",type=Path,default=ROOT/"runs/all_task_ablations")
    args = ap.parse_args()
    import fcntl  # The compute queue runs on the Linux GPU host.
    args.work = args.work.resolve()
    args.work.mkdir(parents=True,exist_ok=True)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",WANDB_MODE="offline",
                      GIT_NO_LAZY_FETCH="1",GIT_ALLOW_PROTOCOL="file")
    with (args.work/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        args.lock_fd = lock.fileno()
        campaign(args)


if __name__ == "__main__":
    main()
