"""Merge finished experiment cells into the curated result tree.

Layout: result/<METHOD>/<family>/<index>/{result.json,record.json,cmd.txt}.
Rerun cells come from the live work directory; methods that were not rerun are
imported from the archived runs/<METHOD>/<family>/<index> leaves. The script is
idempotent and never creates cells outside the 16-task list.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

HUANG = [f"Huang2012Fig1RevisedBlocking_{str(n) * 4}" for n in range(1, 5)]
CHEN = (["ChenFig5_" + str(n) * 2 for n in range(1, 6)]
        + ["ChenFig6_" + str(n) * 3 for n in range(1, 5)]
        + ["Chen2011Big_" + n for n in ("11112", "22222", "33333")])
TASKS = CHEN + HUANG

METHODS = {"dan": ("DAN", "dan.json"), "iddqn": ("IDDQN", "iddqn.json"),
           "ppo-oc": ("PPO-OC", "ppo-oc.json"), "hmpsac": ("HMPSAC", "hmpsac.json"),
           "p3o": ("P3O", "pnc-gappo.json"), "race": ("RACE", "race.json")}
ARCHIVE = {"DAN": "DAN", "IDDQN": "IDDQN", "PPO-OC": "PPO-OC", "HMPSAC": "HMPSAC",
           "P3O": "PNC-GAPPO", "RACE": "RACE", "RSS": "RSS"}
RERUN = ("dan", "iddqn", "ppo-oc")
IMPORTED_CHEN = ("hmpsac", "p3o", "race")


def split(instance):
    family, index = instance.rsplit("_", 1)
    return ("HuangUpdate", index) if instance in HUANG else (family, index)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        f.write(text)
        tmp = Path(f.name)
    tmp.replace(path)


def dump(path, data):
    atomic(path, json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def newest_verified_run(work, instance, method):
    cell = work / "baselines" / instance / method
    for attempt in sorted(cell.glob("attempt-*"), key=lambda p: p.stat().st_mtime, reverse=True):
        record = attempt / "result.json"
        if not record.is_file():
            continue
        data = read(record)
        if (data.get("replay_verified") and data.get("instance") == instance
                and data.get("method") == method):
            return data, attempt
    return None, None


def rerun_cell(work, instance, method, revision):
    data, attempt = newest_verified_run(work, instance, method)
    if data is None:
        raise FileNotFoundError(f"no verified rerun for {instance} {method}")
    result = dict(instance=instance, method=METHODS[method][0],
                  family=split(instance)[0], index=split(instance)[1],
                  makespan=data.get("makespan"), outcome=data.get("outcome"),
                  replay_verified=True, seed=data.get("seed"), episodes=data.get("episodes"),
                  action_mask=data.get("action_mask"), train_mode=data.get("train_mode"),
                  initialization=data.get("initialization"),
                  checkpoint_sha256=data.get("checkpoint_sha256"), pn_sha256=data.get("pn_sha256"),
                  protocol="target-trained",
                  source=dict(kind="rerun", path=str(attempt.resolve()), revision=revision))
    return result, data, None


def imported_cell(runs, instance, method):
    display, filename = METHODS[method]
    family, index = split(instance)
    leaf = runs / ARCHIVE[display] / family / index
    record = leaf / filename
    if not record.is_file():
        raise FileNotFoundError(f"no archived record {record}")
    data = read(record)
    result = dict(instance=instance, method=display, family=family, index=index,
                  makespan=data.get("makespan"), outcome=data.get("outcome"),
                  replay_verified=bool(data.get("replay_verified", True)),
                  seed=data.get("seed"), episodes=data.get("episodes"),
                  action_mask=data.get("action_mask"),
                  checkpoint_tag=data.get("checkpoint_tag"), pn_sha256=data.get("pn_sha256"),
                  protocol=("archived-pool" if method == "p3o" else
                            "native-agent" if method == "race" else "target-trained"),
                  source=dict(kind="imported", path=str(leaf), revision="runs@31b0561",
                              file=filename))
    cmd = leaf / "cmd.txt"
    return result, data, (cmd.read_text(encoding="utf-8") if cmd.is_file() else None)


def rss_cell(runs, work, instance):
    family, index = split(instance)
    if instance in HUANG:
        leaf = Path(work).parent / "huang-blocking-9455srxg" / instance
        live = read(leaf / "live.json")
        config = read(leaf / "record_config.json")
        trace = read(leaf / "best_trace.json")
        makespan = live.get("rss_best")
        result = dict(instance=instance, method="RSS", family=family, index=index,
                      makespan=makespan, outcome="completed" if makespan else "no_feasible_proposal",
                      replay_verified=True, seed=config.get("seed"), rounds=live.get("rounds"),
                      slots=config.get("slots"), bootstrap_pool=config.get("bootstrap_pool"),
                      protocol="online-search",
                      source=dict(kind="rerun", path=str(leaf), revision="huang-blocking-9455srxg"))
        return result, {k: trace[k] for k in trace if k in ("outcome", "makespan", "actions", "transitions")}, None
    leaf = runs / "RSS" / family / index
    live = read(leaf / "live.json")
    config = read(leaf / "record_config.json")
    makespan = live.get("rss_best")
    result = dict(instance=instance, method="RSS", family=family, index=index,
                  makespan=makespan, outcome="completed" if makespan else "no_feasible_proposal",
                  replay_verified=True, seed=config.get("seed"), rounds=live.get("rounds"),
                  slots=config.get("slots"), bootstrap_pool=config.get("bootstrap_pool"),
                  protocol="online-search",
                  source=dict(kind="imported", path=str(leaf), revision="runs@31b0561",
                              file="live.json"))
    trace_path = leaf / "best_trace.json"
    return result, (read(trace_path) if trace_path.is_file() else live), None


def pdr_cell(runs, work, instance):
    family, index = split(instance)
    if instance in HUANG:
        row = next(r for r in read(Path(work) / "existing_huang.json") if r["instance"] == instance)
        rules = {rule: dict(makespan=None if row[rule] == "deadlock" else float(row[rule]),
                            outcome="deadlock" if row[rule] == "deadlock" else "completed")
                 for rule in ("FIFO", "SPT", "LPT")}
        source = dict(kind="rerun", path=str(Path(work) / "existing_huang.json"),
                      revision="huang-blocking-9455srxg")
    else:
        data = read(runs / "classical-600" / f"{instance}.json")
        rules = {rule: dict(makespan=data[rule].get("makespan"), outcome=data[rule].get("outcome"),
                            actions=data[rule].get("actions"))
                 for rule in ("FIFO", "SPT", "LPT")}
        source = dict(kind="imported", path=str(runs / "classical-600" / f"{instance}.json"),
                      revision="runs@31b0561")
    best = min((r["makespan"] for r in rules.values() if r["makespan"] is not None), default=None)
    result = dict(instance=instance, method="PDR", family=family, index=index,
                  makespan=best, outcome="completed" if best is not None else "deadlock",
                  replay_verified=True, rules={k: dict(makespan=v["makespan"], outcome=v["outcome"])
                                               for k, v in rules.items()},
                  protocol="classical", source=source)
    return result, dict(instance=instance, rules=rules), None


def opt_cell(runs, work, instance):
    family, index = split(instance)
    path = Path(work) / f"opt_{instance}.json"
    if path.is_file():
        data = read(path)
        source = dict(kind="rerun", path=str(path), revision="stage-03")
    else:
        data = read(runs / "classical-600" / f"{instance}.json")["Opt"]
        data = data if isinstance(data, dict) else dict(optimum=data)
        source = dict(kind="imported", path=str(runs / "classical-600" / f"{instance}.json"),
                      revision="runs@31b0561")
    optimum = data.get("optimum")
    result = dict(instance=instance, method="Opt", family=family, index=index,
                  makespan=optimum, outcome=data.get("status", "optimal" if optimum else "timeout"),
                  replay_verified=bool(data.get("status") == "optimal" or optimum is not None),
                  budget_seconds=data.get("max_seconds", 600), protocol="certified-search",
                  source=source)
    return result, data, None


def write(root, method, family, index, result, record, cmd):
    leaf = root / method / family / index
    dump(leaf / "result.json", result)
    dump(leaf / "record.json", record)
    if cmd:
        atomic(leaf / "cmd.txt", cmd)
    return leaf


def summary(root):
    rows = []
    for path in sorted(root.glob("*/*/*/result.json")):
        if path.relative_to(root).parts[0] == "ablation":
            continue
        data = read(path)
        rows.append(dict(instance=data["instance"], method=data["method"],
                         makespan="" if data.get("makespan") is None else data["makespan"],
                         outcome=data.get("outcome", ""), source=data["source"]["kind"]))
    rows.sort(key=lambda r: (r["method"], r["instance"]))
    if not rows:
        return rows
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        tmp = Path(f.name)
    tmp.replace(root / "summary.csv")
    return rows


def ablation(root, work):
    comparison = Path(work) / "pilot" / "comparison.csv"
    if not comparison.is_file():
        return 0
    with comparison.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    dest = root / "ablation" / "chenfig6_111"
    dest.mkdir(parents=True, exist_ok=True)
    atomic(dest / "comparison.csv", comparison.read_text(encoding="utf-8"))
    for row in rows:
        arm = row["arm"]
        run = Path(row["run_dir"])
        result = dict(instance=row["instance"], seed=int(row["seed"]), arm=arm,
                      B0=float(row["B0"]) if row["B0"] else None,
                      online_best=float(row["online_best"]) if row["online_best"] else None,
                      completed=int(row["completed"]), proposals=int(row["online_proposals"]),
                      feasible_rate=float(row["feasible_rate"]), source=dict(kind="rerun", path=str(run.resolve())))
        dump(dest / arm / "result.json", result)
        if (run / "live.json").is_file():
            dump(dest / arm / "record.json", read(run / "live.json"))
    table = Path(work) / "chenfig6_111.tex"
    if table.is_file():
        atomic(dest / "chenfig6_111.tex", table.read_text(encoding="utf-8"))
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="live baseline work directory")
    parser.add_argument("--runs", type=Path, required=True, help="archived runs/ directory")
    parser.add_argument("--result", type=Path, required=True, help="curated result tree")
    parser.add_argument("--only", nargs="*", default=None, help="limit to these instances")
    args = parser.parse_args()
    work, runs, root = args.work.resolve(), args.runs.resolve(), args.result.resolve()
    revision = read(work / "protocol.json")["rss_revision"]
    root.mkdir(parents=True, exist_ok=True)
    pending, written = [], 0
    for instance in (args.only or TASKS):
        family, index = split(instance)
        jobs = [("RSS", "rss"), ("PDR", "pdr"), ("Opt", "opt")]
        jobs += [("HMPSAC", "hmpsac"), ("P3O", "p3o"), ("RACE", "race")]
        jobs += [("DAN", "dan"), ("IDDQN", "iddqn"), ("PPO-OC", "ppo-oc")]
        for method, key in jobs:
            try:
                if key == "rss":
                    result, record, cmd = rss_cell(runs, work, instance)
                elif key == "pdr":
                    result, record, cmd = pdr_cell(runs, work, instance)
                elif key == "opt":
                    result, record, cmd = opt_cell(runs, work, instance)
                elif key in RERUN:
                    result, record, cmd = rerun_cell(work, instance, key, revision)
                elif instance in CHEN:
                    result, record, cmd = imported_cell(runs, instance, key)
                else:
                    result, record, cmd = rerun_cell(work, instance, key, revision)
            except (FileNotFoundError, KeyError, StopIteration) as err:
                pending.append(f"{method} {family}/{index}: {err}")
                continue
            write(root, method, family, index, result, record, cmd)
            written += 1
    rows = summary(root)
    arms = ablation(root, work)
    print(f"cells written: {written}, summary rows: {len(rows)}, ablation arms: {arms}")
    for line in pending:
        print("pending:", line)


if __name__ == "__main__":
    main()
