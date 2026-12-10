"""Export compact, fully populated stage results. Rename makes a stage visible atomically."""
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile

STAGES = ("01-huang-rss", "02-chenfig6-ablation", "03-huang-baselines", "04-chen-baselines")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")


def csv_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rss_config(run, name):
    cfg = read(run/"record_config.json")
    if cfg["instance"] != name or (cfg["rounds"], cfg["slots"], cfg["bootstrap_pool"]) != (48, 16, 384):
        raise ValueError(f"Unexpected RSS instance or budget: {run}")
    return {k:v for k,v in cfg.items() if k != "out_dir"}


def snapshot(work, stage, names, huang_run):
    outbox = work/"outbox"
    outbox.mkdir(exist_ok=True)
    dest = outbox/stage
    with tempfile.TemporaryDirectory(dir=outbox) as tmp:
        dst = Path(tmp)/stage
        dst.mkdir()
        configs = []
        if stage == STAGES[0]:
            rows = read(work/"existing_huang.json")
            if {r["instance"] for r in rows} != set(names) or len(rows) != len(names):
                raise ValueError("Incomplete Huang batch")
            for row in rows:
                configs.append(rss_config(huang_run/row["instance"], row["instance"]))
        elif stage == STAGES[1]:
            with (work/"pilot/comparison.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                run = Path(row.pop("run_dir"))
                cfg = rss_config(run, row["instance"])
                arm = row["arm"]
                if (cfg["seed"], cfg["bootstrap_epochs"], cfg["trajectory_reuse"], cfg["update_every"]) != (
                        int(row["seed"]), 0 if arm == "no_distillation" else 3,
                        arm != "no_trajectory_reuse", 0 if arm == "no_online_update" else 1):
                    raise ValueError(f"Ablation configuration mismatch: {run}")
                configs.append(dict(arm=arm, **cfg))
            shutil.copyfile(work/"chenfig6_111.tex", dst/"chenfig6_111.tex")
            inputs = read(work/"pilot"/names[0]/"inputs.json")
            write(dst/"inputs.json", {k:v for k,v in inputs.items() if k != "simulator"})
        else:
            methods = ["dan","iddqn","ppo-oc"]
            if stage == STAGES[2]:
                methods += ["hmpsac","p3o","race"]
                shutil.copyfile(work/"huang_results.md", dst/"huang_results.md")
                write(dst/"opt.json", {n:dict(budget_seconds=600, **read(work/f"opt_{n}.json")) for n in names})
            rows = []
            by_cell = {(r["instance"],r["method"]):r for r in read(work/"baseline_results.json")}
            for n in names:
                row = {"instance": n}
                for m in methods:
                    r = by_cell[n,m]
                    path = Path(r["directory"])
                    detail = read(path/("race.json" if m == "race" else "result.json"))
                    if (not detail["replay_verified"] or detail["outcome"] != r["status"]
                            or detail["makespan"] != r["makespan"] or (detail["instance"],detail["method"]) != (n,m)):
                        raise ValueError(f"Result mismatch: {n} {m}")
                    cfg = {k:detail[k] for k in ("method","instance","episodes","seed","pn_sha256","train_mode",
                           "initialization","architecture","checkpoint_sha256","model","action_mask","replay_verified",
                           "outcome","makespan","backend") if k in detail}
                    if m == "race":
                        cfg.update(sync_interval=8, max_steps=4000, validation=["ChenFig5_11","ChenFig5_33","ChenFig5_44"])
                    if (path/"checkpoint_source.json").exists():
                        cfg["checkpoint_source"] = read(path/"checkpoint_source.json")["file"]
                    configs.append(cfg)
                    row[m] = r["makespan"] if r["makespan"] is not None else r["status"]
                rows.append(row)
        csv_table(dst/"table.csv", rows)
        write(dst/"configs.json", configs)
        write(dst/"instances.json", list(names))
        write(dst/"code.json", {"handoff_revision": read(work/"protocol.json")["rss_revision"]})
        if dest.exists():
            if ({p.name:p.read_bytes() for p in dst.iterdir()} !=
                    {p.name:p.read_bytes() for p in dest.iterdir()}):
                raise ValueError(f"Stage differs from existing export: {dest}")
        else:
            os.rename(dst, dest)
