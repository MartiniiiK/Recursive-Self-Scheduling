"""Assemble a self-contained, small directory for external review.

Deliberately excludes the large binaries (LoRA adapters at 63 MB each, the 22 MB
seed library, the 7 MB per-round library snapshots).  Everything a reviewer needs to
judge the method and the numbers is included in compact form.
"""

import glob
import json
import os
import shutil

SRC = "/home/kyle/RSS"
OUT = os.path.join(SRC, "review_pkg")


def fresh():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    for sub in ("CODE/rsi", "CODE/tools", "RESULTS/ppo_base", "RESULTS/round_loop",
                "RESULTS/lm", "RESULTS/logs", "ANALYSIS"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)


def copy_code():
    for f in glob.glob(os.path.join(SRC, "rsi", "*.py")):
        shutil.copy(f, os.path.join(OUT, "CODE/rsi"))
    for f in glob.glob(os.path.join(SRC, "tools", "*.py")):
        shutil.copy(f, os.path.join(OUT, "CODE/tools"))
    for name in ("AGENTS.md", "RESULTS_GRPO.md"):
        p = os.path.join(SRC, name)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(OUT, "CODE"))


def dump_ppo():
    d = os.path.join(SRC, "runs/ppo_base")
    for name in ("summary.json", "train_log.jsonl"):
        shutil.copy(os.path.join(d, name), os.path.join(OUT, "RESULTS/ppo_base"))


def dump_round_loop():
    for arm_dir in sorted(glob.glob(os.path.join(SRC, "runs/full", "*"))):
        if not os.path.isdir(arm_dir):
            continue
        h = os.path.join(arm_dir, "history.json")
        if not os.path.exists(h):
            continue
        arm = os.path.basename(arm_dir)
        dst = os.path.join(OUT, "RESULTS/round_loop", arm)
        os.makedirs(dst, exist_ok=True)
        shutil.copy(h, dst)

    # library composition, without the entries themselves
    stats = {}
    for p in sorted(glob.glob(os.path.join(SRC, "runs/full/A4_full/library_step*.json"))):
        with open(p) as fh:
            blob = json.load(fh)
        from collections import Counter
        stats[os.path.basename(p)] = {
            "round": blob["round"],
            "kinds": dict(Counter(e["kind"] for e in blob["entries"])),
            "family_stats": blob["stats"]["families"],
        }
    with open(os.path.join(OUT, "RESULTS/round_loop/library_stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)


def dump_lm():
    d = os.path.join(SRC, "runs/lm")
    src = os.path.join(d, "train_log.jsonl")
    if os.path.exists(src):
        shutil.copy(src, os.path.join(OUT, "RESULTS/lm"))
    # compact view of the SFT loss curve and every eval, so the reviewer does not
    # have to parse the JSONL
    rows = []
    if os.path.exists(src):
        with open(src) as fh:
            rows = [json.loads(l) for l in fh]
    digest = {
        "sft": [{"step": r["step"], "loss": r.get("sft_loss"),
                 "mean_logprob": r.get("mean_logprob")}
                for r in rows if r.get("stage") == "sft"],
        "baseline": next((r for r in rows if r.get("stage") == "baseline"), None),
        "evals": [{"iter": r["iter"],
                   "held_success": r["held"]["success_rate"],
                   "held_solved": r["held"]["solved"],
                   "held_mean_best_of_k": r["held"]["mean_best_of_k"],
                   "delta_vs_sft": r["delta_held_best"],
                   "held_per_instance": r["held"]["per_instance"]}
                  for r in rows if r.get("stage") == "eval"],
        "grpo": [{k: r[k] for k in ("iter", "n_decisions", "train_succ",
                                    "train_mean_r", "pg_loss", "kl", "clip_frac",
                                    "kl_coef", "skipped_groups") if k in r}
                 for r in rows if r.get("stage") == "grpo"],
    }
    with open(os.path.join(OUT, "RESULTS/lm/digest.json"), "w") as fh:
        json.dump(digest, fh, indent=2)


def dump_logs():
    for name, dst in (("runs/ppo_base.log", "ppo_base.log"),
                      ("runs/lm.log", "lm.log")):
        p = os.path.join(SRC, name)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(OUT, "RESULTS/logs", dst))
    # the round-loop log is 2.3 MB of progress bars; keep only the result lines
    src = os.path.join(SRC, "runs/full.log")
    if os.path.exists(src):
        keep = []
        with open(src, errors="ignore") as fh:
            for line in fh:
                if line.startswith("[A") or "seed library" in line or "llm ready" in line:
                    keep.append(line)
        with open(os.path.join(OUT, "RESULTS/logs/round_loop.log"), "w") as fh:
            fh.writelines(keep)


if __name__ == "__main__":
    fresh()
    copy_code()
    dump_ppo()
    dump_round_loop()
    dump_lm()
    dump_logs()
    total = 0
    for root, _dirs, files in os.walk(OUT):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    print(f"files written under {OUT}, total {total/1024:.0f} KB")
