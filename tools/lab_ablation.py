"""Run one arm of the three mechanism ablations.

    python tools/lab_ablation.py --axis h1 --variant epochs4 --seed 0 \
        --iters 4 --out runs/lab/h1_epochs4_s0

Presets (the only difference between the two arms of an axis is the listed
field; everything else is shared):

  h1  epochs1 vs epochs4      -- epochs per collected batch
  h2  temp0.9 vs temp1.3      -- training sampling temperature
  h3  broadcast vs branch     -- whole-trajectory vs per-state advantage
                                 (both pay for the same diagnostic branches)
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, "/home/kyle/RSS")

from lab.ablate import AblationConfig, run
from lab.report import ablation_table, pdr_reference_md
from lab.spec import MODEL, SEED_LIB, SFT_CKPT

PRESETS = {
    "h1": {"epochs1": {"epochs": 1}, "epochs4": {"epochs": 4}},
    "h2": {"temp0.9": {"train_temp": 0.9}, "temp1.3": {"train_temp": 1.3}},
    "h3": {"broadcast": {"diag_branch": True, "use_branch": False},
           "branch": {"diag_branch": True, "use_branch": True}},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", required=True, choices=sorted(PRESETS))
    ap.add_argument("--variant", required=True)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--instances-per-iter", type=int, default=6)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--eval-k", type=int, default=4)
    ap.add_argument("--eval-temp", type=float, default=0.9)
    ap.add_argument("--branch-states", type=int, default=8)
    ap.add_argument("--suffix-steps", type=int, default=300,
                    help="cap on one branch suffix rollout (steps)")
    ap.add_argument("--eval-every", type=int, default=1,
                    help="evaluate every N iterations (same schedule in every arm)")
    ap.add_argument("--kl-coef", type=float, default=0.1)
    ap.add_argument("--kl-warmup", type=int, default=0)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--init-ckpt", default=SFT_CKPT)
    ap.add_argument("--seed-lib", default=SEED_LIB)
    ap.add_argument("--evidence", choices=("frozen", "none"), default="frozen")
    ap.add_argument("--save-ckpt", action="store_true",
                    help="save LoRA adapters per iteration (66 MB each; off by "
                         "default because the disk is nearly full)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.variant not in PRESETS[args.axis]:
        raise SystemExit(f"{args.variant} not in {sorted(PRESETS[args.axis])}")
    out = args.out or f"runs/lab/{args.axis}_{args.variant}_s{args.seed}"
    cfg = AblationConfig(axis=args.axis, variant=args.variant, out=out,
                         model=args.model, init_ckpt=args.init_ckpt,
                         seed_lib=args.seed_lib, iters=args.iters,
                         instances_per_iter=args.instances_per_iter,
                         group=args.group, eval_k=args.eval_k,
                         eval_temp=args.eval_temp, kl_coef=args.kl_coef,
                         kl_warmup=args.kl_warmup, clip=args.clip, lr=args.lr,
                         seed=args.seed, branch_states=args.branch_states,
                         suffix_steps=args.suffix_steps,
                         eval_every=args.eval_every,
                         evidence=args.evidence, save_ckpt=args.save_ckpt,
                         **PRESETS[args.axis][args.variant])
    os.makedirs(out, exist_ok=True)
    print(f"[ablation] {args.axis}/{args.variant} -> {out}", flush=True)
    result = run(cfg)
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(result, f, indent=1, default=float)

    lines = [f"# 机制消融 · {args.axis} / {args.variant}", "",
             "## 配置", "", "| 项 | 值 |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in result["config"].items()]
    lines += ["", ablation_table(result), ""]
    held = result.get("eval_instances") or []
    if held:
        last = None
        for it in result["iters"]:
            if "eval" in it:
                last = it["eval"]
        finals = {k: v.get("best_of_k") for k, v in
                  (last or {}).get("held", {}).get("per_instance", {}).items()}
        lines += [pdr_reference_md(held, finals), ""]
    lines += ["## 解读口径", "",
              "- H1 看 KL(old‖new)、总变差、argmax 改变比例与开发集 best-of-k。",
              "- H2 看非零优势组比例、不同回报/轨迹数、全死锁率、饱和率。",
              "- H3 看 top1 / Spearman（分支排序 vs 策略排序）与配对 best-of-k。",
              "- 单次运行不是结论；同一配置至少 3 个种子，按开发集选择后再看冻结评估集。",
              ""]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(lines))
    print(f"[ablation] done -> {out}/report.md", flush=True)


if __name__ == "__main__":
    main()
