"""Run the round-level self-evolution comparison: none / frozen / tree.

    python tools/lab_rounds.py --arms none,frozen,tree \
        --instances Chen2011Big_11112 Chen2011Big_33333 ChenFig6_444 \
        --rounds 6 --candidates 4 --seed 0 --out runs/lab/rounds_s0

Every arm starts from the same verified initial schedule, spends the same
candidate count per round, uses the same proposal mix and the same temperature,
and updates its protected best with the same strict-improvement rule.  The only
difference is where the evidence block comes from and whether it changes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Reproducibility of one seed.  The sampler's probabilities come from a bf16 forward
# pass; cuBLAS picks its algorithm and workspace from the memory state, so two launches
# with the same seed can disagree on a near-tie and then diverge from the very next
# round.  That is not a property of the algorithm but it destroys every single-seed
# paired comparison, so the reduction order is pinned before CUDA is initialised.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

sys.path.insert(0, "/home/kyle/RSS")

import torch  # noqa: E402  (after the env var above)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)

from lab.report import (continuation_table, control_table, grpo_table,
                        no_feasible_table, ops_table, proposal_table, window_table,
                        paired_table, pdr_reference_md, write_report)
from lab.rounds import RoundConfig, RoundRunner
from lab.spec import SFT_CKPT, MODEL, SEED_LIB
from rsi.library import TrajectoryLibrary
from rsi.lora_lm import LoRAConfig, StepLoRAPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="none,frozen,tree")
    ap.add_argument("--pair", action="store_true",
                    help="run the base arm and the window arm in one launch, with "
                         "the same drawn seed; the only difference is the "
                         "multi-anchor + resource-order window mechanism")
    ap.add_argument("--instances", nargs="+",
                    default=["Chen2011Big_11112", "ChenFig6_444",
                             "ChenFig5_77"])
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--candidates", type=int, default=2,
                    help="initial / fallback candidates per round; the controller "
                         "decides the actual number each round")
    ap.add_argument("--max-candidates", type=int, default=8,
                    help="per-round backstop")
    ap.add_argument("--max-total", type=int, default=60,
                    help="per-instance backstop on evolution candidates")
    ap.add_argument("--control", choices=("agent", "fixed"), default="agent",
                    help="agent: the model allocates rounds/candidates and gives a "
                         "reason; fixed: the old constant schedule (control arm)")
    ap.add_argument("--control-temperature", type=float, default=0.7)
    ap.add_argument("--full", type=int, default=0,
                    help="candidates generated from scratch per round; 0 means "
                         "half of the decided number, rounded up")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=None,
                    help="omit to draw a fresh seed from the OS and record it; "
                         "pass it to replay a launch")
    ap.add_argument("--inloop-grpo", action="store_true",
                    help="SkillRL-style weight updates inside the loop: each round's "
                         "verified rollouts become a GRPO group and the next round "
                         "samples from the updated policy (KL anchored to SFT)")
    ap.add_argument("--inloop-epochs", type=int, default=1)
    ap.add_argument("--inloop-kl", type=float, default=0.05)
    ap.add_argument("--inloop-clip", type=float, default=0.2)
    ap.add_argument("--inloop-lr", type=float, default=5e-5,                    help="optimizer learning rate used by the in-loop updates "
                         "(SFT used a much larger one)")
    ap.add_argument("--inloop-rollback-kl", type=float, default=0.0,
                    help=">0: undo an in-loop update whose mean KL exceeds this")
    ap.add_argument("--inloop-sJ-frac", type=float, default=0.10,
                    help="s_J as a fraction of the best known makespan; fixes the "
                         "scale of the intra-group makespan credit before sampling")
    ap.add_argument("--node-budget", type=int, default=4000)
    ap.add_argument("--max-prompt-tokens", type=int, default=1600)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--init-ckpt", default=SFT_CKPT)
    ap.add_argument("--seed-lib", default=SEED_LIB)
    ap.add_argument("--out", default="runs/lab/rounds")
    ap.add_argument("--no-model", action="store_true",
                    help="mechanics-only mode: rule candidates, no evidence, no GPU")
    args = ap.parse_args()

    if args.seed is None:
        # A fixed default seed turns every launch into a replay of the same
        # experiment, which hides exactly the variance a single paired run cannot
        # see.  The drawn value is printed and written into the result file, so
        # the launch can be replayed with --seed.
        args.seed = int.from_bytes(os.urandom(4), "little") % 100000
        print(f"[rounds] drawn seed {args.seed} (replay with --seed {args.seed})",
              flush=True)
    os.makedirs(args.out, exist_ok=True)
    lib = None if args.no_model else TrajectoryLibrary.load(args.seed_lib)
    policy = None
    if not args.no_model:
        policy = StepLoRAPolicy(args.model, LoRAConfig(
            r=16, max_prompt_tokens=args.max_prompt_tokens,
            lr=args.inloop_lr if args.inloop_grpo else 2e-4))
        policy.load(args.init_ckpt)
        if args.inloop_grpo:
            # the KL anchor has to be the post-SFT adapter, not the base model
            policy.snapshot_reference()
            print("[rounds] in-loop GRPO enabled; KL anchored to the SFT adapter",
                  flush=True)
            if len(args.instances) > 1:
                print("[rounds] WARNING: in-loop learning with "
                      f"{len(args.instances)} instances shares one adapter across "
                      "tasks; run one instance per process for per-task weights",
                      flush=True)
        print(f"[rounds] loaded {args.init_ckpt} lora={policy.n_lora}", flush=True)

    results = {}
    arms = ["base", "window"] if args.pair else [a.strip() for a in
                                                   args.arms.split(",") if a.strip()]
    for arm in arms:
        # Each arm gets its own policy object.  The previous loop built the model
        # once, before the arm loop, so with in-loop learning the second arm
        # started from the first arm's updated adapter (and its optimizer state),
        # and "the only difference is the mechanism" was false.
        if not args.no_model:
            policy = StepLoRAPolicy(args.model, LoRAConfig(
                r=16, max_prompt_tokens=args.max_prompt_tokens,
                lr=args.inloop_lr if args.inloop_grpo else 2e-4))
            policy.load(args.init_ckpt)
            if args.inloop_grpo:
                policy.snapshot_reference()
            print(f"[rounds] arm {arm}: fresh adapter from {args.init_ckpt}",
                  flush=True)
        ev_arm = "tree" if arm in ("base", "window") else arm
        cfg = RoundConfig(rounds=args.rounds, candidates_per_round=args.candidates,
                          max_candidates_per_round=args.max_candidates,
                          max_total_candidates=args.max_total,
                          control=args.control,
                          control_temperature=args.control_temperature,
                          full_generate=args.full, temperature=args.temperature,
                          arm=ev_arm,
                          inloop_grpo=args.inloop_grpo,
                          inloop_epochs=args.inloop_epochs,
                          inloop_kl=args.inloop_kl,
                          inloop_clip=args.inloop_clip,
                          inloop_rollback_kl=args.inloop_rollback_kl,
                          inloop_sJ_frac=args.inloop_sJ_frac,
                          out_dir=args.out,
                          # the base arm is the same search without the window and
                          # without the alternative anchors, so the difference
                          # between the two arms is one mechanism
                          windows=(arm != "base"),
                          alt_anchor=(arm != "base"),
                          node_budget=args.node_budget, seed=args.seed)
        runner = RoundRunner(args.instances, policy, lib, cfg)
        res = runner.run()
        results[arm] = res
        with open(os.path.join(args.out, f"rounds_{arm}_s{args.seed}.json"), "w") as f:
            json.dump(res, f, indent=1, default=float)
        meta = {"arm": arm, "seed": args.seed, "max_rounds": args.rounds,
                "start": "best verified trajectory of this instance in the "
                         "rollout library (PPO-greedy and PDR are display-only)",
                "in_loop_learning": ("GRPO on this round's rollouts"
                                     if args.inloop_grpo else "none (fixed adapter)"),
                "initial_candidates": args.candidates,
                "max_candidates_per_round": args.max_candidates,
                "max_total_candidates": args.max_total,
                "control": args.control,
                "full_generate": args.full or "half of decided n",
                "temperature": args.temperature,
                "instances": ", ".join(args.instances),
                "init_ckpt": "rules only" if args.no_model else args.init_ckpt,
                "seed_lib": "—" if args.no_model else args.seed_lib,
                "cost": res["global_cost"]}
        extra = []
        finals = {x["instance"]: x.get("final_J") for x in res["instances"]}
        extra += [no_feasible_table(res), ""] if no_feasible_table(res) else []
        extra += [pdr_reference_md(args.instances, finals), ""]
        extra += [ops_table(res), ""] if ops_table(res) else []
        extra += [proposal_table(res), ""] if proposal_table(res) else []
        extra += [window_table(res), ""]
        extra += [continuation_table(res), ""] if continuation_table(res) else []
        extra += [grpo_table(res), ""] if grpo_table(res) else []
        for name in args.instances:
            extra += [control_table(res, name), ""]
        if res["trees"]:
            stats = list(res["trees"].values())[0]
            extra += ["## 树容量统计（第一个实例）", "",
                      "| 项 | 值 |", "|---|---|"] + \
                     [f"| {k} | {v} |" for k, v in stats.items()]
            extra += ["", "（各实例的完整树统计见 JSON。）"]
        write_report(os.path.join(args.out, f"report_{arm}_s{args.seed}.md"),
                     f"轮级自进化 · arm={arm} · seed={args.seed}", meta,
                     list(runner.ledgers.values()), extra=extra,
                     seed=str(args.seed))
        print(f"[rounds] arm={arm} done -> {args.out}", flush=True)
        if args.inloop_grpo:
            ck = os.path.join(args.out, f"adapter_{arm}_s{args.seed}.pt")
            runner.policy.save(ck, extra={"arm": arm, "seed": args.seed,
                                          "inloop_grpo": True})
            print(f"[rounds] updated adapter saved -> {ck}", flush=True)

    if len(results) >= 2:
        arms = list(results)
        rows = []
        for name in args.instances:
            a = next((x for x in results[arms[0]]["instances"]
                      if x["instance"] == name), {})
            b = next((x for x in results[arms[-1]]["instances"]
                      if x["instance"] == name), {})
            rows.append({"instance": name, "a_J": a.get("final_J"),
                         "b_J": b.get("final_J"),
                         "delta": (None if a.get("final_J") is None
                                   or b.get("final_J") is None
                                   else b["final_J"] - a["final_J"]),
                         "a_first": (a.get("improved_rounds") or ["—"])[0],
                         "b_first": (b.get("improved_rounds") or ["—"])[0],
                         "only_a": "yes" if a.get("final_J") is not None
                         and b.get("final_J") is None else "",
                         "only_b": "yes" if b.get("final_J") is not None
                         and a.get("final_J") is None else ""})
        with open(os.path.join(args.out, f"compare_{arms[0]}_vs_{arms[-1]}_s{args.seed}.md"),
                  "w") as f:
            f.write(f"# 配对比较：{arms[0]} vs {arms[-1]} (seed {args.seed})\n\n")
            f.write(paired_table(rows, arms[0], arms[-1]) + "\n")


if __name__ == "__main__":
    main()
