"""SkillRL's two training stages, applied to step-level dispatching.

Stage 1 -- cold-start SFT
    For every decision point of an elite trajectory in the library, the model is shown
    the same prompt the Agent sees at inference time and trained to emit the action
    that trajectory took.  Without this the policy starts from a base model that has
    never seen the task, and a policy-gradient step on 36 sequential decisions has
    essentially no chance of finding an improvement on its own.

Stage 2 -- GRPO
    For one instance, sample ``G`` complete trajectories with the current policy, keep
    the group's own mean reward as the baseline (this is what removes the value
    network), and take a clipped policy-gradient step with a KL penalty to the frozen
    reference.  The reference is free: switching the LoRA adapters off reproduces the
    pre-training model exactly, because ``B`` starts at zero.

    A trajectory is the response, so the trajectory-level advantage is broadcast to all
    of its decisions, and the ratio is computed per decision.  Groups whose rewards are
    all equal carry no signal and are skipped, which happens often: a whole group can
    deadlock on the same instance.

Reward
    ``r = -J / W`` for a completed schedule and ``-(2 + partial/W)`` for a deadlock,
    where ``W`` is the instance's total processing work.  Any legal schedule costs at
    most about one work unit, so a deadlock is strictly worse than the slowest legal
    outcome.  This is the bug that invalidated the earlier rule-level GRPO run, where
    the deadlock term was anchored on a reference makespan and made dying late
    attractive.

Run:
  python tools/train_sft_grpo.py --seed-lib runs/full/seed_library.json --out runs/lm
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import types
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora")
sys.path.insert(0, "/home/kyle/RSS")

import numpy as np  # noqa: E402

from rsi.library import FULL, ELITE, TrajectoryLibrary  # noqa: E402
from rsi.lora_lm import LoRAConfig, StepLoRAPolicy, canonical_choice, parse_transition  # noqa: E402
from rsi.propose import FEATURE_LABELS, render_candidates, render_state  # noqa: E402
from rsi.propose import SYSTEM_GENERATE  # noqa: E402
from rsi.rollout import Roller  # noqa: E402
from rsi.traj import EpisodeTask  # noqa: E402

ROOT = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/workspace" if False else "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"


def list_instances():
    names = [os.path.basename(f)[:-len("_init.txt")]
             for f in glob.glob(os.path.join(ROOT, "*_init.txt"))]
    return sorted(names)


class Cache:
    def __init__(self):
        self.d = {}

    def get(self, n):
        if n not in self.d:
            self.d[n] = Roller(n)
        return self.d[n]


# ------------------------------------------------------------------ prompt build
def messages_from_record(rec: dict, instance: str, lib: TrajectoryLibrary,
                         work_total: float, use_library: bool = True) -> List[dict]:
    """Rebuild the exact prompt the Agent saw at a recorded decision point."""
    shim = types.SimpleNamespace(
        sim=types.SimpleNamespace(M=np.asarray(rec["state"]["marking"])),
        clock=float(rec["clock"]), fired_work=float(rec["work_done"]),
        W=work_total, steps=[None] * int(rec["i"]))
    raw = {}
    for cand in rec["feasible"]:
        for k, v in (cand.get("raw") or {}).items():
            raw.setdefault(k, []).append(float(v))
    raw = {k: np.asarray(v) for k, v in raw.items()}
    acts = [c["transition"] for c in rec["feasible"]]

    blocks = []
    if use_library:
        got = lib.retrieve(instance, rec)
        if got:
            blocks.append("# Reusable schedules and continuations retrieved from the "
                          "trajectory library\n" + lib.render(got, max_tokens=600))
    blocks.append("# Current state\n" + render_state(shim, instance, lib))
    blocks.append(
        f"# Enabled transitions ({len(acts)}); choose exactly one\n"
        "Columns: op = processing time of the operation this transition fires, "
        "crit_left = longest remaining processing path after it, "
        "job_left = remaining work of its job, advance = clock time this firing "
        "consumes, slack_left = smallest remaining time on its input tokens, "
        "unlocks/holds = enabled transitions gained/kept, conflicts = enabled "
        "transitions sharing an input place, queued = tokens waiting at its output "
        "place, wait_rank = 0 means it has waited longest.\n"
        + render_candidates(raw, acts))
    blocks.append("Reply with one line: CHOICE: <transition id>")
    return [{"role": "system", "content": SYSTEM_GENERATE},
            {"role": "user", "content": "\n\n".join(blocks)}]


def sft_examples(lib: TrajectoryLibrary, instances: Sequence[str],
                 cache: Cache, per_instance: int, max_steps: int) -> List[dict]:
    """Decision points from the best complete trajectories, best schedule first."""
    out = []
    for inst in instances:
        fam = lib.family(inst)
        sols = [e for e in lib.family_entries(fam, FULL)
                if e.instance == inst and e.makespan is not None]
        if not sols:
            continue
        sols.sort(key=lambda e: e.makespan)
        W = float(np.sum(np.asarray(cache.get(inst).pf.job_work, dtype=np.float64)))
        for e in sols[:per_instance]:
            for rec in e.steps[:max_steps]:
                if len(rec["feasible"]) < 2:
                    continue                    # a forced move teaches nothing
                out.append({"instance": inst, "record": rec, "W": W,
                            "answer": canonical_choice(rec["chosen"]),
                            "makespan": e.makespan})
    return out


# ------------------------------------------------------------------ GRPO rollout
def rollout_group(policy: StepLoRAPolicy, lib: TrajectoryLibrary, cache: Cache,
                  instance: str, group: int, temperature: float,
                  use_library: bool = True) -> List[dict]:
    """Sample ``group`` complete trajectories for one instance, batched step by step."""
    tasks = [EpisodeTask(cache.get(instance), instance) for _ in range(group)]
    recs = [[] for _ in range(group)]

    while True:
        active = [i for i, t in enumerate(tasks) if t.running]
        if not active:
            break
        prompts, pending = [], []
        for i in active:
            t = tasks[i]
            acts, raw = t.peek_raw()
            if not acts:
                continue
            if len(acts) < 2:
                # forced move: take it without spending a generation call
                t.take(0)
                continue
            msgs = _msgs_from_task(t, lib, instance, raw, acts, use_library)
            prompts.append(policy.render(msgs))
            pending.append((i, acts, msgs))
        if not pending:
            continue
        texts = policy.generate(prompts, temperature=temperature)
        for (i, acts, msgs), txt in zip(pending, texts):
            a = parse_transition(txt, acts)
            if a is None:
                a = acts[0]             # reject the sample, keep the episode finite
            idx = acts.index(a)
            recs[i].append({"msgs": msgs, "answer": canonical_choice(a)})
            tasks[i].take(idx)

    results = []
    for i, t in enumerate(tasks):
        ep = t.result()
        done = ep.outcome == "completed"
        if done:
            r = -ep.makespan / t.W
        else:
            frac = t.steps[-1]["work_fraction"] if t.steps else 0.0
            r = -(2.0 + frac)
        results.append({"episode": ep, "reward": r, "completed": done,
                        "steps": recs[i], "instance": instance, "W": t.W})
    return results


def _msgs_from_task(t, lib, instance, raw, acts, use_library):
    from rsi.propose import messages_generate
    return messages_generate(t, instance, lib, raw, acts, use_library=use_library)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-lib", default="runs/full/seed_library.json")
    ap.add_argument("--out", default="runs/lm")
    ap.add_argument("--model", default="/home/kyle/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--sft-steps", type=int, default=120)
    ap.add_argument("--sft-batch", type=int, default=4)
    ap.add_argument("--sft-per-instance", type=int, default=2)
    ap.add_argument("--grpo-iters", type=int, default=12)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--instances-per-iter", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--kl-coef", type=float, default=0.02)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--max-sft-steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    cache = Cache()
    lib = TrajectoryLibrary.load(args.seed_lib)

    names = list_instances()
    idx = np.random.default_rng(0).permutation(len(names))
    held = sorted(names[i] for i in idx[:6])
    train = sorted(names[i] for i in idx[6:])
    if args.train_limit:
        train = train[:args.train_limit]
    print(f"train {len(train)} heldout {len(held)}", flush=True)

    policy = StepLoRAPolicy(args.model, LoRAConfig(r=args.lora_r, lr=args.lr))
    print(f"lora modules: {policy.n_lora}", flush=True)

    log = open(os.path.join(args.out, "train_log.jsonl"), "w")

    # ---- stage 1: SFT
    data = sft_examples(lib, train, cache, args.sft_per_instance, args.max_sft_steps)
    print(f"sft examples: {len(data)}", flush=True)
    if not data:
        raise SystemExit("no SFT data: the seed library has no complete trajectory")
    order = rng.permutation(len(data))
    step_i = 0
    for s in range(args.sft_steps):
        batch = [data[j] for j in order[(s * args.sft_batch) % len(order):
                                        (s * args.sft_batch) % len(order) + args.sft_batch]]
        if len(batch) < 2:
            batch = [data[j] for j in order[:args.sft_batch]]
        msgs = [messages_from_record(d["record"], d["instance"], lib, d["W"]) for d in batch]
        ans = [d["answer"] for d in batch]
        st = policy.sft_step(msgs, ans)
        step_i += 1
        if s % 10 == 0 or s == args.sft_steps - 1:
            print(f"sft {s:3d} loss {st.get('sft_loss', float('nan')):.4f} "
                  f"logp {st.get('mean_logprob', float('nan')):.4f}", flush=True)
            log.write(json.dumps({"stage": "sft", "step": s, **st}) + "\n")
            log.flush()
    policy.save(os.path.join(args.out, "sft.pt"), extra={"sft_steps": step_i})
    # The KL anchor for GRPO is this checkpoint, not the base model.
    policy.snapshot_reference()
    print(f"SFT done -> {args.out}/sft.pt", flush=True)

    # ---- stage 2: GRPO
    for it in range(args.grpo_iters):
        t0 = time.time()
        chosen = [train[(it * args.instances_per_iter + k) % len(train)]
                  for k in range(args.instances_per_iter)]
        all_msgs, all_ans, all_adv, all_old, all_ref = [], [], [], [], []
        stats_rows = []
        for inst in chosen:
            group_out = rollout_group(policy, lib, cache, inst, args.group,
                                      args.temperature)
            rewards = np.array([g["reward"] for g in group_out], dtype=np.float64)
            if rewards.std() < 1e-9:
                stats_rows.append({"instance": inst, "skipped": "all-equal",
                                   "succ": int(sum(g["completed"] for g in group_out))})
                continue
            adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
            msgs, ans, a_flat = [], [], []
            for gi, g in enumerate(group_out):
                for s in g["steps"]:
                    msgs.append(s["msgs"])
                    ans.append(s["answer"])
                    a_flat.append(float(adv[gi]))
            if not msgs:
                continue
            old = policy.score(msgs, ans)
            ref = policy.reference_logprobs(msgs, ans)
            all_msgs += msgs
            all_ans += ans
            all_adv += a_flat
            all_old += old
            all_ref += ref
            stats_rows.append({"instance": inst, "succ": int(sum(g["completed"] for g in group_out)),
                               "mean_r": float(rewards.mean()), "best_r": float(rewards.max()),
                               "n_decisions": len(msgs)})
        if not all_msgs:
            print(f"grpo {it}: nothing to learn (all groups flat)", flush=True)
            log.write(json.dumps({"stage": "grpo", "iter": it, "skipped": True}) + "\n")
            log.flush()
            continue
        st = policy.grpo_step(all_msgs, all_ans, all_adv, all_old, all_ref,
                              clip=args.clip, kl_coef=args.kl_coef)
        rec = {"stage": "grpo", "iter": it, "n_decisions": len(all_msgs),
               "secs": round(time.time() - t0, 1), "groups": stats_rows, **st}
        print(f"grpo {it:3d} dec {len(all_msgs):5d} pg {st.get('pg_loss', 0):+.4f} "
              f"kl {st.get('kl', 0):+.4f} clip {st.get('clip_frac', 0):.2f} "
              f"({rec['secs']}s) groups={[ (g['instance'][:14], g.get('succ'), g.get('skipped')) for g in stats_rows ]}",
              flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        policy.save(os.path.join(args.out, f"grpo_step{it}.pt"))

    policy.save(os.path.join(args.out, "final.pt"))
    log.close()
    print(f"done -> {args.out}/final.pt", flush=True)


if __name__ == "__main__":
    main()
