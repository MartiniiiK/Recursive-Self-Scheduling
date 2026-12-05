"""The three mechanism ablations, on a fixed library and a shared SFT start.

Every arm starts from the same adapter (``runs/lm_v2/sft.pt``), sees the same
fixed seed library, uses the same instance order for a given seed, and is
evaluated on the same schedule with the same number of samples.

  H1  update magnitude:   epochs per collected batch  {1, 4}
  H2  group exploration:  training sampling temperature {0.9, 1.3},
                          evaluation temperature and K fixed
  H3  advantage:          whole-trajectory broadcast vs per-state branch
                          estimate.  Both variants pay for the same diagnostic
                          branch rollouts; only the branch arm uses them.

Diagnostics are collected per iteration, not only at the end, because the
question is whether the update moves at all and whether the groups carry signal:

  * H1: KL(behaviour || updated), total variation, argmax-change fraction on
    the same batch, plus the extra backward cost of the extra epochs.
  * H2: distinct returns per group, distinct trajectories, all-deadlock rate,
    saturated-success rate, fraction of groups with non-zero advantage.
  * H3: top-1 agreement and Spearman correlation between the branch ordering
    q(s,a) and the policy ordering, before and after the update.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rsi.lora_lm import LoRAConfig, StepLoRAPolicy
from rsi.library import TrajectoryLibrary
from rsi.traj import reference_scale

from .evidence import frozen_evidence
from .exec import Job, JobResult, run_jobs, state_key
from .spec import Cost, list_instances, split_instances


@dataclass
class AblationConfig:
    axis: str = "h1"                    # h1 | h2 | h3
    variant: str = "epochs1"
    model: str = "/home/kyle/models/Qwen3-4B-Instruct-2507"
    init_ckpt: str = "runs/lm_v2/sft.pt"
    seed_lib: str = "runs/full/seed_library.json"
    out: str = "runs/lab/ablate"
    iters: int = 4
    instances_per_iter: int = 6
    group: int = 4
    eval_k: int = 4
    train_temp: float = 0.9
    eval_temp: float = 0.9
    epochs: int = 1
    kl_coef: float = 0.1
    kl_warmup: int = 0
    clip: float = 0.2
    lr: float = 1e-4
    seed: int = 0
    branch_states: int = 8
    suffix_steps: int = 300             # cap on one branch suffix rollout
    grpo_batch: int = 4                 # micro-batch for the differentiable pass
    eval_every: int = 1                 # same schedule for every arm
    max_steps: int = 4000
    max_prompt_tokens: int = 1600
    use_branch: bool = False            # consume branch advantages
    diag_branch: bool = False           # compute them anyway (broadcast control)
    evidence: str = "frozen"            # frozen | none
    save_ckpt: bool = False             # adapters are reproducible; disk is tight

    def to_dict(self) -> dict:
        return dict(self.__dict__)


# --------------------------------------------------------------- diagnostics
def distribution_diagnostics(policy, msgs, n_cands, old_dists,
                             temperature: float) -> dict:
    """KL(behaviour || updated), TV and argmax change on the same decisions."""
    if not msgs:
        return {}
    new = policy.choice_logprobs(msgs, n_cands, temperature=temperature,
                                 requires_grad=False)
    kls, tvs, changed = [], [], []
    for old_t, new_t in zip(old_dists, new):
        old = np.asarray(old_t.exp().detach().float().cpu(), dtype=np.float64)
        new_d = np.asarray(new_t.exp().detach().float().cpu(), dtype=np.float64)
        old = np.clip(old, 1e-12, None)
        new_d = np.clip(new_d, 1e-12, None)
        old = old / old.sum()
        new_d = new_d / new_d.sum()
        kls.append(float(np.sum(old * (np.log(old) - np.log(new_d)))))
        tvs.append(float(0.5 * np.abs(old - new_d).sum()))
        changed.append(float(np.argmax(old) != np.argmax(new_d)))
    return {"kl_old_new": float(np.mean(kls)),
            "tv_old_new": float(np.mean(tvs)),
            "argmax_changed": float(np.mean(changed))}


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x))
    return ranks


def ordering_agreement(q: Dict[int, float], probs: Dict[int, float]) -> dict:
    acts = [a for a in q if a in probs]
    if len(acts) < 2:
        return {"n": len(acts), "top1": None, "spearman": None}
    qv = np.array([q[a] for a in acts], dtype=np.float64)
    pv = np.array([probs[a] for a in acts], dtype=np.float64)
    top1 = float(acts[int(np.argmin(qv))] == acts[int(np.argmax(pv))])
    rq, rp = _ranks(qv), _ranks(-pv)
    if rq.std() < 1e-12 or rp.std() < 1e-12:
        rho = None
    else:
        rho = float(np.corrcoef(rq, rp)[0, 1])
    return {"n": len(acts), "top1": top1, "spearman": rho}


@contextlib.contextmanager
def frozen_adapter(policy: StepLoRAPolicy):
    """Run the *reference* adapter without disturbing the trainable one."""
    ref = getattr(policy, "_ref_state", None)
    if ref is None:
        yield policy
        return
    live = {k: v.detach().clone() for k, v in policy.model.state_dict().items()
            if "lora_" in k}
    policy._load_adapter_state(ref)
    try:
        yield policy
    finally:
        policy._load_adapter_state(live)


# ------------------------------------------------------------------- rollout
def _evidence_fn(lib: TrajectoryLibrary, kind: str):
    if kind == "none":
        return None
    return lambda job, prefix, state: frozen_evidence(lib, job.instance, state,
                                                      prefix)


def rollout_groups(policy, lib, instances: Sequence[str], group: int,
                   temperature: float, rng, cfg: AblationConfig,
                   meter: Cost) -> Dict[str, List[JobResult]]:
    jobs = [Job(instance=inst, tag=f"{inst}#{g}", proposal={"kind": "generate"})
            for inst in instances for g in range(group)]
    res = run_jobs(policy, lib, jobs, temperature, rng,
                   max_steps=cfg.max_steps,
                   evidence_fn=_evidence_fn(lib, cfg.evidence), meter=meter)
    out: Dict[str, List[JobResult]] = {i: [] for i in instances}
    for job, r in zip(jobs, res):
        out[r.job.instance].append(r)
    return out


def evaluate(policy, lib, instances: Sequence[str], k: int, temperature: float,
             rng, cfg: AblationConfig, meter: Cost) -> dict:
    jobs = [Job(instance=i, tag="eval") for i in instances for _ in range(k)]
    res = run_jobs(policy, lib, jobs, temperature, rng,
                   max_steps=cfg.max_steps,
                   evidence_fn=_evidence_fn(lib, cfg.evidence),
                   collect_prompts=False, meter=meter)
    rows: Dict[str, dict] = {}
    for r in res:
        row = rows.setdefault(r.job.instance, {"best_of_k": None, "succ": [],
                                               "rewards": []})
        row["succ"].append(1.0 if r.completed else 0.0)
        row["rewards"].append(r.reward)
        if r.makespan is not None:
            row["best_of_k"] = (r.makespan if row["best_of_k"] is None
                                else min(row["best_of_k"], r.makespan))
    out = {}
    for name, row in rows.items():
        out[name] = {"best_of_k": row["best_of_k"],
                     "succ": float(np.mean(row["succ"])),
                     "mean_r": float(np.mean(row["rewards"]))}
    solved = [v["best_of_k"] for v in out.values() if v["best_of_k"] is not None]
    return {"per_instance": out, "solved": len(solved),
            "success_rate": float(np.mean([v["succ"] for v in out.values()])),
            "mean_best_of_k": float(np.mean(solved)) if solved else None}


# ---------------------------------------------------------- branch advantage
def branch_advantages(policy, lib, results: Sequence[JobResult], rng,
                      cfg: AblationConfig, meter: Cost) -> Tuple[dict, dict]:
    """q(s,a) under the frozen policy for states where the group disagreed.

    Returns (advantage map keyed by (instance, state_key), diagnostics).  The
    map is only *used* when ``cfg.use_branch``; the diagnostics are computed for
    both variants so the control pays the same simulation and inference cost.
    """
    # 1. group the sampled decisions by exact state
    buckets: Dict[tuple, dict] = {}
    for r in results:
        for p in r.prompts:
            k = int(p["step"])
            if k >= len(r.trace.steps):
                continue
            st = r.trace.steps[k]["state"]
            key = (r.job.instance, state_key(st))
            b = buckets.setdefault(key, {"actions": {}, "prompt": p,
                                         "state": st, "trace": r.trace,
                                         "step": k})
            a = int(r.trace.steps[k]["chosen"])
            b["actions"][a] = b["actions"].get(a, 0) + 1

    contested = [(k, b) for k, b in buckets.items() if len(b["actions"]) >= 2]
    contested.sort(key=lambda kb: (-len(kb[1]["actions"]), kb[1]["step"]))
    selected = contested[:cfg.branch_states]

    adv: Dict[tuple, Dict[int, float]] = {}
    diag: Dict[tuple, dict] = {}
    jobs: List[Job] = []
    pair_keys: List[tuple] = []
    pair_actions: List[int] = []
    probs_by_key: Dict[tuple, Dict[int, float]] = {}
    for key, b in selected:
        inst = key[0]
        feats = [int(f["transition"]) for f in b["trace"].steps[b["step"]]["feasible"]]
        if len(feats) < 2:
            continue
        start = {"marking": b["state"]["marking"],
                 "remaining": b["state"]["remaining"],
                 "clock": float(b["trace"].steps[b["step"]]["clock"]),
                 "work": float(b["trace"].steps[b["step"]]["work_done"])}
        # The policy distribution over the enabled set is read *before* the
        # frozen-adapter block: ``reference_choice_logprobs`` restores the live
        # adapter when it returns, so calling it inside the block would silently
        # switch the suffix rollouts back to the updated policy.
        ref_lp = policy.reference_choice_logprobs(
            [b["prompt"]["msgs"]], [b["prompt"]["n_cands"]],
            temperature=cfg.train_temp)[0]
        probs_by_key[key] = {a: float(ref_lp[i].exp())
                             for i, a in enumerate(feats)}
        for a in feats:
            jobs.append(Job(instance=inst, tag="branch", plan=[int(a)],
                            start=start, continue_after_plan=True))
            pair_keys.append(key)
            pair_actions.append(int(a))

    if not jobs:
        return {}, {}
    # One batched suffix drive: every (state, action) pair shares the same
    # sequential decision rounds, so this costs one episode's wall clock instead
    # of one per branch.
    with frozen_adapter(policy):
        res = run_jobs(policy, lib, jobs, 1e-3, rng,
                       max_steps=cfg.suffix_steps, collect_prompts=False,
                       meter=meter)
    q_by_key: Dict[tuple, Dict[int, float]] = {}
    for key, a, r in zip(pair_keys, pair_actions, res):
        j_ref = reference_scale(key[0])
        q_by_key.setdefault(key, {})[a] = (float(r.makespan) if r.completed
                                          else 2.0 * j_ref)
    for key, q in q_by_key.items():
        probs = probs_by_key[key]
        feats = list(q)
        j_ref = reference_scale(key[0])
        # Branch returns are put on the same reward scale as the broadcast arm
        # (-J/J_ref for a completion, -2 for a deadlock) before normalising, so
        # the two advantages mixed in one batch are comparable.
        qr = {a: -q[a] / j_ref for a in feats}
        v = sum(probs.get(a, 0.0) * qr[a] for a in feats)
        sd = float(np.std([qr[a] for a in feats])) + 1e-8
        adv[key] = {a: (qr[a] - v) / sd for a in feats}
        diag[key] = {"q": q, "v": v, "probs": probs,
                     "agreement_ref": ordering_agreement(q, probs)}
    return adv, diag


def _live_agreement(policy, lib, results, diag: dict, cfg: AblationConfig) -> dict:
    """Same q ordering, but the live policy's preference on the same prompts."""
    rows = []
    by_key = {}
    for r in results:
        for p in r.prompts:
            k = int(p["step"])
            if k >= len(r.trace.steps):
                continue
            key = (r.job.instance, state_key(r.trace.steps[k]["state"]))
            if key in diag:
                by_key[key] = p
    keys = [k for k in diag if k in by_key]
    if not keys:
        return {"n": 0, "top1": None, "spearman": None}
    lp = policy.choice_logprobs([by_key[k]["msgs"] for k in keys],
                                [by_key[k]["n_cands"] for k in keys],
                                temperature=cfg.train_temp, requires_grad=False)
    top1, rhos = [], []
    for k, row in zip(keys, lp):
        feats = list(diag[k]["q"].keys())
        probs = {a: float(row[i].exp()) for i, a in enumerate(feats)}
        got = ordering_agreement(diag[k]["q"], probs)
        if got["top1"] is not None:
            top1.append(got["top1"])
        if got["spearman"] is not None:
            rhos.append(got["spearman"])
    return {"n": len(top1),
            "top1": float(np.mean(top1)) if top1 else None,
            "spearman": float(np.mean(rhos)) if rhos else None}


# ----------------------------------------------------------------------- main
def run(cfg: AblationConfig) -> dict:
    os.makedirs(cfg.out, exist_ok=True)
    log = open(os.path.join(cfg.out, "train_log.jsonl"), "w")

    def logline(d):
        log.write(json.dumps(d, default=float) + "\n")
        log.flush()

    names = list_instances()
    train, held = split_instances(names)
    lib = TrajectoryLibrary.load(cfg.seed_lib)
    rng = np.random.default_rng(cfg.seed)

    policy = StepLoRAPolicy(cfg.model, LoRAConfig(r=16, lr=cfg.lr,
                                                 max_prompt_tokens=cfg.max_prompt_tokens))
    policy.load(cfg.init_ckpt)
    policy.snapshot_reference()
    import torch
    policy.opt = torch.optim.AdamW([p for p in policy.model.parameters()
                                    if p.requires_grad],
                                   lr=cfg.lr, betas=(0.9, 0.99), weight_decay=0.0)
    print(f"[ablate] {cfg.axis}/{cfg.variant} lora={policy.n_lora}", flush=True)

    eval_subset = train[:max(4, cfg.instances_per_iter)]
    cost = Cost()
    base_held = evaluate(policy, lib, held, cfg.eval_k, cfg.eval_temp, rng, cfg, cost)
    # The train instances are exercised by the rollouts themselves; a second
    # evaluation set at every checkpoint doubles the cost of a run for a number
    # that is not used to compare arms.
    base_train = {"per_instance": {}, "solved": 0, "success_rate": 0.0,
                  "mean_best_of_k": None}
    logline({"stage": "baseline", "held": base_held, "train_sample": base_train})
    print(f"[baseline] held succ {base_held['success_rate']:.3f} "
          f"solved {base_held['solved']}/{len(held)} "
          f"best_of_k {base_held['mean_best_of_k']}", flush=True)

    order = list(train)
    np.random.default_rng(cfg.seed).shuffle(order)
    cursor = 0
    iters = []
    for it in range(cfg.iters):
        t0 = time.time()
        take = min(cfg.instances_per_iter, len(order))
        chosen = [order[(cursor + k) % len(order)] for k in range(take)]
        cursor += take
        meter = Cost()
        groups = rollout_groups(policy, lib, chosen, cfg.group, cfg.train_temp,
                                rng, cfg, meter)

        msgs, n_cands, idxs, old, adv = [], [], [], [], []
        group_rows = []
        all_results: List[JobResult] = []          # for branch diagnostics only
        graded_results: List[JobResult] = []       # aligned with msgs / adv
        for inst, g in groups.items():
            rewards = np.array([x.reward for x in g], dtype=np.float64)
            returns = sorted({round(float(x), 6) for x in rewards})
            n_traj = len({tuple(x.trace.actions) for x in g})
            group_rows.append({
                "instance": inst, "succ": int(sum(x.completed for x in g)),
                "mean_r": float(rewards.mean()), "best_r": float(rewards.max()),
                "n_distinct_rewards": len(returns), "n_distinct_traj": n_traj,
                "all_deadlock": bool(not any(x.completed for x in g)),
                "saturated": float(np.mean([1.0 if (x.completed and
                                                    x.reward > -1.0 and
                                                    abs(x.reward + 1.0) < 1e-3)
                                            else 0.0 for x in g])),
            })
            if rewards.std() < 1e-9:
                group_rows[-1]["skipped"] = "all-equal"
                all_results.extend(g)
                continue
            group_adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
            for gi, x in enumerate(g):
                all_results.append(x)
                graded_results.append(x)
                for p in x.prompts:
                    msgs.append(p["msgs"])
                    n_cands.append(p["n_cands"])
                    idxs.append(int(p["idx"]))
                    old.append(p["dist"])
                    adv.append(float(group_adv[gi]))

        # ---- H3: branch estimate replaces the broadcast where it exists
        branch_diag = {}
        agreement_live = {}
        if cfg.diag_branch and all_results:
            bm, branch_diag = branch_advantages(policy, lib, all_results, rng,
                                                cfg, meter)
            if cfg.use_branch and bm:
                # Replace the broadcast advantage wherever a branch estimate
                # exists; every other decision keeps the trajectory advantage.
                k2 = 0
                for r in graded_results:
                    for p in r.prompts:
                        k = int(p["step"])
                        key = ((r.job.instance,
                                state_key(r.trace.steps[k]["state"]))
                               if k < len(r.trace.steps) else None)
                        if key is not None and key in bm:
                            a = int(r.trace.steps[k]["chosen"])
                            if a in bm[key]:
                                adv[k2] = float(bm[key][a])
                        k2 += 1
            agreement_live = _live_agreement(policy, lib, all_results,
                                             branch_diag, cfg)
        cost = cost.merged(meter)

        nonzero = 0
        for r in group_rows:
            if not r.get("skipped"):
                nonzero += 1
        stats = {"stage": "rollout", "iter": it, "groups": group_rows,
                 "n_decisions": len(msgs),
                 "nonzero_adv_groups": nonzero,
                 "nonzero_adv_frac": nonzero / max(1, len(group_rows)),
                 "all_deadlock_frac": float(np.mean(
                     [1.0 if r["all_deadlock"] else 0.0 for r in group_rows])),
                 "distinct_rewards_mean": float(np.mean(
                     [r["n_distinct_rewards"] for r in group_rows])),
                 "distinct_traj_mean": float(np.mean(
                     [r["n_distinct_traj"] for r in group_rows])),
                 "saturated_mean": float(np.mean(
                     [r["saturated"] for r in group_rows])),
                 "branch_states": len(branch_diag),
                 "branch_agreement_ref": _agg_agreement(
                     [v["agreement_ref"] for v in branch_diag.values()]),
                 "branch_agreement_live": agreement_live,
                 "cost": meter.to_dict()}
        logline(stats)
        print(f"[rollout {it}] dec {len(msgs)} nonzero {nonzero}/{len(group_rows)} "
              f"distinct_r {stats['distinct_rewards_mean']:.2f} "
              f"branch {len(branch_diag)} ({time.time() - t0:.0f}s)", flush=True)

        if not msgs:
            print(f"[grpo {it}] nothing to learn (all groups flat)", flush=True)
            iters.append(stats)
            continue

        ref = policy.reference_choice_logprobs(msgs, n_cands,
                                               temperature=cfg.train_temp)
        kl_now = cfg.kl_coef * min(1.0, (it + 1) / max(1, cfg.kl_warmup)) \
            if cfg.kl_warmup > 0 else cfg.kl_coef
        ep_stats = []
        for _ in range(cfg.epochs):
            ep_stats.append(policy.choice_grpo_step(
                msgs, n_cands, idxs, adv, old, ref,
                temperature=cfg.train_temp, clip=cfg.clip, kl_coef=kl_now,
                batch_size=cfg.grpo_batch))
        update = {"stage": "update", "iter": it, "epochs": cfg.epochs,
                  "kl_coef": kl_now,
                  "pg_loss": float(np.mean([s.get("pg_loss", 0) for s in ep_stats])),
                  "kl": float(np.mean([s.get("kl", 0) for s in ep_stats])),
                  "clip_frac": float(np.mean([s.get("clip_frac", 0)
                                              for s in ep_stats])),
                  "grad_norm": float(np.mean([s.get("grad_norm", 0)
                                              for s in ep_stats])),
                  "secs": round(time.time() - t0, 1)}
        if cfg.axis == "h1":
            update.update(distribution_diagnostics(policy, msgs, n_cands, old,
                                                   cfg.train_temp))
            update["extra_backward_passes"] = (cfg.epochs - 1) * len(msgs)
        if cfg.diag_branch:
            update["branch_agreement_after"] = _live_agreement(
                policy, lib, all_results, branch_diag, cfg)
        logline(update)
        print(f"[update {it}] pg {update['pg_loss']:+.4f} kl {update['kl']:+.4f} "
              f"clip {update['clip_frac']:.2f} secs {update['secs']}", flush=True)

        ev_h = evaluate(policy, lib, held, cfg.eval_k, cfg.eval_temp, rng, cfg, cost)
        paired = _paired_delta(base_held, ev_h)
        rec = {"stage": "eval", "iter": it, "held": ev_h,
               "train_sample": {"per_instance": {}, "solved": 0,
                                "success_rate": 0.0, "mean_best_of_k": None},
               "delta_held_best": ((ev_h["mean_best_of_k"] or 0.0)
                                   - (base_held["mean_best_of_k"] or 0.0)),
               **paired}
        logline(rec)
        print(f"  [eval] held succ {ev_h['success_rate']:.3f} "
              f"solved {ev_h['solved']}/{len(held)} "
              f"mean_best {ev_h['mean_best_of_k']} | paired delta "
              f"{paired['delta_paired']} over {paired['paired_n']} common "
              f"(SFT solved {base_held['solved']})", flush=True)
        stats["update"] = update
        stats["eval"] = rec
        iters.append(stats)
        if cfg.save_ckpt:
            policy.save(os.path.join(cfg.out, f"step{it}.pt"))

    if cfg.save_ckpt:
        policy.save(os.path.join(cfg.out, "final.pt"))
    log.close()
    return {"config": cfg.to_dict(), "baseline": {"held": base_held,
                                                  "train_sample": base_train},
            "eval_instances": list(held),
            "iters": iters, "cost": cost.to_dict()}


def _paired_delta(base: dict, new: dict) -> dict:
    """Mean best-of-k difference over instances solved in *both* evaluations.

    Comparing the mean over each run's own solved set is not a paired statistic:
    an arm that solves fewer instances can look better because the instances it
    lost were the slow ones.  The paired set is reported together with its size
    and with the number of unpaired instances.
    """
    b = base.get("per_instance", {})
    n = new.get("per_instance", {})
    common = [k for k in b if b[k].get("best_of_k") is not None
              and n.get(k, {}).get("best_of_k") is not None]
    if not common:
        return {"delta_paired": None, "paired_n": 0, "unpaired_n": len(b)}
    d = float(np.mean([n[k]["best_of_k"] - b[k]["best_of_k"] for k in common]))
    return {"delta_paired": d, "paired_n": len(common),
            "unpaired_n": len(b) - len(common),
            "paired_instances": common}


def _agg_agreement(rows: Sequence[dict]) -> dict:
    top1 = [r["top1"] for r in rows if r.get("top1") is not None]
    rho = [r["spearman"] for r in rows if r.get("spearman") is not None]
    return {"n": len(top1),
            "top1": float(np.mean(top1)) if top1 else None,
            "spearman": float(np.mean(rho)) if rho else None}
