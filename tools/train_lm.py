"""SkillRL's SFT + GRPO stages for step-level dispatching, built to run long.

This is the canonical trainer; ``train_sft_grpo.py`` was the smoke version kept only
for reference.  Everything here is aimed at "run for hours and still be trustworthy":

* **All instances in flight at once.**  Generation is the bottleneck and it is
  sequential in time, so the only way to use the GPU is to keep many independent
  trajectories in the batch.  ``rollout_many`` walks every (instance, group member)
  pair in one interleaved loop, so the cost per instance falls as the batch grows
  instead of staying flat.
* **Bounded policy step.**  One Adam step on ~130 decisions moved the KL to the SFT
  checkpoint by 2.99 in a single iteration, which throws the cold start away.  The
  same batch is now reused for ``--grpo-epochs`` passes, the learning rate defaults
  lower, and the KL weight defaults higher and ramps in.
* **Evaluation against the SFT checkpoint.**  Without it there is no way to see
  whether any of this helps.  Held-out instances are measured with best-of-k sampling
  and compared against the same measurement taken right after SFT.

Run:
  python tools/train_lm.py --out runs/lm --grpo-iters 12 --instances-per-iter 8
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

from rsi.library import FULL, TrajectoryLibrary  # noqa: E402
from rsi.lora_lm import LoRAConfig, StepLoRAPolicy  # noqa: E402
from rsi.propose import render_candidates, render_state, SYSTEM_GENERATE  # noqa: E402
from rsi.propose import messages_generate  # noqa: E402
from rsi.rollout import Roller  # noqa: E402
from rsi.traj import EpisodeTask  # noqa: E402

ROOT = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"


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
    raw: Dict[str, List[float]] = {}
    for cand in rec["feasible"]:
        for k, v in (cand.get("raw") or {}).items():
            raw.setdefault(k, []).append(float(v))
    raw_np = {k: np.asarray(v) for k, v in raw.items()}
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
        + render_candidates(raw_np, acts))
    blocks.append("Reply with one line: CHOICE: <letter>")
    return [{"role": "system", "content": SYSTEM_GENERATE},
            {"role": "user", "content": "\n\n".join(blocks)}]


def sft_examples(lib: TrajectoryLibrary, instances: Sequence[str],
                 cache: Cache, per_instance: int, max_steps: int) -> List[dict]:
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
                marks = [int(c["transition"]) for c in rec["feasible"]]
                out.append({"instance": inst, "record": rec, "W": W,
                            "n_cands": len(marks),
                            "target": marks.index(int(rec["chosen"])),
                            "makespan": e.makespan})
    return out


# --------------------------------------------------------------- interleaved rollout
def rollout_many(policy: StepLoRAPolicy, lib: TrajectoryLibrary, cache: Cache,
                 instances: Sequence[str], group: int, temperature: float,
                 rng, use_library: bool = True) -> Dict[str, List[dict]]:
    """Sample ``group`` trajectories for every instance, all in flight together.

    Each round prompts every active trajectory and sends the whole batch to the model
    in one call.  With a single instance the batch is only ``group`` wide and the GPU
    idles; with ten instances it is ``10 * group`` wide at nearly the same wall-clock
    cost per round, which is what makes a long run affordable.

    The action is drawn from the categorical the model puts on the enabled set, and the
    distribution it was drawn from is stored with the decision.  That stored
    distribution is ``pi_old`` for the policy-gradient ratio; scoring the answer after
    the fact, as an earlier version did, would compare the update against a number that
    was never the probability of the choice.
    """
    tasks: List[EpisodeTask] = []
    recs: List[List[dict]] = []
    for inst in instances:
        for _ in range(group):
            tasks.append(EpisodeTask(cache.get(inst), inst))
            recs.append([])

    while True:
        active = [i for i, t in enumerate(tasks) if t.running]
        if not active:
            break
        msgs_batch, n_batch, pending = [], [], []
        progressed = False
        for i in active:
            t = tasks[i]
            acts, raw = t.peek_raw()
            if not acts:
                continue
            if len(acts) < 2:
                t.take(0)                # forced move, no reason to ask the model
                progressed = True
                continue
            msgs = messages_generate(t, t.instance, lib, raw, acts,
                                     use_library=use_library)
            msgs_batch.append(msgs)
            n_batch.append(len(acts))
            pending.append(i)
        if msgs_batch:
            idxs, _lps, dists = policy.sample_choices(
                rng, msgs_batch, n_batch, temperature=temperature)
            for j, i in enumerate(pending):
                recs[i].append({"msgs": msgs_batch[j], "n_cands": n_batch[j],
                                "idx": idxs[j], "dist": dists[j],
                                # Position of this decision in the episode.  Forced
                                # moves are taken without a prompt, so the recorded
                                # decisions are a subsequence of the episode steps and
                                # the index is what maps one onto the other.
                                "step": len(tasks[i].steps)})
                tasks[i].take(idxs[j])
            progressed = True
        if not progressed:
            break

    out: Dict[str, List[dict]] = {inst: [] for inst in instances}
    for i, t in enumerate(tasks):
        ep = t.result()
        done = ep.outcome == "completed"
        # The canonical episode score: -J/J_ref for a completion, exactly -1 for a
        # deadlock.  Re-deriving a reward here would reintroduce the mismatch between
        # what the score means and what the group advantage is computed from.
        r = float(sum(ep.rewards))
        out[t.instance].append({"reward": r, "completed": done, "steps": recs[i],
                                "makespan": ep.makespan,
                                "ep_rewards": list(ep.rewards)})
    return out


def evaluate(policy: StepLoRAPolicy, lib: TrajectoryLibrary, cache: Cache,
             instances: Sequence[str], k: int, temperature: float, rng,
             use_library: bool = True) -> dict:
    """Best-of-k makespan and success rate: the numbers a gain has to show up in."""
    res = rollout_many(policy, lib, cache, instances, group=k,
                       temperature=temperature, rng=rng, use_library=use_library)
    rows = {}
    for inst, g in res.items():
        good = [x["makespan"] for x in g if x["completed"]]
        rows[inst] = {"best_of_k": min(good) if good else None,
                      "succ": float(np.mean([x["completed"] for x in g])),
                      "mean_r": float(np.mean([x["reward"] for x in g]))}
    solved = [v["best_of_k"] for v in rows.values() if v["best_of_k"] is not None]
    return {"per_instance": rows,
            "success_rate": float(np.mean([v["succ"] for v in rows.values()])),
            "solved": len(solved),
            "mean_best_of_k": float(np.mean(solved)) if solved else None}


def _optimizer(policy: StepLoRAPolicy, lr: float):
    import torch
    return torch.optim.AdamW([p for p in policy.model.parameters() if p.requires_grad],
                             lr=lr, betas=(0.9, 0.99), weight_decay=0.0)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-lib", default="runs/full/seed_library.json")
    ap.add_argument("--out", default="runs/lm")
    ap.add_argument("--model", default="/home/kyle/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--sft-steps", type=int, default=400)
    ap.add_argument("--sft-batch", type=int, default=4)
    ap.add_argument("--sft-per-instance", type=int, default=3)
    ap.add_argument("--sft-lr", type=float, default=2e-4)
    ap.add_argument("--grpo-iters", type=int, default=12)
    ap.add_argument("--grpo-epochs", type=int, default=2)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--instances-per-iter", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--kl-coef", type=float, default=0.1)
    ap.add_argument("--kl-warmup", type=int, default=2)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--eval-k", type=int, default=4)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--keep-best", action="store_true",
                    help="refuse to export a policy that is worse than the run's own "
                         "best so far: after every evaluation the adapter is compared "
                         "against the incumbent and rolled back if it lost.  Without "
                         "this the run exports whatever the last iteration happened to "
                         "produce, so a finished run can be worse than its own start.")
    ap.add_argument("--init-from", default="",
                    help="load an existing adapter and skip SFT.  An ablation arm has "
                         "to start from the same SFT checkpoint as the run it is "
                         "compared against, both so the comparison is paired and so the "
                         "arm does not pay for SFT again.")
    ap.add_argument("--init-ckpt", default="",
                    help="load this adapter and skip SFT; the KL anchor becomes it")
    ap.add_argument("--advantage", choices=("trajectory", "decision"),
                    default="trajectory",
                    help="trajectory: one advantage per episode, broadcast to its "
                         "decisions; decision: the episode's remaining reward at that "
                         "step, normalised inside the group")
    ap.add_argument("--max-sft-steps", type=int, default=40)
    ap.add_argument("--max-prompt-tokens", type=int, default=1600,
                    help="left-truncate prompts beyond this; the candidate table and "
                         "the instruction sit at the end, so they are always kept")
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

    policy = StepLoRAPolicy(args.model, LoRAConfig(r=args.lora_r, lr=args.sft_lr,
                                                  max_prompt_tokens=args.max_prompt_tokens))
    print(f"lora modules: {policy.n_lora} grad_ckpt={policy.gc_on}", flush=True)
    if args.init_from:
        # Zero SFT steps is the whole implementation: the loop below then does
        # nothing, and the save / reference snapshot that follow anchor the KL to the
        # loaded adapter, which is exactly the state an ablation arm must start from.
        policy.load(args.init_from)
        args.sft_steps = 0
        print(f"init from {args.init_from}: SFT skipped", flush=True)
    log = open(os.path.join(args.out, "train_log.jsonl"), "w")

    def logline(d):
        log.write(json.dumps(d) + "\n")
        log.flush()

    # ---- stage 1: SFT
    if args.init_ckpt:
        # Reuse a finished SFT adapter.  SFT is deterministic given the seed, so
        # repeating it for every ablation arm costs the same half hour four times and
        # adds nothing but a chance for the arms to differ for the wrong reason.
        policy.load(args.init_ckpt)
        policy.snapshot_reference()
        policy.opt = _optimizer(policy, args.lr)
        print(f"SFT skipped, adapter loaded from {args.init_ckpt}", flush=True)
        logline({"stage": "sft", "skipped": True, "init_ckpt": args.init_ckpt})
    else:
        data = sft_examples(lib, train, cache, args.sft_per_instance, args.max_sft_steps)
        print(f"sft examples: {len(data)}", flush=True)
        if not data:
            raise SystemExit("no SFT data: the seed library has no complete trajectory")
        order = rng.permutation(len(data))
        for s in range(args.sft_steps):
            lo = (s * args.sft_batch) % len(order)
            idxs = order[lo:lo + args.sft_batch]
            if len(idxs) == 0:
                # Only guard against an empty slice.  Testing for fewer than two
                # samples here made ``--sft-batch 1`` cycle on the same single example
                # forever: the loss fell to zero because the model memorised it, not
                # because it learned the task.
                idxs = order[:args.sft_batch]
            batch = [data[j] for j in idxs]
            msgs = [messages_from_record(d["record"], d["instance"], lib, d["W"])
                    for d in batch]
            # The same temperature is used here, when sampling, and in the GRPO
            # update.  Temperature is part of the definition of the policy being
            # optimised, so all three stages have to agree on it or the ratio and the
            # KL describe different distributions.
            st = policy.choice_sft_step(msgs, [d["n_cands"] for d in batch],
                                        [d["target"] for d in batch],
                                        temperature=args.temperature)
            if s % 25 == 0 or s == args.sft_steps - 1:
                print(f"sft {s:4d} loss {st.get('sft_loss', float('nan')):.4f} "
                      f"logp {st.get('mean_logprob', float('nan')):.4f}", flush=True)
                logline({"stage": "sft", "step": s, **st})
        policy.save(os.path.join(args.out, "sft.pt"),
                    extra={"sft_steps": args.sft_steps})
        policy.snapshot_reference()      # KL anchor is this checkpoint, not the base
        policy.opt = _optimizer(policy, args.lr)
        print(f"SFT done -> {args.out}/sft.pt", flush=True)

    best_path = os.path.join(args.out, "best.pt")
    best_score = None
    if args.keep_best:
        policy.save(best_path)      # the incumbent starts as the SFT policy

    def accept(ev):
        """Secondary safety net for the exported weights; not the deliverable rule.

        The deliverable is protected per instance by ``_update_delivered`` below, which
        is what the handoff document requires.  This pooled comparison only decides
        which adapter file is called ``final.pt``, and it is deliberately looser: it
        allows one instance to regress while another improves.  Use it to avoid
        exporting an obviously bad checkpoint, never to demonstrate that nothing got
        worse.

        Compares two evaluations: solve more instances first, then be faster on them.

        ``best_of_k`` is not comparable when the number of solved instances changes,
        and the solved count alone ignores quality, so the two are compared in that
        order.  An unsolved instance contributes no makespan and no bonus, which is the
        intended asymmetry: coverage can only be traded for speed, never the reverse.
        """
        vals = [v["best_of_k"] for v in ev["per_instance"].values()
                if v["best_of_k"] is not None]
        return (len(vals), -(sum(vals) / len(vals)) if vals else float("-inf"))

    # ---- SFT baseline: everything later is measured against this
    eval_subset = train[:max(4, args.instances_per_iter)]
    base_held = evaluate(policy, lib, cache, held, args.eval_k, args.temperature, rng)
    base_train = evaluate(policy, lib, cache, eval_subset, args.eval_k,
                          args.temperature, rng)
    logline({"stage": "baseline", "held": base_held, "train_sample": base_train})

    # ---- per-instance protected best (the deliverable, not the weights)
    # Each instance keeps its own best replayable makespan.  A round replaces it only
    # on a strict improvement and a tie keeps the incumbent, so the delivered value per
    # instance is monotone no matter how the policy wanders.  This is tracked per
    # instance rather than pooled because a pooled score lets one instance get worse as
    # long as another gets better, which is exactly the trade the requirement forbids.
    delivered: Dict[str, dict] = {}

    def _seed_baseline(ev):
        for name, v in ev["per_instance"].items():
            delivered.setdefault(name, {"J": v.get("best_of_k"), "source": "SFT",
                                        "begin": v.get("best_of_k"),
                                        "candidate": v.get("best_of_k")})

    _seed_baseline(base_held)
    _seed_baseline(base_train)

    def _update_delivered(ev_h, ev_t, it):
        """Fold one round's evaluation into the deliverable, returning its rows."""
        rows, improved, degraded = [], 0, 0
        seen = {}
        for ev in (ev_h, ev_t):
            for name, v in ev["per_instance"].items():
                seen[name] = v.get("best_of_k")
        for name, cand in seen.items():
            d = delivered.setdefault(name, {"J": None, "source": "尚无可行解",
                                            "begin": None, "candidate": None})
            begin = d["J"]
            if cand is not None and (begin is None or cand < begin):
                d["J"] = cand
                d["source"] = f"it{it}"
                improved += 1
            elif cand is not None and begin is not None and cand > begin:
                degraded += 1
            rows.append({"instance": name, "round_begin": begin, "candidate": cand,
                         "round_end": d["J"], "improved": bool(
                             cand is not None and (begin is None or cand < begin)),
                         "degraded": bool(cand is not None and begin is not None
                                          and cand > begin)})
        return rows, improved, degraded
    print(f"[baseline] held succ {base_held['success_rate']:.3f} "
          f"solved {base_held['solved']}/{len(held)} "
          f"best_of_k {base_held['mean_best_of_k']}", flush=True)

    # ---- stage 2: GRPO
    order_inst = list(train)
    rng.shuffle(order_inst)
    cursor = 0
    for it in range(args.grpo_iters):
        t0 = time.time()
        take = min(args.instances_per_iter, len(order_inst))
        chosen = [order_inst[(cursor + k) % len(order_inst)] for k in range(take)]
        cursor += take

        groups = rollout_many(policy, lib, cache, chosen, args.group, args.temperature,
                              rng)
        msgs_all, n_all, tgt_all, adv_all, old_all = [], [], [], [], []
        rows = []
        skip = 0
        for inst, g in groups.items():
            rewards = np.array([x["reward"] for x in g], dtype=np.float64)
            succ = int(sum(x["completed"] for x in g))
            rows.append({"instance": inst, "succ": succ,
                         "mean_r": float(rewards.mean()), "best_r": float(rewards.max())})
            if rewards.std() < 1e-9:
                skip += 1
                continue
            adv = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
            # Decision-level credit: the reward still to be collected from that step
            # onward, normalised inside the group.  A trajectory-level advantage gives
            # every decision of a slow episode the same sign even when most of those
            # decisions were right and one was wrong, which is the failure mode that a
            # step-level formulation is meant to remove.
            to_go = []
            for x in g:
                ep_r = np.asarray(x.get("ep_rewards") or [], dtype=np.float64)
                suffix = np.concatenate([np.cumsum(ep_r[::-1])[::-1], [0.0]])
                to_go.append([float(suffix[min(int(s["step"]), len(suffix) - 1)])
                              for s in x["steps"]])
            flat = np.array([v for row in to_go for v in row], dtype=np.float64)
            if args.advantage == "decision" and flat.size and flat.std() > 1e-9:
                adv_dec = (flat - flat.mean()) / (flat.std() + 1e-8)
            else:
                adv_dec = None
            k = 0
            for gi, x in enumerate(g):
                for s in x["steps"]:
                    msgs_all.append(s["msgs"])
                    n_all.append(s["n_cands"])
                    tgt_all.append(s["idx"])
                    old_all.append(s["dist"])
                    adv_all.append(float(adv_dec[k]) if adv_dec is not None
                                   else float(adv[gi]))
                    k += 1
        if not msgs_all:
            print(f"grpo {it}: every group flat, nothing to learn", flush=True)
            logline({"stage": "grpo", "iter": it, "skipped": skip})
            continue

        # ``pi_old`` comes from the sampler; the reference is the frozen SFT policy on
        # the same candidate set.  Nothing is re-scored after the fact.
        ref = policy.reference_choice_logprobs(msgs_all, n_all,
                                               temperature=args.temperature)
        # KL weight ramps in: early on the policy has no reason to drift hard, and a
        # large penalty at that point only adds noise to an already noisy gradient.
        kl_now = args.kl_coef * min(1.0, (it + 1) / max(1, args.kl_warmup))
        ep_stats = []
        for _ in range(args.grpo_epochs):
            ep_stats.append(policy.choice_grpo_step(
                msgs_all, n_all, tgt_all, adv_all, old_all, ref,
                temperature=args.temperature, clip=args.clip, kl_coef=kl_now))
        rec = {"stage": "grpo", "iter": it, "n_decisions": len(msgs_all),
               "n_instances": len(chosen), "skipped_groups": skip,
               "train_succ": float(np.mean([r["succ"] / args.group for r in rows])),
               "train_mean_r": float(np.mean([r["mean_r"] for r in rows])),
               "train_best_r": float(np.max([r["best_r"] for r in rows])),
               "kl_coef": kl_now,
               "pg_loss": float(np.mean([s.get("pg_loss", 0) for s in ep_stats])),
               "kl": float(np.mean([s.get("kl", 0) for s in ep_stats])),
               "clip_frac": float(np.mean([s.get("clip_frac", 0) for s in ep_stats])),
               "secs": round(time.time() - t0, 1)}
        print(f"grpo {it:3d} inst {len(chosen):2d} dec {len(msgs_all):5d} "
              f"succ {rec['train_succ']:.3f} r {rec['train_mean_r']:+.4f} | "
              f"pg {rec['pg_loss']:+.4f} kl {rec['kl']:+.4f} "
              f"clip {rec['clip_frac']:.2f} ({rec['secs']}s)", flush=True)
        logline(rec)

        if (it + 1) % args.eval_every == 0:
            ev_h = evaluate(policy, lib, cache, held, args.eval_k, args.temperature, rng)
            ev_t = evaluate(policy, lib, cache, eval_subset, args.eval_k,
                            args.temperature, rng)
            d_h = ((ev_h["mean_best_of_k"] or 0.0)
                   - (base_held["mean_best_of_k"] or 0.0))
            print(f"  [eval] held succ {ev_h['success_rate']:.3f} "
                  f"solved {ev_h['solved']}/{len(held)} "
                  f"best_of_k {ev_h['mean_best_of_k']} (delta {d_h:+.1f} vs SFT) | "
                  f"train succ {ev_t['success_rate']:.3f}", flush=True)
            # The deliverable is updated per instance, and the three columns are
            # logged separately so a round in which the model produced something
            # slower is visible as candidate > round_end rather than being hidden.
            rows_del, n_improved, n_degraded = _update_delivered(ev_h, ev_t, it)
            n_done = sum(1 for v in delivered.values() if v["J"] is not None)
            print(f"  [deliver] 严格改进 {n_improved} / 退化尝试 {n_degraded} / "
                  f"累计可行 {n_done}/{len(delivered)}", flush=True)
            logline({"stage": "eval", "iter": it, "held": ev_h,
                     "train_sample": ev_t, "delta_held_best": d_h,
                     "delivered_rows": rows_del,
                     "n_improved": n_improved, "n_degraded": n_degraded,
                     "delivered": {k: v["J"] for k, v in delivered.items()}})
            if args.keep_best:
                cand = accept(ev_h)
                if best_score is None or cand > best_score:
                    best_score = cand
                    policy.save(best_path)
                    print(f"  [keep-best] accepted {cand} -> {best_path}", flush=True)
                else:
                    # Roll back and re-anchor: continuing from a candidate that already
                    # lost cannot be defended as "building on the best so far".
                    policy.load(best_path)
                    policy.snapshot_reference()
                    print(f"  [keep-best] rejected {cand}; restored {best_score}",
                          flush=True)
            policy.save(os.path.join(args.out, f"grpo_step{it}.pt"))

    # The exported policy is the incumbent under the acceptance rule, not the last
    # update.  A policy-gradient run has no monotonicity guarantee of its own: the
    # objective it ascends is the sampled return, while the number being reported is
    # the best of k samples, which is a different and much noisier statistic.
    best_path = os.path.join(args.out, "best.pt")
    if args.keep_best and os.path.exists(best_path):
        policy.load(best_path)
        print(f"exporting incumbent {best_path}", flush=True)
    policy.save(os.path.join(args.out, "final.pt"))
    log.close()
    print(f"done -> {args.out}/final.pt", flush=True)


if __name__ == "__main__":
    main()
