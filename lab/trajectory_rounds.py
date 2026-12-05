"""Round loop for the free-rollout / trajectory-GRPO mainline.

One round is a straight line with one transaction at the end:

    freeze the graph snapshot, the adapter and one round context
    preallocate groups and their per-slot random streams
    sample complete trajectories from the initial state, in waves
    verify every trajectory independently and stage its graph delta
    take the strict improvement as the new incumbent (delivery only)
    build terminal advantages from the verified makespans and update the adapter
    publish graph + samples + adapter + ledger in one round transaction

Nothing inside a round may read what the same round discovered: the snapshot is
taken before the first sample and is the only graph any sampler sees.  That is
what makes "the round started from graph G_r" a fact rather than an intention.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .evidence import GraphEvidence
from .intent import (MAX_INTENT_TOKENS, intent_diagnostics, render_plan,
                    sample_intents, sample_plan_intents)
from .exec import collect_root_rollouts, verify_outcome
from .reachability import (ReachabilityStore, case_hash, resource_signature)
from .spec import Cost
from .trajectory_grpo import (build_batch, intent_advantages, ratio_check,
                             sigma_from_work, utility,
                              trajectory_grpo_step)


@dataclass
class TrajConfig:
    instance: str
    rounds: int = 6
    episodes_per_round: int = 256
    group_size: int = 32
    rollout_batch: int = 64
    max_steps: int = 4000
    temperature: float = 0.9
    epsilon: float = 0.10
    novel_weight: float = 2.0
    clip: float = 0.2
    kl_coef: float = 0.02
    lr: Optional[float] = None
    grpo_epochs: int = 1
    micro_batch: int = 16
    ratio_tol: float = 0.05
    ratio_median_tol: float = 0.02
    intent_mode: str = "plan"
    intent_steps: int = 8
    intents_per_group: int = 8
    intent_temperature: float = 0.9
    intent_max_tokens: int = MAX_INTENT_TOKENS
    intent_batch: int = 8
    seed: int = 0
    max_total_episodes: Optional[int] = None
    max_sim_steps: Optional[int] = None
    eval_k: int = 0
    out_dir: str = ""
    sigma: Optional[float] = None
    resume: bool = False


def _rng(seed: int, rnd: int, group: int, slot: int = 0) -> np.random.Generator:
    """Per-group, per-slot stream: independent of completion order."""
    s = (int(seed) * 1000003 + int(rnd) * 7919 + int(group) * 104729
         + int(slot) * 15485863) % (2 ** 63 - 1)
    return np.random.default_rng(s)


class TrajectoryRunner:
    """Drives rounds for one instance: graph, policy, ledger, budget."""

    def __init__(self, policy, lib, cfg: TrajConfig):
        self.policy = policy
        self.lib = lib
        self.cfg = cfg
        self.instance = cfg.instance
        os.makedirs(cfg.out_dir or ".", exist_ok=True)
        self.db_path = os.path.join(cfg.out_dir or ".", "reachability.sqlite")
        from rsi.rollout import Roller
        roller = Roller(self.instance)
        self.roller = roller
        self.store = ReachabilityStore(self.db_path)
        self.case = self.store.initialize_case(
            {"case_hash": self._case_hash(roller), "instance": self.instance,
             "lotsize": 0, "system": self.instance},
            {"marking": roller.M0, "remaining": roller.R0.ravel()})
        self.work_total = float(np.sum(np.asarray(roller.pf.op_times, dtype=np.float64)))
        self.sigma = float(cfg.sigma if cfg.sigma is not None
                           else sigma_from_work(self.work_total))
        self.cost = Cost()
        self.round_log: List[dict] = []
        self.update_log: List[dict] = []
        # the reference adapter is frozen, so a law computed once stays valid
        self._ref_cache: Dict[Any, Any] = {}
        self.incumbent: Optional[float] = None
        self.incumbent_actions: Optional[List[int]] = None
        self.first_feasible: Optional[dict] = None
        self.used_episodes = 0
        self.used_sim = 0
        self.started_round = self.store.last_committed_round()

    # ------------------------------------------------------------------ helpers
    def _case_hash(self, roller) -> str:
        paths = []
        try:
            base = os.path.dirname(os.path.abspath(__file__))
            for name in (f"{self.instance}_init.txt", f"{self.instance}_matrix.txt"):
                cand = os.path.join(base, "..", "pn", name)
                if os.path.exists(cand):
                    paths.append(cand)
        except Exception:
            pass
        return case_hash(self.instance, paths)

    def _seed_baseline(self, view) -> None:
        """Round-zero graph from the same-instance seed library, if it has one."""
        if self.lib is None:
            return
        entries = [e for e in getattr(self.lib, "entries", [])
                   if getattr(e, "instance", None) == self.instance
                   and getattr(e, "makespan", None) is not None]
        entries.sort(key=lambda e: e.makespan)
        deltas, rows = [], []
        for e in entries[:4]:
            tr = self._replay(list(e.action_seq))
            verdict = verify_outcome(tr, self.roller)
            if verdict.get("outcome") != "completed":
                continue
            d = self.store.stage_verified(
                {"episode_id": f"seed-{getattr(e, 'eid', len(deltas))}",
                 "outcome": verdict["outcome"], "steps": tr.steps},
                verdict, round_idx=0, source="seed",
                signature=resource_signature(self.roller.pf, tr.actions))
            deltas.append(d)
            rows.append({"episode_id": d.episode_id, "group_id": "seed",
                         "slot_id": 0, "outcome": verdict["outcome"],
                         "J": verdict["J"], "reward": None,
                         "sim_steps": tr.sim_steps, "decisions": 0,
                         "verify_ok": verdict.get("verified")})
            if self.incumbent is None or float(verdict["J"]) < self.incumbent:
                self.incumbent = float(verdict["J"])
                self.incumbent_actions = [int(a) for a in tr.actions]
                self.first_feasible = {"J": self.incumbent, "round": 0,
                                       "episode": d.episode_id,
                                       "sim_steps": self.used_sim}
        if deltas:
            self.store.commit_round({"round": 0, "seed": self.cfg.seed,
                                     "incumbent": self.incumbent,
                                     "model_version": self._policy_version()},
                                    deltas, rows)
            self._write_incumbent()

    def _replay(self, actions: Sequence[int]):
        from .exec import run_plan
        return run_plan(self.instance, list(actions), tag="replay")

    def _policy_version(self) -> str:
        v = getattr(self.policy, "version", None)
        if isinstance(v, str):
            return v
        return "policy"

    def _checkpoint(self, rec: dict) -> None:
        """Write what is known after every round.

        A run is useful the moment its first round closes; holding the numbers in memory
        until the last round means nothing can be inspected while it is still going, and
        a crash loses everything.
        """
        if not self.cfg.out_dir:
            return
        try:
            with open(os.path.join(self.cfg.out_dir, "rounds.json"), "w") as f:
                json.dump(self._report(), f, indent=1, default=float)
        except Exception as exc:                     # never fail a run over reporting
            print(f"[traj] checkpoint failed: {exc}", flush=True)

    def _sample_intents(self, ctx_text: str, n: int, r: int, g: int) -> List[dict]:
        """Propose ``n`` intentions for one group, in the configured language.

        ``plan`` writes them the way the checkpoint already speaks: a short opening
        plan of transitions.  ``text`` asks for a sentence instead; it is kept because a
        checkpoint fine-tuned on intentions should use it, but on the current SFT
        adapter it produces out-of-distribution strings, so plan is the default.
        """
        cfg = self.cfg
        if str(cfg.intent_mode) == "text":
            drawn = sample_intents(
                self.policy, ctx_text, n, temperature=cfg.intent_temperature,
                max_new_tokens=cfg.intent_max_tokens, batch_size=cfg.intent_batch)
            for k, z in enumerate(drawn):
                z["intent_id"] = f"g{g}z{k}"
                z["group_id"], z["round"] = f"r{r}-g{g}", r
                z["actions"] = []
                z["steps"] = 0
                z["rows"] = []
                z["diagnostics"] = intent_diagnostics(z["text"], path_ids=[])
            return drawn
        drawn = sample_plan_intents(
            self.policy, self.instance, ctx_text, n,
            steps=cfg.intent_steps, temperature=cfg.intent_temperature,
            max_steps=cfg.max_steps, seed=zlib.crc32(f"{cfg.seed}-{r}-{g}".encode()))
        for k, z in enumerate(drawn):
            z["intent_id"] = f"g{g}z{k}"
            z["group_id"], z["round"] = f"r{r}-g{g}", r
            z["diagnostics"] = intent_diagnostics(render_plan(z["actions"]),
                                                 path_ids=[])
        return drawn

    def _write_incumbent(self) -> None:
        if not self.cfg.out_dir:
            return
        with open(os.path.join(self.cfg.out_dir, "incumbent.json"), "w") as f:
            json.dump({"J": self.incumbent, "actions": self.incumbent_actions,
                       "first_feasible": self.first_feasible}, f, indent=1)

    # --------------------------------------------------------------------- run
    def run(self) -> dict:
        view = self.store.snapshot(self.started_round)
        if self.started_round == 0 and not view._paths:      # noqa: SLF001
            self._seed_baseline(view)
            view = self.store.snapshot(0)
        for r in range(self.started_round + 1, int(self.cfg.rounds) + 1):
            if self._budget_done():
                break
            view = self.store.snapshot(r - 1)
            self._run_round(r, view)
        return self._report()

    def _budget_done(self) -> bool:
        if (self.cfg.max_total_episodes is not None
                and self.used_episodes >= int(self.cfg.max_total_episodes)):
            return True
        if (self.cfg.max_sim_steps is not None
                and self.used_sim >= int(self.cfg.max_sim_steps)):
            return True
        return False

    def _run_round(self, r: int, view) -> None:
        t0 = time.time()
        cfg = self.cfg
        version = self._policy_version()
        ctx = GraphEvidence(view).build_round_context()
        # One reading of the graph per round.  Every attempt writes its own proposal
        # from it: that proposal is the object the intent-level comparison needs, and
        # it is what makes "read history, decide what to try" a learned capability
        # rather than a fixed prompt prefix.
        n_groups = max(1, cfg.episodes_per_round // max(1, cfg.group_size))
        n_intents = max(1, int(getattr(cfg, "intents_per_group", 8)))
        n_reps = max(1, int(cfg.group_size) // n_intents)
        deltas, rows, packets = [], [], []
        obs_all: Dict[str, List[int]] = {}
        intents_round: List[dict] = []
        intents_work: List[dict] = []
        waves = 0
        groups_per_wave = max(1, cfg.rollout_batch // max(1, cfg.group_size))
        for w in range(0, n_groups, groups_per_wave):
            wave_specs = []
            for g in range(w, min(w + groups_per_wave, n_groups)):
                drawn = self._sample_intents(ctx["text"], n_intents, r, g)
                for z in drawn:
                    # the training rows stay out of the record, but everything that
                    # describes the proposal -- including the utility it earned -- has to
                    # reach the report, so the record is built after the credit step
                    intents_work.append(z)
                for k, z in enumerate(drawn):
                    wave_specs.append({
                        "group_id": f"r{r}-g{g}", "size": n_reps,
                        "rng": _rng(cfg.seed, r, g * 1000 + k),
                        "intent": z})
            groups = collect_root_rollouts(
                self.policy, self.lib, self.instance, view, wave_specs,
                sampling={"temperature": cfg.temperature, "epsilon": cfg.epsilon,
                          "max_steps": cfg.max_steps, "graph_round": r - 1,
                          "novel_weight": cfg.novel_weight},
                meter=self.cost, context_text=ctx["text"],
                context_id=hashlib.sha256(ctx["text"].encode()).hexdigest()[:16],
                policy_version=version)
            waves += 1
            for grp in groups:
                for p in grp.episodes:
                    packets.append(p)
                    obs_all.update(p.observations)
                    if p.verify.get("verified") or p.outcome in ("truncated",
                                                                 "rejected"):
                        d = self.store.stage_verified(
                            {"episode_id": p.episode_id, "outcome": p.outcome,
                             "steps": p.steps}, p.verify, round_idx=r,
                            source="rollout",
                            signature=resource_signature(self.roller.pf, p.actions),
                            policy_version=version)
                        deltas.append(d)
                    rows.append({"episode_id": p.episode_id, "group_id": p.group_id,
                                 "slot_id": p.slot_id, "outcome": p.outcome,
                                 "J": p.J, "reward": None,
                                 "sim_steps": p.sim_steps,
                                 "decisions": len(p.decisions),
                                 "policy_version": version, "graph_round": r - 1,
                                 "verify_ok": bool(p.verify.get("verified"))})
                    self.used_episodes += 1
                    self.used_sim += p.sim_steps
        # ---- delivery: strict improvement only
        best = None
        for p in packets:
            if p.outcome == "completed" and p.J is not None:
                if best is None or float(p.J) < float(best.J):
                    best = p
        improved = False
        if best is not None and (self.incumbent is None
                                 or float(best.J) < self.incumbent):
            self.incumbent = float(best.J)
            self.incumbent_actions = list(best.actions)
            improved = True
            if self.first_feasible is None:
                self.first_feasible = {"J": self.incumbent, "round": r,
                                       "episode": best.episode_id,
                                       "sim_steps": self.used_sim}
        # ---- learning: terminal advantages over complete trajectories
        plan_rows = []
        by_g: Dict[str, List[dict]] = {}
        for z in intents_work:
            by_g.setdefault(z["group_id"], []).append(z)
        for gid, zs in by_g.items():
            means = []
            for z in zs:
                mine = [p for p in packets
                        if p.group_id == gid and p.intent_id == z["intent_id"]]
                us = [utility(p.J, p.outcome, self.sigma) for p in mine]
                done = [float(p.J) for p in mine
                        if p.outcome == "completed" and p.J is not None]
                # The makespans themselves are recorded, not only the average utility:
                # a mean utility that mixes a completion with a failure is not a makespan
                # and cannot be inverted back into one.
                z["n"] = len(us)
                z["n_done"] = len(done)
                z["n_dead"] = sum(1 for p in mine if p.outcome == "deadlock")
                z["J_each"] = [None if p.J is None else float(p.J) for p in mine]
                z["outcomes"] = [str(p.outcome) for p in mine]
                z["J_mean"] = (float(np.mean(done)) if done else None)
                z["J_best"] = (float(min(done)) if done else None)
                means.append(float(np.mean(us)) if us else 0.0)
            adv = intent_advantages(means)
            for z, m, a in zip(zs, means, adv):
                z["mean_utility"] = m
                z["advantage"] = a
                plan_rows.append({"advantage": a, "rows": z.get("rows") or []})
        # The report needs the makespan each proposal actually earned, so the record is
        # built here -- after the credit step -- and not when the proposal was drawn.
        intents_round = [{k: z.get(k) for k in
                          ("intent_id", "text", "steps", "actions", "group_id",
                           "round", "diagnostics", "mean_utility", "advantage",
                           "n", "n_done", "n_dead", "J_each", "outcomes",
                           "J_mean", "J_best")}
                         for z in intents_work]
        pkt_dicts = [{"J": p.J, "outcome": p.outcome,
                      "decisions": p.decisions,
                      "group_id": p.group_id, "intent_id": p.intent_id,
                      "intent_text": p.intent_text, "intent_logq": p.intent_logq,
                      "intent_ids": p.intent_ids,
                      "intent_prompt_ids": p.intent_prompt_ids,
                      "intent_temperature": p.intent_temperature}
                     for p in packets]
        batch = build_batch(pkt_dicts, obs_all, self.sigma,
                            plan_rows=plan_rows)
        # The update audits its own reconstruction on the first gradient pass: the ratio
        # denominator is q_theta.detach() from that same forward, so it is one by
        # construction, and the sampling-time value is compared against it before any
        # weight moves. Sampling values are never used as denominators -- a bf16 forward
        # moves the logits by ~1e-2 when the batch shape changes.
        upd = dict(trajectory_grpo_step(
            self.policy, batch, clip=cfg.clip, kl_coef=cfg.kl_coef,
            epochs=cfg.grpo_epochs, batch_size=cfg.micro_batch, lr=cfg.lr,
            ref_cache=self._ref_cache, tol=cfg.ratio_tol,
            median_tol=cfg.ratio_median_tol), round=r)
        self.update_log.append(upd)
        # ---- publish
        manifest = {"round": r, "seed": cfg.seed,
                    "model_version": version, "tokenizer_version": "",
                    "template_version": ctx["template"],
                    "adapter_sha": self._adapter_sha(),
                    "optim_sha": self._optim_sha(),
                    "baseline": self.incumbent,
                    "incumbent": self.incumbent,
                    "budget": {"episodes": self.used_episodes,
                               "sim_steps": self.used_sim}}
        summary = self.store.commit_round(manifest, deltas, rows, obs_all)
        self._save_adapter(r)
        self._write_incumbent()
        # Free the cache and record the footprint: a slow leak then shows up as a number
        # in the round line instead of as an out-of-memory error two rounds later.
        try:
            import torch
            torch.cuda.empty_cache()
            gpu_gib = round(torch.cuda.memory_allocated() / 2 ** 30, 2)
        except Exception:
            gpu_gib = None
        n_done = sum(1 for p in packets if p.outcome == "completed")
        n_dead = sum(1 for p in packets if p.outcome == "deadlock")
        n_trunc = len(packets) - n_done - n_dead
        rec = {"round": r, "episodes": len(packets), "completed": n_done,
               "deadlock": n_dead, "truncated": n_trunc,
               "candidate_best": (None if best is None else float(best.J)),
               "incumbent": self.incumbent, "improved": improved,
               "waves": waves, "graph": summary,
               "graph_states": view.stats()["states"],
               "within_round_improved_from_new_edges": improved,
               "adapter_sha": manifest["adapter_sha"],
               "seconds": round(time.time() - t0, 1),
               "gpu_gib": gpu_gib,
               "intents": intents_round,
               "cost": {"sim_steps": self.used_sim,
                        "decisions": self.cost.decisions,
                        "calls": self.cost.calls}}
        self.round_log.append(rec)
        self._checkpoint(rec)
        for z in intents_round:
            print(f"    {z['intent_id']:<6} J={z['J_each']} "
                  f"done={z['n_done']}/{z['n']} "
                  f"mean={None if z['J_mean'] is None else round(z['J_mean'], 1)} "
                  f"best={z['J_best']} adv={z['advantage']:+.4f} "
                  f"| {z['text'][8:60]}", flush=True)
        uniq = len({z["text"] for z in intents_round})
        print(f"[traj r{r}] episodes={len(packets)} ok={n_done} dead={n_dead} "
              f"trunc={n_trunc} best={rec['candidate_best']} "
              f"incumbent={self.incumbent} upd={upd.get('updated')} "
              f"intents={len(intents_round)}/{uniq}uniq "
              f"states+={summary['states_new']} edges+={summary['edges_new']} "
              f"{rec['seconds']}s gpu={rec.get('gpu_gib')}GiB", flush=True)

    # ------------------------------------------------------------------ outputs
    def _adapter_sha(self) -> str:
        import torch
        h = hashlib.sha256()
        for n, p in self.policy.model.named_parameters():
            if "lora_" in n:
                h.update(n.encode())
                h.update(p.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()[:24]

    def _optim_sha(self) -> str:
        try:
            h = hashlib.sha256()
            for st in self.policy.opt.state.values():
                for v in st.values():
                    if hasattr(v, "detach"):
                        h.update(v.detach().float().cpu().numpy().tobytes())
            return h.hexdigest()[:24]
        except Exception:
            return ""

    def _save_adapter(self, r: int) -> None:
        if not self.cfg.out_dir:
            return
        try:
            self.policy.save(os.path.join(self.cfg.out_dir, "adapter.pt"),
                             extra={"round": r, "seed": self.cfg.seed})
        except Exception as exc:
            print(f"[traj] adapter save failed: {exc}", flush=True)

    def _report(self) -> dict:
        view = self.store.snapshot()
        return {"instance": self.instance, "seed": self.cfg.seed,
                "sigma": self.sigma, "rounds": self.round_log,
                "updates": self.update_log,
                "incumbent": self.incumbent,
                "incumbent_actions": self.incumbent_actions,
                "first_feasible": self.first_feasible,
                "graph": view.stats(),
                "overview": view.overview().to_dict(),
                "cost": {"episodes": self.used_episodes,
                         "sim_steps": self.used_sim,
                         "decisions": self.cost.decisions,
                         "calls": self.cost.calls},
                "config": {k: getattr(self.cfg, k) for k in
                           ("rounds", "episodes_per_round", "group_size",
                            "rollout_batch", "max_steps", "temperature",
                            "epsilon", "clip", "kl_coef", "grpo_epochs",
                            "micro_batch")}}
