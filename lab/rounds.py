"""One round of self-evolution, and the three-arm comparison.

A round is: from the protected best, ask the model for a few complete schedules
and a few local edits (or, before any feasible schedule exists, restarts from
measured dead ends), execute every proposal from the initial marking, verify the
completed ones by replay, fold them into the per-instance ledger (strict
improvement only), insert them into the prefix tree, and hand the next round the
tree's evidence.

The arms differ **only** in the evidence block shown to the model (``none`` /
``frozen`` / ``tree``).  Every arm builds and updates its own prefix tree, because
the tree is the loop's memory rather than a treatment: a ``none`` run that kept no
memory at all would be a different search system, and the comparison would no
longer isolate "what the model is told".
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rsi.library import FULL, TrajectoryLibrary
from rsi.propose import messages_generate
from rsi.rollout import Roller

from .control import BudgetState, ControlDecision, decide_many, fallback_decision
from .dist import behaviour_logp_t, mixture_all, slot_probs
from .evidence import frozen_evidence, tree_evidence
from .exec import (Job, JobResult, Trace, run_jobs, run_plan, run_rule,
                    state_key, verify_outcome, verify_trace)
from .ledger import InstanceLedger
from .spec import Cost
from .tree import PrefixTree


def torch_log(p) -> object:
    """Log of a probability vector, as the tensor type the update expects.

    The proposal distribution is the model's scores times the evidence prior, computed in
    numpy; the GRPO step wants ``log pi_old`` as a tensor so it can mask and renormalise
    it exactly like the model's own output.
    """
    import torch
    return torch.log(torch.as_tensor(np.asarray(p, dtype=np.float64),
                                     dtype=torch.float32).clamp_min(1e-12))


# --------------------------------------------------------------- plan editing
def step_messages(trace: Trace, k: int, lib, evidence_for):
    """Rebuild the prompt that was shown at step ``k`` of a recorded execution.

    Used by both proposal operators that need a distribution over the enabled set
    at a *past* state: the anchor edit scan and the dead-end restart switch.
    """
    import types
    rec = trace.steps[k]
    acts = [int(c["transition"]) for c in rec["feasible"]]
    raw = {name: np.asarray([float(c["raw"].get(name, 0.0))
                             for c in rec["feasible"]])
           for name in (rec["feasible"][0].get("raw") or {})}
    shim = types.SimpleNamespace(
        sim=types.SimpleNamespace(M=np.asarray(rec["state"]["marking"])),
        clock=float(rec["clock"]), fired_work=float(rec["work_done"]),
        W=trace.work_total, steps=[None] * int(rec["i"]))
    m = messages_generate(shim, trace.instance, lib, raw, acts,
                          use_library=False)
    ev = evidence_for(trace.actions[:k], rec["state"])
    if ev:
        m[1]["content"] = ev + "\n\n" + m[1]["content"]
    return m, acts


def categorical_edits(policy, lib, trace: Trace, max_positions: int,
                      n_edits: int, evidence_for,
                      temperature: float = 1.0,
                      prior: Optional[Dict[int, float]] = None,
                      prior_weight: float = 0.0) -> List[Dict[int, int]]:
    """Local-edit proposals from the categorical head the model was trained on.

    Free-form edit text was measured to be unusable: on ``Chen2011Big_11112`` the
    SFT adapter answered the edit prompt with a transition id, not an EDIT line.
    The head was trained to name one row of the enabled set, so the edit operator
    uses it that way: score every anchor decision point under the current
    policy, and propose replacing the anchor action at the points where the model
    prefers a different action most strongly.  A later edit is still followed by
    a model-driven continuation, so the operator stays a *local* perturbation.
    """
    import types
    points = [k for k, rec in enumerate(trace.steps)
              if len(rec["feasible"]) >= 2][:max_positions]
    if not points:
        return []
    msgs, metas = [], []
    for k in points:
        m, acts = step_messages(trace, k, lib, evidence_for)
        msgs.append(m)
        metas.append((k, acts, int(trace.steps[k]["chosen"])))
    lps = policy.choice_logprobs(msgs, [len(a) for _, a, _ in metas],
                                 temperature=temperature, requires_grad=False)
    scored = []
    for (k, acts, chosen), lp in zip(metas, lps):
        p = np.asarray(lp.exp().detach().float().cpu(), dtype=np.float64)
        p = p / max(p.sum(), 1e-12)
        j = acts.index(chosen)
        mask = np.ones(len(p), dtype=bool)
        mask[j] = False
        alt = int(np.argmax(np.where(mask, p, -1.0)))
        margin = float(p[alt] - p[j])
        # the model says which replacement is most plausible; the tree says where
        # this path is measurably wrong or unexplored.  Positions are ranked by
        # the sum, the replacement action still comes from the model's ranking.
        rank = margin + prior_weight * (prior or {}).get(int(k), 0.0)
        scored.append((rank, margin, k, int(acts[alt])))
    scored.sort(reverse=True)
    return [{k: a} for rank, margin, k, a in scored[:n_edits]
            if rank > 0.02]


def parse_edits(text: str, n_steps: int) -> Dict[int, int]:
    """Kept for reading archived proposals; the live operator is categorical."""
    out: Dict[int, int] = {}
    for k, t in re.findall(r"EDIT\s*:?\s*(\d+)\s*[,\s]\s*T?\s*(\d+)", text,
                           re.I):
        k, t = int(k), int(t)
        if 0 <= k < n_steps and k not in out:
            out[k] = t
    return out


# ------------------------------------------------------------------ baseline
def seed_from_library(lib: TrajectoryLibrary, instance: str,
                      top: int = 12) -> Optional[Tuple[Trace, str]]:
    """The best entry this instance has in the rollout library.

    The library is the record of our own reinforcement-learning rollouts
    (``runs/full/seed_library.json``; every entry was written by the PPO
    rollout of that instance, ``source=ppo_seed``).  This is the **only**
    admissible start: the loop begins from the best trajectory the learning
    procedure itself produced, not from a hand-designed rule and not from a
    minimum taken across methods.

    PPO-greedy and the PDR rules (SPT/SRPT/LRPT/FIFO) are display-only
    references computed after a run for the summary table.  They must never
    enter seeding, proposals, evidence, the controller, or the stop rule.

    Every entry here is re-executed from the initial marking and checked by
    ``verify_trace``; an entry that does not replay is skipped, never trusted.
    """
    fam = lib.family(instance)
    rows = [e for e in lib.family_entries(fam, FULL)
            if e.instance == instance and e.makespan is not None]
    rows.sort(key=lambda e: e.makespan)
    roller = Roller(instance)
    for e in rows[:top]:
        tr = run_plan(instance, e.action_seq, tag=f"seed_lib:{e.source}")
        if tr.J is not None and not verify_trace(tr, roller):
            return tr, f"seed_lib:{e.source}"
    return None




# ---------------------------------------------------------------------- config
@dataclass
class RoundConfig:
    rounds: int = 12                    # hard backstop on rounds
    candidates_per_round: int = 2       # initial / fallback candidates
    max_candidates_per_round: int = 8   # per-round backstop
    max_total_candidates: int = 60      # per-instance backstop
    full_generate: int = 0              # 0 => half of the decided n, rounded up
    control: str = "agent"              # agent | fixed
    control_temperature: float = 0.7
    temperature: float = 0.9
    arm: str = "tree"                  # none | frozen | tree
    failure_records: int = 12           # rollout failures replayed at bootstrap
    max_dead_ends: int = 24             # measured dead ends kept for restarts
    edit_prior_weight: float = 0.5       # tree evidence weight in edit ranking
    # ---- in-loop policy learning (SkillRL style) ----
    inloop_grpo: bool = False            # update the weights inside the loop
    inloop_epochs: int = 1               # passes over this round's decisions
    inloop_clip: float = 0.2             # PPO-style ratio clip
    inloop_kl: float = 0.05              # KL weight to the frozen SFT anchor
    inloop_min_decisions: int = 4        # a group thinner than this teaches nothing
    inloop_rollback_kl: float = 0.0      # >0: undo an update whose mean KL exceeds it
    # ---- credit assignment over search proposals ----
    inloop_w_makespan: float = 1.0       # weight on the intra-group makespan credit
    inloop_w_feasible: float = 1.0       # weight on the relative feasibility signal
    inloop_sJ_frac: float = 0.10         # s_J = this fraction of the best known J
    repair_window: int = 24
    # mechanism switches, so a paired run can differ in exactly one thing: the
    # base arm keeps the original proposal families, the window arm adds the
    # resource-order window and the alternative anchors.  Defaults are on.
    windows: bool = True
    alt_anchor: bool = True              # how far a repair may keep the old order
    out_dir: str = ""                    # if set, successes/failures are persisted
    max_steps: int = 4000
    node_budget: int = 4000
    max_plan_positions: int = 60
    seed: int = 0


# ---------------------------------------------------------------------- runner
class RoundRunner:
    def __init__(self, instances: Sequence[str], policy, lib: TrajectoryLibrary,
                 cfg: RoundConfig):
        self.instances = list(instances)
        self.policy = policy
        self.lib = lib
        self.cfg = cfg
        # One generator per instance, derived from the launch seed and the
        # instance name.  A single shared generator makes the draws of one task
        # depend on how many candidates the other tasks happened to spend, which
        # is neither reproducible nor comparable across arms; a per-task stream is
        # both, and two arms of the same launch still see the same value.
        self.rng = np.random.default_rng(cfg.seed)
        self._rngs: Dict[str, np.random.Generator] = {}
        # 0 = the post-SFT adapter; each applied in-loop update increments it
        self.policy_version = 0
        self._round_version = 0
        # analysis caches: one Roller per instance, one chain report per trace
        self._roller_cache: Dict[str, object] = {}
        self._crit_cache: Dict[tuple, List[dict]] = {}
        # forks already spent in this round, and forks spent in earlier rounds
        self._fork_spent: Dict[str, set] = {}
        self._fork_history: Dict[str, set] = {}
        self._last_improve: Dict[str, int] = {n: 0 for n in instances}
        self._completed: Dict[str, List[Trace]] = {n: [] for n in instances}
        self.diag_log: List[dict] = []
        self.ledgers: Dict[str, InstanceLedger] = {
            n: InstanceLedger(n) for n in self.instances}
        # The tree is the loop's memory, not an arm: every arm builds and updates
        # its own tree from the traces it executes.  The arms differ only in the
        # evidence block the model is shown (none / frozen / tree), never in
        # whether the loop remembers what it did.
        self.trees: Dict[str, PrefixTree] = {
            n: PrefixTree(n, node_budget=cfg.node_budget) for n in self.instances}
        self.global_cost = Cost()
        self.round_logs: List[dict] = []
        self.candidate_log: List[dict] = []
        self.prompt_samples: Dict[str, str] = {}
        self.decision_log: List[dict] = []
        self.stopped: Dict[str, bool] = {n: False for n in self.instances}
        self.stop_reason: Dict[str, str] = {}
        self.dead_ends: Dict[str, List[List[int]]] = {n: [] for n in self.instances}
        self.dead_traces: Dict[str, List[Trace]] = {n: [] for n in self.instances}
        # one verdict per accepted-or-rejected candidate, keyed by what it was,
        # so a report can ask "was this dead end proved" without re-running
        self.verdicts: Dict[tuple, dict] = {}
        self._window_stat: Dict[str, int] = {"built": 0, "incomplete": 0}
        self.bootstrap: Dict[str, dict] = {}
        self._tried: Dict[str, set] = {n: set() for n in self.instances}
        self.round_ops: List[dict] = []
        self.update_log: List[dict] = []
        self._tau_cache: Dict[str, float] = {}
        self.used_cand: Dict[str, int] = {n: 0 for n in self.instances}
        self.counts: Dict[str, Dict[str, int]] = {
            n: {"completed": 0, "deadlock": 0, "total": 0}
            for n in self.instances}
        self._tree_snap: Dict[str, dict] = {
            n: {"created": 0, "deadlock": 0} for n in self.instances}

    # ------------------------------------------------------------------ seeding
    def seed(self) -> None:
        """Bootstrap every instance from its own rollout experience.

        A feasible trajectory, when the rollout produced one, is the incumbent.
        When it did not, the instance still enters the loop: the rollout's
        failed attempts are replayed and kept as measured dead ends, because the
        failures are the experience that says where the search goes nowhere.
        Reaching feasibility is then the loop's own job, which is the point of
        the self-evolution claim.
        """
        for name in self.instances:
            got = seed_from_library(self.lib, name) if self.lib is not None else None
            n_fail, n_dead = self._bootstrap_failures(name)
            self.bootstrap[name] = {
                "feasible_start": got is not None,
                "start_source": (got[1] if got else ""),
                "start_J": (got[0].J if got else None),
                "failure_records": n_fail,
                "dead_ends": n_dead,
            }
            if got is None:
                print(f"[seed] {name}: no feasible rollout; replayed {n_fail} "
                      f"failure record(s) -> {n_dead} measured dead end(s)",
                      flush=True)
                continue
            tr, src = got
            led = self.ledgers[name]
            led.seed_baseline(tr, src, round_idx=0, roller=Roller(name))
            led.cost.add(sim_steps=tr.sim_steps, candidates=1)
            led.log_seed_row(0, src)
            print(f"[seed] {name}: J={tr.J} from {src}", flush=True)
            tree = self.trees.get(name)
            if tree is not None:
                tree.insert(tr, round_idx=0, protect=True)
    def _bootstrap_failures(self, name: str) -> Tuple[int, int]:
        """Replay this instance's failed rollout attempts; keep them as dead ends.

        Only the simulation is charged: no model call happens here.  The
        replayed failures give the tree real deadlock counterexamples before the
        first round, and give the proposal side prefixes that are confirmed
        reachable, which is what a restart proposal needs.
        """
        if self.lib is None:
            return 0, 0
        # failure records are stored with ``outcome='deadlock'`` and no makespan;
        # they are not in the "full solution" pool, so they are taken from the raw
        # entry list instead of ``family_entries``
        rows = [e for e in self.lib.entries
                if e.instance == name and e.makespan is None
                and getattr(e, "outcome", "") != "completed" and e.action_seq]
        rows.sort(key=lambda e: -len(e.action_seq))
        n_fail = 0
        for e in rows[:self.cfg.failure_records]:
            tr = run_plan(name, e.action_seq, tag=f"rollout_failure:{e.source}")
            if tr.J is not None or tr.outcome != "deadlock":
                continue                      # not a dead end; nothing to learn
            n_fail += 1
            self.global_cost.add(sim_steps=tr.sim_steps)
            self.ledgers[name].cost.add(sim_steps=tr.sim_steps)
            tree = self.trees.get(name)
            if tree is not None and tr.actions:
                tree.insert(tr, round_idx=0)
            self._note_dead_end(name, tr)
        return n_fail, len(self.dead_ends.get(name, []))

    def _note_dead_end(self, name: str, tr: Trace) -> None:
        """Remember one replayed dead end, keeping the trace itself.

        The actions alone are not enough: the restart operator has to rebuild the
        prompt at the fork, and it needs the recorded candidate table to do that.
        """
        if tr.outcome != "deadlock" or len(tr.actions) < 2:
            return
        p = [int(a) for a in tr.actions]
        bucket = self.dead_ends.setdefault(name, [])
        if p in bucket:
            return
        bucket.append(p)
        bucket.sort(key=len, reverse=True)
        del bucket[self.cfg.max_dead_ends:]
        kept = {tuple(a) for a in bucket}
        traces = self.dead_traces.setdefault(name, [])
        traces.append(tr)
        traces[:] = [t for t in traces if tuple(int(a) for a in t.actions) in kept]
        traces.sort(key=lambda t: -len(t.actions))

    def _restart_specs(self, name: str, k: int) -> List[Tuple[Trace, dict]]:
        """Dead ends paired with the deepest state that still has an untried action.

        Anchoring at the last step is wrong: the deadlocked state has no enabled
        action, and its parent frequently has exactly one, so the executor is
        forced to repeat the same action and the "new" candidate is a
        deterministic copy of the failure.  Anchoring at a real fork forces a
        different branch.  Actions already known to deadlock immediately are in
        the tree as children, so they never appear as untried.
        """
        tree = self.trees.get(name)
        if tree is None:
            return []
        out: List[Tuple[Trace, dict]] = []
        seen = set()
        for tr in self.dead_traces.get(name, []):
            fork = tree.failure_fork(tr.actions)
            if fork is None or not fork["prefix"]:
                continue
            sig = (tuple(fork["prefix"]), tuple(sorted(fork["untried"])))
            if sig in seen:
                continue
            seen.add(sig)
            out.append((tr, fork))
            if len(out) >= k:
                break
        return out

    def _restart_jobs(self, name: str, k: int, r: int, evidence_for) -> List[Job]:
        """Restart proposals: replay a confirmed prefix, then force an untried action.

        The switch action is chosen by the policy among the actions that are
        fireable at the fork and have never been tried there, so the candidate is
        guaranteed to be a different branch, while the model still ranks which
        new branch looks best.
        """
        specs = self._restart_specs(name, k)
        if not specs:
            return []
        picks: List[Tuple[Trace, dict, int, float]] = []
        if self.policy is not None and self.lib is not None:
            msgs, metas = [], []
            for tr, fork in specs:
                m, acts = step_messages(tr, fork["depth"], self.lib, evidence_for)
                msgs.append(m)
                metas.append((tr, fork, acts))
            lps = self.policy.choice_logprobs(
                msgs, [len(a) for _, _, a in metas],
                temperature=self.cfg.temperature, requires_grad=False)
            self.global_cost.add(decisions=len(msgs), calls=1)
            for (tr, fork, acts), lp in zip(metas, lps):
                p = np.asarray(lp.exp().detach().float().cpu(), dtype=np.float64)
                p = p / max(p.sum(), 1e-12)
                idx = {int(a): i for i, a in enumerate(acts)}
                cand = [(float(p[idx[a]]), int(a)) for a in fork["untried"]
                        if int(a) in idx]
                if not cand:
                    continue
                cand.sort(reverse=True)
                picks.append((tr, fork, cand[0][1], cand[0][0]))
        else:
            for tr, fork in specs:
                picks.append((tr, fork, int(fork["untried"][0]), 0.0))
        jobs: List[Job] = []
        for i, (tr, fork, act, prob) in enumerate(picks):
            jobs.append(Job(instance=name, tag=f"retry{i}",
                            anchor=list(fork["prefix"]),
                            edits={int(fork["depth"]): act},
                            proposal={"kind": "dead_end_restart", "round": r,
                                      "fork_depth": fork["depth"],
                                      "switch_to": act,
                                      "n_untried": len(fork["untried"]),
                                      "switch_prob": prob,
                                      "dead_end_len": len(tr.actions)}))
        return jobs

    def _splice_jobs(self, name: str, k: int, r: int) -> List[Job]:
        """Recombine two prefixes that reach the same physical state.

        When two verified executions pass through the same $(M,R)$, the shorter
        verified suffix is a legal continuation for the other prefix; the
        spliced plan is replayed from the initial marking, so a bad swap costs
        simulation only, never delivery.
        """
        tree = self.trees.get(name)
        if tree is None or k <= 0:
            return []
        tried = self._tried.get(name, set())
        best = self.ledgers[name].best_trace
        best_plan = tuple(int(a) for a in best.actions) if best is not None else ()
        out: List[Job] = []
        for c in tree.splice_candidates(top=max(2, 2 * k)):
            plan = tuple(int(a) for a in c["plan"])
            if not plan or plan in tried or plan == best_plan:
                continue
            # ``predicted_J`` and ``suffix_len`` were computed by the tree and
            # then dropped here, so the table rendered the prediction as 0 and
            # reported the donor's *prefix* length as if it were the suffix.  Both
            # fields are what make a splice comparable to the other rows.
            recv_g = float(c.get("recv_g", 0.0))
            donor_remaining = float(c.get("remaining_donor", 0.0))
            out.append(Job(instance=name, tag=f"splice{len(out)}", plan=list(plan),
                           proposal={"kind": "splice", "round": r,
                                     "from_prefix_len": len(c["from_prefix"]),
                                     "donor_prefix_len": len(c["donor_prefix"]),
                                     "suffix_len": max(0, len(plan) - len(c["from_prefix"])),
                                     "predicted_J": recv_g + donor_remaining,
                                     "remaining_donor": donor_remaining,
                                     "gain_estimate": c["gain_estimate"]}))
            if len(out) >= k:
                break
        return out

    def _window_jobs(self, name: str, r: int, limit: int = 2) -> List[Job]:
        """Resource-order windows around the protected best.

        Each job is a concrete prefix that fires a competing start *before* the
        anchor's choice, then hands the rest to the policy.  The forced actions are
        heuristic, not model samples: they are marked in the proposal so the update
        never treats them as behaviour, and every window still has to be replayed
        from the initial marking to count.
        """
        best = self.ledgers[name].best_trace
        if best is None or limit <= 0:
            return []
        from .window import build_window, find_windows
        roller = self._roller(name)
        out: List[Job] = []
        for spec in find_windows(best, roller, max_windows=max(2, limit)):
            if len(out) >= limit:
                break
            got = build_window(best, roller, spec)
            self.global_cost.add(sim_steps=int(got.get("expand_used", 0)) if got else 0)
            if not got:
                self._window_stat["incomplete"] = self._window_stat.get("incomplete", 0) + 1
                continue
            desc = (f"window: on resource P{spec.resource} start T{spec.early} "
                    f"before T{spec.late} (anchor waited {spec.wait:g} there; "
                    f"anchor J={best.J:g}, {got['window_len']} forced actions, "
                    f"clock {got['clock']:g}, "
                    f"{len(got.get('alternatives') or [])} start orders kept, "
                    f"~{got['expand_used']} sim steps to build)")
            out.append(Job(instance=name, tag=f"win{len(out)}",
                           plan=[int(a) for a in got["plan"]],
                           continue_after_plan=True,
                           proposal={"kind": "window", "round": r,
                                     "desc": desc, "resource": int(spec.resource),
                                     "early": int(spec.early),
                                     "late": int(spec.late),
                                     "anchor_J": float(best.J),
                                     "window_len": int(got["window_len"]),
                                     "window_clock": float(got["clock"]),
                                     "alt_orders": got.get("alternatives"),
                                     "build_sims": int(got["expand_used"]),
                                     "heuristic_forced": True}))
            self._window_stat["built"] = self._window_stat.get("built", 0) + 1
        return out

    def _alt_anchor_jobs(self, name: str, r: int, limit: int = 2) -> List[Job]:
        """Edits around a verified schedule whose resource order differs.

        ``_alt_anchor_edits`` existed but was never called, so a slightly slower
        schedule that serves the machines in another order could only ever supply a
        restart prefix and never act as a re-planning anchor.  These jobs are that
        path: the anchor is the alternative schedule itself, and delivery still only
        accepts a candidate that beats the protected best.
        """
        best = self.ledgers[name].best_trace
        excl = tuple(int(a) for a in best.actions) if best is not None else ()
        reps = self._structure_reps(name, excl, k=limit)
        if not reps:
            return []
        ev_for = lambda prefix, state: ""          # noqa: E731
        out: List[Job] = []
        for tr in reps:
            got = self._alt_anchor_edits(name, ev_for, 1, r, traces=[tr])
            out.extend(got)
            if len(out) >= limit:
                break
        return out[:limit]

    # ------------------------------------------------------------------ rounds
    def _rng_for(self, name: str) -> np.random.Generator:
        """The random stream of one instance, fixed by the seed and the name."""
        got = self._rngs.get(name)
        if got is None:
            import zlib
            salt = int(zlib.crc32(name.encode("utf-8")) % 100000)
            got = np.random.default_rng(int(self.cfg.seed) * 1000003 + salt)
            self._rngs[name] = got
        return got

    def _can_run(self, name: str, r: int) -> bool:
        return (not self.stopped[name]
                and r <= self.cfg.rounds
                and self.used_cand[name] < self.cfg.max_total_candidates)

    def _budget_state(self, name: str, r: int) -> BudgetState:
        """The statistics the controller is allowed to see.

        Only verified quantities enter: the protected best, round-level
        improvements, completed/deadlock counts, and the tree counters.  No
        unverified model claim reaches the controller.
        """
        led = self.ledgers[name]
        flat = 0
        for row in reversed(led.rows):
            if row.round == 0 or row.improved:
                break
            flat += 1
        last = led.rows[-1] if led.rows else None
        tree = self.trees.get(name)
        snap = self._tree_snap.get(name, {"created": 0, "deadlock": 0})
        if tree is not None:
            st = tree.stats()
            new_nodes = st["total_created_nodes"] - snap.get("created", 0)
            new_dead = st["total_deadlock"] - snap.get("deadlock", 0)
            new_div = len(tree.divergences(top=8))
        else:
            new_nodes = new_dead = new_div = 0
        remaining = max(0, self.cfg.max_total_candidates - self.used_cand[name])
        specs = self._restart_specs(name, self.cfg.max_dead_ends)
        return BudgetState(
            instance=name, round=r,
            best_J=led.best_J,
            round_begin_J=(last.end_J if last else None),
            flat_rounds=flat,
            used_candidates=self.used_cand[name],
            n_completed=self.counts[name]["completed"],
            n_deadlock=self.counts[name]["deadlock"],
            n_candidates_total=self.counts[name]["total"],
            last_n=(last.n_candidates if last else self.cfg.candidates_per_round),
            last_best_J=(last.candidate_best_J if last else None),
            last_completed=(last.n_completed if last else 0),
            last_candidates=(last.n_candidates if last else 0),
            new_nodes=new_nodes, new_deadlocks=new_dead,
            new_divergences=new_div,
            lo=1,
            feasible=(led.best_J is not None),
            untried_forks=len(specs),
            open_branches=sum(len(f["untried"]) for _, f in specs),
            hi=max(1, min(self.cfg.max_candidates_per_round, remaining)),
            remaining=remaining,
            rounds_left=max(0, self.cfg.rounds - r))

    def _evidence_fn(self, best_paths: Dict[str, List[int]]):
        """The only thing that differs between arms: what the model is shown.

        ``none`` shows nothing even though it still builds its own tree, so the
        contrast with ``tree`` measures the evidence and not the memory.
        """
        if self.cfg.arm == "none":
            return None
        if self.cfg.arm == "frozen":
            return lambda job, prefix, state: frozen_evidence(
                self.lib, job.instance, state, prefix)
        return lambda job, prefix, state: tree_evidence(
            self.trees[job.instance], prefix, state,
            best_paths.get(job.instance))

    def _anchor_edit_proposals(self, led: InstanceLedger, evidence_for,
                               n_edits: int) -> List[Dict[int, int]]:
        """Categorical scan for the positions the current policy would change."""
        if led.best_trace is None or n_edits <= 0:
            return []
        if self.policy is None or self.lib is None:
            return []
        prior = (self.trees[led.instance].edit_prior(led.best_trace.actions)
                 if self.trees.get(led.instance) is not None else None)
        props = categorical_edits(self.policy, self.lib, led.best_trace,
                                  self.cfg.max_plan_positions,
                                  n_edits, evidence_for,
                                  temperature=self.cfg.temperature,
                                  prior=prior,
                                  prior_weight=self.cfg.edit_prior_weight)
        n_steps = sum(1 for rec in led.best_trace.steps
                      if len(rec["feasible"]) >= 2)
        self.global_cost.add(decisions=min(n_steps, self.cfg.max_plan_positions),
                             calls=1 if n_steps else 0)
        if not props:
            print(f"[edit] {led.instance}: policy prefers the anchor everywhere",
                  flush=True)
        return props

    def _alt_anchor_edits(self, name: str, evidence_for, n_edits: int,
                          r: int, traces: Optional[Sequence[Trace]] = None) -> List[Job]:
        """Edits around *other* verified paths, not only the protected best.

        A second feasible schedule may order the same operations differently and
        therefore sit in a different basin.  Its replay costs simulation only,
        and any proposal it yields still has to beat the protected best to be
        delivered, so this widens where the search looks without touching the
        delivery rule.
        """
        tree = self.trees.get(name)
        if tree is None or n_edits <= 0 or self.policy is None or self.lib is None:
            return []
        best = self.ledgers[name].best_trace
        excl = tuple(int(a) for a in best.actions) if best is not None else ()
        jobs: List[Job] = []
        sources = list(traces) if traces else None
        if sources is None:
            for c in tree.completed_paths(top=3, exclude=excl):
                if len(jobs) >= n_edits:
                    break
                tr = run_plan(name, c["actions"], tag="alt_anchor")
                self.global_cost.add(sim_steps=tr.sim_steps)
                self.ledgers[name].cost.add(sim_steps=tr.sim_steps)
                if tr.J is None:
                    continue
                sources = (sources or []) + [tr]
            if not sources:
                return []
        for tr in sources:
            if len(jobs) >= n_edits:
                break
            prior = tree.edit_prior(tr.actions)
            props = categorical_edits(self.policy, self.lib, tr,
                                      self.cfg.max_plan_positions, 1,
                                      evidence_for,
                                      temperature=self.cfg.temperature,
                                      prior=prior,
                                      prior_weight=self.cfg.edit_prior_weight)
            n_steps = sum(1 for rec in tr.steps if len(rec["feasible"]) >= 2)
            self.global_cost.add(decisions=min(n_steps, self.cfg.max_plan_positions),
                                 calls=1 if n_steps else 0)
            for ed in props:
                pos = sorted(int(k) for k in ed)
                jobs.append(Job(instance=name, tag=f"edit_alt{len(jobs)}",
                                anchor=list(tr.actions), edits=ed,
                                proposal={"kind": "alt_anchor_edit", "round": r,
                                          "anchor": "alt", "anchor_J": float(tr.J),
                                          "desc": (f"alt anchor (J={tr.J:g}, resource "
                                                   f"order differs): replace "
                                                   f"{len(pos)} decision(s) at "
                                                   f"step(s) {pos[:4]}"),
                                          "unexecuted_edits": ed}))
                if len(jobs) >= n_edits:
                    break
        return jobs

    def step_round(self, r: int) -> List[dict]:
        t_round = time.time()
        # the version that samples this round: an update at the END of round r can
        # only influence round r+1, so every candidate carries the version that
        # produced it and attribution stops being a guess
        self._round_version = self.policy_version
        active = [n for n in self.instances if self._can_run(n, r)]
        if not active:
            return []

        states = [self._budget_state(n, r) for n in active]
        use_agent = self.cfg.control == "agent" and self.policy is not None
        if use_agent:
            decisions = decide_many(self.policy, states,
                                    temperature=self.cfg.control_temperature)
            self.global_cost.add(decisions=len(states), calls=1)
        elif self.cfg.control == "fixed":
            decisions = [ControlDecision(
                min(self.cfg.candidates_per_round, s.hi), True,
                "fixed schedule (control arm)", "fixed") for s in states]
        else:
            decisions = [fallback_decision(s) for s in states]
        dec_by = {s.instance: d for s, d in zip(states, decisions)}
        for s, d in zip(states, decisions):
            self.decision_log.append({
                "round": r, "instance": s.instance, **d.to_dict(),
                "stats": {"best_J": s.best_J, "flat_rounds": s.flat_rounds,
                          "deadlock_frac": (s.n_deadlock /
                                            max(1, s.n_candidates_total)),
                          "new_nodes": s.new_nodes,
                          "new_deadlocks": s.new_deadlocks,
                          "remaining": s.remaining,
                          "hi": s.hi}})
        print("[control r%d] %s" % (r, "; ".join(
            f"{s.instance}: n={d.n_candidates} cont={int(d.cont)} "
            f"[{d.source}] {d.reason[:70]}"
            for s, d in zip(states, decisions))), flush=True)

        for led in self.ledgers.values():
            led.start_round()
        best_paths = {n: (l.best_trace.actions if l.best_trace else [])
                      for n, l in self.ledgers.items()}

        if self.policy is None:
            # Mechanics-only path (no GPU): one rule candidate per instance.
            from rsi.agent import rule_programs
            names = list(rule_programs())
            for name in active:
                led = self.ledgers[name]
                tr = run_rule(name, names[r % len(names)])
                self._submit(led, tr, f"rule:{names[r % len(names)]}", r)
                led.cost.add(sim_steps=tr.sim_steps, candidates=1)
                self.global_cost.add(sim_steps=tr.sim_steps, candidates=1)
                self.used_cand[name] += 1
            return self._close(r, dec_by, active)

        n_by: Dict[str, int] = {}
        jobs: List[Job] = []
        per_inst: Dict[str, int] = {}
        alloc_log: Dict[str, dict] = {}
        self._round_prop = {}
        begin_J: Dict[str, Optional[float]] = {}
        for name in active:
            led = self.ledgers[name]
            begin_J[name] = led.best_trace.J if led.best_trace is not None else None
            n = max(1, dec_by[name].n_candidates)
            if self.cfg.arm == "tree":
                def ev_for(prefix, state, _n=name):
                    return tree_evidence(self.trees[_n], prefix, state,
                                         best_paths.get(_n))
            elif self.cfg.arm == "frozen" and self.lib is not None:
                def ev_for(prefix, state, _n=name):
                    return frozen_evidence(self.lib, _n, state, prefix)
            else:
                def ev_for(prefix, state):
                    return ""
            # The four operators are no longer a fixed priority: they become rows of
            # one table, frozen for this round, and the policy samples the rows it
            # wants to spend the budget on.
            entries = self._proposal_entries(name, r, ev_for)
            msgs = self._proposal_messages(name, r, entries) if entries else None
            chosen, pm = self._sample_proposals(name, r, n, entries, msgs)
            self._round_prop[name] = pm
            alloc = {"n": n, "table": len(entries), "infeasible": led.best_trace is None,
                     "generate": sum(1 for c in chosen if c["entry"]["kind"] == "generate"),
                     "restart": sum(1 for c in chosen
                                    if c["entry"]["kind"] == "dead_end_restart"),
                     "splice": sum(1 for c in chosen if c["entry"]["kind"] == "splice"),
                     "edit": sum(1 for c in chosen if c["entry"]["kind"] == "anchor_edit"),
                     "empty": [], "decided_n": n}
            alloc_log[name] = alloc
            self._round_entries = getattr(self, "_round_entries", {})
            self._round_entries[name] = entries
            self._round_stage = getattr(self, "_round_stage", {})
            self._round_stage[name] = self._stage(name, r)
            n_by[name] = n
            jobs_i = [c["job"] for c in chosen]
            jobs.extend(jobs_i)
            per_inst[name] = len(jobs_i)
        self.round_ops.append({"round": r, "ops": alloc_log})
        if not jobs:
            return self._close(r, dec_by, active)

        meter = Cost()
        results = run_jobs(self.policy, self.lib, jobs, self.cfg.temperature,
                           self._rng_for(name), max_steps=self.cfg.max_steps,
                           evidence_fn=self._evidence_fn(best_paths),
                           meter=meter, rejoin_fn=self._rejoin_fn())
        self.global_cost = self.global_cost.merged(meter)
        for res in results:
            led = self.ledgers[res.job.instance]
            led.cost.add(sim_steps=res.trace.sim_steps,
                         decisions=res.decisions, candidates=1)
            led.cost.calls += 1 if res.decisions else 0
            if res.prompts and res.job.instance not in self.prompt_samples:
                self.prompt_samples[res.job.instance] = \
                    res.prompts[0]["msgs"][1]["content"][:4000]
            self._submit(led, res.trace, res.job.tag, r)
        for name, c in per_inst.items():
            self.used_cand[name] += c
        for res in results:
            tree = self.trees.get(res.job.instance)
            if tree is None:
                continue
            prop = res.job.proposal or {}
            tree.attach_proposal(
                res.trace, kind=prop.get("kind", ""),
                continuation=prop.get("continuation", res.job.continue_mode),
                start_node=prop.get("start_node"),
                landed=prop.get("edits_landed"),
                policy_version=self._round_version, round_idx=r,
                rejoined=int(prop.get("rejoined", 0) or 0))
        self._note_round(r, active, results, jobs)
        # after the round is verified, learn from it: the next round samples from
        # the updated policy, which is what separates weight learning from a
        # memory that only changes the prompt text
        self._policy_update(r, results, begin_J)
        # wall clock is dominated by model loading once, so only the round's
        # own generation and simulation time is charged here
        dt = time.time() - t_round
        self.global_cost.seconds += dt
        share = dt / max(1, len(active))
        for name in active:
            self.ledgers[name].cost.seconds += share
        return self._close(r, dec_by, active)

    # -------------------------------------------------------- proposal table
    # ------------------------------------------------------ analysis helpers
    EXPLORE_EPS = 0.10          # uniform share, so untried rows keep a chance

    def _evidence_prior(self, name: str, kind: str, continuation: str,
                        node: Optional[int], r: int,
                        predicted_J: Optional[float] = None) -> dict:
        """Score one concrete proposal from what the tree already knows about it.

        The stage priors this replaces were a fixed table per operator family: they
        encoded "this phase favours restarts" but nothing about *this* proposal.  What
        the tree can actually say is narrower and more useful -- this perturbation,
        finished this way, was tried n times, completed this often, its edits landed
        this often, and the fork it starts from has this record.  A combination that
        has never been tried is not penalised for that; it is boosted, because the
        first round of any new continuation has no evidence and zero prior would make
        it unreachable.
        """
        tree = self.trees.get(name)
        ev = (tree.proposal_evidence(kind, continuation, node) if tree is not None
              else {"n": 0, "ok_rate": 0.0, "land_rate": 0.0, "partial_rate": 0.0,
                    "last_round": -1, "node_n": 0, "node_ok": 0.0, "best_J": None})
        w = 1.0
        if ev["n"] == 0:
            w *= 1.25                     # untried (kind, continuation): worth a slot
        else:
            w *= 0.60 + 0.80 * ev["ok_rate"]
            if ev["last_round"] >= r - 2:
                w *= 1.15                 # recently informative
            if ev["node_n"] and ev["node_ok"] <= 0.0:
                w *= 0.70                 # this start node keeps failing the same way
            if ev["partial_rate"] > 0.5:
                w *= 0.70                 # the second edit rarely lands
            if ev["land_rate"] < 0.5:
                w *= 0.85
        if continuation == "repair":
            w *= 1.10                     # keeps legal order: cheaper than re-planning
        elif continuation == "rejoin":
            w *= 1.15                     # takes a verified suffix when one is reached
        best = self.ledgers[name].best_trace
        if predicted_J is not None and best is not None and best.J:
            gain = (float(best.J) - float(predicted_J)) / max(1.0, float(best.J))
            if gain > 0:
                w *= 1.0 + min(1.0, gain)
        return {"prior": float(min(4.0, max(0.05, w))), "evidence": ev}

    def _stage(self, name: str, r: int) -> str:
        led = self.ledgers[name]
        if led.best_trace is None:
            return "infeasible"
        if r - self._last_improve.get(name, 0) >= 2:
            return "stalled"
        return "feasible"

    def _roller(self, name: str):
        """One Roller per instance, reused by the clock analysis."""
        got = self._roller_cache.get(name)
        if got is None:
            got = Roller(name)
            self._roller_cache[name] = got
        return got

    # rejoin diagnostics: how often a verified suffix was found, and why
    _rejoin_stat = {"miss": 0, "exact": 0, "dom": 0, "slack": 0.0}

    def _rejoin_fn(self):
        """A verified suffix that starts at the state a run has just reached."""
        def fn(job: Job, state: dict):
            tree = self.trees.get(job.instance)
            if tree is None:
                return None
            # a bare ``return None`` here used to hide a NameError on the key
            # helper, which made every rejoin probe look like "no suffix": a
            # broken mechanism and a missing one must not look the same
            key = state_key({"marking": state["marking"],
                             "remaining": state["remaining"]})
            best = self.ledgers[job.instance].best_trace
            got = tree.rejoin_suffix(key, want_shorter_than=(best.J if best else None),
                                     clock_now=float(state.get("clock") or 0.0))
            if got is None:
                self._rejoin_stat["miss"] += 1
                return None
            self._rejoin_stat["exact" if got.get("exact") else "dom"] += 1
            self._rejoin_stat["slack"] = max(self._rejoin_stat.get("slack", 0.0),
                                            float(got.get("slack") or 0.0))
            return got["suffix"]
        return fn

    def _critical_edits_for(self, trace: Trace) -> List[dict]:
        """Chain-anchored edits of one verified schedule, cached by its action list."""
        key = (trace.instance, tuple(int(a) for a in trace.actions))
        if key in self._crit_cache:
            return self._crit_cache[key]
        try:
            from .critical import critical_edits
            out = critical_edits(trace, self._roller(trace.instance),
                                 max_single=8, max_linked=4)
        except Exception as exc:                    # never let analysis stop the loop
            print(f"[critical] {trace.instance}: {type(exc).__name__}: {exc}",
                  flush=True)
            out = []
        self._crit_cache[key] = out
        return out

    def _untried_forks(self, name: str, limit: int = 6) -> List[Tuple[Trace, dict]]:
        """Cross-round fork table, deduped by exact state and untried action.

        A fork is worth a slot only if the edge has not already been explored.  Two
        traces that reach the same physical state contribute one row per untried
        action, not two, and a row already spent this round is not offered again; the
        history across rounds is what makes "did we try a different structure" a
        measurable quantity rather than an impression.  Sources are every prefix the
        loop has executed: dead ends, truncated runs and verified completions.
        """
        tree = self.trees.get(name)
        if tree is None:
            return []
        sources: List[Trace] = list(self.dead_traces.get(name, []))
        best = self.ledgers[name].best_trace
        if best is not None:
            sources.append(best)
        sources.extend(self._completed.get(name, []))
        spent = self._fork_spent.setdefault(name, set())
        out: List[Tuple[Trace, dict]] = []
        seen: set = set()
        for tr in sources:
            fork = tree.failure_fork(tr.actions)
            if fork is None or not fork["prefix"]:
                continue
            node = tree.nodes.get(fork["node"])
            st = getattr(node, "state", None)
            for act in fork["untried"]:
                key = (st, int(act)) if st is not None else (tuple(fork["prefix"]),
                                                            int(act))
                if key in seen or key in spent:
                    continue
                seen.add(key)
                out.append((tr, dict(fork, single=act)))
                if len(out) >= limit * 3:
                    break
            if len(out) >= limit * 3:
                break
        return out

    # ---------------------------------------------------------- attribution
    def _structure_key(self, trace: Trace) -> tuple:
        """Which operation started on which resource, in which order.

        Filtering on ``delta > 0`` lost exactly the events that matter here: a
        firing can start an operation and take a resource while advancing the clock
        by zero, because the clock advance is the longest *remaining* input time and
        that can be zero when the machine is already free.  Dropping those firings
        made two genuinely different resource orders look identical, and the library
        then refused to keep the shorter of them.

        The signature is per resource place: the ordered transitions that took it.
        """
        try:
            pf = self._roller(trace.instance).pf
        except Exception:
            return tuple(int(a) for a in trace.actions)
        by_res: Dict[int, List[int]] = {}
        for a in trace.actions:
            t = int(a)
            if pf.op_place_of[t] < 0:
                continue                     # not an operation start
            for p in pf.pre_places[t]:
                if pf.is_res[p]:
                    by_res.setdefault(int(p), []).append(t)
        return tuple((p, tuple(v)) for p, v in sorted(by_res.items()))

    def _lib_add(self, name: str, trace: Trace) -> None:
        """Insert one verified schedule into the structure library.

        One representative per resource order, and the representative is the
        shortest schedule with that order.  Ties keep the earlier one, so the
        library is deterministic for a given execution order.
        """
        if trace.J is None:
            return
        lib = self._completed.setdefault(name, [])
        key = self._structure_key(trace)
        for i, t in enumerate(lib):
            if self._structure_key(t) == key:
                if float(trace.J) < float(t.J if t.J is not None else 1e18):
                    lib[i] = trace
                return
        lib.append(trace)
        lib.sort(key=lambda t: (t.J if t.J is not None else 1e18))
        del lib[6:]

    def _structure_reps(self, name: str, exclude: tuple, k: int = 2) -> List[Trace]:
        """Verified schedules whose resource order differs from the anchor's."""
        lib = self._completed.get(name, [])
        best = self.ledgers[name].best_trace
        anchor_key = self._structure_key(best) if best is not None else None
        out: List[Trace] = []
        for tr in lib:
            if tr.J is None or tuple(int(a) for a in tr.actions) == exclude:
                continue
            if anchor_key is not None and self._structure_key(tr) == anchor_key:
                continue
            out.append(tr)
            if len(out) >= k:
                break
        return out

    def _chain_of(self, trace: Trace):
        """Cached critical-chain report of one schedule."""
        key = ("chain", trace.instance, tuple(int(a) for a in trace.actions))
        got = self._crit_cache.get(key)
        if got is None:
            try:
                from .critical import analyse
                got = analyse(trace, self._roller(trace.instance))
            except Exception as exc:
                print(f"[critical] analyse failed: {type(exc).__name__}: {exc}",
                      flush=True)
                got = None
            self._crit_cache[key] = got
        return got

    def _note_round(self, r: int, active: Sequence[str], results, jobs) -> None:
        """Answer the four attribution questions for this round, per instance.

        1. was a critical waiting chain found, and what does it say the delay was;
        2. were structurally new branches actually tried, including how many linked
           edits ran in full rather than half;
        3. did the round produce better candidates -- per-operator feasible rate and
           the best value it reached;
        4. is the makespan credit present (this lives in the update log, which is
           written right after this call).
        """
        by_inst: Dict[str, List[JobResult]] = {}
        for res in results:
            by_inst.setdefault(res.job.instance, []).append(res)
        for name in active:
            led = self.ledgers[name]
            group = by_inst.get(name, [])
            entries = (getattr(self, "_round_entries", {}) or {}).get(name, [])
            stage = (getattr(self, "_round_stage", {}) or {}).get(name) or \
                self._stage(name, r)
            # 1. critical chain of the protected best
            chain, top_gap, causes = None, 0.0, {}
            if led.best_trace is not None:
                chain = self._chain_of(led.best_trace)
                if chain is not None:
                    top_gap = max((s.gap for s in chain.steps), default=0.0)
                    causes = chain.causes()
            # 2. structure: new forks spent, and distinct shapes completed
            spent = self._fork_spent.setdefault(name, set())
            hist = self._fork_history.setdefault(name, set())
            new_forks = len(spent - hist)
            hist |= spent
            spent.clear()
            shapes = []
            kinds = {}
            linked_done = linked_full = 0
            by_cont: Dict[str, List[int]] = {}
            # window accounting: how many were offered, how many ran, how many
            # executed every forced action, and where the model took over
            win_ran = win_ok = win_full = 0
            win_fallback: List[int] = []
            tail_steps = 0
            for res in group:
                prop = res.job.proposal or {}
                if prop.get("kind") != "window":
                    continue
                win_ran += 1
                if res.trace.J is not None:
                    win_ok += 1
                plan_len = len(prop.get("plan") or [])
                if (plan_len and res.trace.rejected_at is None
                        and len(res.trace.actions) >= plan_len):
                    win_full += 1
                if prop.get("fallback_at") is not None:
                    win_fallback.append(int(prop["fallback_at"]))
                tail_steps += int(prop.get("tail_steps", 0) or 0)
            win_stats = {"window_ran": win_ran, "window_ok": win_ok,
                         "window_full": win_full,
                         "window_built": int(self._window_stat.get("built", 0)),
                         "window_allocated": int(self._window_stat.get("allocated", 0)),
                         "window_incomplete": int(self._window_stat.get("incomplete", 0)),
                         "window_fallback_at": (int(np.median(win_fallback))
                                                if win_fallback else None),
                         "window_tail_steps": tail_steps}
            for res in group:
                k = res.job.proposal.get("kind", "")
                ok = res.trace.J is not None
                d = kinds.setdefault(k, [0, 0])
                d[1] += 1
                d[0] += int(ok)
                cont = res.job.proposal.get("continuation", res.job.continue_mode)
                c = by_cont.setdefault(f"{k}|{cont}", [0, 0])
                c[1] += 1
                c[0] += int(ok)
                if ok:
                    shapes.append(self._structure_key(res.trace))
                if k == "critical_linked":
                    linked_done += 1
                    linked_full += int(not res.job.proposal.get("partial", False))
            # keep a small, structurally diverse library of verified schedules.
            # Same structure means the same resource order, so the shorter of the
            # two represents it; previously the first one seen won, which could
            # keep the slower schedule and throw the better representative away.
            lib = self._completed.setdefault(name, [])
            for res in group:
                if res.trace.J is None:
                    continue
                self._lib_add(name, res.trace)
            del lib[6:]
            if led.best_trace is not None:
                imp = [row.round for row in led.rows if getattr(row, "improved", False)]
                if imp:
                    self._last_improve[name] = max(self._last_improve.get(name, 0),
                                                   int(imp[-1]))
            self.diag_log.append({
                "round": r, "instance": name, "stage": stage,
                "table": len(entries),
                "table_by_kind": {k: sum(1 for e in entries if e["kind"] == k)
                                  for k in {e["kind"] for e in entries}},
                "chain_found": bool(chain is not None and chain.steps),
                "chain_causes": causes, "chain_top_gap": round(float(top_gap), 3),
                "forks_new": new_forks, "forks_spent": len(hist),
                "shapes_completed": len(set(shapes)),
                "orders_in_lib": len({self._structure_key(t) for t in
                                      self._completed.get(name, [])}),
                "by_kind": {k: {"ok": v[0], "n": v[1]} for k, v in kinds.items()},
                "by_cont": {k: {"ok": v[0], "n": v[1]} for k, v in by_cont.items()},
                "rejoined": sum(int((res.job.proposal or {}).get("rejoined", 0))
                                for res in group),
                "linked_ran": linked_done, "linked_full": linked_full,
                **win_stats,
            })

    # ------------------------------------------------------------ table building
    def _proposal_entries(self, name: str, r: int, ev_for) -> List[dict]:
        """The search space of this round: 起点 x 改动 x 续写, one row per combination.

        A proposal is no longer "change this decision".  It is a triple: where the run
        starts, what is changed, and how it is finished.  The third part matters
        because the same perturbation is often better carried by keeping the original
        order where it is still legal than by letting the policy re-plan the whole
        remainder; without it the search cannot tell "this change is bad" from "this
        change was finished badly".

        Three continuations are offered where they make sense: ``free`` (the policy
        decides every remaining step), ``repair`` (keep the anchor's order while it is
        still enabled, ask the policy only where a real decision appears) and
        ``rejoin`` (if the run reaches a state the tree has already finished from,
        take that verified suffix).  Each row carries the evidence the tree has about
        that (kind, continuation) pair, and the score used for sampling comes from that
        evidence rather than from a fixed per-family table.
        """
        entries: List[dict] = []
        led = self.ledgers[name]
        best = led.best_trace
        tree = self.trees.get(name)

        def add(kind: str, desc: str, job: Optional[Job], continuation: str = "free",
                node: Optional[int] = None, predicted_J: Optional[float] = None,
                fork_key=None) -> None:
            if job is None:
                return
            job.continue_mode = continuation
            job.repair_window = int(self.cfg.repair_window)
            ev = self._evidence_prior(name, kind, continuation, node, r, predicted_J)
            entries.append({"kind": kind, "desc": desc, "job": job,
                            "continuation": continuation, "prior": ev["prior"],
                            "evidence": ev["evidence"], "start_node": node,
                            "fork_key": fork_key})

        def variants(kind: str, base_desc: str, mk_job, node=None,
                     predicted_J=None, modes=("free", "repair"),
                     fork_key=None) -> None:
            """Same change, several continuations."""
            for cont in modes:
                add(kind, f"{base_desc}; continue={cont}", mk_job(), cont, node,
                    predicted_J, fork_key=fork_key)

        # 1. splices: the suffix is replayed, so there is nothing to continue
        for j in self._splice_jobs(name, 6, r):
            p = j.proposal
            add("splice",
                (f"splice: {p['from_prefix_len']} replayed actions to a shared "
                 f"state, then {p.get('suffix_len', 0)} actions of another verified "
                 f"schedule (predicted J={p.get('predicted_J', 0):g}, "
                 f"{1 if p.get('predicted_J') else 0} known)"), j, "replay",
                predicted_J=p.get("predicted_J"))

        # 2. restarts on untried forks, one row per (state, untried action) x continuation
        specs = self._untried_forks(name, 4)
        if specs:
            picks = self._rank_forks(name, specs, ev_for)[:4]
            for tr, fork, act, prob in picks:
                node = tree.nodes.get(fork["node"]) if tree is not None else None
                st = getattr(node, "state", None)
                fkey = (st, int(act)) if st is not None else (tuple(fork["prefix"]),
                                                              int(act))
                # repair follows the anchor after the forced action; when the fork
                # is the end of the prefix there is nothing to follow, so a repair
                # row would be the same execution as the free row and would spend
                # two slots on one experiment
                fork_modes = (("free",) if int(fork["depth"]) >= len(fork["prefix"])
                              else ("free", "repair"))
                variants("dead_end_restart",
                         (f"restart: replay {fork['depth']} actions to a fork with "
                          f"{len(fork['untried'])} untried transitions, force T{act}"),
                         lambda tr=tr, fork=fork, act=act, prob=prob: Job(
                             instance=name, tag="", anchor=list(fork["prefix"]),
                             edits={int(fork["depth"]): int(act)},
                             proposal={"kind": "dead_end_restart", "round": r,
                                       "fork_depth": fork["depth"],
                                       "switch_to": int(act),
                                       "n_untried": len(fork["untried"]),
                                       "switch_prob": prob,
                                       "dead_end_len": len(tr.actions)}),
                         node=fork["node"], fork_key=fkey, modes=fork_modes)

        # 3. critical-chain edits: the change is chosen by the analysis, the
        #    continuation is chosen by the policy, so every change gets several rows
        crit = self._critical_edits_for(best) if best is not None else []
        crit_single = [e for e in crit if e["kind"] == "critical_single"][:3]
        crit_linked = [e for e in crit if e["kind"] == "critical_linked"][:2]
        # rejoin is not offered: a measured 62 lookups over three rounds found 5
        # nodes that even shared the marking and none that was both dominant and
        # fast enough.  The marking is an order-dependent token count, so two
        # different orderings almost never coincide, and a mode that cannot fire
        # only spends slots and pollutes its own evidence.
        modes = ("free", "repair")
        for e in crit_single:
            variants("critical_single",
                     f"critical edit ({e['cause']}, wait {e['gap']:g}): {e['why']}",
                     lambda e=e: Job(instance=name, tag="", anchor=list(best.actions),
                                     edits=dict(e["edits"]),
                                     proposal={"kind": "critical_single", "round": r,
                                               "critical": {"cause": e["cause"],
                                                            "gap": e["gap"],
                                                            "anchor_step": e["anchor_step"]},
                                               "unexecuted_edits": dict(e["edits"])}),
                     modes=modes)
        for e in crit_linked:
            variants("critical_linked",
                     f"linked edit ({e['cause']}, wait {e['gap']:g}): {e['why']}",
                     lambda e=e: Job(instance=name, tag="", anchor=list(best.actions),
                                     edits=dict(e["edits"]),
                                     proposal={"kind": "critical_linked", "round": r,
                                               "critical": {"cause": e["cause"],
                                                            "gap": e["gap"],
                                                            "anchor_step": e["anchor_step"]},
                                               "unexecuted_edits": dict(e["edits"])}),
                     modes=("free", "repair"))

        # 3b. resource-order windows: a reordering of two competing starts on the
        #     same machine, built by a bounded search and then replayed like
        #     anything else
        if best is not None and self.cfg.windows:
            for j in self._window_jobs(name, r, limit=2):
                add("window", j.proposal.get("desc", "window"), j, "free",
                    predicted_J=j.proposal.get("window_clock"))
        if best is not None and self.cfg.alt_anchor:
            for j in self._alt_anchor_jobs(name, r, limit=2):
                variants("alt_anchor_edit", j.proposal.get("desc", "alt anchor"),
                         lambda j=j: replace(j), modes=("free", "repair"))

        # 4. the categorical scan, kept as the model's own suggestion of where to push
        if best is not None:
            for ed in (self._anchor_edit_proposals(led, ev_for, 2) or []):
                pos = sorted(int(k) for k in ed)
                variants("anchor_edit",
                         f"edit: replace {len(pos)} decision(s) at step(s) {pos[:4]}",
                         lambda ed=ed: Job(instance=name, tag="",
                                          anchor=list(best.actions), edits=ed,
                                          proposal={"kind": "anchor_edit", "round": r,
                                                    "unexecuted_edits": ed}),
                         modes=("free", "repair"))

        # 5. from scratch: allocated a floor slot in the sampler, and offered here so
        #    the table shows it like any other row
        add("generate", "generate: a complete new trajectory from the initial marking",
            Job(instance=name, tag="", proposal={"kind": "generate", "round": r}),
            "free")

        # two rows that would execute the same plan are one experiment, not two:
        # the sampler draws without replacement, so a duplicate silently halves
        # the width of the table
        seen_rows: set = set()
        uniq: List[dict] = []
        for e in entries:
            job = e["job"]
            key = (e["kind"], e["continuation"],
                   tuple(job.plan or ()), tuple(job.anchor or ()),
                   tuple(sorted((int(k), int(v)) for k, v in (job.edits or {}).items())))
            if key in seen_rows:
                continue
            seen_rows.add(key)
            uniq.append(e)
        return uniq[:48]

    def _rank_forks(self, name: str, specs, ev_for):
        """Score each concrete (fork, untried action) with the policy at that state."""
        if self.policy is None or self.lib is None:
            return [(tr, fork, int(fork["single"]), 0.0) for tr, fork in specs]
        msgs, metas = [], []
        for tr, fork in specs:
            m, acts = step_messages(tr, fork["depth"], self.lib, ev_for)
            msgs.append(m)
            metas.append((tr, fork, acts))
        lps = self.policy.choice_logprobs(msgs, [len(a) for _, _, a in metas],
                                         temperature=self.cfg.temperature,
                                         requires_grad=False)
        self.global_cost.add(decisions=len(msgs), calls=1)
        out = []
        for (tr, fork, acts), lp in zip(metas, lps):
            p = np.asarray(lp.exp().detach().float().cpu(), dtype=np.float64)
            p = p / max(p.sum(), 1e-12)
            idx = {int(a): i for i, a in enumerate(acts)}
            act = int(fork["single"])
            out.append((tr, fork, act, float(p[idx[act]]) if act in idx else 0.0))
        out.sort(key=lambda x: -x[3])
        return out

    def _proposal_messages(self, name: str, r: int, entries: List[dict]) -> List[dict]:
        """The single prompt that the whole table is scored against."""
        from rsi.lora_lm import choice_label
        led = self.ledgers[name]
        c = self.counts[name]
        best = led.best_trace.J if led.best_trace is not None else None
        lines = [f"Instance {name}. Round {r} of {self.cfg.rounds}.",
                 (f"Best verified makespan so far: {best:g}."
                  if best is not None else
                  "No feasible schedule has been verified yet."),
                 f"Candidates executed so far: {c['total']}, "
                 f"of which {c['deadlock']} ended in deadlock.",
                 f"Known dead ends: {len(self.dead_traces.get(name, []))}.",
                 f"Proposals available: {len(entries)}.",
                 "", "Proposals:"]
        for i, e in enumerate(entries):
            lines.append(f"{choice_label(i)}) {e['desc']}")
        lines += ["", "Pick exactly one proposal to spend the next candidate on.",
                  "Answer with one line: CHOICE: <letter>"]
        return [{"role": "system",
                 "content": ("You choose the next search move for a scheduling "
                             "problem. Prefer the move most likely to beat the current "
                             "best makespan. Reply with exactly one line.")},
                {"role": "user", "content": "\n".join(lines)}]

    def _sample_proposals(self, name: str, r: int, n: int, entries: List[dict],
                          msgs: Optional[dict]) -> Tuple[List[dict], Dict[str, dict]]:
        """Draw ``n`` rows without replacement, keeping each slot's conditional law.

        Sampling a set is done sequentially: at slot ``k`` the distribution is the
        table distribution renormalised over the rows not already spent, so the set
        contains ``n`` different proposals instead of ``n`` draws that may repeat.  The
        conditional law is recorded per slot, which is exactly what the importance
        ratio needs; the mask is carried along so the update can restrict the
        categorical to the same rows.
        """
        m = len(entries)
        if m == 0:
            return [], {}
        chosen: List[dict] = []
        if self.policy is None:
            for slot in range(min(n, m)):
                job = replace(entries[slot]["job"], tag=f"p{slot}")
                chosen.append({"entry": entries[slot], "job": job})
            return chosen, {}
        raw = self.policy.choice_logprobs([msgs], [m],
                                          temperature=self.cfg.temperature,
                                          requires_grad=False)[0]
        self.global_cost.add(decisions=1, calls=1)
        logp = np.asarray(raw.detach().float().cpu(), dtype=np.float64)
        # the evidence weight reweights the model's own scores, and the uniform
        # share keeps a row with no evidence reachable.  The chain lives in
        # ``lab.dist`` so the gradient step can rebuild exactly this law from new
        # log-probs; taking a shortcut there is what made the ratio drift from 1
        # even at identical weights.
        prior = np.asarray([float(e.get("prior", 1.0)) for e in entries],
                           dtype=np.float64)
        eps = float(self.EXPLORE_EPS)
        p_all = mixture_all(logp, prior, eps)
        lp = torch_log(p_all)
        remaining = list(range(m))
        meta: Dict[str, dict] = {}
        # Allocated slots are not sampled, so they carry no proposal decision and
        # no gradient; they exist so that a round always contains one independent
        # generation and at least one resource-order window when one is available.
        # ``n_alloc`` counts them, and the sampled slots are the rest, so the batch
        # is still exactly ``n`` candidates long.
        n_alloc = 0
        if n > 2:
            wins = [i for i, e in enumerate(entries) if e["kind"] == "window"]
            if wins:
                wi = max(wins, key=lambda i: float(entries[i].get("prior", 1.0)))
                chosen.append({"entry": entries[wi],
                               "job": replace(entries[wi]["job"], tag="pwin")})
                remaining = [x for x in remaining if x != wi]
                n_alloc += 1
                self._window_stat["allocated"] = self._window_stat.get("allocated", 0) + 1
        gen = next((i for i, e in enumerate(entries) if e["kind"] == "generate"), None)
        if gen is not None and n > n_alloc + 1:
            chosen.append({"entry": entries[gen],
                           "job": replace(entries[gen]["job"], tag="pfloor")})
            remaining = [x for x in remaining if x != gen]
            n_alloc += 1
        for slot in range(n_alloc, n):
            if not remaining:                     # table smaller than the budget
                remaining = list(range(m))
            mask = list(remaining)
            w = slot_probs(p_all, mask)
            j = int(self._rng_for(name).choice(len(mask), p=w))
            gi = mask[j]
            remaining = [x for x in remaining if x != gi]
            job = replace(entries[gi]["job"], tag=f"p{slot}")
            chosen.append({"entry": entries[gi], "job": job})
            fk = entries[gi].get("fork_key")
            if fk is not None:
                self._fork_spent.setdefault(name, set()).add(fk)
            meta[job.tag] = {"msgs": msgs, "n_cands": m, "idx": j, "mask": mask,
                             "old": lp, "table": m, "row": gi,
                             "prior": [float(x) for x in prior], "eps": eps,
                             "label": entries[gi]["kind"]}
        return chosen, meta

    def _advantages(self, name: str, results: Sequence[JobResult],
                    u0_J: Optional[float]) -> Tuple[List[float], dict]:
        """Credit for "which of these feasible schedules is faster", not "did we set a record".

        Delivery and learning are separated here.  The ledger still replaces the
        protected best only on a strict improvement, because that is what the deliverable
        is.  Training must not use the same threshold: with a book best of 100 and
        candidates at 101, 105 and 110, all three differ in quality while the
        record-breaking credit ``B(S) - B(S \\ {i})`` is zero for every one of them, and
        on a mature task that is every round.

        So the makespan term compares an attempt with the *other feasible attempts of the
        same round*::

            A^J_i = clip( (mean_{j in F, j != i} J_j - J_i) / s_J, -1, +1 )

        where ``F`` is the set of replay-verified traces in this group.  A failure and a
        lone success carry ``A^J_i = 0``.  ``s_J`` is fixed before sampling -- a tenth of
        the best makespan known when the round started, falling back to the net's own
        total processing time when nothing is feasible yet -- so the score's scale never
        depends on the ledger value, and a candidate does not need to beat the record to
        have a gradient.

        The feasibility term stays as it was, ``A^F_i = f_i - mean_{j != i} f_j``, so a
        group with a single success still learns to finish.  The two are summed without
        any group-standard-deviation normalisation, which keeps the size of a makespan
        difference readable.  The old record-breaking contribution is still computed and
        logged, as a metric that says which proposal actually improved delivery.
        """
        Js = [x.trace.J for x in results]
        fs = [0.0 if j is None else 1.0 for j in Js]
        feas = [float(j) for j in Js if j is not None]
        us = [self._grpo_reward(name, x.trace) for x in results]
        u0 = 0.0 if u0_J is None else 1.0 + self._tau(name) / (self._tau(name) + u0_J)
        B = max([u0] + us) if us else u0
        s_j = self._makespan_scale(name, u0_J, feas)
        adv: List[float] = []
        a_js: List[float] = []
        a_fs: List[float] = []
        margins: List[float] = []
        for i, J_i in enumerate(Js):
            others_f = fs[:i] + fs[i + 1:]
            a_f = fs[i] - (sum(others_f) / len(others_f) if others_f else 0.0)
            a_j = 0.0
            if J_i is not None and len(feas) >= 2:
                others_j = [float(J) for k, J in enumerate(Js)
                            if k != i and J is not None]
                a_j = float(np.clip((float(np.mean(others_j)) - float(J_i)) / s_j,
                                    -1.0, 1.0))
            # the record-breaking contribution, kept as a diagnostic only
            rest = [u0] + us[:i] + us[i + 1:]
            margins.append(B - max(rest) if rest else 0.0)
            a_js.append(a_j)
            a_fs.append(a_f)
            adv.append(self.cfg.inloop_w_makespan * a_j
                       + self.cfg.inloop_w_feasible * a_f)
        info = {"u0": u0, "B": B, "s_J": s_j,
                "n_success": int(sum(fs)),
                "distinct_J": len({round(v, 6) for v in feas}),
                "refresh": (bool(feas) and
                            (u0_J is None or min(feas) < float(u0_J) - 1e-12)),
                "make_signal": any(abs(x) > 1e-12 for x in a_js),
                "adv_make": float(np.mean([abs(x) for x in a_js])) if a_js else 0.0,
                "adv_feas": float(np.mean([abs(x) for x in a_fs])) if a_fs else 0.0,
                "marginal": float(np.mean([abs(x) for x in margins])) if margins else 0.0}
        return adv, info

    def _makespan_scale(self, name: str, u0_J: Optional[float],
                        feas: Sequence[float]) -> float:
        """``s_J``: the divisor that turns a makespan difference into a score.

        Fixed at the start of the round and independent of the ledger, so that being
        allowed to learn never depends on beating the record.  A tenth of the best
        known makespan keeps the score comparable across rounds and tasks; when nothing
        is feasible yet the net's own total processing time stands in, and a positive
        floor keeps the division safe.
        """
        if u0_J is not None and u0_J > 0:
            base = float(u0_J)
        elif self._tau(name) > 0:
            base = float(self._tau(name))
        elif feas:
            base = float(np.mean(feas))
        else:
            base = 1.0
        return max(1e-6, float(self.cfg.inloop_sJ_frac) * base)

    def _grpo_reward(self, name: str, trace: Trace) -> float:
        """Finite reward with the required ordering: every success beats any failure.

        A failure is $+\\infty$ in the scheduling objective, but an infinity cannot
        enter a group mean or a standard deviation, so the batch sees ``0`` for a
        failure and $1+\\tau/(\\tau+J)$ for a success.  That mapping keeps the order
        ``shorter completion > longer completion > failure`` and stays bounded in
        $(1, 2]$.  $\\tau$ is fixed per task and constant across rounds, so rewards
        from different rounds remain comparable.
        """
        if trace.J is None:
            return 0.0
        tau = self._tau(name)
        return 1.0 + tau / (tau + float(trace.J))

    def _tau(self, name: str) -> float:
        """Utility scale for one task: the net's own total processing time.

        It has to exist before any rollout, because the hard instances have no feasible
        start and a fallback scale of 1 collapses ``1 + tau/(tau + J)`` to a constant,
        which would throw away exactly the makespan differences the credit exists to
        rank.  The sum of the positive operation times is a property of the PN alone, so
        it is defined from the first round and never changes.
        """
        if name not in self._tau_cache:
            work = 0.0
            try:
                ot = np.asarray(Roller(name)._sim.pn.operationTimes, dtype=float)
                work = float(ot[ot > 0].sum())
            except Exception:                    # keep the loop alive, not the number
                work = 0.0
            if work <= 0:
                led = self.ledgers[name]
                base = led.begin_J if led.begin_J is not None else led.first_feasible_J
                work = float(base) if base else 1.0
            self._tau_cache[name] = work
        return self._tau_cache[name]

    def _policy_update(self, r: int, results: Sequence[JobResult],
                       begin_J: Dict[str, Optional[float]]) -> dict:
        """Learn from this round: which search proposal was worth its slot.

        Two kinds of decision enter the batch, both sampled by the same policy at the
        same frozen table.  The first is the *proposal* decision: the prompt lists
        every concrete move available this round -- a splice, a restart at a named fork
        with a named untried transition, an edit at a named position, or a fresh
        generation -- and the policy picks one per budget slot.  The second is the
        ordinary transition decision inside the executed trajectory.  Both inherit the
        credit of the candidate they produced, so the four operators finally contribute
        to the same group instead of being mixed in from separate runs.

        Credit is the leave-one-out contribution to the round's deliverable: how much
        worse the best utility of this round would be without this candidate, plus a
        small relative-feasibility term.  The makespan part is deliberately not divided
        by the group standard deviation, because its magnitude is the whole point: a
        lone success at 80 must teach more than a lone success at 98.

        Only decisions the policy actually sampled carry a behaviour distribution;
        fixed plans and forced switches are search artifacts and contribute none.  A
        group whose credits are all equal -- every attempt failed, or every attempt
        produced the same makespan -- updates no parameter, but its dead ends stay in
        the tree and become rows of the next round's table.

        The KL anchor is the frozen post-SFT adapter, not the base model: anchoring to
        the base model would penalise exactly the adaptation SFT produced.
        """
        if not self.cfg.inloop_grpo or self.policy is None or not results:
            return {}
        if getattr(self.policy, "_ref_state", None) is None:
            rec = {"round": r, "updated": False, "skipped": "no reference snapshot"}
            self.update_log.append(rec)
            return rec
        msgs: List[dict] = []
        beh: List[Optional[dict]] = []
        n_cands: List[int] = []
        idxs: List[int] = []
        old: List[object] = []
        adv: List[float] = []
        masks: List[Optional[List[int]]] = []
        by_inst: Dict[str, List[JobResult]] = {}
        for res in results:
            by_inst.setdefault(res.job.instance, []).append(res)
        groups_flat = 0
        groups_used = 0
        n_success = n_failure = 0
        distinct_J = 0
        u0_seen: List[float] = []
        make_seen: List[float] = []
        feas_seen: List[float] = []
        marg_seen: List[float] = []
        B_seen: List[float] = []
        table_sizes: List[int] = []
        make_signal = 0
        make_no_refresh = 0
        for inst, group in by_inst.items():
            a_vals, info = self._advantages(inst, group, begin_J.get(inst))
            n_success += info["n_success"]
            n_failure += len(group) - info["n_success"]
            distinct_J = max(distinct_J, info["distinct_J"])
            make_seen.append(info["adv_make"])
            feas_seen.append(info["adv_feas"])
            marg_seen.append(info["marginal"])
            if info["make_signal"]:
                make_signal += 1
                # the fix is exactly this cell: the round taught a comparison
                # between feasible schedules without improving the record
                if not info["refresh"]:
                    make_no_refresh += 1
            u0_seen.append(info["u0"])
            B_seen.append(info["B"])
            prop = self._round_prop.get(inst) or {}
            rows = sum(len(res.prompts or ()) + (1 if res.job.tag in prop else 0)
                       for res in group)
            if max(a_vals) - min(a_vals) < 1e-12 or rows < self.cfg.inloop_min_decisions:
                groups_flat += 1
                continue
            groups_used += 1
            for res, ai in zip(group, a_vals):
                for p in res.prompts or []:
                    msgs.append(p["msgs"])
                    n_cands.append(int(p["n_cands"]))
                    idxs.append(int(p["idx"]))
                    old.append(p["dist"])
                    adv.append(float(ai))
                    masks.append(None)
                    beh.append(None)
                pm = prop.get(res.job.tag)
                if pm:
                    msgs.append(pm["msgs"])
                    n_cands.append(int(pm["n_cands"]))
                    idxs.append(int(pm["idx"]))
                    old.append(pm["old"])
                    adv.append(float(ai))
                    masks.append(list(pm["mask"]))
                    beh.append({"prior": pm.get("prior"), "eps": pm.get("eps", 0.0)})
                    table_sizes.append(int(pm["table"]))
        base = {"round": r, "groups": len(by_inst), "flat_groups": groups_flat,
                "batch_success": n_success, "batch_failure": n_failure,
                "distinct_J": distinct_J,
                "make_signal": make_signal, "make_no_refresh": make_no_refresh,
                "adv_make": (float(np.mean(make_seen)) if make_seen else 0.0),
                "adv_feas": (float(np.mean(feas_seen)) if feas_seen else 0.0),
                "marginal": (float(np.mean(marg_seen)) if marg_seen else 0.0),
                "u0": (float(np.mean(u0_seen)) if u0_seen else None),
                "B": (float(np.max(B_seen)) if B_seen else None),
                "table": (int(np.mean(table_sizes)) if table_sizes else None)}
        if not msgs:
            rec = dict(base, updated=False, decisions=0,
                       reason="no group with distinguishable credit")
            self.update_log.append(rec)
            return rec
        # Before anything is updated, the recorded behaviour distribution must still
        # be the one the current weights produce: that is the check that no update
        # leaked into a round mid-flight and that pi_old is what it claims to be.
        pre = self._prob_shift(msgs, n_cands, old, adv, masks, beh)
        ref = self.policy.reference_choice_logprobs(msgs, n_cands,
                                                    temperature=self.cfg.temperature)
        before = None
        if self.cfg.inloop_rollback_kl > 0:
            before = {k: v.detach().clone() for k, v in
                      self.policy.model.state_dict().items() if "lora_" in k}
        stats = []
        for _ in range(max(1, self.cfg.inloop_epochs)):
            stats.append(self.policy.choice_grpo_step(
                msgs, n_cands, idxs, adv, old, ref, masks=masks,
                behaviour=beh,
                temperature=self.cfg.temperature, clip=self.cfg.inloop_clip,
                kl_coef=self.cfg.inloop_kl))
        kl = float(np.mean([s.get("kl", 0.0) for s in stats]))
        n_prop = sum(1 for m in masks if m is not None)
        rec = dict(base, updated=True, groups_used=groups_used,
                   decisions=len(msgs), dec_prop=n_prop, dec_act=len(msgs) - n_prop,
                   epochs=max(1, self.cfg.inloop_epochs),
                   pg_loss=float(np.mean([s.get("pg_loss", 0.0) for s in stats])),
                   kl=kl,
                   clip_frac=float(np.mean([s.get("clip_frac", 0.0) for s in stats])),
                   mean_abs_adv=float(np.mean([abs(x) for x in adv])),
                   adv_max=float(np.max(adv)))
        # Mean KL to the anchor is an average over all recorded decisions; what
        # actually matters is how much the distribution moved on the prompts that
        # were in this batch, where the candidate list is the same before and after.
        rec.update(self._prob_shift(msgs, n_cands, old, adv, masks, beh))
        rec["pre_tv"] = pre.get("tv_mean")
        rec["pi_old_mismatch"] = bool((pre.get("tv_mean") or 0.0) > 1e-3)
        if (self.cfg.inloop_rollback_kl > 0 and kl > self.cfg.inloop_rollback_kl
                and before is not None):
            self.policy._load_adapter_state(before)
            rec.update(updated=False, rolled_back=True,
                       reason=f"mean KL {kl:.4f} over the {self.cfg.inloop_rollback_kl}")
        else:
            self.policy_version += 1
        rec["version"] = self.policy_version
        self.update_log.append(rec)
        tag = "rolled back" if rec.get("rolled_back") else "ok"
        print(f"[grpo r{r}] dec={len(msgs)} (prop={n_prop}) "
              f"groups={groups_used}/{len(by_inst)} tbl={rec.get('table')} "
              f"succ={n_success} fail={n_failure} B={rec.get('B')} "
              f"pg={rec['pg_loss']:+.4f} kl={kl:.4f} "
              f"tv={rec.get('tv_mean', 0.0):.4f}/{rec.get('tv_max', 0.0):.4f} "
              f"flip={rec.get('argmax_flip', 0.0):.2f} v{self.policy_version} [{tag}]",
              flush=True)
        return rec

    def _prob_shift(self, msgs: Sequence[dict], n_cands: Sequence[int],
                    old: Sequence[object], adv: Sequence[float],
                    masks: Optional[Sequence[Optional[List[int]]]] = None,
                    behaviour: Optional[Sequence[Optional[dict]]] = None) -> dict:
        """How far the same prompts moved: total variation, before vs after.

        ``old`` holds ``log pi_old`` for every decision that entered the batch, so
        re-scoring those prompts with the updated adapter gives a per-decision
        total-variation distance on an identical candidate set.  For a proposal
        decision the categorical is restricted to the rows that were still on the table
        at that slot, so the comparison is between the same conditionals the sampler
        used.
        """
        try:
            after = self.policy.choice_logprobs(list(msgs), list(n_cands),
                                                temperature=self.cfg.temperature)
        except Exception as exc:                     # never let diagnostics break a run
            return {"tv_error": str(exc)[:120]}
        tv: List[float] = []
        tv_model: List[float] = []
        flip = 0
        for k, (lp_old, lp_new) in enumerate(zip(old, after)):
            po = np.exp(lp_old.detach().float().cpu().numpy().astype(np.float64))
            raw_new = np.exp(lp_new.detach().float().cpu().numpy().astype(np.float64))
            # the same chain the sampler used, so "did the distribution move" is
            # asked of the behaviour law and not of the raw model softmax
            beh_k = behaviour[k] if behaviour is not None else None
            if beh_k:
                pn = mixture_all(np.log(np.clip(raw_new, 1e-30, None)),
                                 beh_k.get("prior"), float(beh_k.get("eps", 0.0)))
            else:
                pn = raw_new
            sel = masks[k] if masks is not None else None
            po_s, pn_s, raw_s = po, pn, raw_new
            if sel is not None:
                po_s, pn_s, raw_s = po[sel], pn[sel], raw_new[sel]
            po_s = po_s / max(po_s.sum(), 1e-12)
            pn_s = pn_s / max(pn_s.sum(), 1e-12)
            raw_s = raw_s / max(raw_s.sum(), 1e-12)
            tv.append(float(0.5 * np.abs(po_s - pn_s).sum()))
            tv_model.append(float(0.5 * np.abs(po_s - raw_s).sum()))
            if int(np.argmax(po_s)) != int(np.argmax(pn_s)):
                flip += 1
        a = np.abs(np.asarray(adv, dtype=np.float64))
        top = tv
        if len(a) == len(tv) and len(tv) >= 5:
            thr = float(np.quantile(a, 0.9))
            top = [t for t, x in zip(tv, a) if x >= thr]
        return {"tv_model_mean": float(np.mean(tv_model)) if tv_model else 0.0,
                "tv_mean": float(np.mean(tv)) if tv else 0.0,
                "tv_max": float(np.max(tv)) if tv else 0.0,
                "tv_p90": float(np.quantile(tv, 0.9)) if tv else 0.0,
                "tv_top_adv": float(np.mean(top)) if top else 0.0,
                "argmax_flip": (flip / len(tv)) if tv else 0.0}

    def _persist(self, r: int, name: str, tr: Trace, info: dict) -> None:
        """Append this candidate to the success library or the failure record.

        Successes are the reusable side: their action sequence can be replayed,
        retrieved, and used as an edit or splice anchor.  Failures keep the
        executed prefix and the failure type, because that is what tells the next
        round which sequence not to repeat.  A deadlock stores no makespan at all,
        so an infinity never reaches a downstream average.
        """
        d = self.cfg.out_dir
        if not d:
            return
        os.makedirs(d, exist_ok=True)
        ok = info["candidate_J"] is not None
        rec = {"round": r, "instance": name,
               "kind": tr.proposal.get("kind", ""),
               "success": ok,
               "makespan": info["candidate_J"],
               "failure_type": "" if ok else tr.outcome,
               "rejected_at": tr.rejected_at,
               "actions": [int(a) for a in tr.actions],
               "steps": len(tr.actions), "sim_steps": tr.sim_steps}
        path = os.path.join(d, "successes.jsonl" if ok else "failures.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def _submit(self, led: InstanceLedger, tr: Trace, source: str, r: int) -> None:
        """One verification result drives the ledger, the tree, the dead ends.

        A completion must replay to the goal; a dead end must be *proved* to have
        no enabled transition and to be off the goal, because that is the only
        failure that may later become a restart prefix.  A truncated or rejected
        run claims nothing about the instance and enters the tree as a fact about
        what was executed, not as a statement that the instance is stuck.
        """
        roller = Roller(led.instance)
        verdict = verify_outcome(tr, roller)
        self.verdicts[(led.instance, source, tuple(int(a) for a in tr.actions))] = verdict
        if tr.outcome == "completed" and not verdict.get("verified", False):
            problems = verdict.get("problems") or ["replay did not reach the goal"]
            print(f"[verify-fail] {led.instance} r{r} {source}: {problems[:2]}",
                  flush=True)
            self.candidate_log.append({
                "round": r, "instance": led.instance, "source": source,
                "proposal": tr.proposal, "outcome": "verify_failed",
                "J": None, "problems": problems, "verdict": verdict,
                "executed_actions": [int(a) for a in tr.actions]})
            return
        info = led.submit(tr, source, round_idx=r)
        self._tried[led.instance].add(tuple(int(a) for a in tr.actions))
        c = self.counts[led.instance]
        c["total"] += 1
        if tr.outcome == "completed":
            c["completed"] += 1
        elif tr.outcome == "deadlock":
            if verdict.get("deadlock_ok"):
                c["deadlock"] += 1
                self._note_dead_end(led.instance, tr)
            else:
                c["deadlock_unconfirmed"] = c.get("deadlock_unconfirmed", 0) + 1
        tree = self.trees.get(led.instance)
        if tree is not None and tr.actions:
            tree.insert(tr, round_idx=r)
            if led.best_trace is not None:
                tree.protect(led.best_trace.actions)
        if info["improved"]:
            print(f"[improve] {led.instance} r{r} {source}: "
                  f"J={info['candidate_J']}", flush=True)
        self.candidate_log.append({
            "round": r, "instance": led.instance, "source": source,
            "kind": tr.proposal.get("kind", ""),
            "success": info["candidate_J"] is not None,
            "failure_type": ("" if info["candidate_J"] is not None
                             else tr.outcome),
            "proposal": tr.proposal, "outcome": tr.outcome,
            "J": info["candidate_J"],
            "first_feasible": (led.first_feasible_round == r and
                               info["candidate_J"] is not None and
                               led.first_feasible_J == info["candidate_J"]),
            "rejected_at": tr.rejected_at, "truncated": tr.truncated,
            "verdict": {k: verdict.get(k) for k in ("verified", "deadlock_ok",
                                                    "goal", "replayed_steps")},
            "edits_landed": tr.proposal.get("edits_landed"),
            "edits_missed": tr.proposal.get("missed_pos"),
            "fallback_at": tr.proposal.get("fallback_at"),
            "improved": info["improved"],
            "policy_version": self._round_version,
            "executed_actions": [int(a) for a in tr.actions]})
        self._persist(r, led.instance, tr, info)

    def _close(self, r: int, dec_by: Optional[Dict[str, object]] = None,
               active: Optional[List[str]] = None) -> List[dict]:
        dec_by = dec_by or {}
        names = list(active) if active else list(self.instances)
        rows = []
        for name in names:
            led = self.ledgers[name]
            d = dec_by.get(name)
            stopped = False
            if d is not None:
                stopped = bool((not d.cont) or
                               self.used_cand[name] >= self.cfg.max_total_candidates)
                if stopped and not self.stopped[name]:
                    self.stop_reason[name] = (
                        "controller stop: " + d.reason[:140] if not d.cont
                        else "candidate backstop reached")
                self.stopped[name] = self.stopped[name] or stopped
            row = led.end_round(
                r, decided_n=(d.n_candidates if d is not None else None),
                decision_source=(d.source if d is not None else ""),
                reason=(d.reason if d is not None else ""),
                stopped_after=stopped)
            rows.append(row.to_dict())
            print(f"[round {r}] {led.instance}: begin={row.begin_J} "
                  f"cand={row.candidate_best_J} end={row.end_J} "
                  f"done={row.n_completed}/{row.n_candidates} "
                  f"n_dec={row.decided_n} stop={int(row.stopped_after)}",
                  flush=True)
        self.round_logs.append({"round": r, "rows": rows,
                                "policy_version": self._round_version})
        for name, tree in self.trees.items():
            st = tree.stats()
            self._tree_snap[name] = {"created": st["total_created_nodes"],
                                     "deadlock": st["total_deadlock"]}
        return rows

    # -------------------------------------------------------------------- run
    def run(self) -> dict:
        self.seed()
        for name, tree in self.trees.items():
            st = tree.stats()
            self._tree_snap[name] = {"created": st["total_created_nodes"],
                                     "deadlock": st["total_deadlock"]}
        for r in range(1, self.cfg.rounds + 1):
            if all(self.stopped[n] or
                   self.used_cand[n] >= self.cfg.max_total_candidates
                   for n in self.instances):
                break
            self.step_round(r)
        for led in self.ledgers.values():
            led.check_best_replay(Roller(led.instance))
        return self.result()

    def result(self) -> dict:
        return {
            "arm": self.cfg.arm,
            "config": self.cfg.__dict__,
            "global_cost": self.global_cost.to_dict(),
            "instances": [self.ledgers[n].summary() for n in self.instances],
            "trees": {n: t.stats() for n, t in self.trees.items()},
            "round_logs": self.round_logs,
            "round_ops": self.round_ops,
            "updates": self.update_log,
            "diagnostics": self.diag_log,
            "rejoin": dict(self._rejoin_stat),
            "window": dict(self._window_stat),
            "seed": int(self.cfg.seed),
            "proposals": {n: {f"{k[0]}|{k[1]}": v for k, v in t.pstat.items()}
                          for n, t in self.trees.items()},
            "candidates": self.candidate_log,
            "decisions": self.decision_log,
            "stop": {n: {"stopped": self.stopped[n],
                          "reason": self.stop_reason.get(n, ""),
                          "used_candidates": self.used_cand[n]}
                     for n in self.instances},
            "unavailable": [],
            "bootstrap": self.bootstrap,
            "prompt_samples": self.prompt_samples,
        }
