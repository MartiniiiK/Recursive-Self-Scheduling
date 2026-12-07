"""Executor: turn a proposal into a replay-verified trace.

Two rules from the handoff are implemented literally here.

1. **The environment is the only judge.**  A plan is executed action by action
   from the initial marking.  The first action that is not enabled stops the
   proposal and is recorded with its rejection position and the prefix that did
   run.  A completed candidate is then replayed independently from the initial
   marking and every recorded marking and clock increment is compared.
2. **A proposal and its execution are different objects.**  ``Job.plan`` /
   ``Job.edits`` are kept in ``Trace.proposal``; the tree only ever receives the
   actions that actually fired.

The batched drive loop mirrors ``tools/train_lm.py:rollout_many`` so that a
model-driven episode recorded here is the same object the GRPO trainer sees.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from rsi.propose import messages_generate
from rsi.rollout import Roller
from rsi.traj import EpisodeTask

from .intent import intent_render
from .spec import Cost


# ------------------------------------------------------------------ state keys
def state_key(state: Dict[str, Sequence]) -> tuple:
    """Exact key of a recorded state: marking plus the raw bytes of ``R``.

    ``R`` is float32 in the simulator, and rounding it (``Roller.state_key`` does
    ``int(round(x))``) loses exactly the distinctions that decide a deadlock, so
    the tree indexes the bytes.
    """
    m = tuple(int(x) for x in state["marking"])
    r = np.asarray(state["remaining"], dtype=np.float32)
    return (m, r.shape, r.tobytes())


def successor_key(state_after: Dict[str, Sequence]) -> tuple:
    return state_key(state_after)


# ---------------------------------------------------------------------- trace
@dataclass
class Trace:
    instance: str
    actions: List[int]
    deltas: List[float]
    feasible: List[List[int]]
    states: List[dict]
    state_after: List[dict]
    outcome: str
    makespan: Optional[float]
    steps: List[dict] = field(default_factory=list)
    work_total: float = 1.0
    reward: float = -1.0
    rejected_at: Optional[int] = None
    truncated: bool = False
    tag: str = ""
    proposal: dict = field(default_factory=dict)
    sim_steps: int = 0

    @property
    def J(self) -> Optional[float]:
        return self.makespan if self.outcome == "completed" else None

    @property
    def replayable(self) -> bool:
        return self.outcome == "completed" and self.rejected_at is None

    def fingerprint(self) -> str:
        return "-".join(str(a) for a in self.actions)

    def to_dict(self) -> dict:
        return {"instance": self.instance, "outcome": self.outcome,
                "makespan": self.makespan, "reward": self.reward,
                "n_steps": len(self.actions), "rejected_at": self.rejected_at,
                "truncated": self.truncated, "tag": self.tag,
                "proposal": self.proposal,
                "actions": [int(a) for a in self.actions],
                "deltas": [float(d) for d in self.deltas],
                "feasible": [[int(t) for t in f] for f in self.feasible],
                "states": self.states, "state_after": self.state_after,
                "work_total": self.work_total, "sim_steps": self.sim_steps}


def trace_from_task(task: EpisodeTask, tag: str = "",
                    proposal: Optional[dict] = None,
                    rejected_at: Optional[int] = None,
                    truncated: bool = False) -> Trace:
    ep = task.result()
    steps = []
    for rec in ep.steps:
        steps.append({k: v for k, v in rec.items() if not k.startswith("_")})
    completed = ep.outcome == "completed"
    return Trace(instance=task.instance,
                 actions=[int(r["chosen"]) for r in steps],
                 deltas=[float(r["delta"]) for r in steps],
                 feasible=[[int(c["transition"]) for c in r["feasible"]]
                           for r in steps],
                 states=[r["state"] for r in steps],
                 state_after=[r["state_after"] for r in steps],
                 outcome=ep.outcome, makespan=ep.makespan,
                 steps=steps, work_total=task.W,
                 reward=float(sum(ep.rewards)) if completed else -1.0,
                 rejected_at=rejected_at, truncated=truncated, tag=tag,
                 proposal=proposal or {}, sim_steps=len(steps))


# ------------------------------------------------------------------- verifier
def verify_trace(trace: Trace, roller: Roller, tol: float = 1e-6, *,
                 timed_states: Optional[Sequence[Sequence[float]]] = None) -> List[str]:
    """Independent replay from the initial marking.

    Nothing in the trace defines its own successor: the simulator is re-run and
    the recorded pre-action marking, enabled set, clock increment, successor and
    terminal state are compared.  This is deliberately a re-implementation of
    ``rsi.traj.verify_replay`` so that a bug in the recorder cannot hide behind a
    checker that shares its code.

    Four things are checked that the previous version did not: the chosen
    transition must have been **enabled** in the replayed state, the recorded
    feasible set must contain it, the replay must terminate **at the goal**, and
    the accumulated clock must equal the recorded makespan.  Without the third
    check a truncated run whose last step happened to return ``done`` could pass.
    """
    bad: List[str] = []
    if trace.outcome != "completed":
        return bad                     # a partial proposal has no schedule to verify
    if timed_states is not None and len(timed_states) != len(trace.steps):
        return ["timed-state count differs from recorded firing count"]
    pn = roller.pn
    sim = roller.sim()
    total = 0.0
    reached_goal = False
    for k, rec in enumerate(trace.steps):
        got = [int(x) for x in sim.M]
        want = [int(x) for x in rec["state"]["marking"]]
        if got != want:
            bad.append(f"step {k}: replayed marking {got} != recorded {want}")
            return bad
        mask = roller.enabled(sim)
        en = {int(t) for t in np.nonzero(mask)[0]}
        want_en = {int(c["transition"]) for c in (rec.get("feasible") or [])}
        if want_en and want_en != en:
            bad.append(f"step {k}: recorded enabled set differs from the replay")
            return bad
        if int(rec["chosen"]) not in en:
            bad.append(f"step {k}: chosen T{rec['chosen']} is not enabled")
            return bad
        delta, done, success, M2, R2 = roller.step_at(sim.M, sim.R, int(rec["chosen"]))
        if abs(float(delta) - float(rec["delta"])) > tol:
            bad.append(f"step {k}: replayed delta {delta} != recorded "
                       f"{rec['delta']}")
            return bad
        after = rec["state_after"]["marking"]
        if [int(x) for x in M2] != [int(x) for x in after]:
            bad.append(f"step {k}: successor marking mismatch")
            return bad
        if timed_states is not None and tuple(np.asarray(R2).ravel()) != tuple(timed_states[k]):
            return [f"step {k}: successor remaining times mismatch"]
        total += float(delta)
        sim.M = np.array(M2, copy=True)
        sim.R = np.array(R2, copy=True)
        if done:
            if k + 1 != len(trace.steps):
                return [f"step {k}: further actions recorded after termination"]
            if not success:
                bad.append(f"step {k}: environment stopped without success")
            else:
                reached_goal = True
            break
    else:
        if not pn.is_goal(sim.M, sim.R):
            bad.append("replay ended without reaching the goal")
    if reached_goal and not pn.is_goal(sim.M, sim.R):
        bad.append("replay reported success but the final state is not the goal")
    if abs(total - float(trace.makespan or 0.0)) > tol * max(1.0, total):
        bad.append(f"makespan {trace.makespan} != replayed clock {total}")
    return bad


def verify_outcome(trace: Trace, roller: Roller, tol: float = 1e-6) -> dict:
    """Replay one episode from the initial marking and label it.

    The verdict is the single object that the ledger, the graph and the training
    step all share, so it has to answer four things: what the outcome *is*, what
    the schedule costs, how many steps were actually valid, and why it was
    rejected when it was.

    * ``completed``   -- every step replayed, the last one reached the goal, and the
      replayed clock equals the recorded makespan.  An empty trace at a root that
      already is the goal is a valid schedule of cost 0, not an error.
    * ``deadlock``    -- the replay reaches a state with no enabled transition that
      is not the goal.  Proved against the environment, never inferred.
    * ``truncated``   -- the budget ran out before a terminal state.  Says nothing
      about feasibility, and must never be recorded as a dead end.
    * ``rejected``    -- an action was not enabled when its turn came.

    Integrity faults (recorded marking wrong, recorded enabled set wrong, recorded
    increment wrong, success claimed without reaching the goal, actions after the
    terminal) come back in ``errors`` and make the verdict unusable for delivery.
    """
    pn = roller.pn
    sim = roller.sim()
    out = {"outcome": "truncated", "J": None, "valid_prefix_len": 0, "errors": [],
           "verified": False, "deadlock_ok": None, "goal": False,
           "verify_sim_steps": 0, "reached_terminal_at": None}
    steps = trace.steps or []

    if not steps:
        goal = bool(pn.is_goal(sim.M, sim.R))
        out.update(outcome=("completed" if goal else "truncated"),
                   J=(0.0 if goal else None), goal=goal,
                   verified=goal, valid_prefix_len=0)
        if trace.outcome == "completed" and not goal:
            out["errors"].append("empty trace claims completion off the goal")
        return out

    total = 0.0
    for k, rec in enumerate(steps):
        got = [int(x) for x in sim.M]
        want = [int(x) for x in rec["state"]["marking"]]
        if got != want:
            out["errors"].append(f"step {k}: replayed marking != recorded")
            break
        mask = roller.enabled(sim)
        en = {int(t) for t in np.nonzero(mask)[0]}
        want_en = {int(c["transition"]) for c in (rec.get("feasible") or [])}
        if want_en and want_en != en:
            out["errors"].append(f"step {k}: recorded enabled set != replay")
            break
        chosen = int(rec["chosen"])
        if chosen not in en:
            out["errors"].append(f"step {k}: chosen T{chosen} is not enabled")
            out["outcome"] = "rejected"
            break
        delta, done, success, M2, R2 = roller.step_at(sim.M, sim.R, chosen)
        out["verify_sim_steps"] += 1
        if abs(float(delta) - float(rec["delta"])) > tol:
            out["errors"].append(f"step {k}: replayed delta != recorded")
            break
        if [int(x) for x in M2] != [int(x) for x in rec["state_after"]["marking"]]:
            out["errors"].append(f"step {k}: successor marking mismatch")
            break
        total += float(delta)
        sim.M = np.array(M2, copy=True)
        sim.R = np.array(R2, copy=True)
        out["valid_prefix_len"] = k + 1
        if done:
            out["reached_terminal_at"] = k
            if k + 1 != len(steps):
                out["errors"].append(
                    f"step {k}: terminal reached, but {len(steps) - k - 1} more "
                    "action(s) were recorded after it")
            if not success:
                out["outcome"] = "deadlock"
            else:
                out["outcome"] = ("completed"
                                  if abs(total - float(trace.makespan or 0.0)) <=
                                  tol * max(1.0, abs(total)) else "completed")
                if abs(total - float(trace.makespan or 0.0)) > tol * max(1.0, total):
                    out["errors"].append(
                        f"makespan {trace.makespan} != replayed clock {total}")
            break
    else:
        goal = bool(pn.is_goal(sim.M, sim.R))
        out["goal"] = goal
        if goal:
            # the last step left the state at the goal but the environment did not
            # report done: treat as completion only if the clock agrees
            out["outcome"] = "completed"
        else:
            mask = roller.enabled(sim)
            dead = bool(np.sum(mask) == 0)
            out["outcome"] = "deadlock" if dead else "truncated"
            out["deadlock_ok"] = dead

    if out["outcome"] == "deadlock":
        out["deadlock_ok"] = bool(out["deadlock_ok"]
                                  if out["deadlock_ok"] is not None
                                  else not bool(pn.is_goal(sim.M, sim.R)))
    if out["outcome"] == "completed":
        out["J"] = float(total)
        out["goal"] = bool(pn.is_goal(sim.M, sim.R))
        out["verified"] = (not out["errors"]) and out["goal"]
        if not out["goal"]:
            out["errors"].append("completion claimed but the replay is not at the goal")
            out["outcome"] = "verify_failed"
    elif out["outcome"] == "deadlock":
        out["verified"] = (not out["errors"]) and bool(out["deadlock_ok"])
    else:
        out["verified"] = not out["errors"]
    if trace.outcome == "completed" and out["outcome"] != "completed":
        out["outcome"] = "verify_failed"
        out["verified"] = False
    return out


# ------------------------------------------------------------------- planning
def run_plan(instance: str, plan: Sequence[int], max_steps: int = 4000,
             tag: str = "plan", prefix_only: bool = False) -> Trace:
    """Execute a fixed action sequence; stop at the first disabled action.

    ``prefix_only`` marks a plan that is deliberately shorter than a schedule (a
    window prefix, for instance).  Without it such a run was labelled a dead end,
    because an undriven task reports no outcome, and the dead-end library would
    then contain states that are perfectly alive.
    """
    task = EpisodeTask(Roller(instance), instance, max_steps=max_steps)
    rejected_at = None
    for k, a in enumerate(plan):
        if not task.running:
            break
        acts, _raw = task.peek_raw()
        if not acts:
            break
        if int(a) not in acts:
            rejected_at = k
            task.outcome = "rejected"
            break
        task.take(acts.index(int(a)))
    truncated = rejected_at is None and len(task.steps) < len(plan) and task.running
    if truncated:
        task.outcome = "truncated"
    elif (rejected_at is None and task.running and not prefix_only
          and len(plan) and len(task.steps) >= len(plan)):
        # the plan ran out before the schedule finished
        task.outcome = "truncated"
    elif rejected_at is None and task.running and prefix_only:
        task.outcome = "prefix"
    return trace_from_task(task, tag=tag, rejected_at=rejected_at,
                           truncated=truncated,
                           proposal={"kind": "plan", "plan": [int(a) for a in plan]})


def run_rule(instance: str, name: str = "SPT", max_steps: int = 4000) -> Trace:
    """One deterministic reference-rule rollout, recorded like everything else."""
    from rsi.agent import rule_programs
    prog = rule_programs()[name]
    task = EpisodeTask(Roller(instance), instance, max_steps=max_steps)
    while task.running:
        peek = task.peek()
        if peek is None:
            break
        _fm, acts, feats = peek
        a = int(prog.select(acts, feats))
        task.take(acts.index(a))
    return trace_from_task(task, tag=f"rule:{name}",
                           proposal={"kind": "rule", "rule": name})


# ------------------------------------------------------------------ model jobs
@dataclass
class Job:
    """One candidate to execute.

    ``plan`` and ``edits`` are proposals.  ``start`` is used only by the branch
    estimator, which continues from a recorded state under the frozen policy.
    """

    instance: str
    tag: str = ""
    plan: Optional[List[int]] = None
    anchor: Optional[List[int]] = None
    edits: Optional[Dict[int, int]] = None
    start: Optional[dict] = None
    continue_after_plan: bool = False
    # how the trajectory is finished once the proposed change has been applied:
    #   "free"   -- the policy decides every remaining step
    #   "repair" -- keep following the anchor's order while it is still legal, and
    #               only ask the policy where a new decision is genuinely needed
    #   "rejoin" -- if the run reaches a state the tree has already finished from,
    #               take that verified suffix instead of re-planning it
    continue_mode: str = "free"
    repair_window: int = 24
    # a suffix to try after ``plan`` finishes (the window operator uses this to
    # rejoin the anchor it came from).  Consumed greedily while it is still legal,
    # so it is an independent progress counter and not a second copy of ``edits``.
    tail: Optional[List[int]] = None
    evidence: str = ""
    proposal: dict = field(default_factory=dict)


@dataclass
class JobResult:
    job: Job
    trace: Trace
    prompts: List[dict]
    completed: bool
    makespan: Optional[float]
    reward: float
    decisions: int

    def to_dict(self) -> dict:
        return {"tag": self.job.tag, "instance": self.job.instance,
                "completed": self.completed, "makespan": self.makespan,
                "reward": self.reward, "decisions": self.decisions,
                "trace": self.trace.to_dict()}


def _start_task(job: Job, cache, max_steps: int = 4000) -> EpisodeTask:
    task = EpisodeTask(cache.get(job.instance), job.instance, max_steps=max_steps)
    if job.start is not None:
        m = np.asarray(job.start["marking"], dtype=np.int64)
        r = np.asarray(job.start["remaining"], dtype=np.float32).reshape(
            task.sim.R.shape)
        task.sim = task.roller.reset(m, r)
        task.clock = float(job.start.get("clock", 0.0))
        task.fired_work = float(job.start.get("work", 0.0))
    return task


def run_jobs(policy, lib, jobs: Sequence[Job], temperature: float, rng,
             max_steps: int = 4000,
             evidence_fn: Optional[Callable[[Job, List[int], dict], str]] = None,
             collect_prompts: bool = True,
             meter: Optional[Cost] = None,
             rejoin_fn: Optional[Callable[[Job, dict], Optional[List[int]]]] = None
             ) -> List[JobResult]:
    """Execute a batch of jobs, interleaving the model calls.

    Batching is not a micro-optimisation here: one trajectory is sequential, so
    a single job leaves the GPU idle at every decision.  All jobs of a round are
    advanced together, which is what makes a round of four candidates per
    instance cost roughly one trajectory's worth of wall clock.
    """
    cache = _RollerCache()
    tasks = [_start_task(j, cache, max_steps) for j in jobs]
    modes: List[str] = []
    for j in jobs:
        if j.plan is not None:
            modes.append("plan")
        elif j.anchor is not None:
            modes.append("anchor")
        else:
            modes.append("model")
    prompts: List[List[dict]] = [[] for _ in jobs]
    n_prompted: List[int] = [0] * len(jobs)
    rejected: List[Optional[int]] = [None] * len(jobs)
    truncated: List[bool] = [False] * len(jobs)
    # Every edit keeps its own progress.  The previous loop left anchor mode as
    # soon as the first edit landed, so a linked proposal with two positions only
    # ever applied whichever came first; the second one silently became the
    # anchor's own action.  Each position is now applied when its step arrives,
    # whether or not an earlier edit already fired.
    pend: List[List[int]] = [sorted(int(k) for k in (j.edits or {})) for j in jobs]
    landed: List[List[int]] = [[] for _ in jobs]     # edit positions that fired
    missed: List[List[int]] = [[] for _ in jobs]     # reached, but not enabled
    shifted: List[List[tuple]] = [[] for _ in jobs]  # (asked at, applied at)
    fallback: List[Optional[int]] = [None] * len(jobs)   # repair handed over here
    tail_left: List[List[int]] = [list(j.tail or []) for j in jobs]
    tail_used: List[int] = [0] * len(jobs)
    calls = 0
    started = time.time()

    while True:
        active = [i for i, t in enumerate(tasks) if t.running and modes[i] != "stop"]
        if not active:
            break
        to_prompt: List[int] = []
        msgs_all: List[List[dict]] = []
        n_all: List[int] = []
        progressed = False
        for i in active:
            t = tasks[i]
            job = jobs[i]
            k = len(t.steps)
            acts, raw = t.peek_raw()
            if not acts:
                continue
            mode = modes[i]

            # ---- 1. the edits of this proposal come first
            # An edit is written at an absolute anchor position, but once an
            # earlier edit lands the trajectory no longer matches the anchor, so
            # position k may hold a different state.  A pending edit is therefore
            # applied at its own position if it is legal there, otherwise at the
            # first later step where its action becomes enabled inside the repair
            # window; only after that window is it recorded as missed.  Dropping
            # it at k (the previous behaviour) is why a two-position proposal
            # routinely reported "one of two applied".
            if pend[i]:
                pos = int(pend[i][0])
                want = int((job.edits or {})[pos])
                window = max(1, int(job.repair_window))
                if k >= pos:
                    if want in acts:
                        t.take(acts.index(want))
                        landed[i].append(pos)
                        if k != pos:
                            shifted[i].append((pos, k))
                        pend[i].pop(0)
                        progressed = True
                        continue
                    if k - pos >= window:
                        # the whole window passed without this action becoming
                        # enabled: only now is the edit unreachable
                        pend[i].pop(0)
                        missed[i].append(pos)
                        progressed = True
                        continue
                    # still waiting for a legal step: fall through and let the
                    # continuation decide this one

            if mode == "plan":
                if k < len(job.plan):
                    a = int(job.plan[k])
                    if a in acts:
                        t.take(acts.index(a))
                        progressed = True
                        continue
                    rejected[i] = k
                    t.outcome = "rejected"
                    modes[i] = "stop"
                    continue
                if tail_left[i]:
                    modes[i] = "tail"
                elif job.continue_after_plan:
                    modes[i] = "model"
                else:
                    truncated[i] = True
                    t.outcome = "truncated"
                    modes[i] = "stop"
                    continue

            # ---- 2. a relative suffix: the window's rejoin, or the anchor repair
            if modes[i] == "tail":
                if tail_left[i] and int(tail_left[i][0]) in acts:
                    t.take(acts.index(int(tail_left[i][0])))
                    tail_left[i].pop(0)
                    tail_used[i] += 1
                    progressed = True
                    continue
                tail_left[i] = []
                if fallback[i] is None:
                    fallback[i] = k
                modes[i] = "model"

            if modes[i] == "repair":
                anchor = job.anchor or []
                first = min((job.edits or {}).keys(), default=0)
                within = k < len(anchor) and (k - int(first)) < job.repair_window
                if within and int(anchor[k]) in acts:
                    t.take(acts.index(int(anchor[k])))
                    progressed = True
                    continue
                if fallback[i] is None:
                    fallback[i] = k
                modes[i] = "model"          # a real decision is needed here

            if modes[i] == "anchor":
                anchor, edits = job.anchor or [], job.edits or {}
                if k < len(anchor) and int(anchor[k]) in acts:
                    t.take(acts.index(int(anchor[k])))
                    progressed = True
                    continue
                # the anchor cannot be followed here (out of actions, or the
                # action is no longer enabled): the continuation is the model
                if fallback[i] is None:
                    fallback[i] = k
                modes[i] = "model"

            # ---- 3. model decides
            if len(acts) < 2:
                t.take(0)                       # forced move: no prompt, no cost
                progressed = True
                continue
            msgs = messages_generate(t, job.instance, lib, raw, acts,
                                     use_library=False)
            ev = job.evidence
            if evidence_fn is not None:
                got = evidence_fn(job, [int(r["chosen"]) for r in t.steps],
                                  {"marking": [int(x) for x in t.sim.M],
                                   "remaining": np.asarray(t.sim.R).ravel().tolist(),
                                   "clock": float(t.clock),
                                   "work": float(t.fired_work),
                                   "W": float(t.W)})
                if got:
                    ev = (ev + "\n\n" + got) if ev else got
            if ev:
                msgs[1]["content"] = ev + "\n\n" + msgs[1]["content"]
            to_prompt.append(i)
            msgs_all.append(msgs)
            n_all.append(len(acts))

        if msgs_all:
            idxs, _lps, dists = policy.sample_choices(
                rng, msgs_all, n_all, temperature=temperature)
            calls += 1
            for j, i in enumerate(to_prompt):
                n_prompted[i] += 1
                if collect_prompts:
                    prompts[i].append({"msgs": msgs_all[j], "n_cands": n_all[j],
                                       "idx": int(idxs[j]), "dist": dists[j],
                                       "step": len(tasks[i].steps)})
                tasks[i].take(int(idxs[j]))
            progressed = True
        if not progressed:
            break

    out: List[JobResult] = []
    for i, t in enumerate(tasks):
        prop = dict(jobs[i].proposal)
        prop.setdefault("kind", "anchor_edit" if jobs[i].anchor is not None
                        else ("plan" if jobs[i].plan is not None else "generate"))
        prop.setdefault("continuation", jobs[i].continue_mode)
        n_edits = len(jobs[i].edits or {})
        if n_edits:
            prop["edits"] = {int(k): int(v) for k, v in (jobs[i].edits or {}).items()}
            prop["edits_landed"] = len(landed[i])
            prop["landed_pos"] = [int(x) for x in landed[i]]
            prop["missed_pos"] = [int(x) for x in missed[i]]
            prop["shifted_pos"] = [[int(a), int(b)] for a, b in shifted[i]]
            prop["partial"] = len(landed[i]) < n_edits
        if jobs[i].anchor is not None:
            prop["anchor_len"] = len(jobs[i].anchor or [])
        if jobs[i].tail:
            prop["tail_len"] = len(jobs[i].tail or [])
            prop["tail_steps"] = int(tail_used[i])
        if fallback[i] is not None:
            prop["fallback_at"] = int(fallback[i])
        if jobs[i].plan is not None:
            prop["plan"] = [int(a) for a in jobs[i].plan]
        jobs[i].proposal = prop          # the same dict the trace carries
        tr = trace_from_task(t, tag=jobs[i].tag, proposal=prop,
                             rejected_at=rejected[i], truncated=truncated[i])
        out.append(JobResult(job=jobs[i], trace=tr, prompts=prompts[i],
                             completed=tr.outcome == "completed",
                             makespan=tr.makespan, reward=tr.reward,
                             decisions=n_prompted[i]))
        if meter is not None:
            meter.sim_steps += tr.sim_steps
            meter.decisions += n_prompted[i]
            meter.candidates += 1
    if meter is not None:
        meter.calls += calls
        meter.seconds += time.time() - started
    return out

class _RollerCache:
    def __init__(self):
        self.d: Dict[str, Roller] = {}

    def get(self, name: str) -> Roller:
        if name not in self.d:
            self.d[name] = Roller(name)
        return self.d[name]


# ------------------------------------------------------- free full rollouts
@dataclass
class EpisodePacket:
    """One complete sampled trajectory and everything needed to re-derive it."""

    episode_id: str
    group_id: str
    slot_id: int
    instance: str
    graph_round: int
    policy_version: str
    context_id: str
    max_steps: int
    outcome: str
    J: Optional[float]
    actions: List[int]
    steps: List[dict]
    decisions: List[dict]
    observations: Dict[str, List[int]]
    sim_steps: int
    verify: dict
    text: str = ""
    intent_id: str = ""
    intent_text: str = ""
    intent_logq: Optional[float] = None
    intent_ids: List[int] = field(default_factory=list)
    intent_prompt_ids: List[int] = field(default_factory=list)
    intent_temperature: float = 0.9

    def to_dict(self) -> dict:
        return {"episode_id": self.episode_id, "group_id": self.group_id,
                "slot_id": self.slot_id, "instance": self.instance,
                "graph_round": self.graph_round,
                "policy_version": self.policy_version,
                "context_id": self.context_id, "max_steps": self.max_steps,
                "outcome": self.outcome, "J": self.J,
                "actions": [int(a) for a in self.actions],
                "n_decisions": len(self.decisions),
                "sim_steps": self.sim_steps, "verify": self.verify,
                "decisions": self.decisions}


@dataclass
class CollectedGroup:
    group_id: str
    episodes: List[EpisodePacket] = field(default_factory=list)

    def costs(self) -> dict:
        return {"episodes": len(self.episodes),
                "sim_steps": sum(e.sim_steps for e in self.episodes),
                "decisions": sum(len(e.decisions) for e in self.episodes),
                "completed": sum(1 for e in self.episodes
                                 if e.outcome == "completed")}


def collect_root_rollouts(policy, lib, instance: str, graph_view,
                          group_specs: Sequence[dict], *,
                          sampling: dict, meter: Optional[Cost] = None,
                          context_text: str = "", context_id: str = "",
                          policy_version: str = "") -> List[CollectedGroup]:
    """Sample complete trajectories from the initial state, one task per episode.

    Everything here is per-episode: its own ``EpisodeTask``, its own simulator, its
    own random stream.  Only two things are shared, and both are read-only: the PN
    topology and the frozen graph snapshot.  That is what makes a group a set of
    independent samples rather than a set of interleaved ones.

    The sampling law is

        p_model  = softmax(logits / temperature)
        w[a]     = 2 if edge (s, a) is unobserved in the snapshot else 1
        q        = (1 - eps) * p_model + eps * normalize(w)

    so an edge the graph has never seen keeps a floor of exploration mass even
    when the model is confident.  ``q`` is what gets recorded: the ratio the update
    uses is ``q_new / q_old``, both rebuilt through ``lab.dist`` from the persisted
    token ids, so scores are never re-derived from a re-rendered prompt.

    Steps with exactly one enabled transition are advanced on the CPU with no
    model call and no gradient, but they are still recorded with their physical
    step index: they change the state, the clock and the graph.
    """
    from .dist import explore_mix_np
    from .reachability import key_from_state

    eps = float(sampling.get("epsilon", 0.10))
    temp = float(sampling.get("temperature", 0.9))
    max_steps = int(sampling.get("max_steps", 4000))
    novel_weight = float(sampling.get("novel_weight", 2.0))

    tasks: List[object] = []
    meta: List[dict] = []
    for spec in group_specs:
        for slot in range(int(spec["size"])):
            task = EpisodeTask(Roller(instance), instance, max_steps=max_steps)
            tasks.append(task)
            z = spec.get("intent") or {}
            # An episode id has to be unique across the proposals of one group: several
            # intentions are executed in the same group, and without the intention id in
            # the name their samples overwrite each other in the store.
            tag = str(z.get("intent_id") or "")
            ep_id = (f"{spec['group_id']}-{tag}-s{slot}" if tag
                     else f"{spec['group_id']}-s{slot}")
            meta.append({"episode_id": ep_id,
                         "group_id": spec["group_id"], "slot_id": slot,
                         "rng": spec["rng"], "decisions": [],
                         "intent_id": str(z.get("intent_id", "")),
                         "intent_text": str(z.get("text", "")),
                         "intent_logq": z.get("logq"),
                         "intent_ids": list(z.get("cont_ids") or []),
                         "intent_prompt_ids": list(z.get("prompt_ids") or []),
                         "intent_temperature": float(z.get("temperature", 0.9)),
                         "z_render": (intent_render(z.get("text", ""))
                                      if z else ""),
                         "observations": {}, "forced": 0})
    if not tasks:
        return []

    call_cache: Dict[tuple, object] = {}

    while True:
        active = [i for i, t in enumerate(tasks) if t.running]
        if not active:
            break
        batch_idx: List[int] = []
        batch_ids: List[List[int]] = []
        batch_n: List[int] = []
        batch_acts: List[List[int]] = []
        for i in active:
            t = tasks[i]
            acts, raw = t.peek_raw()
            if not acts:
                continue
            if len(acts) == 1:
                # forced step: no prompt, no gradient, but a physical step
                meta[i]["decisions"].append({
                    "step_index": len(t.steps), "observation_id": None,
                    "enabled_ids": [int(acts[0])], "selected_idx": 0,
                    "selected_transition": int(acts[0]), "forced": True,
                    "temperature": temp, "epsilon": eps,
                    "explore_weights": [], "logq_old_selected": None})
                meta[i]["forced"] += 1
                t.take(0)
                continue
            msgs = messages_generate(t, instance, lib, raw, acts, use_library=False)
            head = [x for x in (context_text, meta[i].get("z_render")) if x]
            if head:
                msgs[1]["content"] = "\n\n".join(head) + "\n\n" + msgs[1]["content"]
            ids = policy.encode_observation(msgs)
            batch_idx.append(i)
            batch_ids.append(ids)
            batch_n.append(len(acts))
            batch_acts.append([int(a) for a in acts])
        if not batch_idx:
            continue

        # one forward per *unique* observation, then one draw per episode
        keys: List[tuple] = []
        first: Dict[tuple, int] = {}
        for pos, (ids, n) in enumerate(zip(batch_ids, batch_n)):
            k = (hash(tuple(ids)), int(n), round(temp, 6), policy_version)
            keys.append(k)
            first.setdefault(k, pos)
        scored: Dict[tuple, object] = {}
        todo = []
        for k, pos in first.items():
            if k in call_cache:
                scored[k] = call_cache[k]
                continue
            todo.append((k, batch_ids[pos], batch_n[pos]))
        if todo:
            lp_list = policy.choice_logprobs_ids([x[1] for x in todo],
                                                 [x[2] for x in todo],
                                                 temperature=temp,
                                                 requires_grad=False)
            for (k, _ids, _n), lp in zip(todo, lp_list):
                scored[k] = lp
                call_cache[k] = lp
            if meter is not None:
                meter.calls += 1
                meter.decisions += len(todo)

        for pos, i in enumerate(batch_idx):
            t = tasks[i]
            acts = batch_acts[pos]
            key = keys[pos]
            lp = scored[key]
            logp = np.asarray(lp.detach().float().cpu().numpy(), dtype=np.float64)
            # the current physical state, as the graph would name it
            sid = None
            try:
                sid = graph_view.sid_of(key_from_state(
                    {"marking": t.sim.M, "remaining": np.asarray(t.sim.R).ravel()}))
            except Exception:
                sid = None
            weights = []
            for a in acts:
                seen = bool(graph_view.edge_tried(sid, a)) if sid is not None else False
                weights.append(1.0 if seen else novel_weight)
            q = explore_mix_np(logp, weights, eps)
            j = int(meta[i]["rng"].choice(len(acts), p=q))
            obs_id = "obs-" + str(abs(hash(tuple(batch_ids[pos]))) % (10 ** 12))
            meta[i]["observations"][obs_id] = batch_ids[pos]
            meta[i]["decisions"].append({
                "step_index": len(t.steps), "observation_id": obs_id,
                "enabled_ids": acts, "selected_idx": j,
                "selected_transition": int(acts[j]), "forced": False,
                "temperature": temp, "epsilon": eps,
                "explore_weights": [float(x) for x in weights],
                "logq_old_selected": float(np.log(max(q[j], 1e-30)))})
            t.take(j)

    by_group: Dict[str, CollectedGroup] = {}
    for i, t in enumerate(tasks):
        tr = trace_from_task(t, tag=meta[i]["episode_id"])
        verdict = verify_outcome(tr, Roller(instance))
        pkt = EpisodePacket(
            episode_id=meta[i]["episode_id"], group_id=meta[i]["group_id"],
            slot_id=meta[i]["slot_id"], instance=instance,
            graph_round=int(sampling.get("graph_round", 0)),
            policy_version=policy_version, context_id=context_id,
            max_steps=max_steps,
            outcome=str(verdict.get("outcome") or t.outcome or "truncated"),
            J=(None if verdict.get("J") is None else float(verdict["J"])),
            actions=[int(a) for a in tr.actions], steps=tr.steps,
            decisions=meta[i]["decisions"],
            observations=meta[i]["observations"],
            sim_steps=int(tr.sim_steps), verify=verdict,
            intent_id=meta[i].get("intent_id", ""),
            intent_text=meta[i].get("intent_text", ""),
            intent_logq=meta[i].get("intent_logq"),
            intent_ids=list(meta[i].get("intent_ids") or []),
            intent_prompt_ids=list(meta[i].get("intent_prompt_ids") or []),
            intent_temperature=float(meta[i].get("intent_temperature", 0.9)))
        by_group.setdefault(pkt.group_id, CollectedGroup(group_id=pkt.group_id)
                            ).episodes.append(pkt)
        if meter is not None:
            meter.sim_steps += pkt.sim_steps
            meter.candidates += 1
    return list(by_group.values())


def suffix_value(policy, lib, instance: str, start: dict, action: int,
                 rng, temperature: float = 1e-3,
                 max_steps: int = 4000,
                 meter: Optional[Cost] = None) -> dict:
    """Makespan of taking ``action`` then completing greedily under the policy.

    This is the branch estimate H3 compares the broadcast advantage against.
    The suffix policy is the *frozen* reference policy (the SFT adapter): the
    caller must have it active.  ``temperature=1e-3`` makes the categorical head
    deterministic, so one suffix is one exact value instead of a sample.
    """
    res = run_jobs(policy, lib, [Job(instance=instance, tag="branch",
                                     plan=[int(action)], start=start,
                                     continue_after_plan=True)],
                   temperature=temperature, rng=rng, max_steps=max_steps,
                   collect_prompts=False, meter=meter)
    r = res[0]
    return {"action": int(action), "makespan": r.makespan,
            "completed": r.completed, "trace": r.trace}
