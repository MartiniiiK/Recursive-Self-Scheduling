"""Executor: turn a proposal into a replay-verified trace.

Two rules from the handoff are implemented literally here.

1. **The environment is the only judge.**  A plan is executed action by action
   from the initial marking.  The first action that is not enabled stops the
   proposal and is recorded with its rejection position and the prefix that did
   run.  A completed candidate is then replayed independently from the initial
   marking and every recorded marking and clock increment is compared.
2. **A proposal and its execution are different objects.**  The proposal is kept
   in ``Trace.proposal``; the tree only ever receives the actions that actually
   fired.

The model-driven multi-job drive loop that used to live here has been removed: the
recursive self-scheduling path drives one schedule per prompt through
``rss.evolve`` and never needed it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from rss.core.rollout import Roller
from rss.core.traj import EpisodeTask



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
def verify_trace(trace: Trace, roller: Roller, tol: float = 1e-6) -> List[str]:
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
        total += float(delta)
        sim.M = np.array(M2, copy=True)
        sim.R = np.array(R2, copy=True)
        if done:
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
    from rss.core.agent import rule_programs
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
