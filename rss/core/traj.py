"""Enriched trajectory records: the single data source for the whole experiment.

One episode is one scheduling run.  The record keeps far more than the action
sequence, because the two proposal operators and the library all read it:

* every visited state stores the **complete feasible set**, so a proposal can be
  checked for legality with a set-membership test and no simulator call;
* every candidate also stores ``delta_if_fired`` (the clock advance it would
  cause), so single-step lookahead is available offline;
* the chosen action stores the probability the sampler assigned to it, so the
  log-likelihood of any recorded trajectory is recoverable after the fact.

A record is *self-verifying*: legality (``chosen in feasible``) and makespan
(``sum of deltas``) are both checkable from the record alone.  ``verify`` below
does exactly that, and is used on every episode before it enters the library.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from rss.core.ppo import DEADLOCK_PENALTY, POLICY_FEATURES, Episode, feature_matrix

INF = float("inf")

# Scores to maximise.  A completed schedule returns -J / J_ref in (-1, 0) and a
# deadlock returns exactly -1, so the two never overlap on any instance.
COMPLETION_REWARD = 1.0  # unused: a completion is scored purely by -J / J_ref
DEADLOCK_REWARD = 1.0   # deadlock sentinel magnitude


def work_total(roller) -> float:
    """Total processing work of the instance, the natural scale for rewards."""
    return float(np.sum(np.asarray(roller.pf.job_work, dtype=np.float64)))


#: ``J_ref`` cached per instance name.  A name is exactly one (system, lotsize)
#: combination -- the lot sizes are baked into the ``_init.txt``/``_matrix.txt`` pair --
#: so keying on the name is what guarantees the scale is never pooled across systems
#: or across lot sizes.
_SCALE_CACHE: Dict[str, float] = {}


def reference_scale(name: str) -> float:
    """``J_ref`` of one instance: the largest makespan its four reference rules reach.

    The instance is the unit of measurement.  ``Chen2011Big_11112`` and
    ``Chen2011Big_88888`` are two different instances with the same total work
    (``W = 102`` each) but reference makespans of 101 and 648, so a scale shared
    across lot sizes would misprice both of them.  Everything below therefore goes
    through ``Roller(name)``, which loads that single instance and nothing else.

    The reward is ``-J / J_ref`` for a completed schedule and ``-1`` for a deadlock,
    so every instance lands in the same unit interval and the two outcomes never
    overlap.  ``J_ref`` is measured from the four reference rules rather than
    assumed, because ``J / W`` is not bounded by one: the clock advance of a firing
    is the largest remaining input time, so the same work is counted again whenever
    a token waits, and measured values reach 7.18 (``ChenFig5_88``).

    Dividing by ``J_ref`` also keeps the per-step reward usable: ``-delta / J_ref``
    telescopes exactly to ``-J / J_ref``, so shaping survives without breaking the
    scale.
    """
    if name in _SCALE_CACHE:
        return _SCALE_CACHE[name]
    scale = 0.0
    try:
        from rss.core.agent import rule_programs, rollout_rule
        from rss.core.rollout import Roller
        roller = Roller(name)
        for _k, prog in rule_programs().items():
            ms, _ = rollout_rule(roller, prog)
            if ms is not None and ms < 1e9:
                scale = max(scale, float(ms))
    except Exception:
        scale = 0.0
    if scale <= 0.0:
        # No reference rule solved this instance; fall back to a positive scale so the
        # divisor is never zero.
        try:
            from rss.core.rollout import Roller
            roller = Roller(name)
            scale = max(work_total(roller), 1.0)
        except Exception:
            scale = 1.0
    _SCALE_CACHE[name] = scale
    return scale


def _state_dict(M, R) -> dict:
    return {"marking": [int(x) for x in M],
            "remaining": [float(x) for x in np.asarray(R).ravel()]}


def run_episode(roller,
                choose: Callable[[np.ndarray, List[int], np.random.Generator, float],
                                 tuple],
                rng: np.random.Generator,
                instance: str,
                temperature: float = 1.0,
                max_steps: int = 4000) -> Episode:
    """Roll one episode and record it in full.

    ``choose(feat_matrix, acts, rng, temperature)`` must return
    ``(index, prob, value)`` where ``index`` selects into ``acts``.  Keeping the
    decision rule outside means PPO, a uniform sampler, a reference rule and the
    LLM all share this exact recording path.
    """
    task = EpisodeTask(roller, instance, max_steps=max_steps)
    while task.running:
        peek = task.peek()
        if peek is None:
            break
        fm, acts, _feats = peek
        idx, prob, value = choose(fm, list(acts), rng, temperature)
        task.take(int(idx), prob=prob, value=value)
    return task.result()


class EpisodeTask:
    """One episode advanced one decision at a time.

    This is the only place a step record is built, so an episode sampled by PPO
    and an episode walked by the Agent are recorded identically and can be
    compared, de-duplicated and retrieved against each other.
    """

    def __init__(self, roller, instance: str, max_steps: int = 4000,
                 success_bonus: Optional[float] = None):
        # Every task gets its own simulator.  A ``Roller`` owns exactly one scratch
        # ``Sim`` and ``step_at`` resets it before every step, so two tasks sharing a
        # Roller silently overwrite each other's state.  That was invisible while one
        # trajectory per instance was sampled at a time, and became a wrong-candidate
        # crash as soon as GRPO sampled a group of trajectories for the same instance
        # in parallel.
        self.roller = type(roller)(instance)
        self.instance = instance
        self.W = work_total(self.roller)
        # Completion is scored -J / J_ref, so it lies in (-1, 0); a deadlock is -1.
        # The clamp at J_ref - eps keeps a pathologically slow completion from being
        # scored below a deadlock; within the clamp the ordering is by total clock.
        self.J_ref = reference_scale(instance) if success_bonus is None else float(success_bonus)
        self.norm = max(self.J_ref - 1e-6, 1e-6)
        self.sim = self.roller.sim()
        self.ctx = self.roller.ctx()
        self.clock = 0.0
        self.fired_work = 0.0
        self.steps: List[dict] = []
        self.log_probs: List[float] = []
        self.values: List[float] = []
        self.rewards: List[float] = []
        self.entropies: List[float] = []
        self.outcome: Optional[str] = None      # set only once terminal
        self.makespan: Optional[float] = None
        self.max_steps = max_steps
        self.invalid_attempts = 0
        self.penalised = False
        self.saturated = False

    # ------------------------------------------------------------------ queries
    @property
    def running(self) -> bool:
        return self.outcome is None

    def peek(self):
        """Return ``(feat_matrix, acts, feats)`` for the current state, or None."""
        if not self.running:
            return None
        if len(self.steps) >= self.max_steps:
            self.outcome = "deadlock"
            return None
        mask = self.roller.enabled(self.sim)
        acts, feats = self.roller.pf.candidate_features(
            self.sim.M, self.sim.R, mask, None, self.ctx)
        if not acts:
            self.outcome = "deadlock"
            return None
        return feature_matrix(feats, acts), list(acts), feats

    def peek_raw(self):
        """Candidates in physical units, for prompts.  Same state as ``peek``."""
        if not self.running:
            return [], {}
        mask = self.roller.enabled(self.sim)
        return self.roller.pf.raw_candidates(self.sim.M, self.sim.R, mask, self.ctx)

    # ------------------------------------------------------------------- update
    def take(self, idx: int, prob: float = 1.0, value: float = 0.0) -> None:
        peek = self.peek()
        if peek is None:
            return
        fm, acts, feats = peek
        idx = int(idx)
        if not (0 <= idx < len(acts)):
            raise IndexError(f"candidate index {idx} outside 0..{len(acts) - 1}")
        a = int(acts[idx])
        # Physical values are stored alongside the standardised ones: the policy
        # consumes z-scores, but any prompt (SFT, GRPO, or a reader) must show clock
        # advances and remaining work as they are, and it must match what the Agent
        # saw when it made the decision.
        _racts, raw = self.peek_raw()

        # The state must be captured BEFORE the step.  ``roller.step_at`` resets and
        # then advances the same simulator object that ``self.sim`` points at, so
        # reading ``self.sim.M`` after the call returns the post-action marking.
        # Writing that into the record paired each action with the state it produced
        # instead of the state it was chosen in, which silently misaligned every SFT
        # prompt while ``verify()`` still reported no problems.
        M_pre = np.array(self.sim.M, copy=True)
        R_pre = np.array(self.sim.R, copy=True)

        delta, done, success, M2, R2 = self.roller.step_at(M_pre, R_pre, a)
        self.steps.append({
            "i": len(self.steps),
            "clock": self.clock,
            "clock_fraction": self.clock / self.W if self.W > 0 else 0.0,
            "state": {"marking": [int(x) for x in M_pre],
                      "remaining": [float(x) for x in np.asarray(R_pre).ravel()]},
            "state_after": {"marking": [int(x) for x in M2],
                            "remaining": [float(x) for x in np.asarray(R2).ravel()]},
            "work_done": self.fired_work,
            "work_fraction": self.fired_work / self.W if self.W > 0 else 0.0,
            "n_feasible": len(acts),
            "feasible": [
                {"transition": int(t),
                 "delta_if_fired": float(raw["delta"][k]),
                 "raw": {name: float(raw[name][k]) for name in raw
                         if len(raw[name]) > k},
                 "features": {name: float(feats[name][k])
                              for name in feats if len(feats[name]) > k}}
                for k, t in enumerate(acts)
            ],
            "chosen": a,
            "chosen_index": idx,
            "chosen_prob": float(prob),
            "delta": float(delta),
            "_feat": fm,
        })
        self.log_probs.append(float(np.log(max(prob, 1e-12))))
        self.values.append(float(value))
        self.rewards.append(-float(delta) / self.norm)
        self.entropies.append(0.0)

        self.clock += float(delta)
        j = int(self.roller.pf.job_of[a])
        if 0 <= j < self.roller.pf.n_jobs and self.roller.pf.op_place_of[a] >= 0:
            self.fired_work += float(self.roller.pf.op_times[self.roller.pf.op_place_of[a]])

        if done:
            self.outcome = "completed" if success else "deadlock"
            self.makespan = self.clock if success else None
            # A completion needs no terminal term: the per-step credits already sum to
            # exactly -J / J_ref, which is what the score is defined to be.
            return
        self.sim.M, self.sim.R = M2, R2
        self.ctx["tick"] += 1

    # ------------------------------------------------------------------ output
    def result(self) -> Episode:
        if self.outcome == "deadlock":
            # A deadlock is scored exactly -1, uniformly, regardless of how far it got.
            # The partial -delta sums are discarded so the total cannot drift away from
            # the sentinel; per-step credits stay length-aligned for PPO.
            n = max(len(self.steps), 1)
            self.rewards = [0.0] * (n - 1) + [-DEADLOCK_REWARD]
            self.penalised = True
        elif self.outcome == "completed" and self.rewards:
            # A completion is scored -min(J, J_ref)/J_ref.  The clamp matters: J_ref is
            # the worst reference-rule makespan, not an upper bound, and a badly ordered
            # schedule can be slower (measured -1.23 unscaled, i.e. below a deadlock).
            # The clamp keeps every completion in [-1, 0) and preserves the order among
            # completions up to the saturation point.
            target = -min(float(self.makespan), self.J_ref - 1e-6) / self.J_ref
            total = float(sum(self.rewards))
            scale = target / total if total != 0.0 else 0.0
            self.rewards = [r * scale for r in self.rewards]
            self.saturated = float(self.makespan) >= self.J_ref
        return Episode(instance=self.instance, steps=self.steps,
                       outcome=self.outcome or "deadlock", makespan=self.makespan,
                       log_probs=self.log_probs, values=self.values,
                       rewards=self.rewards, entropies=self.entropies,
                       work_total=self.W, saturated=self.saturated)


def verify(ep: Episode, tol: float = 1e-6) -> List[str]:
    """Return a list of problems; empty means the record is internally consistent."""
    bad: List[str] = []
    total = 0.0
    for k, rec in enumerate(ep.steps):
        ids = [f["transition"] for f in rec["feasible"]]
        if rec["chosen"] not in ids:
            bad.append(f"step {k}: chosen {rec['chosen']} not in feasible {ids}")
        if not (0 <= rec["chosen_index"] < len(ids)):
            bad.append(f"step {k}: chosen_index out of range")
        elif ids[rec["chosen_index"]] != rec["chosen"]:
            bad.append(f"step {k}: chosen_index does not select chosen")
        if rec["n_feasible"] != len(ids):
            bad.append(f"step {k}: n_feasible {rec['n_feasible']} != {len(ids)}")
        total += float(rec["delta"])
    if ep.outcome == "completed":
        if ep.makespan is None:
            bad.append("completed but no makespan")
        elif abs(total - ep.makespan) > tol * max(1.0, abs(ep.makespan)):
            bad.append(f"makespan {ep.makespan} != sum(delta) {total}")
    else:
        if ep.makespan is not None:
            bad.append("deadlock but makespan recorded")
    return bad


def to_json(ep: Episode, extra: Optional[dict] = None) -> dict:
    """Serialisable form; drops the in-memory feature matrices."""
    steps = []
    for rec in ep.steps:
        r = {k: v for k, v in rec.items() if not k.startswith("_")}
        steps.append(r)
    out = {"instance": ep.instance, "outcome": ep.outcome,
           "makespan": ep.makespan, "steps": steps}
    if extra:
        out.update(extra)
    return out


def verify_replay(ep: Episode, roller, tol: float = 1e-6) -> List[str]:
    """Replay the recorded actions from the initial marking and compare states.

    ``verify`` only checks internal consistency: that the chosen transition is in the
    recorded feasible set and that the deltas sum to the makespan.  Both can be true
    while every recorded state is shifted by one step, which is exactly the bug this
    function exists to catch.  Here the environment is the judge: start from the
    initial marking, fire the recorded actions in order, and require that the marking
    stored for step ``k`` equals the one reached after ``k`` decisions.
    """
    bad: List[str] = []
    sim = roller.sim()
    for k, rec in enumerate(ep.steps):
        got_M = [int(x) for x in sim.M]
        want_M = rec["state"]["marking"]
        if got_M != want_M:
            bad.append(f"step {k}: replayed marking != recorded pre-action marking")
            break
        ids = [f["transition"] for f in rec["feasible"]]
        if rec["chosen"] not in ids:
            bad.append(f"step {k}: chosen not feasible under replay")
            break
        delta, done, _succ, M2, R2 = roller.step_at(sim.M, sim.R, rec["chosen"])
        if abs(float(delta) - float(rec["delta"])) > tol:
            bad.append(f"step {k}: replayed delta {delta} != recorded {rec['delta']}")
            break
        # The successor state comes from the environment, not from the record, so the
        # comparison stays meaningful: the record is checked against the simulator at
        # every step rather than being allowed to define its own successor.
        after = rec.get("state_after")
        if after is not None:
            if [int(x) for x in M2] != after["marking"]:
                bad.append(f"step {k}: recorded successor marking != environment")
                break
        sim.M = np.array(M2, copy=True)
        sim.R = np.array(R2, copy=True)
        if done:
            break
    return bad


def fingerprint(ep: Episode) -> str:
    """Exact identity of the action path, used for de-duplication."""
    return "-".join(str(rec["chosen"]) for rec in ep.steps)


def state_keys(ep: Episode) -> List[int]:
    """Stable per-step state hashes, used for approximate de-duplication."""
    keys = []
    for rec in ep.steps:
        h = 1469598103934665603
        for x in rec["state"]["marking"]:
            h = ((h ^ int(x)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        for x in rec["state"]["remaining"]:
            h = ((h ^ int(round(float(x)) & 0xFFFF)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        keys.append(h)
    return keys
