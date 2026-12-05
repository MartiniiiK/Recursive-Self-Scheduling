"""Adaptive search-budget control.

A fixed "6 rounds x 4 candidates" schedule decides the two quantities that matter
most for evolution -- how long the loop runs and how wide each round searches --
before seeing anything.  That is the wrong place to put a constant: an instance
whose baseline is already optimal needs one round to prove nothing is left,
while a hard instance that deadlocks four candidates in a row needs a wider
round before the local-edit operator has anything to descend from.

So the local model allocates the budget.  Each round it sees the verified best,
how it moved, how many candidates completed or deadlocked, and how much new
evidence the replay tree gained, and answers three lines:

    CANDIDATES: <int>        how many candidates this round
    CONTINUE: <yes|no>       whether to run another round after this one
    REASON: <one sentence>   why

A hard backstop (max rounds, max candidates per round, max total candidates per
instance) bounds the run regardless of what the model says.  When the reply
cannot be parsed, a deterministic fallback rule decides and the reason is
synthesised from the same statistics; `source` records which happened, so the
report never silently attributes a fallback to the model.

The controller is not trained for this prompt, so parse failures are expected
and must be visible.  ``last_source`` distribution is part of the run report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

CONTROL_SYSTEM = (
    "You allocate search effort in a recursive scheduling loop. You see the best "
    "verified makespan, how it changed, how many candidates completed or "
    "deadlocked, and how much new evidence the replay tree gained. "
    "Decide how many new candidates to run in the next round, and whether to "
    "continue at all. If no feasible schedule exists yet, the only goal is "
    "reaching the goal marking: widen the round and keep branching off the "
    "measured dead ends. Otherwise, fewer candidates when several rounds brought "
    "no strict improvement and no new evidence. More when most candidates "
    "deadlocked (the search has not found the right region), or when new deadlock "
    "counterexamples or new diverging branches appeared. "
    "Opening an untried branch is worth more than another sample of the kind that "
    "keeps failing: if the same dead ends repeat and no new branch appeared, more "
    "candidates of the same kind will not help. "
    "Answer with exactly three lines and nothing else. Example:\n"
    "CANDIDATES: 3\n"
    "CONTINUE: yes\n"
    "REASON: four candidates deadlocked, widen this round to find a feasible region.\n"
    "Now answer for the instance below, starting with the CANDIDATES line."
)

_CAND_RE = re.compile(r"CANDIDATES?\s*[:=]\s*(\d+)", re.I)
_CONT_RE = re.compile(r"CONTINUE\s*[:=]\s*(yes|no|true|false|stop|continue)\b", re.I)
_REASON_RE = re.compile(r"REASON\s*[:=]\s*(.+)", re.I)


@dataclass
class BudgetState:
    """Everything the controller is allowed to condition on."""

    instance: str
    round: int
    best_J: Optional[float]
    round_begin_J: Optional[float]
    flat_rounds: int                 # consecutive rounds without a strict gain
    used_candidates: int
    n_completed: int                 # this instance, all rounds
    n_deadlock: int
    n_candidates_total: int
    last_n: int                      # candidates executed last round
    last_best_J: Optional[float]     # best candidate of the last round
    last_completed: int
    last_candidates: int
    new_nodes: int                   # tree nodes created last round
    new_deadlocks: int               # deadlock terminals added last round
    new_divergences: int             # branching points currently visible
    lo: int
    hi: int
    remaining: int
    rounds_left: int
    feasible: bool = True            # is there a verified schedule at all yet
    untried_forks: int = 0           # dead ends that still have an untried action
    open_branches: int = 0           # how many untried actions those forks offer

    def render(self) -> str:
        def j(x):
            return "none" if x is None else f"{x:g}"
        dead_frac = (self.n_deadlock / self.n_candidates_total
                     if self.n_candidates_total else 0.0)
        if not self.feasible:
            return "\n".join([
                f"Instance: {self.instance}",
                f"Round {self.round}; rounds left after this one: {self.rounds_left}.",
                "No feasible schedule has been reached yet: every attempt so far "
                "ended in a deadlock. The goal of this round is feasibility, not "
                "makespan.",
                f"Last round: {self.last_n} candidates, {self.last_completed} "
                f"completed, deadlock fraction {dead_frac:.2f}.",
                f"All rounds: {self.n_candidates_total} candidates, "
                f"{self.n_completed} completed, {self.n_deadlock} deadlocked.",
                f"Measured dead ends available to restart from: "
                f"{self.new_deadlocks} new last round, "
                f"{self.new_divergences} branching points visible.",
                f"Untried branches: {self.open_branches} unused actions across "
                f"{self.untried_forks} measured dead ends.",
                f"Allowed now: CANDIDATES between {self.lo} and {self.hi}; "
                f"candidate budget left {self.remaining}.",
            ])
        return "\n".join([
            f"Instance: {self.instance}",
            f"Round {self.round}; rounds left after this one: {self.rounds_left}.",
            f"Best verified makespan: {j(self.best_J)} "
            f"(round began at {j(self.round_begin_J)}).",
            f"Rounds since the last strict improvement: {self.flat_rounds}.",
            f"Last round: {self.last_n} candidates, {self.last_completed} completed, "
            f"best {j(self.last_best_J)}.",
            f"All rounds: {self.n_candidates_total} candidates, "
            f"{self.n_completed} completed, deadlock fraction {dead_frac:.2f}.",
            f"New evidence last round: {self.new_nodes} tree nodes, "
            f"{self.new_deadlocks} deadlock counterexamples, "
            f"{self.new_divergences} branching points visible.",
            f"Untried branches: {self.open_branches} unused actions across "
            f"{self.untried_forks} measured dead ends.",
            f"Allowed now: CANDIDATES between {self.lo} and {self.hi}; "
            f"candidate budget left {self.remaining}.",
        ])


@dataclass
class ControlDecision:
    n_candidates: int
    cont: bool
    reason: str
    source: str                      # agent | agent_clamped | fallback
    raw: str = ""

    def to_dict(self) -> dict:
        return {"n_candidates": self.n_candidates, "continue": self.cont,
                "reason": self.reason, "source": self.source,
                "raw": self.raw[:300]}


def control_messages(state: BudgetState) -> List[dict]:
    return [{"role": "system", "content": CONTROL_SYSTEM},
            {"role": "user", "content": state.render()}]


def fallback_decision(state: BudgetState, raw: str = "") -> ControlDecision:
    """Deterministic rule used when the reply is unparseable.

    It is deliberately conservative: it only reacts to two signals that were
    measured to matter (deadlock fraction and new evidence), never to the raw
    makespan, which is noisy at this sample size.
    """
    dead_frac = (state.n_deadlock / state.n_candidates_total
                 if state.n_candidates_total else 0.0)
    if not state.feasible:
        n = state.hi
        cont = state.remaining > n and state.rounds_left > 0
        reason = ("fallback: no feasible schedule yet, so widen to the maximum "
                  f"and keep retrying the measured dead ends; n={n}, "
                  f"continue={cont}")
        return ControlDecision(n, cont, reason, "fallback", raw)
    new_help = state.new_deadlocks > 0 or state.new_divergences >= 2
    n = state.last_n
    if dead_frac >= 0.5 or new_help:
        n = min(state.hi, max(state.last_n, 1) + 1)
    elif state.flat_rounds >= 2 and state.new_nodes == 0:
        n = max(state.lo, state.last_n - 1)
    n = min(max(n, state.lo), state.hi)
    cont = state.flat_rounds < 3 and state.remaining > n and state.rounds_left > 0
    reason = (f"fallback: {state.flat_rounds} flat round(s), deadlock fraction "
              f"{dead_frac:.2f}, {state.new_nodes} new nodes, "
              f"{state.new_deadlocks} new deadlocks; n={n}, continue={cont}")
    return ControlDecision(n, cont, reason, "fallback", raw)


def parse_control(text: str, state: BudgetState) -> Optional[ControlDecision]:
    """Parse the three-line reply; returns None when the size is missing.

    The prompt pre-fills ``CANDIDATES: ``, so the model's continuation usually
    starts with the bare integer; the leading-integer branch accepts that form.
    """
    text = text or ""
    m = _CAND_RE.search(text)
    if not m:
        m = re.match(r"\s*[^\d\n]{0,12}?(\d+)\b", text)
    if not m:
        return None
    n = int(m.group(1))
    clamped = min(max(n, state.lo), state.hi)
    cont_m = _CONT_RE.search(text or "")
    if cont_m:
        cont = cont_m.group(1).lower() in ("yes", "true", "continue")
    else:
        cont = (state.remaining > clamped and
                (not state.feasible or state.flat_rounds < 3))
    r_m = _REASON_RE.search(text or "")
    reason = (r_m.group(1).strip() if r_m else "").strip()
    if not reason:
        reason = "agent gave no reason line"
    source = "agent" if clamped == n else "agent_clamped"
    return ControlDecision(clamped, cont, reason[:300], source, text)


def decide_many(policy, states: Sequence[BudgetState],
                temperature: float = 0.7,
                max_new_tokens: int = 96,
                use_base_model: bool = True) -> List[ControlDecision]:
    """Ask the model once for all instances; never raises on a bad reply.

    The budget decision is taken with the *base* instruct model (task LoRA
    disabled).  The task adapter was trained only to emit one CHOICE token, and
    free-form generation under it collapses to token noise -- measured on
    ``ChenFig5_11`` and ``Chen2011Big_11112``: replies looked like
    ``'E7556B874ABVX32089...'`` and parsed as failures on every round.  Budget
    allocation is a general reasoning task over supplied statistics, so the base
    model is the appropriate controller; the specialised head still selects
    actions.
    """
    if policy is None or not states:
        return [fallback_decision(s) for s in states]
    # Pre-filling the first field removes the easiest failure for a small model:
    # deciding whether to start with "CANDIDATES" at all.  The continuation is
    # then a digit, and only the other two lines remain free-form.
    prompts = [policy.render(control_messages(s)) + "CANDIDATES: "
               for s in states]
    restore = False
    try:
        if use_base_model:
            from rsi.lora_lm import set_lora
            set_lora(policy.model, False)
            restore = True
        texts = policy.generate(prompts, temperature=temperature,
                                max_new_tokens=max_new_tokens)
    except Exception as exc:                      # generation must not kill a round
        texts = ["" for _ in states]
        for s in states:
            s.__dict__["_gen_error"] = repr(exc)[:120]
    finally:
        if restore:
            from rsi.lora_lm import set_lora
            set_lora(policy.model, True)
    out: List[ControlDecision] = []
    for s, t in zip(states, texts):
        d = parse_control(t, s)
        if d is None:
            print(f"[control-parse-fail] {s.instance}: {t[:140]!r}", flush=True)
        out.append(d if d is not None else fallback_decision(s, t))
    return out
