"""The two proposal operators, both driven by the Agent.

Operation A -- generate from scratch
    The Agent starts at the initial marking and picks one enabled transition per
    decision.  The candidate list it is shown *is* the feasible set, so every
    trajectory it produces is legal by construction; the environment alone decides
    whether the schedule completes or deadlocks.

Operation B -- edit an existing trajectory
    The Agent is shown an anchor trajectory step by step and may change any number
    of positions, at its own discretion.  Every proposed replacement must be an
    enabled transition **at that recorded step**, so the edit is legal in the same
    sense.  After the last edit the rest of the schedule is walked by the Agent,
    never by copying the anchor: the point of the operator is to find out what the
    Agent would do from the state the edit creates, not to replay a stored answer.

Execution of an edit is layered so that the Agent's plan is honoured but never
trusted blindly: before the first edit the anchor is replayed for free; at a
planned edit position the replacement is taken if it is still enabled in the live
state; everywhere else the Agent is asked.  A planned edit that has become
unreachable is simply dropped and the Agent decides at that step instead.

Nothing here scores a proposal.  The environment does, through the recorded
makespan, and the caller compares against the anchor's own makespan.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .library import Entry, TrajectoryLibrary
from .lora_lm import choice_label
from .traj import EpisodeTask, verify

FEATURE_LABELS = [
    ("op_t", "op", 1),
    ("cp", "crit_left", 1),
    ("ops", "ops_left", 0),
    ("jobrem", "job_left", 1),
    ("delta", "advance", 1),
    ("slack", "slack_left", 1),
    ("newly", "unlocks", 0),
    ("kept", "holds", 0),
    ("conflict", "conflicts", 0),
    ("queued", "queued", 0),
    ("fifo", "wait_rank", 0),
]

SYSTEM_GENERATE = (
    "You are a dispatching controller for a timed Petri net job shop. "
    "At each decision you choose exactly one enabled transition. "
    "The clock advances by the chosen transition's spend only, so the objective "
    "is to reach the goal marking with the smallest total clock time. "
    "If no transition can fire before the goal, the schedule deadlocks and the "
    "episode is a total failure. "
    "Answer with one line only: CHOICE: <transition id>"
)

SYSTEM_EDIT = (
    "You are revising an existing dispatching schedule for a timed Petri net. "
    "Propose the decision positions you want to change, and the transition you "
    "would take instead at each. "
    "A replacement must be one of the transitions that were available at that step. "
    "You may propose as many or as few edits as you judge useful; there is no fixed "
    "number, and proposing none is allowed. "
    "After your last edit the schedule is continued by you from that point, so an "
    "edit should only be proposed if the resulting state looks worth continuing from. "
    "Answer with one line per edit: EDIT: <step> <transition id>"
)


def _fmt(x, nd=2):
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def pseudo_rec(raw: Dict[str, np.ndarray], acts: Sequence[int],
               work_fraction: float = 0.0, clock_fraction: float = 0.0) -> dict:
    return {"work_fraction": work_fraction, "clock_fraction": clock_fraction,
            "n_feasible": len(acts),
            "feasible": [{"transition": int(t),
                          "features": {k: float(raw[k][i]) for k in raw
                                       if len(raw[k]) > i}}
                         for i, t in enumerate(acts)]}


def render_state(task: EpisodeTask, instance: str, lib: TrajectoryLibrary) -> str:
    marking = np.asarray(task.sim.M).ravel()
    nonzero = [f"p{p}={int(v)}" for p, v in enumerate(marking) if v]
    if len(nonzero) > 24:
        nonzero = nonzero[:24] + [f"...(+{len(nonzero) - 24})"]
    W = task.W
    return (f"Instance {instance} (family {lib.family(instance)})\n"
            f"clock={task.clock:.1f}  work_done={task.fired_work:.1f}/{W:.1f} "
            f"({task.fired_work / W if W else 0:.2f})  "
            f"step={len(task.steps)}\n"
            f"marking: {' '.join(nonzero) if nonzero else 'empty'}")


def render_candidates(raw: Dict[str, np.ndarray], acts: Sequence[int]) -> str:
    """One line per enabled transition, in physical units the Agent can reason about.

    Each row starts with a single-letter label.  The letter is the answer the policy
    emits, and it is what makes the decision a categorical over the enabled set: the
    model names a row, not a free-form number, so the legal answers are exactly the
    rows printed here.
    """
    rows = []
    for i, t in enumerate(acts):
        parts = []
        for key, label, nd in FEATURE_LABELS:
            v = raw.get(key)
            if v is not None and len(v) > i:
                parts.append(f"{label}={float(v[i]):.{nd}f}")
        rows.append(f"  {choice_label(i)}) T{int(t)}: " + " ".join(parts))
    return "\n".join(rows)


def messages_generate(task: EpisodeTask, instance: str, lib: TrajectoryLibrary,
                      raw: Dict[str, np.ndarray], acts: Sequence[int],
                      use_library: bool = True) -> List[dict]:
    rec = pseudo_rec(raw, acts, task.fired_work / task.W if task.W else 0.0,
                     task.clock / task.W if task.W else 0.0)
    blocks = []
    if use_library:
        got = lib.retrieve(instance, rec)
        if got:
            blocks.append("# Reusable schedules and continuations retrieved from the "
                          "trajectory library\n" + lib.render(got, max_tokens=700))
    blocks.append("# Current state\n" + render_state(task, instance, lib))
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
    blocks.append("Reply with one line: CHOICE: <letter>")
    return [{"role": "system", "content": SYSTEM_GENERATE},
            {"role": "user", "content": "\n\n".join(blocks)}]


def messages_plan_edit(anchor: Entry, instance: str, lib: TrajectoryLibrary,
                       max_positions: int = 60) -> List[dict]:
    """Show the anchor as a step-by-step table of what was chosen and what was legal."""
    lines = []
    for rec in anchor.steps[:max_positions]:
        avail = ",".join(f"T{f['transition']}" for f in rec["feasible"])
        lines.append(f"step {rec['i']}: chose T{rec['chosen']} | available {avail}")
    if len(anchor.steps) > max_positions:
        lines.append(f"... ({len(anchor.steps) - max_positions} more steps)")
    outcome = ("completed" if anchor.outcome == "completed"
               else f"deadlocked at step {len(anchor.steps) - 1}")
    head = (f"Instance {instance} (family {lib.family(instance)})\n"
            f"Anchor trajectory: {outcome}, "
            f"makespan={anchor.makespan if anchor.makespan is not None else 'n/a'}, "
            f"{len(anchor.steps)} decisions\n"
            f"work_fraction reached={anchor.steps[-1]['work_fraction']:.2f}")
    tail = ("Propose edits as lines of the form: EDIT: <step> <transition id>\n"
            "Only use transitions listed as available at that step. "
            "If the anchor is already good, reply exactly: NO EDIT")
    return [{"role": "system", "content": SYSTEM_EDIT},
            {"role": "user", "content": "\n\n".join([head, "\n".join(lines), tail])}]


INT_RE = re.compile(r"-?\d+")


def parse_choice(text: str, acts: Sequence[int]) -> Optional[int]:
    """Return the index into ``acts`` of the transition the reply names."""
    allowed = {int(t): i for i, t in enumerate(acts)}
    # prefer the token after CHOICE:
    m = re.search(r"CHOICE\s*:?\s*T?\s*(-?\d+)", text, re.I)
    cands = []
    if m:
        cands.append(int(m.group(1)))
    cands += [int(x) for x in INT_RE.findall(text)]
    for c in cands:
        if c in allowed:
            return allowed[c]
    return None


EDIT_RE = re.compile(r"EDIT\s*:?\s*(\d+)\s*[,\s]\s*T?\s*(\d+)", re.I)


def parse_edits(text: str, anchor: Entry) -> Dict[int, int]:
    """Keep only edits whose transition was enabled at the recorded step."""
    out: Dict[int, int] = {}
    for k, t in EDIT_RE.findall(text):
        k, t = int(k), int(t)
        if not (0 <= k < len(anchor.steps)):
            continue
        avail = {f["transition"] for f in anchor.steps[k]["feasible"]}
        if t in avail:
            out[k] = t
    return out


@dataclass
class Walk:
    """One trajectory being produced, either from scratch or by editing."""

    task: EpisodeTask
    lib: TrajectoryLibrary
    instance: str
    anchor: Optional[Entry] = None
    edits: Dict[int, int] = field(default_factory=dict)
    source: str = "agent_generate"
    use_library: bool = True
    max_invalid: int = 5

    calls: int = 0
    free_steps: int = 0
    applied_edits: int = 0
    invalid: int = 0
    status: str = "running"
    first_edit: Optional[int] = None
    feedback: str = ""

    def __post_init__(self):
        if self.anchor is not None and self.edits:
            self.first_edit = min(self.edits)

    # ------------------------------------------------------------------ helpers
    def _anchor_action(self, k: int) -> Optional[int]:
        if self.anchor is None or k >= len(self.anchor.action_seq):
            return None
        return int(self.anchor.action_seq[k])

    def needs_llm(self) -> bool:
        return self.status == "running" and self._decision(k=None) == "llm"

    def _decision(self, k=None) -> str:
        """Decide what governs step ``k``: anchor replay, planned edit, or the Agent."""
        if not self.task.running:
            return "done"
        if k is None:
            k = len(self.task.steps)
        if self.anchor is not None and self.first_edit is not None and k < self.first_edit:
            return "anchor"
        if k in self.edits:
            return "edit"
        return "llm"

    # ------------------------------------------------------------------- driving
    def advance_free(self) -> None:
        """Take every step that can be taken without asking the Agent."""
        while self.task.running:
            k = len(self.task.steps)
            kind = self._decision(k)
            if kind == "llm":
                break
            peek = self.task.peek()
            if peek is None:
                break
            _fm, acts, _feats = peek

            if kind == "anchor":
                a = self._anchor_action(k)
                if a is None or a not in acts:
                    # The anchor no longer applies here; hand this step and every
                    # later one to the Agent instead of guessing an action.
                    self.first_edit = k
                    continue
                self.task.take(acts.index(a))
                self.free_steps += 1
                continue

            # kind == "edit": honour the Agent's plan while it is still reachable.
            want = self.edits.get(k)
            if want is not None and want in acts:
                self.task.take(acts.index(want))
                self.applied_edits += 1
                self.free_steps += 1
                continue
            # The planned replacement is not enabled in the state the trajectory has
            # actually reached, so drop it rather than stall on it, and let the
            # Agent decide this step.
            self.edits.pop(k, None)
            break
        self._settle()

    def _settle(self) -> None:
        if not self.task.running and self.status == "running":
            self.status = "finished"

    def messages(self) -> List[dict]:
        acts, raw = self.task.peek_raw()
        if not acts:
            return []
        msgs = messages_generate(self.task, self.instance, self.lib, raw, acts,
                                 use_library=self.use_library)
        if self.feedback:
            msgs.append({"role": "user", "content": self.feedback})
        return msgs

    def take_text(self, text: str) -> None:
        peek = self.task.peek()
        if peek is None:
            self._settle()
            return
        _fm, acts, _feats = peek
        self.calls += 1
        idx = parse_choice(text, acts)
        if idx is None:
            self.invalid += 1
            # Tell the Agent what was wrong and what is available.  Rejecting
            # silently would waste the attempt and teach it nothing.
            self.feedback = (
                f"Your reply ({text.strip()[:60]!r}) did not name an enabled "
                f"transition. The only enabled transitions are: "
                + ", ".join(f"T{int(a)}" for a in acts)
                + ". Reply with one line: CHOICE: <one of those ids>")
            if self.invalid >= self.max_invalid:
                self.status = "invalid"
            return
        self.feedback = ""
        self.task.take(idx)

    def finish(self) -> dict:
        ep = self.task.result()
        problems = verify(ep)
        return {"episode": ep, "anchor": self.anchor, "source": self.source,
                "calls": self.calls, "free_steps": self.free_steps,
                "applied_edits": self.applied_edits,
                "proposed_edits": len(self.edits),
                "invalid": self.invalid, "status": self.status,
                "problems": problems}


def run_walks(walks: Sequence[Walk], llm, temperature: float = 0.8,
              max_tokens: int = 24, max_rounds: int = 4000) -> List[dict]:
    """Drive many independent walks, batching one LLM call per decision round."""
    live = [w for w in walks if w.status == "running"]
    for _ in range(max_rounds):
        pending = []
        for w in live:
            if w.status != "running":
                continue
            w.advance_free()
            if w.status == "running" and w.needs_llm():
                pending.append(w)
        if not pending:
            break
        msgs = [w.messages() for w in pending]
        texts = llm.generate(msgs, temperature=temperature, max_tokens=max_tokens)
        for w, t in zip(pending, texts):
            w.take_text(t)
    return [w.finish() for w in walks]


def plan_edits_batch(pairs: Sequence[Tuple[str, Entry]], lib: TrajectoryLibrary,
                     llm, temperature: float = 0.8) -> List[Dict[int, int]]:
    """Ask the Agent which positions to change, one batched call per anchor."""
    msgs = [messages_plan_edit(a, inst, lib) for inst, a in pairs]
    texts = llm.generate(msgs, temperature=temperature, max_tokens=256)
    return [parse_edits(t, a) for t, (_inst, a) in zip(texts, pairs)]
