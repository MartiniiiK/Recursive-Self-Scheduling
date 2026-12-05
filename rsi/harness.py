"""The self-modifiable artifact of FORGE: the *harness*.

Frozen: the language-model weights.
Evolved: this JSON.  It carries five things, and all five are allowed to change:

1. ``diagnose_prompt`` -- how to read an evidence package,
2. ``edit_grammar``    -- which edits are legal at all,
3. ``controller``      -- how much evidence to buy and how many candidates to write,
4. ``skills``          -- textual procedures with a trigger condition and a credit count,
5. ``rule``            -- the dispatch rule that is actually executed at every step.

The split matters for the paper's claim.  ``rule`` is cheap to specialise and is what a
single instance needs; the other four are what a *new manufacturing system* can reuse.
``without_rule()`` therefore constructs the transferable object.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from .features import FEATURE_NAMES
from .program import DispatchProgram

# Every op is *measured* by the simulator.  Ops whose effect cannot be measured inside
# one round are deliberately not in this list: prose-only "lessons" belong to the skill
# library, where they are credited from the ledger instead of being scored on the spot.
EDIT_OPS = ("set_weight", "fit_rule", "search_config")

DEFAULT_PROMPT = """You are the diagnosis module of a scheduling-improvement loop.

You read a JSON evidence package harvested from the reachable tree of a timed Petri net
and you write a small number of *edits* to a linear dispatch rule.

How to read the package:

* `direction[f]` is the gain-weighted mean of `feature(winner) - feature(chosen)` over all
  harvested divergences, in per-state z units.  A positive value means the better action
  scored HIGHER on that feature, so the weight of that feature should be INCREASED.
  The sign is already the direction of the weight change you should write.
* `support[f]` is the fraction of divergences agreeing with that sign.  Ignore entries
  with support below 0.6; they are noise.
* `magnitude` matters less than sign consistency.  Small edits are preferred because an
  edit is accepted only if the simulator measures a real improvement.
* Deadlocks are worse than slow schedules.  Never write a weight change larger than the
  `max_abs_delta` given in the controller.

Preferred ops, in order:

1. `fit_rule` when several features point in a consistent direction: let the solver fit
   the whole weight vector to the harvested preference pairs.  This is usually the
   strongest move because it uses all the evidence at once.
2. `set_weight` when one or two features dominate: change only those, by a small delta.
3. `search_config` when the search barely improved on the seed (see `search.best_found`
   versus `search.seed_makespan`): the budget is being spent badly.

Never refer to a specific instance by name, and never propose a step-level override.
Answer with JSON only.
"""


def _hid(seed: str) -> str:
    return hashlib.sha1(seed.encode()).hexdigest()[:8]


@dataclass
class Skill:
    """A reusable procedure: a trigger condition, an action, and its measured credit."""

    id: str
    when: str
    do: str
    evidence_count: int = 0
    accepted: int = 0

    @property
    def credit(self) -> float:
        return self.accepted / self.evidence_count if self.evidence_count > 0 else 0.0

    def to_dict(self) -> dict:
        return {"id": self.id, "when": self.when, "do": self.do,
                "evidence_count": self.evidence_count, "accepted": self.accepted}

    @staticmethod
    def from_dict(d: dict) -> "Skill":
        return Skill(id=str(d.get("id", "s0")), when=str(d.get("when", "")),
                     do=str(d.get("do", "")),
                     evidence_count=int(d.get("evidence_count", 0)),
                     accepted=int(d.get("accepted", 0)))


@dataclass
class Controller:
    """How much evidence to buy, and how many candidate edits to write per round."""

    candidates_per_round: int = 4
    cf_per_round: int = 300          # MCTS iterations per (instance, seed) pair
    search_seconds: float = 20.0
    c_puct: float = 1.0
    prior_temperature: float = 0.6    # how sharply the rule pre-selects actions in rollouts
    seeds: List[str] = field(default_factory=lambda: ["harness", "SPT", "LRPT"])
    top_divergences: int = 8
    max_feature_edits: int = 2
    max_abs_delta: float = 0.5
    l2: float = 0.05
    anneal: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Controller":
        base = Controller()
        for k, v in (d or {}).items():
            if hasattr(base, k):
                setattr(base, k, v)
        return base


@dataclass
class Harness:
    harness_id: str = "h0"
    parent: Optional[str] = None
    generation: int = 0
    diagnose_prompt: str = DEFAULT_PROMPT
    edit_grammar: List[str] = field(default_factory=lambda: list(EDIT_OPS))
    controller: Controller = field(default_factory=Controller)
    skills: List[Skill] = field(default_factory=list)
    rule: Dict[str, float] = field(default_factory=lambda: {"b_nn": 1.0})
    lessons: List[str] = field(default_factory=list)
    notes: str = ""

    # ------------------------------------------------------------------ program
    def program(self, name: str = "rule") -> DispatchProgram:
        return DispatchProgram(weights=dict(self.rule), name=name, operator="harness_rule")

    # ------------------------------------------------------------------ genetics
    def clone(self, **kw) -> "Harness":
        h = Harness(
            harness_id=self.harness_id, parent=self.parent, generation=self.generation,
            diagnose_prompt=self.diagnose_prompt, edit_grammar=list(self.edit_grammar),
            controller=Controller.from_dict(self.controller.to_dict()),
            skills=[Skill.from_dict(s.to_dict()) for s in self.skills],
            rule=dict(self.rule), lessons=list(self.lessons), notes=self.notes,
        )
        for k, v in kw.items():
            setattr(h, k, v)
        return h

    def child(self, tag: str, **kw) -> "Harness":
        """A new harness derived from this one, with a fresh id and the parent recorded."""
        h = self.clone(**kw)
        h.parent = self.harness_id
        h.harness_id = _hid(json.dumps([self.harness_id, tag, h.generation], sort_keys=True))
        return h

    def without_rule(self) -> "Harness":
        """The object that transfers to a new manufacturing system."""
        h = self.clone()
        h.rule = {"b_nn": 1.0}
        h.notes = (h.notes + " | transferred without rule").strip(" |")
        return h

    def reset_rule(self, weights: Dict[str, float]) -> "Harness":
        h = self.clone()
        h.rule = dict(weights)
        return h

    # ------------------------------------------------------------------ prompt
    def system_prompt(self) -> str:
        grammar = ", ".join(f"`{g}`" for g in self.edit_grammar) or "(none)"
        skills = "\n".join(f"- WHEN {s.when} THEN {s.do} (credit {s.accepted}/{s.evidence_count})"
                           for s in sorted(self.skills, key=lambda s: -s.credit)[:4])
        lessons = "\n".join(f"- {x}" for x in self.lessons[-4:])
        return (
            f"{self.diagnose_prompt}\n\n"
            f"Legal ops (nothing else will be executed): {grammar}.\n"
            f"Controller: {json.dumps(self.controller.to_dict())}\n"
            f"Current rule: {json.dumps({k: round(v, 3) for k, v in self.rule.items()})}\n\n"
            f"Skills that paid off before:\n{skills or '- (none yet)'}\n\n"
            f"Recent lessons:\n{lessons or '- (none yet)'}\n\n"
            "Reply with this JSON object and nothing else:\n"
            '{"edits": [{"op": "set_weight|fit_rule|search_config",\n'
            '            "changes": {"feature": delta},        // set_weight only\n'
            '            "features": ["..."], "l2": 0.2,        // fit_rule only\n'
            '            "source": "cf|path",                  // fit_rule: which evidence\n'
            '            "cf_per_round": 300, "c_puct": 1.0,   // search_config only\n'
            '            "why": "one sentence, referencing features not instances"}],\n'
            ' "lesson": "optional one-sentence reusable lesson"}'
        )

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return {
            "harness_id": self.harness_id,
            "parent": self.parent,
            "generation": self.generation,
            "diagnose_prompt": self.diagnose_prompt,
            "edit_grammar": list(self.edit_grammar),
            "controller": self.controller.to_dict(),
            "skills": [s.to_dict() for s in self.skills],
            "rule": {k: round(float(v), 6) for k, v in self.rule.items()},
            "lessons": list(self.lessons),
            "notes": self.notes,
        }

    @staticmethod
    def from_dict(d: dict) -> "Harness":
        return Harness(
            harness_id=str(d.get("harness_id", "h0")),
            parent=d.get("parent"),
            generation=int(d.get("generation", 0)),
            diagnose_prompt=str(d.get("diagnose_prompt", DEFAULT_PROMPT)),
            edit_grammar=list(d.get("edit_grammar") or EDIT_OPS),
            controller=Controller.from_dict(d.get("controller") or {}),
            skills=[Skill.from_dict(x) for x in (d.get("skills") or [])],
            rule={str(k): float(v) for k, v in (d.get("rule") or {"b_nn": 1.0}).items()},
            lessons=list(d.get("lessons") or []),
            notes=str(d.get("notes", "")),
        )

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)

    @staticmethod
    def load(path: str) -> "Harness":
        with open(path) as fh:
            return Harness.from_dict(json.load(fh))

    def signature(self) -> str:
        return _hid(json.dumps([self.edit_grammar, self.controller.to_dict(),
                                sorted(self.rule.items())], sort_keys=True))


# ---------------------------------------------------------------------- helpers
def sanitize_rule(weights: Dict[str, float], max_abs: float = 5.0) -> Dict[str, float]:
    """Keep only known features, clamp magnitudes, always keep a bias term."""
    out = {}
    for k, v in weights.items():
        if k not in FEATURE_NAMES:
            continue
        out[k] = max(-max_abs, min(max_abs, float(v)))
    if "b_nn" not in out:
        out["b_nn"] = 0.0
    return out
