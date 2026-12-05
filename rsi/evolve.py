"""Harness evolution: edit the *improver*, not just the rule.

Runs every ``evolve_every`` generations and rewrites four of the five harness fields.
Every rewrite is derived from a measured statistic in the ledger, never from taste:

* **grammar**    -- an op with >= 3 trials and zero accepts is removed.  Spending budget
  on an edit family that has never once survived the judge is pure waste.
* **controller** -- the number of candidates per round follows the recent accept rate:
  when almost nothing is accepted the round is over-generating, when most is accepted it
  is under-generating.
* **skills**     -- an accepted op with >= 2 accepts becomes a skill carrying its trigger
  condition and its credit.  This is the cross-instance memory: it is what a new
  manufacturing system inherits.
* **lessons**    -- free-text notes (e.g. from the language model) that enter the next
  prompt; they are never executed, so they cannot corrupt the loop.

The mutation is a *proposal*: :meth:`rsi.forge.Forge.maybe_revert_ctrl` rolls it back if
the next generation's unit gain (improvement per simulated transition) does not improve.
That is what makes "the improver gets better" a measured claim rather than a story.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .harness import EDIT_OPS, Controller, Harness, Skill


def _op_stats(ledger) -> Dict[str, dict]:
    st: Dict[str, dict] = {}
    for r in ledger:
        s = st.setdefault(r["op"], {"n": 0, "acc": 0, "gain": 0.0})
        s["n"] += 1
        if r["accepted"]:
            s["acc"] += 1
            s["gain"] += max(float(r["parent_obj"]) - float(r["child_obj"]), 0.0)
    return st


def _trigger(op: str, ledger) -> str:
    """A trigger condition read off the evidence that made this op pay off."""
    for r in reversed(ledger):
        if r["op"] != op or not r["accepted"]:
            continue
        pay = r.get("payload") or {}
        if op == "set_weight":
            feats = sorted((pay.get("changes") or {}).keys())
            if feats:
                return ("the best counterfactual alternative scores higher on "
                        + " and ".join(feats) + " with consistent support")
        elif op == "fit_rule":
            src = pay.get("source", "cf")
            fs = sorted((pay.get("features") or []))[:3]
            return (f"the {src} evidence agrees across several features and enough "
                    "preference pairs were harvested"
                    + (f" (notably {', '.join(fs)})" if fs else ""))
        elif op == "search_config":
            return "the search improves the seed by less than 2% at the current budget"
    return "evidence is thin and the last edit was rejected"


def _action(op: str) -> str:
    return {
        "set_weight": "tilt only those weights, by at most max_abs_delta",
        "fit_rule": "refit the whole vector on the harvested preference pairs",
        "search_config": "raise cf_per_round before writing more rule edits",
    }.get(op, op)


def evolve_harness(harness: Harness, ledger, gen: int,
                   min_trials: int = 3) -> Tuple[Optional[Harness], str]:
    """Return a mutated harness (or None when no defensible mutation exists)."""
    if not ledger:
        return None, "no ledger rows yet"

    notes: List[str] = []
    grammar = list(harness.edit_grammar)
    skills = [Skill.from_dict(s.to_dict()) for s in harness.skills]
    ctrl = Controller.from_dict(harness.controller.to_dict())
    stats = _op_stats(ledger)

    # ---- 1. drop edit families that have never survived the judge
    dead = [op for op, s in stats.items()
            if s["n"] >= min_trials and s["acc"] == 0 and op in grammar]
    if dead and len(grammar) - len(dead) >= 1:
        grammar = [g for g in grammar if g not in dead]
        notes.append(f"drop {','.join(dead)} (0/{max(stats[o]['n'] for o in dead)} accepted)")

    # ---- 2. controller follows the accept rate
    recent = list(ledger)[-8:]
    if recent:
        rate = sum(1 for r in recent if r["accepted"]) / len(recent)
        if rate < 0.2 and ctrl.candidates_per_round > 1:
            ctrl.candidates_per_round -= 1
            notes.append(f"candidates/round -> {ctrl.candidates_per_round} "
                         f"(accept rate {rate:.2f})")
        elif rate >= 0.6 and ctrl.candidates_per_round < 4:
            ctrl.candidates_per_round += 1
            notes.append(f"candidates/round -> {ctrl.candidates_per_round} "
                         f"(accept rate {rate:.2f})")

    # ---- 3. skills from ops with real credit, and refresh the credit of old ones
    by_do = {s.do: s for s in skills}
    for op, s in stats.items():
        if s["acc"] == 0:
            continue
        act = _action(op)
        if act in by_do:
            sk = by_do[act]
            sk.evidence_count = int(s["n"])
            sk.accepted = int(s["acc"])
        else:
            skills.append(Skill(id=f"s{len(skills) + 1}", when=_trigger(op, ledger),
                                do=act, evidence_count=int(s["n"]), accepted=int(s["acc"])))
            notes.append(f"new skill for {op} ({s['acc']}/{s['n']})")

    changed = (grammar != harness.edit_grammar
               or ctrl.to_dict() != harness.controller.to_dict()
               or [s.to_dict() for s in skills] != [s.to_dict() for s in harness.skills])
    if not changed:
        return None, "no defensible harness mutation"

    h2 = harness.child(f"evolve{gen}", edit_grammar=grammar, controller=ctrl,
                       skills=skills, generation=gen,
                       notes=(harness.notes + " | " + "; ".join(notes)).strip(" |"))
    return h2, f"harness {harness.harness_id} -> {h2.harness_id}: " + "; ".join(notes)


def add_lesson(harness: Harness, text: str, keep: int = 8) -> Harness:
    """Record a free-text lesson from a diagnoser.  Never executed, only prompted."""
    text = (text or "").strip()
    if not text:
        return harness
    h = harness.clone()
    if text not in h.lessons:
        h.lessons = (h.lessons + [text])[-keep:]
    return h
