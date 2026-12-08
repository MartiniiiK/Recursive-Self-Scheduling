"""Measured action-conditioned completion opportunities for fresh generation."""
from __future__ import annotations

from collections import defaultdict


class FreshHistory:
    """Freeze the verified action witnesses before either wave of the round runs."""

    def __init__(self, con, round_id):
        self.target, = con.execute(
            "select min(J) from system_outcome where exact=1 and round_id<?", (round_id,)
        ).fetchone()
        self.states = defaultdict(dict)
        for key, action, remaining, draw, cut in con.execute(
                """select w.state_key,w.action,w.remaining,w.draw_id,w.cut
                   from system_state_witness w join system_outcome o using(draw_id)
                   where o.exact=1 and o.round_id<? order by w.state_key,w.action""", (round_id,)):
            self.states[key][action] = (remaining, draw, cut)

    def contrast(self, key, clock, menu):
        if self.target is None or len(menu) < 2:
            return None
        facts = self.states.get(key, {})
        seen = [[action, *facts[action]] for action in sorted(menu) if action in facts]
        finishes = [clock + remaining for _, remaining, _, _ in seen]
        if not finishes or not min(finishes) <= self.target + 1e-9 < max(finishes):
            return None
        return dict(state=key, clock=clock, target=self.target, seen=seen)

def opportunity_text(fact, label):
    if not fact:
        return ""
    costs = ", ".join(f"{label(a)}={fact['clock']+remaining:g}" for a,remaining,_,_ in fact["seen"])
    return (f"Before this round our record was {fact['target']:g}. From these queues and timers, "
            f"current clock plus best witnessed remaining duration by choice: {costs}. "
            "Unlisted legal actions are unmeasured. New orders can improve these finishes.")


def opportunity_credit(parts):
    """Bound each fresh proposal's local credit and keep verified interval credit separate."""
    by_draw = defaultdict(list)
    for part in parts:
        for fact in part.get("opportunities", ()):
            k = fact["offset"]
            if any(part.get(field) and part[field][k] for field in ("revision_weights", "decision_mask", "opportunity_weights")):
                continue
            action = part["plan"][k]
            finishes = {a: fact["clock"]+rem for a, rem, _, _ in fact["seen"]}
            if action not in finishes:
                continue
            selected = finishes[action]
            target = fact["target"]
            keeps = selected <= target + 1e-9
            rivals = [value for a,value in finishes.items()
                      if a != action and (value <= target + 1e-9) != keeps]
            if not rivals:
                continue
            # A newly observed better finish supersedes negative historical evidence.
            if not keeps:
                selected = min(selected, part["J"])
                if selected <= target + 1e-9:
                    continue
            other = min(rivals) if keeps else max(rivals)
            advantage = (other-selected) / max(1., other, selected)
            by_draw[part["unit"]].append((part, k, advantage, fact))
    audit = []
    for draw, entries in by_draw.items():
        for part, k, adv, fact in entries:
            weight = adv / len(entries)
            weights = part.setdefault("opportunity_weights", [0.] * len(part["plan"]))
            weights[k] = weight
            audit.append(dict(draw=draw, cut=part["start"]+k, action=part["plan"][k],
                              shown=fact["shown"], state=fact["state"], target=fact["target"],
                              advantage=adv, weight=weight))
    return audit
