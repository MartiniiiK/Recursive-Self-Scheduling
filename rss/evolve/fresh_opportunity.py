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
