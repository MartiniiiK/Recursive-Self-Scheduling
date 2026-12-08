"""Measured action-conditioned completion opportunities for fresh generation."""
from collections import defaultdict

from rss.evolve.fresh_handoff import ReplayHandoffs


class FreshHistory:
    """Freeze the verified action witnesses before either wave of the round runs."""

    def __init__(self, runner, round_id):
        con = runner.store.con
        self.handoffs = ReplayHandoffs(runner, round_id)
        self.target, = con.execute(
            "select min(J) from system_outcome where exact=1 and round_id<?", (round_id,)
        ).fetchone()
        self.states = defaultdict(dict)
        for key, action, remaining, draw, cut in con.execute(
                """select w.state_key,w.action,w.remaining,w.draw_id,w.cut
                   from system_state_witness w join system_outcome o using(draw_id)
                   where o.exact=1 and o.round_id<? order by w.state_key,w.action""", (round_id,)):
            self.states[key][action] = (remaining, draw, cut)
        self.slow = defaultdict(dict)
        # A later continuation can differ even with the same first action.
        for key, action, remaining, draw, cut in con.execute(
                """select state_key,action,max(remaining),draw_id,cut from system_visit
                   where round_id<? group by state_key,action""", (round_id,)):
            self.slow[key][action] = (remaining, draw, cut)

    def contrast(self, key, clock, menu):
        facts = self.states.get(key, {})
        seen = [[action, *facts[action]] for action in sorted(menu) if action in facts]
        if not seen:
            return None
        other = None
        if max(row[1] for row in seen) - min(row[1] for row in seen) <= 1e-9:
            slow = self.slow.get(key, {})
            candidates = [[action, *slow[action]] for action, best, _, _ in seen
                          if action in slow and slow[action][0] > best + 1e-9]
            if not candidates:
                return None
            other = max(candidates, key=lambda row: row[1])
        return dict(state=key, clock=clock, target=self.target, seen=seen, slower_continuation=other)


def opportunity_text(fact, label):
    if not fact:
        return ""
    costs = ", ".join(f"{label(a)}={remaining:g}" for a,remaining,_,_ in fact["seen"])
    text = (f"Arrival clock {fact['clock']:g}. Same queues and timers: best witnessed remaining "
            f"duration by first choice: {costs}.")
    other = fact["slower_continuation"]
    if other:
        text += f" Another completion starting with {label(other[0])} took {other[1]:g} remaining."
    return text + " Each duration includes all later choices. Unlisted choices are unmeasured."
