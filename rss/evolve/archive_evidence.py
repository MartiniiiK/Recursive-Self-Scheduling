"""Read-only provenance for cases that the agent chose to read.

An event is keyed by (draw, absolute cut), never by its firing count.
Clocks are observations. A difference between schedules is not an action reward.
"""
from collections import defaultdict
import hashlib
import json

from rss.intention.dispatch_experience import dispatch_state_key


def _allocations(system, actions, clocks):
    uses = defaultdict(lambda: defaultdict(list))
    for t, clock in zip(actions, clocks):
        for p in system.takes[t]:
            uses[int(p)][clock].append(int(t))
    return {p: [(at, sorted(ts)) for at, ts in sorted(groups.items())]
            for p, groups in uses.items()}


def _group(events, index):
    if index >= len(events):
        return "none"
    at, actions = events[index]
    return "+".join(f"T{t}" for t in actions) + f"@{at:g}"


def _first_difference(a, b):
    return next((k for k, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)) if len(a) != len(b) else None)


def revision_change(system, old_actions, old_clocks, actions, clocks):
    """Group simultaneous acquisitions before comparing their order and timing."""
    old = _allocations(system, old_actions, old_clocks)
    new = _allocations(system, actions, clocks)
    orders, timing, differences = [], [], []
    for p in sorted(old.keys() | new.keys()):
        left, right = old.get(p, []), new.get(p, [])
        if left == right:
            continue
        # A timing difference can precede an order difference. Describe the
        # actual differing group for each changed order, not an earlier delay.
        k = _first_difference([ts for _, ts in left], [ts for _, ts in right])
        if k is None:
            timing.append(p)
            k = _first_difference(left, right)
            kind = "time"
        else:
            orders.append(p)
            kind = "order"
        differences.append(f"p{p} {kind} {_group(left,k)} to {_group(right,k)}")
    out = dict(first_difference=_first_difference(old_actions, actions),
               changed_orders=orders, timing_only=timing)
    if differences:
        out["resource_text"] = "First differing acquisitions (draft to child) " + ", ".join(differences)
    return out


def _reference(kind, case, sha, text, *, rival=None, cut=None, rival_cut=None,
               stop=None, rival_stop=None, **data):
    identity = (kind, case.draw, cut, stop, rival.draw if rival else None, rival_cut, rival_stop,
                data.get("round_id"), data.get("incumbent"))
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    return dict(kind=kind, draw=case.draw, cut=cut, stop=stop,
                rival=rival.draw if rival else None, rival_cut=rival_cut, rival_stop=rival_stop,
                outcome=case.cost, rival_outcome=rival.cost if rival else None,
                text=text, id=key, selection_prompt_sha=sha, **data)


def _state(case, k):
    if k in case.steps:
        return dispatch_state_key(*case.steps[k][:2])
    if k == len(case.actions) and case.end_state is not None:
        return dispatch_state_key(*case.end_state)
    return None


def _first_span(a, b):
    """First actually different action through the next exact rejoin, if observed."""
    k = _first_difference(a.actions, b.actions)
    if k is None or k not in a.steps or k not in b.steps:
        return {}
    span = dict(cut=k, rival_cut=k)
    origin = _state(a, k)
    if origin != _state(b, k):
        return span
    span.update(origin=origin)
    if a.cost is None or b.cost is None:
        return span
    final = _state(b, len(b.actions))
    for x in range(k + 1, len(a.actions) + 1):
        key = _state(a, x)
        if key is None:
            continue
        y = next((i for i in b.cuts_by_state.get(key, ()) if i > k), None)
        if y is None and final == key:
            y = len(b.actions)
        if y is not None:
            span.update(stop=x, rival_stop=y, endpoint=key,
                        elapsed=(a.steps[x][2] if x in a.steps else a.cost) - a.steps[k][2],
                        previous=(b.steps[y][2] if y in b.steps else b.cost) - b.steps[k][2],
                        terminal=x == len(a.actions) or y == len(b.actions))
            break
    return span


def _span_text(a, b, span):
    k = span.get("cut")
    if k is None:
        return ""
    text = f" First split @{k} T{a.actions[k]} vs T{b.actions[k]}."
    if "elapsed" in span:
        end = "finish only" if span["terminal"] else "a shared timed state"
        text += f" Same-state duration to {end} {span['elapsed']:g} vs {span['previous']:g}."
    return text


def case_reference(case, sha, role, difference="", incumbent=None):
    return _reference(role, case, sha, case.describe() + difference,
                      incumbent=incumbent, opening_difference=difference)


def pair_reference(a, b, sha, *, revision=None, system=None):
    """Preserve the direction of the chosen comparison, including unsuccessful trials."""
    span = _first_span(a, b)
    if revision is None:
        text = a.describe() + " vs " + b.describe() + "." + _span_text(a, b, span)
        return _reference("selected pair", a, sha, text, rival=b, **span)
    revision = dict(revision)
    j = revision["reference_J"]
    text = f"{a.draw} revised {b.draw}@{revision['start']}."
    if b.cost is not None:
        text += f" Draft {b.cost:g}."
    if j is not None:
        text += f" Frozen reference {j:g}."
    if a.cost is None:
        text += " " + (revision.get("failure") or "Incomplete") + "."
    else:
        text += f" Finish {a.cost:g}."
        if b.cost is not None:
            revision["draft_gain"] = b.cost-a.cost
            text += f" Saved vs draft {b.cost-a.cost:+g}."
        if j is not None:
            revision["reference_gain"] = j-a.cost
            text += f" Saved vs reference {j-a.cost:+g}."
    if a.cost is not None and b.cost is not None:
        change = revision.get("verified_change")
        if not change or ("resource_text" not in change and
                          (change.get("changed_orders") or change.get("timing_only"))):
            # Pre-change archives and freely revised suffixes have complete clocks too.
            def clocks(case):
                return (c + w for _, _, c, w in case.steps.values())
            change = revision_change(system, b.actions, clocks(b), a.actions, clocks(a))
            revision["verified_change"] = change
        text += _span_text(a, b, span)
        if change.get("resource_text"):
            text += " " + change["resource_text"]
    return _reference("revision", a, sha, text, rival=b, **span, **revision)


def measured_reference(a, b, sha, selection):
    """Selection is a stored measurement, never a new action recommendation."""
    row = dict(selection)
    kind, text = row.pop("kind"), row.pop("text")
    facts = row.get("facts")
    if facts:
        x, y = facts["arm"], facts["other"]
        row.update(stop=x["stop"], rival_stop=y["stop"], origin=facts["state"],
                   endpoint=facts.get("join_state"), terminal=bool(facts["terminal"]),
                   elapsed=x["join"]-x["arrival"], previous=y["join"]-y["arrival"])
        text += (f". Interval {row['elapsed']:g} vs {row['previous']:g}."
                 f" Starts T{x['action']} vs T{y['action']}.")
        # Include all recorded measurements, without translating the old
        # resource-policy guards into instructions or imputing missing values.
        for effect in facts.get("effects", ()):
            if effect["guard"] == "READY_WAITER":
                label = f"T{effect['waiter']} start delay"
            elif effect["guard"] == "ACTIVE_WORK":
                label = f"p{effect['output']} overlap with p{effect['holder']}"
            else:
                continue
            values = [f"{v:g}" if v is not None else "unknown"
                      for v in (effect.get("observed"), effect.get("compared"))]
            text += f" {label} {values[0]} vs {values[1]}."
    if row.get("terminal"):
        text += " Endpoint at finish only."
    if kind == "completion/deadlock":
        row["marking"] = list(map(int, a.steps[row["cut"]][0]))
        row["source_state"] = _state(a, row["cut"])
        row["rival_state"] = _state(b, row["rival_cut"])
        if row["source_state"] == row["rival_state"]:
            row["origin"] = row["source_state"]
    if a.cost is not None and b.cost is not None:
        u, v = a.steps[row["cut"]][2], b.steps[row["rival_cut"]][2]
        row.update(arrival=u, rival_arrival=v, remaining=a.cost-u, rival_remaining=b.cost-v)
        text += f" Whole remaining {a.cost-u:g} vs {b.cost-v:g}."
    return _reference(kind, a, sha, text, rival=b, **row)
