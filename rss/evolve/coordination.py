"""Align executed PN continuations at physical states. All measurements use stored witnesses."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict

import numpy as np

from rss.intention.dispatch_experience import dispatch_state_key


EPS = 1e-9
# The predicates bind transition and place roles against the current PN.
POLICIES = {
    "READY_WAITER": ("ENABLE_START", "WAITER_UNAVAILABLE"),
    "ACTIVE_WORK": ("START_IN_PARALLEL", "NO_OVERLAP"),
}


def bindings(exp, marking, timers, actions):
    """Find realizations of each predicate without firing a simulator transition."""
    net = exp.net
    m = np.asarray(marking, dtype=int)
    r = np.asarray(timers, dtype=float).reshape(exp.shape)
    active = {int(p) for p in np.flatnonzero(np.any(r > EPS, axis=1) & (net.op_time > 0))}
    legal = set(map(int, np.flatnonzero(net.enabled(m))))
    ready_starts = {
        t
        for t in legal
        if exp.takes[t]
        and exp._wait(t, m, r) <= EPS
        and any(net.op_time[p] > 0 for p in exp.job_output[t])
    }
    result = []
    for t in sorted(legal.intersection(actions)):
        if exp._wait(t, m, r) > EPS:
            continue
        busy = active.difference(exp.job_input[t]).difference(exp.job_output[t])
        timed = [p for p in exp.job_output[t] if net.op_time[p] > 0 and m[p] < exp.shape[1]]
        if busy and timed and exp.takes[t]:
            result.append(
                dict(
                    guard="ACTIVE_WORK",
                    first=int(t),
                    place=int(exp.takes[t][0]),
                    waiter=int(t),
                    holder=int(min(busy)),
                    output=int(timed[0]),
                )
            )
        if not exp.releases[t] or not exp.job_input[t]:
            continue
        after = m + net.plus[:, t] - net.minus[:, t]
        for w in map(int, np.flatnonzero(net.enabled(after))):
            if (
                w in legal
                or not exp.job_input[w]
                or not any(net.op_time[p] > 0 for p in exp.job_output[w])
            ):
                continue
            # The waiting tokens must already exist, independent of this holder.
            if any(m[p] - net.minus[p, t] < net.minus[p, w] for p in exp.job_input[w]):
                continue
            if exp._wait(w, m, r) > EPS:
                continue
            for p in exp.releases[t]:
                if m[p] < net.minus[p, w] <= after[p]:
                    result.append(
                        dict(
                            guard="READY_WAITER",
                            first=int(t),
                            place=int(p),
                            waiter=w,
                            holder=int(exp.job_input[t][0]),
                        )
                    )
    for e in result:
        t = e["first"]
        after = m + net.plus[:, t] - net.minus[:, t]
        lost = legal.difference(map(int, np.flatnonzero(net.enabled(after)))).difference([t])
        e["lost_ready_start"] = any(
            after[p] < net.minus[p, w] for w in lost & ready_starts for p in exp.takes[w]
        )
        e["conditions"] = []
        if active:
            e["conditions"].append("WORK_IN_PROGRESS")
        if ready_starts.difference([t]):
            e["conditions"].append("OTHER_START_READY")
        # Capacity available to the waiter after release, or to the starter before acquisition.
        place, waiter = e["place"], e["waiter"]
        free = after[place] if e["guard"] == "READY_WAITER" else m[place]
        if free == net.minus[place, waiter]:
            e["conditions"].append("LAST_REQUIRED_SLOT")
    return result


def clause_keys(binding):
    for condition in ["", *binding["conditions"]]:
        for abort in (POLICIES[binding["guard"]][1], "READY_START_LOST"):
            if abort == "READY_START_LOST" and binding["lost_ready_start"]:
                continue
            yield (binding["guard"], condition, abort)


class Path:
    def __init__(self, exp, draw, w, start):
        self.draw, self.w, self.start = draw, w, start
        self.actions = list(map(int, w.actions))
        self.clock = [0.0, *map(float, w.g)]
        self.mark = [exp.net.start, *w.states]
        self.timers = [exp.initial_residual, *w.rs]
        self.keys = [dispatch_state_key(m, r) for m, r in zip(self.mark, self.timers)]
        self.indices = defaultdict(list)
        for k, key in enumerate(self.keys):
            self.indices[key].append(k)
        self.roles = {}
        self.work, self.overlap = [0.0], [0.0]
        for k, dt in enumerate(np.diff(self.clock)):
            r = np.asarray(self.timers[k]).reshape(exp.shape)[exp.net.op_time > 0]
            work = float(np.minimum(np.maximum(r, 0.0), dt).sum())
            busy = min(float(r.max(initial=0)), dt)
            self.work.append(self.work[-1] + work)
            self.overlap.append(self.overlap[-1] + work - busy)

    def arm(self, exp, start, stop):
        if start not in self.roles:
            self.roles[start] = bindings(
                exp, self.mark[start], self.timers[start], [self.actions[start]]
            )
        return dict(
            draw=self.draw,
            cut=start,
            stop=stop,
            action=self.actions[start],
            arrival=self.clock[start],
            join=self.clock[stop],
            remaining=self.clock[-1] - self.clock[start],
            work=self.work[stop] - self.work[start],
            overlap=self.overlap[stop] - self.overlap[start],
        )


def intervals(a, b, i, j, visited=None):
    """Yield disjoint divergent intervals up to their first ordered rejoin (or completion)."""
    end_a, end_b = len(a.actions), len(b.actions)
    while i < end_a and j < end_b:
        if visited is not None:
            if (i, j) in visited:
                break
            visited.add((i, j))
        if a.actions[i] == b.actions[j] and a.keys[i + 1] == b.keys[j + 1]:
            i, j = i + 1, j + 1
            continue
        for x in range(i + 1, end_a + 1):
            indices = b.indices.get(a.keys[x], ())
            pos = bisect_right(indices, j)
            if pos < len(indices):
                y = indices[pos]
                break
        else:
            x, y = end_a, end_b
        yield i, j, x, y
        i, j = x, y


def _effect(exp, binding, a, i, x, b, j, y):
    if binding["guard"] == "ACTIVE_WORK":
        p, h = binding["output"], binding["holder"]
        # Only the original busy token's remaining processing window counts.
        # A later job on the same place cannot create evidence for this overlap.
        deadline = float(np.asarray(a.timers[i]).reshape(exp.shape)[h].max())
        duration = float(exp.net.op_time[p])

        def overlap(path, start, stop):
            try:
                k = path.actions.index(binding["first"], start, stop)
            except ValueError:
                return None
            elapsed = path.clock[k + 1] - path.clock[start]
            horizon = min(deadline, path.clock[stop] - path.clock[start])
            return min(duration, max(0.0, horizon - elapsed))

        return overlap(a, i, x), overlap(b, j, y)
    waiter = binding["waiter"]
    try:
        ka = a.actions.index(waiter, i + 1, x)
        kb = b.actions.index(waiter, j, y)
    except ValueError:
        return None, None
    # The capacity unlocked by the holder must survive until the waiter starts.
    resource = binding["place"]
    if any(
        a.mark[k][resource] < exp.net.minus[resource, waiter] or not exp.net.enabled(a.mark[k])[waiter]
        for k in range(i + 1, ka + 1)
    ):
        return None, None
    return a.clock[ka + 1] - a.clock[i], b.clock[kb + 1] - b.clock[j]


def measure(exp, a, b, i, j, visited=None):
    for i, j, x, y in intervals(a, b, i, j, visited):
        left, right = a.arm(exp, i, x), b.arm(exp, j, y)
        lead = right["join"] - right["arrival"] - (left["join"] - left["arrival"])
        # Reconverging at equal elapsed time erases this entire permutation.
        if abs(lead) <= EPS:
            continue
        terminal = x == len(a.actions) or y == len(b.actions)
        route = Counter(a.actions[i:x]) != Counter(b.actions[j:y])
        for path, rival, s, z, u, v, arm, other, gain in (
            (a, b, i, x, j, y, left, right, lead),
            (b, a, j, y, i, x, right, left, -lead),
        ):
            effects = []
            for binding in path.roles[s]:
                own, baseline = _effect(exp, binding, path, s, z, rival, u, v)
                effect = None
                if own is not None and baseline is not None:
                    effect = baseline - own if binding["guard"] == "READY_WAITER" else own - baseline
                effects.append(dict(binding, effect=effect, observed=own, compared=baseline))
            yield dict(
                state=path.keys[s],
                join_state=path.keys[z] if path.keys[z] == rival.keys[v] else None,
                arm=arm,
                other=other,
                lead=gain,
                finish=other["remaining"] - arm["remaining"],
                terminal=terminal,
                route=route,
                effects=effects,
            )
