"""Read-only evidence between waves. No simulator calls, ranking or route targets."""
from __future__ import annotations

from dataclasses import dataclass
from math import isclose, isfinite
import numpy as np

from rss.core.siphon import siphon_guard


def stratified_choices(probabilities, n, rng):
    """Randomly assign one independent uniform per stratum to exchangeable groups.

    The screen order is already randomly permuted once for all groups. Keep the
    same order in the inverse CDF. Each group's marginal remains the model law.
    """
    p = np.asarray(probabilities, dtype=np.float64)
    if (n < 1 or p.ndim != 1 or not len(p) or not np.all(np.isfinite(p))
            or (p < 0).any() or not isclose(float(p.sum()), 1., abs_tol=1e-5)):
        raise ValueError("invalid wave choice distribution")
    cdf = np.cumsum(p / p.sum())
    cdf[-1] = 1.
    order = rng.permutation(n)
    uniforms = np.minimum((np.arange(n) + rng.random(n)) / n, np.nextafter(1., 0.))
    return [dict(choice=int(np.searchsorted(cdf, uniforms[s], side="right")),
                 stratum=int(s), u=float(uniforms[s])) for s in order]


def _list(values, letter="p"):
    return ",".join(f"{letter}{p}" for p in values) or "-"


def _state_facts(net, m, clocks):
    """Distinguish processing from already ready job inputs lacking resources."""
    work, blocked = [], []
    for p in net.job_places:
        n = int(m[p])
        if n and net.op_time[p] > 0 and np.any(clocks[p, :n] > 0):
            work.append(int(p))
    for t in range(net.n_t):
        jobs = [p for p in net.job_places if net.minus[p, t]]
        if not jobs or any(m[p] < net.minus[p, t] for p in jobs):
            continue
        # Same oldest tracked input as the PN clock, including multi-token arcs.
        if any(net.op_time[p] > 0 and
               (int(m[p]) > clocks.shape[1] or
                np.any(clocks[p, int(m[p]-net.minus[p, t]):int(m[p])] > 0))
               for p in jobs):
            continue
        missing = [int(p) for p in net.resource_places if m[p] < net.minus[p, t]]
        if missing:
            blocked.append(f"T{t} needs " + _list(missing))
    return tuple(work), tuple(blocked)


@dataclass(frozen=True)
class Event:
    index: int
    at: float
    until: float
    marking: tuple
    action: int
    taken: tuple
    released: tuple
    processing: tuple
    blocked: tuple
    # Intervals of concurrent tracked processing within this clock advance.
    overlap: tuple


@dataclass(frozen=True)
class WaveEvidence:
    draw: str
    J: float | None
    start: int
    begin: float
    end: float
    occupancy: dict
    free: dict
    routes: dict
    certificate: int | None
    empty: tuple
    events: tuple
    deadlock: bool

    def summary(self, compact=False):
        outcome = f"J={self.J:g}" if self.J is not None else (
            "deadlock" if self.deadlock else "incomplete")
        scope = f"steps {self.start+1}-{self.start+len(self.events)}" if self.events else "no observations"
        route = " ".join(f"T{k}x{v}" for k, v in self.routes.items()) or "fixed"
        occ = " ".join(f"p{k}={v:g}" for k, v in self.occupancy.items())
        failure = f", unreachable by step {self.certificate}" if self.certificate else ""
        result = f"{self.draw} {outcome}{failure}, {scope} t={self.begin:g}-{self.end:g}, routes {route}"
        if compact:
            return result
        parallel = sum(b-a for e in self.events for a,b,_ in e.overlap)
        return f"{result}, occupied capacity-time {occ or '-'}, concurrent processing time {parallel:g}"

    def at(self, marking, residual, clock, compact=False):
        """Time-indexed observation only. No assumed state match or inherited actions."""
        text = self.summary(compact)
        if self.certificate:
            text += f". Empty siphon {_list(self.empty)}"
        if not self.events:
            return text
        # Use physical time, never an estimated progress match. At equal clocks
        # report the next positive interval after the zero-duration dispatches.
        j = next((i for i,e in enumerate(self.events) if e.until > clock), len(self.events)-1)
        e = self.events[j]
        scope = "same clock window" if self.begin <= clock < self.end else "outside observed time, boundary only"
        diff = " ".join(f"p{p}={e.marking[p]}/{int(marking[p])}" for p in self.occupancy
                        if int(marking[p]) != e.marking[p])
        r = np.asarray(residual, dtype=float).reshape(len(marking), -1)
        live = [p for p in e.processing if int(marking[p]) and np.any(r[p,:int(marking[p])] > 0)]
        text += (f". {scope} [{e.at:g},{e.until:g}), free then/now {diff or 'same'}, "
                 f"processing at {e.at:g} {_list(e.processing)}, ready inputs blocked "
                 f"{', '.join(e.blocked) or 'none'}. Of those processing places, active now {_list(live)}")
        if not compact:
            window = self.events[max(0,j-1):j+2]
            changes = " | ".join(f"t={s.until:g} T{s.action} acquire {_list(s.taken)} release {_list(s.released)}"
                                 for s in window)
            overlap = " ".join(f"[{a:g},{b:g}) {_list(ps)}" for a,b,ps in e.overlap)
            text += f". Measured events {changes}. Concurrent windows {overlap or 'none'}"
        return text

    def ledger(self):
        return dict(draw_id=self.draw, J=self.J, start=self.start, begin=self.begin, end=self.end,
                    occupancy=self.occupancy, free=self.free, routes=self.routes, deadlock=self.deadlock,
                    certificate=self.certificate, empty=self.empty,
                    parallel_time=sum(b-a for e in self.events for a,b,_ in e.overlap))


def observe(net, row, initial_residual=None):
    """Build time intervals from the existing verification witness or failed suffix.

    No clock or timer is reconstructed for an unobserved failed prefix. Its
    marking alone is known from the executed labels and suffices for proof.
    """
    system = row["system"]
    actions = row["actual"]
    w = row.get("witness")
    complete = bool(row.get("exact") and row.get("replay_ok") and row.get("J") is not None and w is not None)
    cost = float(row["J"]) if complete else None
    events = []
    clock = 0.
    start = 0
    steps = []
    if complete:
        data = w if isinstance(w, dict) else vars(w)
        if not (len(actions) == len(data["g"]) == len(data["states"]) == len(data["rs"])):
            raise ValueError("wave witness length mismatch")
        m = net.start
        timers = (initial_residual if initial_residual is not None else
                  (np.zeros_like(data["rs"][0]) if actions else ()))
        for t, g, after, residual in zip(actions, data["g"], data["states"], data["rs"]):
            steps.append((int(t), m, timers, float(g)))
            m, timers = after, residual
    else:
        failed = system.get("failed_steps") or []
        start = len(actions)-len(failed)
        if start < 0 or any(actions[start+k] != s["action"] for k,s in enumerate(failed)):
            raise ValueError("failed suffix is not the executed wave prefix")
        clock = float(failed[0]["clock"]) if failed else float((system.get("failure_end") or {}).get("clock",0.))
        for s in failed:
            steps.append((int(s["action"]), s["marking"], s["residual"], float(s["clock"])+float(s["delta"])))
    begin = clock
    guard = siphon_guard(net)
    empty, certificate = (), None
    m = np.asarray(net.start, dtype=np.int64)
    resources = tuple(map(int, net.resource_places))
    occupancy = dict.fromkeys(resources, 0.)
    free = occupancy.copy()
    routes = {int(t): 0 for p in net.job_places if np.count_nonzero(net.minus[p]) > 1
              for t in np.flatnonzero(net.minus[p])}
    for i,t in enumerate(actions[:start]):
        m = m + net.plus[:,t] - net.minus[:,t]
        if not certificate:
            empty = guard.certificate(m)
            if empty:
                certificate = i+1
    for k,(t, marking, residual, until) in enumerate(steps, start):
        if not np.array_equal(m, marking) or not isfinite(until) or until < clock:
            raise ValueError("wave witness clock or marking mismatch")
        if t in routes:
            routes[t] += 1
        timers = np.asarray(residual, dtype=float).reshape(len(m),-1)
        work, blocked = _state_facts(net, m, timers)
        parallel = []
        active = [(int(p),float(v)) for p in work for v in timers[p,:int(m[p])] if v>0]
        left = clock
        for end in sorted({min(clock+v, until) for p,v in active}):
            places = tuple(p for p,v in active if clock+v>left)
            if end>left and len(places)>1:
                parallel.append((left,end,places))
            left = end
        for p in resources:
            free[p] += int(m[p]) * (until-clock)
            occupancy[p] += int(net.start[p]-m[p]) * (until-clock)
        events.append(Event(k+1, clock, until, tuple(map(int,m)), t,
                            tuple(p for p in resources for _ in range(int(net.minus[p,t]))),
                            tuple(p for p in resources for _ in range(int(net.plus[p,t]))),
                            work, blocked, tuple(parallel)))
        m = m + net.plus[:,t] - net.minus[:,t]
        if not certificate:
            empty = guard.certificate(m)
            if empty:
                certificate = k+1
        clock = until
    if complete and (certificate or not isclose(clock, cost, abs_tol=1e-6) or not np.array_equal(m,net.goal)):
        raise ValueError("verified wave completion contradicts marking, clock or siphon")
    return WaveEvidence(row["draw_id"], cost, start, begin, clock, occupancy, free, routes,
                        certificate, empty, tuple(events), bool(system.get("physical_deadlock")))
