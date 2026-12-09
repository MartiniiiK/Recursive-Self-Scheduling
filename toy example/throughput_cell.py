"""Timed execution and job identities for the fixture-cell interruption experiment."""
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from cell import CAP, PHASES, instance


@dataclass
class Cell:
    name: str
    places: dict
    holds: dict
    edges: list
    lots: dict
    scenario: str

    @classmethod
    def build(cls, shifted, copies, legacy=False, scenario="fixture"):
        phase = PHASES[int(shifted)]
        target, places, holds, _, edges, _ = instance(phase, scenario)
        base = instance(PHASES[0], scenario)[0]
        lots = {f: n * copies + target[f] - n for f, n in base.items()}
        if legacy:
            # A valve already fine-boring holds F and K until entering inspection.
            # Only this in-flight valve can take this tail in the actual marking.
            lots["V"] -= 1
            lots["L"] = 1
            for p, res, dwell in [("L_in", "", 0), ("L_bore", "FK", 7),
                                  ("L_inspect", "I", places["V4_0"][1]), ("L_out", "", 0)]:
                places[p] = (0, dwell, 0)
                holds[p] = res
            edges.extend([("L_in", "L_bore"), ("L_bore", "L_inspect"), ("L_inspect", "L_out")])
        for family, n in lots.items():
            places[family+"_in"] = (n, 0, 0)
            places[family+"_out"] = (0, 0, n)
        return cls(phase, places, holds, edges, lots, scenario)

    def write(self, folder):
        names = list(self.places)
        rows = np.zeros((len(self.edges), len(names)), dtype=int)
        for t, (p, q) in enumerate(self.edges):
            rows[t, names.index(p)] = -1
            rows[t, names.index(q)] = 1
            for resource in CAP:
                rows[t, names.index(resource)] = int(resource in self.holds[p]) - int(resource in self.holds[q])
        np.savetxt(folder / (self.name+"_init.txt"), np.array(list(self.places.values())).T, fmt="%d")
        np.savetxt(folder / (self.name+"_matrix.txt"), rows, fmt="%d")

    def marking(self, jobs):
        free = CAP.copy()
        for place, ids in jobs.items():
            for resource in self.holds.get(place, ""):
                free[resource] -= len(ids)
        m = np.array([free[p] if p in free else len(jobs.get(p, [])) for p in self.places], dtype=np.int32)
        if (m < 0).any():
            raise ValueError("Resource over-allocation")
        return m


class Execution:
    def __init__(self, cell, pn):
        self.cell, self.pn = cell, pn
        self.m, self.r = pn.get_initial_state()
        self.now = 0
        self.jobs = defaultdict(deque)
        self.entered = {}
        for family, count in cell.lots.items():
            self.add(family, 1, count)
        self.log = []
        self.completions = []

    def add(self, family, first, count):
        for number in range(first, first + count):
            job = f"{family}{number:03d}"
            self.jobs[family+"_in"].append(job)
            self.entered[job] = self.now

    def advance(self, action, boundary=None):
        if not self.pn.get_enabled_transitions(self.m)[action]:
            raise ValueError(f"Disabled action {action} at {self.now}")
        m, r, dt = self.pn.step(self.m, self.r, action)
        if boundary is not None and self.now + dt >= boundary:
            return False  # Event precedes all dispatches tied at its timestamp.
        self.now += int(dt)
        self.m, self.r = m, r
        src, dst = self.cell.edges[action]
        job = self.jobs[src].popleft()
        self.jobs[dst].append(job)
        self.entered[job] = self.now
        if not np.array_equal(m, self.cell.marking(self.jobs)):
            raise RuntimeError("Job ledger disagrees with the timed PN")
        self.log.append(dict(time=self.now, phase=self.cell.name, transition=int(action),
                             job=job, src=src, dst=dst))
        if dst.endswith("_out"):
            self.completions.append(dict(job=job, time=self.now))
        return True

    def interrupt(self, when, copies, folder, load_pn):
        elapsed = when - self.now
        if elapsed < 0:
            raise ValueError("Event already passed")
        self.now = when
        remaining = np.maximum(self.r - elapsed, 0)
        old = self.cell
        legacy = bool(self.jobs["V3_0"])
        new = Cell.build(True, copies, legacy, old.scenario)
        if legacy:
            self.jobs["L_bore"] = self.jobs.pop("V3_0")
        arrivals = new.lots["V"] + new.lots.get("L", 0) - old.lots["V"]
        first = old.lots["V"] + 1
        self.add("V", first, arrivals)
        new.write(folder)
        pn = load_pn(new.name)
        _, r = pn.get_initial_state()
        for i, p in enumerate(old.places):
            dst = "L_bore" if legacy and p == "V3_0" else p
            r[list(new.places).index(dst)] = remaining[i]
        m = new.marking(self.jobs)
        if not np.array_equal(m[:len(CAP)], self.m[:len(CAP)]):
            raise RuntimeError("Intervention changed outstanding resource reservations")
        np.savez(folder / (new.name+"_state.npz"), marking=m, remaining=r)
        self.cell, self.pn = new, load_pn(new.name)
        self.m, self.r = self.pn.get_initial_state()
        return dict(time=when, inserted=[f"V{i:03d}" for i in range(first, first+arrivals)],
                    legacy_job=list(self.jobs["L_bore"]), jobs_at_event={p:list(q) for p,q in self.jobs.items() if q},
                    remaining_by_place={p:float(self.r[i].max()) for i,p in enumerate(new.places) if self.r[i].any()})
