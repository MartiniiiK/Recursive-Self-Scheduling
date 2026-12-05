"""Population-based RSI over a two-channel genome: rule weights *and* pinned decisions.

## Why the previous loop could not evolve

On Chen2011Big_11112 the old driver went 40 -> 39 on round 0 and then made zero progress for
seven consecutive rounds while spending about 115 simulations each time.  Four structural
reasons:

1. every proposal mutated the same champion, so only one neighbourhood was ever searched;
2. when the champion did not change, the same sixty branches were re-measured, so most of the
   budget paid twice for the same labels;
3. of those sixty measured branches only the best four and worst four entered the pool;
4. `history` stored the absolute makespan of a proposal but never its parent's, so the model
   could not tell what its own change was worth.

Fixing those four is necessary but not sufficient.  The measurement below says why.

From the best schedule the old loop could reach (39), with the exact optimum known to be 36:

    single-decision pins        104 measured    best 39    cannot reach 36
    rule switch after step k    all k, 4 rules  best 40    cannot reach 36
    one weight coordinate       284 measured    best 36    reaches it: SPT, t_delta = -3

A weight coordinate is a *coordinated* gene: changing it alters many decisions at once.  A
pinned decision is a *local* gene: it alters exactly one.  The old genome was an action
sequence with pinned steps, so its heritable variation could not express the move that
matters, and the one channel that could express it -- the weights -- was only ever sampled
at random instead of being inherited and mutated.  That, not population size, is why no
evolution happened.

## The genome here

    genome = (weights over the eleven decision-time features, pinned decisions)

Both parts are heritable and each has a mutation operator:

    set_weight(feature, value)   coordinated, one of eleven coordinates
    pin(step, pick)              local, one decision
    crossover                    weights of A with the pins of B

and a verified mutation library accumulates the measured effect of every trial, split by
channel, so generation g+1 can exploit generation g's measurements:

    (feature, value)            -> mean makespan change
    (step, choice, new choice)   -> mean makespan change

## Arms, sharing one simulation budget

    --arm champion   single best individual, both mutation channels   (the old shape)
    --arm pop        population, both channels, no language model
    --arm pop-llm    population plus the language model as a mutation proposer

Falsifiable claim: on an instance where the champion arm stalls, the population arm keeps
descending, and the language model lowers the curve further at the same budget.  If pop and
pop-llm coincide, the model is doing no work and the loop does not need it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, "/home/kyle/RSS")

from rsi.agent import execute, trace  # noqa: E402
from rsi.features import FEATURE_NAMES  # noqa: E402
from rsi.program import DispatchProgram, seed_programs  # noqa: E402
from rsi.rollout import Roller  # noqa: E402

RULES = ("SPT", "SRPT", "LRPT", "FIFO")
FREE = tuple(f for f in FEATURE_NAMES if f != "b_nn")
GRID = (-3.0, -2.0, -1.5, -1.0, -0.6, -0.3, 0.0, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0)


def anchor_weights() -> Dict[str, Dict[str, float]]:
    out = {}
    for p in seed_programs():
        if p.name in RULES:
            out[p.name] = {k: float(v) for k, v in p.weights.items()}
    return out


ANCHORS = anchor_weights()


# ---------------------------------------------------------------------------- genome
@dataclass(frozen=True)
class Genome:
    """Heritable state: rule weights plus pinned decisions."""

    weights: Tuple[Tuple[str, float], ...] = ()
    pins: Tuple[Tuple[int, int], ...] = ()

    def wdict(self) -> Dict[str, float]:
        return {k: v for k, v in self.weights}

    def program(self) -> DispatchProgram:
        return DispatchProgram(weights=self.wdict(), name="genome").project()

    def with_weight(self, feat: str, val: float) -> "Genome":
        w = self.wdict()
        if abs(val) < 1e-9:
            w.pop(feat, None)
        else:
            w[feat] = float(val)
        return Genome(weights=tuple(sorted(w.items())), pins=self.pins)

    def with_pin(self, step: int, pick: int) -> "Genome":
        p = dict(self.pins)
        p[int(step)] = int(pick)
        return Genome(weights=self.weights, pins=tuple(sorted(p.items())))

    def name(self) -> str:
        for r, w in ANCHORS.items():
            if not self.pins and self.wdict() == w:
                return r
        bits = ",".join(f"{k}={v:g}" for k, v in self.weights) or "flat"
        return bits + (f"+{len(self.pins)}pin" if self.pins else "")


@dataclass
class Individual:
    g: Genome
    acts: Tuple[int, ...] = ()
    ms: float = float("inf")
    gen: int = 0
    parent: str = "-"
    depth: int = 0
    tid: str = ""
    origin: str = ""

    @property
    def fp(self) -> str:
        return hashlib.sha1(bytes(str(self.acts), "utf8")).hexdigest()[:10]

    @property
    def coarse(self) -> Tuple[int, ...]:
        n = len(self.acts)
        step = max(1, n // 8)
        return tuple(self.acts[i] for i in range(0, n, step))[:8]


# --------------------------------------------------------------------- gene library
class GeneLibrary:
    """Measured effect of every mutation tried, split by mutation channel."""

    def __init__(self) -> None:
        self.weight: Dict[Tuple[str, float], List[float]] = {}
        self.pin: Dict[Tuple[int, int, int], List[float]] = {}

    def add_weight(self, feat: str, val: float, delta: float) -> None:
        self.weight.setdefault((feat, round(float(val), 1)), []).append(float(delta))

    def add_pin(self, step: int, frm: int, to: int, delta: float) -> None:
        self.pin.setdefault((int(step), int(frm), int(to)), []).append(float(delta))

    @staticmethod
    def _rows(tab: Dict, min_n: int) -> List[dict]:
        rows = []
        for key, ds in tab.items():
            if len(ds) < min_n:
                continue
            rows.append({"key": list(key), "n": len(ds),
                         "mean": sum(ds) / len(ds), "best": min(ds), "worst": max(ds)})
        return rows

    def best_weight(self, k: int = 5, min_n: int = 1) -> List[dict]:
        """Most negative mean first.  delta = new makespan - old makespan, so negative is
        an improvement; sorting the other way round surfaces the disasters."""
        rows = [r for r in self._rows(self.weight, min_n) if r["mean"] < 0]
        rows.sort(key=lambda r: (r["mean"], -r["n"]))
        return rows[:k]

    def worst_weight(self, k: int = 4, min_n: int = 1) -> List[dict]:
        rows = [r for r in self._rows(self.weight, min_n) if r["mean"] > 0]
        rows.sort(key=lambda r: (-r["mean"], -r["n"]))
        return rows[:k]

    def best_pin(self, k: int = 4, min_n: int = 1) -> List[dict]:
        rows = [r for r in self._rows(self.pin, min_n) if r["mean"] < 0]
        rows.sort(key=lambda r: (r["mean"], -r["n"]))
        return rows[:k]

    def worst_pin(self, k: int = 4, min_n: int = 1) -> List[dict]:
        rows = [r for r in self._rows(self.pin, min_n) if r["mean"] > 0]
        rows.sort(key=lambda r: (-r["mean"], -r["n"]))
        return rows[:k]

    def render(self) -> str:
        """Both polarities, with the sign convention stated.

        The effect of a mutation is recorded as ``new makespan - old makespan``, so a
        negative number is an improvement.  Sorting these entries descending and showing
        the head, which is what an earlier version did, hands the reader the eight most
        harmful mutations under the heading "verified changes", and the model copied them:
        every bundle in one twelve-generation run was a disaster taken straight from that
        list.  The two polarities are now separated and labelled.
        """
        out = ["  （数值 = 应用该改动后完工期的变化；负数是缩短，正数是延长）"]
        good = self.best_weight(5)
        if good:
            out.append("  有效的权重改动：")
            for r in good:
                f, v = r["key"]
                out.append(f"    {f} = {v:g}：{r['mean']:+.1f}（{r['n']} 次，"
                           f"最好 {r['best']:+.1f}）")
        good = self.best_pin(4)
        if good:
            out.append("  有效的钉死改动：")
            for r in good:
                s, a, b = r["key"]
                src = "某处" if a < 0 else f"第{a}个"
                out.append(f"    决策点 {s}：{src}→第{b}个：{r['mean']:+.1f}"
                           f"（{r['n']} 次，最好 {r['best']:+.1f}）")
        bad = self.worst_weight(4)
        if bad:
            out.append("  已确认有害的方向（不要重复）：")
            for r in bad:
                f, v = r["key"]
                out.append(f"    {f} = {v:g}：{r['mean']:+.1f}（{r['n']} 次）")
        bad = self.worst_pin(3)
        if bad:
            for r in bad:
                s, a, b = r["key"]
                src = "某处" if a < 0 else f"第{a}个"
                out.append(f"    决策点 {s}：{src}→第{b}个：{r['mean']:+.1f}（{r['n']} 次）")
        return "\n".join(out)

    def __len__(self) -> int:
        return len(self.weight) + len(self.pin)


class DecisionStats:
    """Where in the schedule does changing one decision actually move the makespan?

    For every decision position we keep the makespan obtained when that position took each
    alternative that has been tried.  The spread across alternatives is the leverage of the
    position: a position where every alternative yields the same makespan is not worth a
    simulation, while a position whose alternatives differ by forty units is where the
    remaining gain lives.  The flat decision trace does not carry this, which leaves the
    reader unable to tell an important decision from an irrelevant one.
    """

    def __init__(self) -> None:
        self.at: Dict[int, Dict[int, float]] = {}

    def add(self, step: int, pick: int, ms: float) -> None:
        d = self.at.setdefault(int(step), {})
        cur = d.get(int(pick))
        if cur is None or ms < cur:
            d[int(pick)] = float(ms)

    def leverage(self, k: int = 8, min_n: int = 2) -> List[dict]:
        rows = []
        for step, d in self.at.items():
            if len(d) < min_n:
                continue
            vals = list(d.values())
            best_pick = min(d.items(), key=lambda kv: kv[1])[0]
            rows.append({"step": step, "n": len(vals), "lo": min(vals),
                         "hi": max(vals), "spread": max(vals) - min(vals),
                         "best_pick": best_pick, "tried": dict(sorted(d.items()))})
        rows.sort(key=lambda r: -r["spread"])
        return rows[:k]


class ContrastPool:
    """Two trajectories that agree up to one decision and differ there.

    The makespan difference of such a pair is the causal effect of that single decision,
    because everything before it is identical.  This is strictly stronger evidence than two
    unrelated makespans, and it is the format in which a mutation decision becomes
    answerable.
    """

    def __init__(self, cap: int = 260) -> None:
        self.cap = cap
        self.items: List[Tuple[Tuple[int, ...], float]] = []

    def add(self, ind: Individual) -> None:
        self.items.append((ind.acts, ind.ms))
        if len(self.items) > self.cap:
            self.items = self.items[-self.cap:]

    def pairs(self, k: int = 6, min_prefix: int = 3) -> List[dict]:
        out = []
        n = len(self.items)
        for i in range(n):
            a, ma = self.items[i]
            for j in range(i + 1, n):
                b, mb = self.items[j]
                if abs(ma - mb) < 1e-9:
                    continue
                m = min(len(a), len(b))
                p = 0
                while p < m and a[p] == b[p]:
                    p += 1
                if p < min_prefix or p >= m:
                    continue
                out.append({"prefix": p, "a_pick": a[p], "b_pick": b[p],
                            "ma": ma, "mb": mb, "gap": abs(ma - mb)})
        out.sort(key=lambda r: (-r["gap"], -r["prefix"]))
        seen, keep = set(), []
        for r in out:
            key = (r["prefix"] // 3, r["a_pick"], r["b_pick"])
            if key in seen:
                continue
            seen.add(key)
            keep.append(r)
            if len(keep) >= k:
                break
        return keep


class FailureArchive:
    """Regressions, kept as learning material only.

    A regressed trajectory is never allowed to become the candidate solution.  It is kept
    because a repeated failure is information: it says which direction has already been
    ruled out, which is exactly what stops the loop from spending the next generation
    rediscovering the same mistake.
    """

    def __init__(self, cap: int = 400) -> None:
        self.cap = cap
        self.by_mutation: Dict[str, List[float]] = {}

    def add(self, mutation: str, delta: float) -> None:
        if delta <= 1e-9:
            return
        self.by_mutation.setdefault(mutation, []).append(float(delta))
        if len(self.by_mutation) > self.cap:
            drop = sorted(self.by_mutation, key=lambda m: -len(self.by_mutation[m]))[:50]
            for m in drop:
                self.by_mutation.pop(m, None)

    def render(self, k: int = 6) -> str:
        agg = [(m, len(ds), sum(ds) / len(ds), max(ds))
               for m, ds in self.by_mutation.items() if ds]
        if not agg:
            return "（还没有记录到倒退的改动）"
        agg.sort(key=lambda t: -(t[1] * t[2]))
        return "\n".join(f"  {m}：试了 {n} 次全部变差，平均 {mean:+.1f}，最差 {worst:+.1f}"
                         for m, n, mean, worst in agg[:k])

    def __len__(self) -> int:
        return sum(len(v) for v in self.by_mutation.values())


# ------------------------------------------------------------------------ population
class Population:
    def __init__(self, mu: int) -> None:
        self.mu = mu
        self.members: List[Individual] = []

    def add(self, ind: Optional[Individual]) -> bool:
        if ind is None:
            return False
        if any(m.g == ind.g or m.acts == ind.acts for m in self.members):
            return False
        self.members.append(ind)
        return True

    def best(self) -> Optional[Individual]:
        return min(self.members, key=lambda m: m.ms) if self.members else None

    def median(self) -> float:
        if not self.members:
            return float("inf")
        xs = sorted(m.ms for m in self.members)
        return xs[len(xs) // 2]

    def tournament(self, k: int, rng: random.Random, size: int = 3) -> List[Individual]:
        picked, seen = [], set()
        for _ in range(k):
            pool = rng.sample(self.members, min(size, len(self.members)))
            p = min(pool, key=lambda m: m.ms)
            if p.fp not in seen:
                seen.add(p.fp)
                picked.append(p)
        return picked

    def survive(self, cands: List[Individual],
                elite: Optional[Individual] = None) -> List[Individual]:
        """(mu+lambda) survival, with the best-ever solution pinned into slot zero.

        The elite is not a candidate: it can only be displaced by something strictly better.
        That is what makes the reported solution monotone even when a generation produces
        nothing but regressions, which are kept as evidence elsewhere instead.
        """
        best_for: Dict[Tuple[int, ...], Individual] = {}
        for c in cands:
            cur = best_for.get(c.coarse)
            if cur is None or c.ms < cur.ms:
                best_for[c.coarse] = c
        keep = sorted(best_for.values(), key=lambda m: m.ms)[: self.mu]
        if elite is not None:
            keep = [elite] + [m for m in keep if m.g != elite.g]
            keep = keep[: self.mu]
        if len(keep) < self.mu:
            keys = {k.g for k in keep}
            for c in sorted(cands, key=lambda m: m.ms):
                if len(keep) >= self.mu:
                    break
                if c.g not in keys:
                    keep.append(c)
                    keys.add(c.g)
        self.members = keep
        return keep


# ----------------------------------------------------------------------- search core
class Evolver:
    def __init__(self, roller: Roller, mu: int, rng: random.Random,
                 weight_coords: int, pin_budget: int) -> None:
        self.r = roller
        self.pop = Population(mu)
        self.lib = GeneLibrary()
        self.rng = rng
        self.weight_coords = weight_coords
        self.pin_budget = pin_budget
        self.sims = 0
        self.cache: Dict[str, List[Individual]] = {}
        self.curve: List[dict] = []
        self.best_ever: Optional[Individual] = None
        self.stats = DecisionStats()
        self.contrasts = ContrastPool()
        self.failures = FailureArchive()
        self.ptable: Dict[str, List[dict]] = {}

    def evaluate(self, g: Genome, gen: int = 0, parent: str = "-", depth: int = 0,
                 origin: str = "") -> Optional[Individual]:
        pins = [{"step": s, "pick": p} for s, p in g.pins]
        ms, acts, _ = execute(self.r, [], pins, g.program())
        self.sims += 1
        if ms is None or not acts:
            return None
        tag = hashlib.sha1(bytes(repr((g.weights, g.pins)), "utf8")).hexdigest()[:5]
        ind = Individual(g=g, acts=tuple(int(a) for a in acts), ms=float(ms), gen=gen,
                         parent=parent, depth=depth, origin=origin,
                         tid=f"g{gen}.{tag}")
        # the solution is the best thing ever measured, and only a strict improvement
        # replaces it; everything else exists solely as information
        if self.best_ever is None or ind.ms < self.best_ever.ms - 1e-9:
            self.best_ever = ind
        self.contrasts.add(ind)
        return ind

    def neighbourhood(self, ind: Individual) -> List[Individual]:
        """Both mutation channels around one individual.

        Every measurement is stored twice: as an offspring, and in a per-parent table.  The
        table matters because a makespan observed after changing decision k is only
        comparable to another makespan from the *same* parent; pooling observations across
        different parents and calling the difference causal is how an earlier version of
        this prompt fed the reader misleading numbers.
        """
        coords = list(FREE)
        self.rng.shuffle(coords)
        coords = coords[: self.weight_coords]
        key = f"{ind.fp}|{','.join(coords)}"
        if key in self.cache:
            return self.cache[key]
        out: List[Individual] = []
        tbl: List[dict] = []

        # channel 1: coordinated moves, one weight coordinate at a time
        for feat in coords:
            cur = ind.g.wdict().get(feat)
            for v in GRID:
                if cur is not None and abs(v - cur) < 1e-9:
                    continue
                c = self.evaluate(ind.g.with_weight(feat, v), ind.gen + 1, ind.tid,
                                  ind.depth + 1, f"w:{feat}={v:g}")
                if c is not None:
                    self.lib.add_weight(feat, v, c.ms - ind.ms)
                    tbl.append({"kind": "weight", "feat": feat, "val": v, "ms": c.ms})
                    out.append(c)

        # channel 2: local moves, one pinned decision at a time
        rows = trace(self.r, ind.acts, max_rows=self.pin_budget,
                     only_decision_points=False)
        n = 0
        for row in rows:
            for o in row["options"]:
                if o["pick"] == row["chosen_pick"]:
                    continue
                c = self.evaluate(ind.g.with_pin(row["step"], o["pick"]), ind.gen + 1,
                                  ind.tid, ind.depth + 1,
                                  f"p:{row['step']}->{o['pick']}")
                n += 1
                if c is not None:
                    self.lib.add_pin(row["step"], row["chosen_pick"], o["pick"],
                                     c.ms - ind.ms)
                    tbl.append({"kind": "pin", "step": row["step"], "frm": row["chosen_pick"],
                                "pick": o["pick"], "ms": c.ms})
                    self.failures.add(f"决策点 {row['step']} 改选第 {o['pick']} 个候选",
                                      c.ms - ind.ms)
                    out.append(c)
                if n >= self.pin_budget:
                    break
            if n >= self.pin_budget:
                break
        self.cache[key] = out
        self.ptable.setdefault(ind.fp, []).extend(tbl)
        return out

    def best_children(self, ind: Individual, k: int) -> List[Individual]:
        return sorted(self.neighbourhood(ind), key=lambda c: c.ms)[:k]

    def crossover(self, a: Individual, b: Individual, gen: int) -> Optional[Individual]:
        """One parent donates the coordinated gene, the other donates the local ones."""
        g = Genome(weights=a.g.weights, pins=b.g.pins)
        return self.evaluate(g, gen, f"{a.tid}|{b.tid}", max(a.depth, b.depth) + 1,
                             "crossover")


# ------------------------------------------------------------------------ llm operator

def render_trace(rows: List[dict], limit: int) -> str:
    lines = []
    for row in rows[:limit]:
        opts = "  ".join(
            f"[{o['pick']}]{o.get('op', 0):.1f}/{o.get('cp', 0):.1f}/{o.get('delta', 0):.1f}"
            f"{'*' if o['pick'] == row['chosen_pick'] else ''}"
            for o in row["options"])
        lines.append(f"  决策点 {row['step']:3d}（* 为当前选择）：{opts}")
    return "\n".join(lines)


def render_parent_local(tbl: List[dict], parent_ms: float, k: int = 6) -> str:
    """Causally valid evidence: every number below was measured from the same parent.

    Mixing makespans observed from different parents and presenting their difference as the
    effect of one decision is invalid, because the two runs differ in everything before that
    decision as well.  Only comparisons that share a parent are used here.
    """
    if not tbl:
        return "（还没有对这个个体做过单点实测）"
    pins = sorted((t for t in tbl if t["kind"] == "pin"), key=lambda t: t["ms"])
    wts = sorted((t for t in tbl if t["kind"] == "weight"), key=lambda t: t["ms"])
    lines = []
    if pins:
        lines.append("  钉死类改动（在同一个基础上只改一个决策点）：")
        for t in pins[:k]:
            lines.append(f"    决策点 {t['step']} 从第 {t['frm']} 个改选第 {t['pick']} 个"
                         f" -> {t['ms']:.0f}（{t['ms'] - parent_ms:+.0f}）")
        if len(pins) > k + 2:
            lines.append("    其中最差的：" + "；".join(
                f"决策点 {t['step']} 改选第 {t['pick']} 个 {t['ms']:.0f}"
                for t in pins[-3:]))
    if wts:
        lines.append("  权重类改动（改一个坐标会同时移动很多决策）：")
        for t in wts[:k]:
            lines.append(f"    {t['feat']} = {t['val']:g} -> {t['ms']:.0f}"
                         f"（{t['ms'] - parent_ms:+.0f}）")
    n_better = sum(1 for t in tbl if t["ms"] < parent_ms - 1e-9)
    lines.append(f"  这个个体上一共测了 {len(tbl)} 个单点改动，其中 {n_better} 个严格变好。")
    if n_better == 0:
        lines.append("  注意：没有任何单点改动能让它变好，所以这次必须一次改多处。")
    return "\n".join(lines)


def render_leverage(tbl: List[dict], parent_ms: float, k: int = 6) -> str:
    """Which decision points, changed *from this parent*, move the makespan the most.

    Only neighbours of one parent are compared, so every number below is a valid causal
    contrast: two runs that differ in exactly one decision.  A decision point whose
    alternatives all give the same makespan is not worth more simulations; one whose
    alternatives span forty units is where the remaining gain is.  Mixing measurements from
    different parents and calling the difference a per-decision effect is invalid, which is
    why this is computed per parent rather than from one global table.
    """
    if not tbl:
        return "（还没有对这个个体做过单点实测）"
    by_step: Dict[int, List[dict]] = {}
    for t in tbl:
        if t["kind"] != "pin":
            continue
        by_step.setdefault(int(t["step"]), []).append(t)
    rows = []
    for step, ts in by_step.items():
        mss = [parent_ms] + [t["ms"] for t in ts]
        best = min(ts, key=lambda t: t["ms"])
        rows.append((max(mss) - min(mss), step, best, len(ts)))
    rows.sort(key=lambda r: -r[0])
    out = []
    for spread, step, best, n in rows[:k]:
        verdict = "好于当前" if best["ms"] < parent_ms - 1e-9 else "都不如当前"
        out.append(f"  决策点 {step}（试了 {n} 个替代）：跨度 {spread:.0f}，"
                   f"最好的替代是第 {best['pick']} 个 → {best['ms']:.0f}（{verdict}）")
    live = sum(1 for r in rows if r[0] > 1e-9)
    out.append(f"  共实测了 {len(rows)} 个决策点的替代，其中 {live} 个会改变完工期。")
    return "\n".join(out)


def render_contrasts(pairs: List[dict]) -> str:
    if not pairs:
        return "（还没有只差一个决策的对照轨迹）"
    lines = []
    for p in pairs:
        better, worse = (p["a_pick"], p["b_pick"]) if p["ma"] <= p["mb"] \
            else (p["b_pick"], p["a_pick"])
        lo, hi = min(p["ma"], p["mb"]), max(p["ma"], p["mb"])
        lines.append(f"  前 {p['prefix']} 个决策相同，第 {p['prefix']} 个决策点："
                     f"选第 {better} 个得 {lo:.0f}，选第 {worse} 个得 {hi:.0f}"
                     f"（差 {hi - lo:.0f}）")
    return "\n".join(lines)


SYSTEM = """你在改进一个调度规则，目标是把总完工期压得更低。规则由两部分组成：

1. 一组权重，每个权重作用在一个决策期特征上；权重越大，该特征在打分时越重。
2. 若干"钉死"的决策点，指定某个决策点必须选第几个候选。

每条改动只有两种写法：

  {{"kind": "weight", "feature": "<特征名>", "value": <数值>}}
  {{"kind": "pin", "step": <决策点编号>, "pick": <候选序号>}}

重要：你可以把多条改动放进同一个提案里，它们会被**同时**应用。单点改动往往已经试穷了，
这时必须给出协调的多点改动。

只有严格缩短完工期的提案才会成为新的解。变差的提案不会被丢掉，会被记成"这个方向有害"的
证据供后续参考，但它绝不会成为当前的解。所以你可以大胆尝试，同时认真利用反面证据避免
重复已知的坏方向。

判断依据怎么用：
- "本个体的单点实测"是这个个体上的真实因果结果，最可靠；如果它说没有任何单点改动能变好，
  你必须给出多点组合。
- "对比对"是两条只差一个决策的轨迹，差值是那个决策的因果效果。
- "跨代先验"是跨个体平均出来的，方向可信但数值不可照抄。
- "倒退记录"列出已经确认有害的方向。

只输出一个 JSON 对象，不要解释：

  {{"proposals": [{{"edits": [{{"kind": "weight", "feature": "t_delta", "value": -3.0}},
                            {{"kind": "pin", "step": 12, "pick": 2}}],
                  "why": "一句话"}}]}}"""


def llm_propose(backend, ev, ind: Individual, rows: List[dict], max_props: int,
                max_edits: int, evidence: str = "organized") -> List[List[dict]]:
    """Ask for mutation *bundles*.

    ``evidence="organized"`` carries the four measured views (parent-local trials, per-parent
    leverage, verified priors of both polarities, regression record).  ``evidence="flat"``
    carries only the trajectory and the current solution, which is the control: it isolates
    what the information organisation contributes at an equal simulation budget.
    """
    solution = ev.best_ever or ind
    tbl = ev.ptable.get(ind.fp, [])
    roster = "\n".join(f"  {m.tid} 完工期 {m.ms:.0f} 规则 {m.g.name()} 钉死 {len(m.g.pins)}"
                       for m in sorted(ev.pop.members, key=lambda m: m.ms)[:6])
    head = (f"当前解（上一次严格改进后的结果，只会被严格更好的结果取代）：完工期 "
            f"{solution.ms:.0f}，规则 {solution.g.name()}，"
            f"钉死 {dict(solution.g.pins) or '无'}\n"
            f"这次要改的个体：{ind.tid}，完工期 {ind.ms:.0f}，规则 {ind.g.name()}，"
            f"钉死 {dict(ind.g.pins) or '无'}\n\n")
    tail = (f"【个体的决策点】格式 [候选序号]工序时间/剩余关键路径/时钟推进，* 为当前选择：\n"
            f"{render_trace(rows, 16)}\n\n")
    ask = (f"可用特征名：{', '.join(FREE)}\n"
           f"请给出最多 {max_props} 个提案，每个提案最多 {max_edits} 条改动，"
           f"目标是把完工期压到 {solution.ms:.0f} 以下。只输出 JSON。")
    if evidence == "flat":
        user = head + tail + ask
    else:
        user = (head
                + f"【本个体的单点实测】\n{render_parent_local(tbl, ind.ms)}\n\n"
                + f"【改动杠杆】按跨度排序，跨度大的位置才是剩余收益所在：\n"
                + f"{render_leverage(tbl, ind.ms)}\n\n"
                + f"【对比对】\n{render_contrasts(ev.contrasts.pairs(5))}\n\n"
                + f"【跨代先验】正反两面，均为实测均值：\n{ev.lib.render()}\n\n"
                + f"【倒退记录】已确认有害的方向：\n{ev.failures.render(4)}\n\n"
                + tail
                + f"【种群里其它个体】\n{roster}\n\n" + ask)
    text = backend.chat([{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user}],
                        max_new_tokens=420, temperature=0.8, json_only=True)
    return parse_proposals(text, rows, max_props, max_edits)


def _clean_edit(e: dict, valid: Dict[int, set]) -> Optional[dict]:
    kind = str(e.get("kind", "")).lower()
    if kind == "weight":
        f = str(e.get("feature", ""))
        try:
            v = float(e.get("value"))
        except (TypeError, ValueError):
            return None
        if f in FREE and -3.0 <= v <= 3.0:
            return {"kind": "weight", "feature": f, "value": v}
        return None
    if kind == "pin":
        try:
            s_, p_ = int(e["step"]), int(e["pick"])
        except (KeyError, TypeError, ValueError):
            return None
        if s_ in valid and p_ in valid[s_]:
            return {"kind": "pin", "step": s_, "pick": p_}
    return None


def parse_proposals(text: str, rows: List[dict], max_props: int,
                    max_edits: int) -> List[List[dict]]:
    """Accepts `{"proposals":[{"edits":[...]}]}`, `{"proposals":[[...]]}` and a bare
    `{"edits":[...]}`, so a model that ignores the wrapper still contributes a bundle."""
    blob = extract_object(text)
    if not blob:
        return []
    try:
        raw = json.loads(blob)
    except Exception:  # noqa: BLE001
        return []
    valid = {row["step"]: {o["pick"] for o in row["options"]} for row in rows}
    raw_props = raw.get("proposals")
    if not raw_props:
        raw_props = [raw] if raw.get("edits") else []
    out: List[List[dict]] = []
    for prop in raw_props[:max_props]:
        edits = prop.get("edits") if isinstance(prop, dict) else prop
        if not isinstance(edits, list):
            continue
        clean = [c for c in (_clean_edit(e, valid) for e in edits[:max_edits]
                             if isinstance(e, dict)) if c]
        if clean:
            out.append(clean)
    return out


def extract_object(text: str) -> Optional[str]:
    """Outermost balanced JSON object.  A non-greedy regex matches the inner object of a
    nested answer and silently drops the wrapper, which cost three training runs before."""
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


# ------------------------------------------------------------------------------ driver
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="Chen2011Big_11112")
    ap.add_argument("--arm", default="pop", choices=("champion", "pop"))
    ap.add_argument("--llm", action="store_true",
                    help="let the language model propose mutations; runs as a separate arm")
    ap.add_argument("--rules", default="",
                    help="comma separated extra classic rules to seed, e.g. LRPT,SPT")
    ap.add_argument("--gens", type=int, default=12)
    ap.add_argument("--mu", type=int, default=10)
    ap.add_argument("--parents", type=int, default=3)
    ap.add_argument("--weight-coords", type=int, default=4,
                    help="weight coordinates enumerated per parent per generation")
    ap.add_argument("--pin-budget", type=int, default=30,
                    help="pinned-decision neighbours measured per parent per generation")
    ap.add_argument("--children-per-parent", type=int, default=4)
    ap.add_argument("--proposals", type=int, default=3,
                    help="mutation bundles requested per parent")
    ap.add_argument("--edits-per-proposal", type=int, default=3,
                    help="edits inside one bundle, applied together")
    ap.add_argument("--stagnation", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="/home/kyle/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="runs/rsi_evolve")
    ap.add_argument("--tag", default="", help="suffix for the result file")
    ap.add_argument("--budget", type=int, default=0,
                    help="stop once this many simulations have been spent (0 = by generations)")
    ap.add_argument("--evidence", default="organized", choices=("organized", "flat"),
                    help="what measured information the prompt carries")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    roller = Roller(args.instance)
    ev = Evolver(roller, args.mu, rng, args.weight_coords, args.pin_budget)

    backend = None
    if args.llm:
        os.environ.setdefault("RSI_LLM_PATH", args.model)
        from rsi.backends import from_env
        backend = from_env()
        if backend is None:
            raise SystemExit("no backend; set RSI_LLM_PATH or use --arm pop")
        print(f"backend: {backend.name}")

    print(f"instance {args.instance}  arm {args.arm}  mu {args.mu}  gens {args.gens}")
    for name, w in ANCHORS.items():
        ind = ev.evaluate(Genome(weights=tuple(sorted(w.items()))), 0, "-", 0, "seed")
        if ind is not None:
            ind.tid = f"pdr-{name}"
            ev.pop.add(ind)
    if not ev.pop.members:
        raise SystemExit("no feasible seed rule")
    print("  seeds: " + ", ".join(f"{m.tid}={m.ms:.0f}"
                                  for m in sorted(ev.pop.members, key=lambda m: m.ms)))
    best = ev.pop.best()
    print(f"  champion {best.tid} {best.ms:.0f}  rule {best.g.name()}")

    best_seen: List[Individual] = [best]
    stall, prev = 0, best.ms

    for gen in range(1, args.gens + 1):
        if args.budget and ev.sims >= args.budget:
            print(f"  budget {args.budget} reached after generation {gen - 1}")
            break
        t0 = time.time()
        solution_now = ev.best_ever
        parents = [ev.pop.best()] if args.arm == "champion" \
            else ev.pop.tournament(args.parents, rng)
        hits: List[bool] = []
        bundle_log: List[dict] = []

        offspring: List[Individual] = []
        for p in parents:
            offspring += ev.best_children(p, args.children_per_parent)
            if backend is not None:
                rows = trace(roller, p.acts, max_rows=args.pin_budget,
                             only_decision_points=False)
                for bundle in llm_propose(backend, ev, p, rows, args.proposals,
                                          args.edits_per_proposal, args.evidence):
                    g = p.g
                    for e in bundle:
                        g = (g.with_weight(e["feature"], e["value"])
                             if e["kind"] == "weight" else g.with_pin(e["step"], e["pick"]))
                    c = ev.evaluate(g, gen, p.tid, p.depth + len(bundle), "llm")
                    if c is None:
                        continue
                    c.tid = f"g{gen}.L{c.fp[:5]}"
                    delta = c.ms - p.ms
                    label = "+".join(
                        (f"{e['feature']}={e['value']:g}" if e["kind"] == "weight"
                         else f"钉死{e['step']}→{e['pick']}") for e in bundle)
                    for e in bundle:
                        if e["kind"] == "weight":
                            ev.lib.add_weight(e["feature"], e["value"], delta)
                        else:
                            ev.lib.add_pin(e["step"], -1, e["pick"], delta)
                    offspring.append(c)
                    hit = c.ms < solution_now.ms - 1e-9
                    hits.append(hit)
                    if not hit:
                        ev.failures.add(label, c.ms - solution_now.ms)
                    bundle_log.append({"edits": bundle, "ms": round(c.ms, 2),
                                       "delta": round(delta, 2), "hit": bool(hit)})
                    if hit or delta < 0:
                        offspring += ev.best_children(c, 1)

        if args.arm != "champion" and len(ev.pop.members) >= 2:
            order = sorted(ev.pop.members, key=lambda m: m.ms)
            x = ev.crossover(order[0], order[1], gen)
            if x is not None:
                offspring.append(x)

        before = ev.pop.best().ms
        ev.pop.survive(ev.pop.members + offspring, elite=ev.best_ever)
        now = ev.pop.best()
        # the reported solution is the best ever measured, never this generation's best
        solution = ev.best_ever
        improves = solution.ms < solution_now.ms - 1e-9
        round_best = min((c.ms for c in offspring), default=float("inf"))
        stall = 0 if improves else stall + 1
        prev = solution.ms
        best_seen.append(solution)

        rec = {"gen": gen, "solution": round(solution.ms, 2),
               "round_best": round(round_best, 2) if round_best < float("inf") else None,
               "median": round(ev.pop.median(), 2), "improved": improves,
               "kept_previous": not improves,
               "proposals": len(hits), "hits": int(sum(hits)),
               "bundles": bundle_log,
               "hit_rate": round(sum(hits) / len(hits), 3) if hits else None,
               "pop": len(ev.pop.members),
               "diversity": len({m.coarse for m in ev.pop.members}),
               "depth": max(m.depth for m in ev.pop.members),
               "pins": max(len(m.g.pins) for m in ev.pop.members),
               "offspring": len(offspring), "sims": ev.sims,
               "library": len(ev.lib), "failures": len(ev.failures), "stall": stall,
               "best_rule": solution.g.name(), "seconds": round(time.time() - t0, 1)}
        ev.curve.append(rec)
        hr = f"  hit {rec['hits']}/{rec['proposals']}" if hits else ""
        print(f"  g{gen:2d} solution {solution.ms:7.0f}  round-best {rec['round_best'] or 0:7.0f}"
              f"  med {ev.pop.median():7.0f}  div {rec['diversity']:2d}"
              f"  depth {rec['depth']:2d}  pins {rec['pins']:2d}{hr}"
              f"  sims {ev.sims:5d}  lib {rec['library']:4d}  fail {rec['failures']:3d}"
              f"{'  <-- improved' if improves else '  (kept previous solution)'}"
              f"  ({rec['seconds']}s)")

        if stall >= args.stagnation and args.arm != "champion":
            # the population has converged on one basin; widen it with fresh genomes
            for name, w in ANCHORS.items():
                ind = ev.evaluate(Genome(weights=tuple(sorted(w.items()))), gen,
                                  "immigrant", 0, "immigrant")
                if ind is not None:
                    ind.tid = f"g{gen}.imm{name}"
                    ev.pop.add(ind)
            for _ in range(4):
                ws = tuple(sorted((f, round(rng.gauss(0.0, 1.2), 1)) for f in
                                  rng.sample(list(FREE), 4)))
                ind = ev.evaluate(Genome(weights=ws), gen, "immigrant", 0, "immigrant")
                if ind is not None:
                    ind.tid = f"g{gen}.rnd{ind.fp[:4]}"
                    ev.pop.add(ind)
            stall = 0
            print("       stagnation -> immigrants injected")

    final = ev.pop.best()
    allbest = min(best_seen + ev.pop.members, key=lambda m: m.ms)
    print(f"\n[result] arm {args.arm}  instance {args.instance}")
    print(f"  final population best : {final.ms:.0f}  rule {final.g.name()}")
    print(f"  best ever             : {allbest.ms:.0f}  ({allbest.tid})")
    print(f"  simulations spent     : {ev.sims}")
    print(f"  mutation library      : {len(ev.lib)} verified changes")

    os.makedirs(args.out, exist_ok=True)
    tag = f"-{args.tag}" if args.tag else ""
    path = os.path.join(args.out,
                        f"{args.instance}-{args.arm}{tag}-s{args.seed}.json")
    with open(path, "w") as fh:
        json.dump({"instance": args.instance, "arm": args.arm, "args": vars(args),
                   "curve": ev.curve,
                   "best_ever": {"tid": allbest.tid, "ms": allbest.ms,
                                 "rule": allbest.g.name(),
                                 "weights": dict(allbest.g.weights),
                                 "pins": dict(allbest.g.pins),
                                 "actions": list(allbest.acts)},
                   "population": [{"tid": m.tid, "ms": m.ms, "rule": m.g.name(),
                                   "pins": dict(m.g.pins), "parent": m.parent,
                                   "origin": m.origin}
                                  for m in sorted(ev.pop.members, key=lambda m: m.ms)],
                   "library": {"useful_weight": ev.lib.best_weight(40),
                               "harmful_weight": ev.lib.worst_weight(40),
                               "useful_pin": ev.lib.best_pin(40),
                               "harmful_pin": ev.lib.worst_pin(40)}}, fh, indent=2,
                  ensure_ascii=False)
    print(f"  wrote {path}")


if __name__ == "__main__":
    main()
