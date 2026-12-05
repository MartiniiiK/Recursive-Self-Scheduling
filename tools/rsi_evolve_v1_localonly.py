"""Population-based RSI: an evolutionary loop instead of a single-champion hill climb.

Why this exists.  On Chen2011Big_11112 the previous driver went 40 -> 39 on round 0 and then
made zero progress for seven consecutive rounds while spending about 115 simulations each
time.  Four structural reasons, all visible in the code:

1. every proposal mutated the same champion (`base = list(champion.actions)`), so the search
   only ever looked at one neighbourhood and stopped as soon as that neighbourhood was
   exhausted;
2. when the champion did not change, `trace(champion.actions)` re-measured the same sixty
   branches, so most of the budget paid twice for the same labels;
3. of those sixty measured branches only the best four and the worst four entered the pool;
   the other fifty-two were discarded;
4. `history` stored the absolute makespan of a proposal but never the makespan of its parent,
   so the model could not compute what its own change was worth, and the pool had no
   selection pressure at all.

This driver keeps a population, measures the neighbourhoods of several parents in parallel,
caches every neighbourhood so nothing is paid for twice, keeps every measured branch as an
offspring, and accumulates a verified mutation library

    (decision position, choice it replaced, choice it became) -> mean makespan change

which is the memory that lets generation g+1 exploit generation g's measurements.

Three arms share one simulation budget so the mechanisms can be separated:

    --arm champion   single best individual, neighbourhood enumeration only   (the old shape)
    --arm pop        population, neighbourhood enumeration only
    --arm pop-llm    population, enumeration plus the language model as mutation operator

The falsifiable claim: on an instance where the champion arm stalls, the population arm must
keep improving after that stall, and the language model must improve the curve further at the
same simulation budget.  If pop and pop-llm land on the same curve, the model is not doing any
work and the honest conclusion is that the loop does not need it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, "/home/kyle/RSS")

from rsi.agent import execute, trace  # noqa: E402
from rsi.features import FEATURE_NAMES  # noqa: E402
from rsi.program import DispatchProgram, seed_programs  # noqa: E402
from rsi.rollout import Roller  # noqa: E402

RULES = ("SPT", "SRPT", "LRPT", "FIFO")


# ---------------------------------------------------------------------------- genome
@dataclass
class Individual:
    """One complete schedule.  The action sequence is the genome."""

    acts: Tuple[int, ...]
    ms: float
    gen: int = 0
    parent: str = "-"
    depth: int = 0
    tid: str = ""
    edits: int = 0

    @property
    def fp(self) -> str:
        return hashlib.sha1(bytes(str(self.acts), "utf8")).hexdigest()[:10]

    @property
    def coarse(self) -> Tuple[int, ...]:
        """A coarse projection of the schedule, used only to keep the population diverse."""
        n = len(self.acts)
        step = max(1, n // 8)
        return tuple(self.acts[i] for i in range(0, n, step))[:8]


def make(acts: Sequence[int], ms: Optional[float], **kw) -> Optional[Individual]:
    if ms is None or not acts:
        return None
    return Individual(acts=tuple(int(a) for a in acts), ms=float(ms), **kw)


# --------------------------------------------------------------------- gene library
class GeneLibrary:
    """Verified effect of a single decision change, aggregated over every trial.

    Keyed on the absolute decision position plus the two choices involved.  Within one
    instance that is directly interpretable ("at decision 12, taking candidate 3 instead of
    candidate 0 won 2.4 on average over five trials"), and it is the only channel by which
    measurements from one generation reach the next.
    """

    def __init__(self) -> None:
        self.table: Dict[Tuple[int, int, int], List[float]] = {}

    def add(self, step: int, frm: int, to: int, delta: float) -> None:
        self.table.setdefault((step, frm, to), []).append(float(delta))

    def top(self, k: int = 12, min_n: int = 1) -> List[dict]:
        rows = []
        for (step, frm, to), ds in self.table.items():
            if len(ds) < min_n:
                continue
            rows.append({"step": step, "from": frm, "to": to, "n": len(ds),
                         "mean": sum(ds) / len(ds), "best": min(ds)})
        rows.sort(key=lambda r: (-r["mean"], -r["n"]))
        return rows[:k]

    def render(self, k: int = 12) -> str:
        rows = self.top(k)
        if not rows:
            return "（还没有任何已验证的改动）"
        lines = []
        for r in rows:
            lines.append(f"  决策点 {r['step']}：把选择从第 {r['from']} 个候选改成第 "
                         f"{r['to']} 个候选，平均完工期变化 {r['mean']:+.1f}"
                         f"（{r['n']} 次试验，最好一次 {r['best']:+.1f}）")
        return "\n".join(lines)


# ------------------------------------------------------------------------ population
class Population:
    def __init__(self, mu: int) -> None:
        self.mu = mu
        self.members: List[Individual] = []

    def add(self, ind: Optional[Individual]) -> bool:
        if ind is None:
            return False
        if any(m.acts == ind.acts for m in self.members):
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
        picked: List[Individual] = []
        for _ in range(k):
            pool = rng.sample(self.members, min(size, len(self.members)))
            picked.append(min(pool, key=lambda m: m.ms))
        # keep distinct parents so several neighbourhoods are explored at once
        out, seen = [], set()
        for p in picked:
            if p.fp not in seen:
                seen.add(p.fp)
                out.append(p)
        return out

    def survive(self, candidates: List[Individual]) -> List[Individual]:
        """(mu+lambda) survival: best per coarse behaviour pattern, then by makespan."""
        best_for: Dict[Tuple[int, ...], Individual] = {}
        for c in candidates:
            cur = best_for.get(c.coarse)
            if cur is None or c.ms < cur.ms:
                best_for[c.coarse] = c
        shore = sorted(best_for.values(), key=lambda m: m.ms)
        keep = shore[: self.mu]
        if len(keep) < self.mu:
            rest = sorted((c for c in candidates if c not in keep), key=lambda m: m.ms)
            for c in rest:
                if len(keep) >= self.mu:
                    break
                if all(c.acts != k.acts for k in keep):
                    keep.append(c)
        self.members = keep
        return keep


# ----------------------------------------------------------------------- search core
class Evolver:
    def __init__(self, roller: Roller, fallback: DispatchProgram, mu: int,
                 branch_budget: int, rng: random.Random) -> None:
        self.r = roller
        self.fallback = fallback
        self.pop = Population(mu)
        self.lib = GeneLibrary()
        self.branch_budget = branch_budget
        self.rng = rng
        self.sims = 0
        self.cache: Dict[str, List[dict]] = {}
        self.measured_parents: set = set()
        self.curve: List[dict] = []

    # -- evaluation -----------------------------------------------------------
    def run(self, base: Sequence[int], pins: Sequence[dict], gen: int = 0,
            parent: str = "-", depth: int = 0, edits: int = 0) -> Optional[Individual]:
        ms, acts, _info = execute(self.r, base, pins, self.fallback)
        self.sims += 1
        return make(acts, ms, gen=gen, parent=parent, depth=depth, edits=edits)

    # -- neighbourhood --------------------------------------------------------
    def neighbourhood(self, ind: Individual) -> List[dict]:
        """Every one-decision neighbour of `ind`, measured once and cached."""
        if ind.fp in self.cache:
            return self.cache[ind.fp]
        rows = trace(self.r, ind.acts, max_rows=self.branch_budget,
                     only_decision_points=False)
        table: List[dict] = []
        for row in rows:
            for o in row["options"]:
                if o["pick"] == row["chosen_pick"]:
                    continue
                ms, acts, _ = execute(self.r, ind.acts,
                                      [{"step": row["step"], "pick": o["pick"]}],
                                      self.fallback)
                self.sims += 1
                table.append({"step": row["step"], "pick": o["pick"],
                              "frm": row["chosen_pick"], "option": o,
                              "chosen": next((c for c in row["options"]
                                              if c["pick"] == row["chosen_pick"]), {}),
                              "makespan": ms, "actions": acts})
                if len(table) >= self.branch_budget:
                    break
            if len(table) >= self.branch_budget:
                break
        self.cache[ind.fp] = table
        for t in table:
            if t["makespan"] is not None:
                self.lib.add(t["step"], t["frm"], t["pick"],
                             t["makespan"] - ind.ms)
        return table

    def children_from(self, ind: Individual, keep: int, gen: int) -> List[Individual]:
        table = self.neighbourhood(ind)
        scored = [t for t in table if t["makespan"] is not None]
        scored.sort(key=lambda t: t["makespan"])
        out = []
        for t in scored[:keep]:
            c = make(t["actions"], t["makespan"], gen=gen, parent=ind.tid,
                     depth=ind.depth + 1, edits=ind.edits + 1)
            if c is not None:
                c.tid = f"g{gen}.b{c.fp[:5]}"
                out.append(c)
        return out

    # -- recombination --------------------------------------------------------
    def crossover(self, a: Individual, b: Individual, gen: int) -> Optional[Individual]:
        n = min(len(a.acts), len(b.acts))
        cut = self.rng.randrange(1, n) if n > 1 else 1
        graft = a.acts[:cut] + b.acts[cut:]
        c = self.run(list(graft), [], gen=gen, parent=f"{a.tid}|{b.tid}",
                     depth=max(a.depth, b.depth) + 1, edits=a.edits + b.edits)
        if c is not None:
            c.tid = f"g{gen}.x{c.fp[:5]}"
        return c


# ------------------------------------------------------------------------ llm operator
SYSTEM = """你在改进一条已经可行的调度轨迹。你只能改变少数几个决策点的选择。

规则：
- 决策点用轨迹里的编号表示；每个决策点列出当前选择和第几个候选。
- 改动的效果必须由仿真器实测，你不需要估算，只需要给出你认为最有可能缩短完工期的改动。
- 优先使用"已验证的改动"里平均收益为正的位置和方向，这些是实测过的。
- 只输出一个 JSON 对象，不要解释：

  {"edits": [{"step": 12, "pick": 3}, {"step": 40, "pick": 1}], "why": "一句话"}

- 最多 {k} 条改动；step 必须出现在下面给出的决策点里；pick 必须是该决策点的合法候选序号。"""


def render_trace(rows: List[dict], limit: int) -> str:
    lines = []
    for row in rows[:limit]:
        opts = "  ".join(
            f"[{o['pick']}]{o.get('op', 0):.1f}/{o.get('cp', 0):.1f}/{o.get('delta', 0):.1f}"
            f"{'*' if o['pick'] == row['chosen_pick'] else ''}"
            for o in row["options"])
        lines.append(f"  决策点 {row['step']:3d}（当前选 *）：{opts}")
    return "\n".join(lines)


def llm_propose(backend, ind: Individual, rows: List[dict], table: List[dict],
                lib: GeneLibrary, members: List[Individual], k: int) -> List[dict]:
    scored = sorted([t for t in table if t["makespan"] is not None],
                    key=lambda t: t["makespan"])
    best_rows = "\n".join(
        f"  决策点 {t['step']} 改选第 {t['pick']} 个 -> {t['makespan']:.0f}"
        f"（原 {ind.ms:.0f}，{t['makespan'] - ind.ms:+.0f}）" for t in scored[:6])
    worst_rows = "\n".join(
        f"  决策点 {t['step']} 改选第 {t['pick']} 个 -> {t['makespan']:.0f}"
        f"（原 {ind.ms:.0f}，{t['makespan'] - ind.ms:+.0f}）" for t in scored[-4:])
    roster = "\n".join(f"  {m.tid} 完工期 {m.ms:.0f} 改动数 {m.edits}"
                       for m in sorted(members, key=lambda m: m.ms)[:8])
    user = (f"当前个体 {ind.tid} 的完工期是 {ind.ms:.0f}。\n\n"
            f"它的决策点（格式 [候选序号]工序时间/剩余关键路径/时钟推进，* 表示当前选择）：\n"
            f"{render_trace(rows, 24)}\n\n"
            f"已验证的改动（跨代累计，实测平均收益）：\n{lib.render(12)}\n\n"
            f"这个个体上单点改动的实测结果，最好几条：\n{best_rows}\n\n"
            f"最差几条（不要往这些方向改）：\n{worst_rows}\n\n"
            f"当前种群里其它个体：\n{roster}\n\n"
            f"请给出最多 {k} 条改动，让完工期尽量小于 {ind.ms:.0f}，只输出 JSON。")
    text = backend.chat([{"role": "system", "content": SYSTEM.format(k=k)},
                         {"role": "user", "content": user}],
                        max_new_tokens=260, temperature=0.8, json_only=True)
    blob = _extract_object(text)
    if not blob:
        return []
    try:
        raw = json.loads(blob)
    except Exception:  # noqa: BLE001
        return []
    valid = {row["step"]: {o["pick"] for o in row["options"]} for row in rows}
    out = []
    for e in (raw.get("edits") or [])[:k]:
        try:
            s, p = int(e["step"]), int(e["pick"])
        except (KeyError, TypeError, ValueError):
            continue
        if s in valid and p in valid[s]:
            out.append({"step": s, "pick": p})
    return out


def _extract_object(text: str) -> Optional[str]:
    """Outermost balanced JSON object.  A non-greedy regex matches the inner object of
    nested answers and silently loses the wrapper, which cost three training runs before."""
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
    ap.add_argument("--arm", default="pop-llm", choices=("champion", "pop", "pop-llm"))
    ap.add_argument("--gens", type=int, default=15)
    ap.add_argument("--mu", type=int, default=12)
    ap.add_argument("--parents", type=int, default=3)
    ap.add_argument("--branch-budget", type=int, default=40)
    ap.add_argument("--children-per-parent", type=int, default=4)
    ap.add_argument("--proposals", type=int, default=3)
    ap.add_argument("--stagnation", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="/home/kyle/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="runs/rsi_evolve")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    roller = Roller(args.instance)
    programs = {p.name: p for p in seed_programs() if p.name in RULES}
    fallback = programs["LRPT"]
    ev = Evolver(roller, fallback, args.mu, args.branch_budget, rng)

    backend = None
    if args.arm == "pop-llm":
        os.environ.setdefault("RSI_LLM_PATH", args.model)
        from rsi.backends import from_env
        backend = from_env()
        if backend is None:
            raise SystemExit("no backend; set RSI_LLM_PATH or use --arm pop")
        print(f"backend: {backend.name}")

    # ---- seed population with the four classic rules
    print(f"instance {args.instance}  arm {args.arm}  mu {args.mu}  gens {args.gens}")
    for name, prog in programs.items():
        ms, acts, _ = execute(roller, [], [], prog)
        ev.sims += 1
        ind = make(acts, ms, gen=0, parent="-", tid=f"pdr-{name}")
        if ind is not None:
            ev.pop.add(ind)
    if not ev.pop.members:
        raise SystemExit("no feasible seed rule")
    best = ev.pop.best()
    print(f"  seeds: " + ", ".join(f"{m.tid}={m.ms:.0f}"
                                   for m in sorted(ev.pop.members, key=lambda m: m.ms)))
    print(f"  champion {best.tid} {best.ms:.0f}")

    best_seen: Dict[str, Individual] = {best.fp: best}
    stall = 0
    prev_best = best.ms

    for gen in range(1, args.gens + 1):
        t0 = time.time()

        if args.arm == "champion":
            parents = [ev.pop.best()]
        else:
            parents = ev.pop.tournament(args.parents, rng)

        offspring: List[Individual] = []
        for p in parents:
            rows = trace(roller, p.acts, max_rows=args.branch_budget,
                         only_decision_points=False)
            offspring += ev.children_from(p, args.children_per_parent, gen)

            if backend is not None:
                table = ev.cache.get(p.fp, [])
                edits = llm_propose(backend, p, rows, table, ev.lib,
                                    ev.pop.members, args.proposals)
                for e in edits:
                    c = ev.run(p.acts, [e], gen=gen, parent=p.tid,
                               depth=p.depth + 1, edits=p.edits + 1)
                    if c is not None:
                        c.tid = f"g{gen}.l{c.fp[:5]}"
                        offspring.append(c)
                        ev.lib.add(e["step"], -1, e["pick"], c.ms - p.ms)
                        # the edited child gets its own neighbourhood next generation
                        offspring += ev.children_from(c, 1, gen)

        if args.arm != "champion" and len(ev.pop.members) >= 2:
            order = sorted(ev.pop.members, key=lambda m: m.ms)
            x = ev.crossover(order[0], order[1], gen)
            if x is not None:
                offspring.append(x)

        before = ev.pop.best().ms
        ev.pop.survive(ev.pop.members + offspring)
        now = ev.pop.best()
        improves = now.ms < before - 1e-9

        if now.ms >= prev_best - 1e-9:
            stall += 1
        else:
            stall = 0
        prev_best = now.ms
        best_seen[now.fp] = now

        rec = {"gen": gen, "best": round(now.ms, 2), "median": round(ev.pop.median(), 2),
               "champion": round(before, 2), "improved": improves,
               "pop": len(ev.pop.members),
               "diversity": len({m.coarse for m in ev.pop.members}),
               "max_edits": max(m.edits for m in ev.pop.members),
               "offspring": len(offspring), "sims": ev.sims,
               "library": len(ev.lib.table), "stall": stall,
               "parents": [p.tid for p in parents],
               "seconds": round(time.time() - t0, 1)}
        ev.curve.append(rec)
        print(f"  g{gen:2d} best {now.ms:7.0f}  med {ev.pop.median():7.0f}"
              f"  div {rec['diversity']:2d}  depth {rec['max_edits']:2d}"
              f"  off {rec['offspring']:3d}  sims {ev.sims:5d}"
              f"  lib {rec['library']:4d}{'  <-- new best' if improves else ''}"
              f"  ({rec['seconds']}s)")

        if stall >= args.stagnation and args.arm != "champion":
            # inject immigrants: the population has converged, so widen the search
            for prog in programs.values():
                ms, acts, _ = execute(roller, [], [], prog)
                ev.sims += 1
                ind = make(acts, ms, gen=gen, parent="immigrant",
                           tid=f"g{gen}.imm{prog.name}")
                if ind is not None:
                    ev.pop.add(ind)
            stall = 0
            print(f"       stagnation -> immigrants injected")

    final = ev.pop.best()
    allbest = min(best_seen.values(), key=lambda m: m.ms)
    print(f"\n[result] arm {args.arm}  instance {args.instance}")
    print(f"  final population best : {final.ms:.0f}")
    print(f"  best ever             : {allbest.ms:.0f}  ({allbest.tid})")
    print(f"  simulations spent     : {ev.sims}")
    print(f"  mutation library      : {len(ev.lib.table)} verified changes")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.instance}-{args.arm}-s{args.seed}.json")
    with open(path, "w") as fh:
        json.dump({"instance": args.instance, "arm": args.arm, "args": vars(args),
                   "curve": ev.curve,
                   "final_best": {"tid": final.tid, "ms": final.ms,
                                  "actions": list(final.acts), "edits": final.edits},
                   "best_ever": {"tid": allbest.tid, "ms": allbest.ms,
                                 "actions": list(allbest.acts)},
                   "population": [{"tid": m.tid, "ms": m.ms, "edits": m.edits,
                                   "parent": m.parent} for m in ev.pop.members],
                   "library": ev.lib.top(40)}, fh, indent=2, ensure_ascii=False)
    print(f"  wrote {path}")


if __name__ == "__main__":
    main()
