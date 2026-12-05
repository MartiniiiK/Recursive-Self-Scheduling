"""Trajectory-centric RSI: the Agent proposes schedules, the simulator labels them.

The unit of knowledge here is a **labelled trajectory**, not a rule:

    (instance, action sequence, makespan)

Seed labels come from classic dispatching rules (FIFO / SPT / SRPT / LRPT).  After that a
language model reads the labelled history, looks at where the current best schedule spends
its clock, and proposes *edits to that schedule*; the deterministic simulator executes the
edited schedule and returns the exact makespan, which becomes a new label.  The comparison
between the new label and the history is what gets extracted as reusable information.

Everything the model is allowed to say is executable and checked:

    {"base": 3, "edits": [{"step": 5, "pick": 1, "why": "..."}],
     "fallback": "FIFO", "hypothesis": "..."}

``pick`` is an index into the numbered list of enabled actions shown at that step, so the
model never has to invent a transition id.  Execution is deterministic: at step i use the
edit if one targets i, else keep the base schedule's action if it is still enabled, else
fall back to the named rule for the remainder.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from rss.core.program import DispatchProgram, seed_programs
from rss.core.rollout import FAIL_PENALTY, INF, Roller

RULES = ("SPT", "SRPT", "LRPT", "FIFO")


# --------------------------------------------------------------------- artifacts
@dataclass
class Trajectory:
    id: int
    actions: List[int]
    makespan: Optional[float]          # None == infeasible
    origin: str = "pdr"                # "pdr" | "agent"
    label: str = ""                    # rule name or the model's hypothesis
    parent: Optional[int] = None
    edits: List[dict] = field(default_factory=list)
    note: str = ""

    @property
    def feasible(self) -> bool:
        return self.makespan is not None

    def to_dict(self, with_actions: bool = False) -> dict:
        d = {"id": self.id, "makespan": None if self.makespan is None else round(self.makespan, 2),
             "origin": self.origin, "label": self.label, "parent": self.parent,
             "n_steps": len(self.actions), "edits": self.edits, "note": self.note}
        if with_actions:
            d["actions"] = self.actions
        return d


def rule_programs() -> Dict[str, DispatchProgram]:
    return {p.name: p for p in seed_programs() if p.name in RULES}


# --------------------------------------------------------------------- execution
def rollout_rule(roller: Roller, prog: DispatchProgram) -> Tuple[Optional[float], List[int]]:
    """Execute one deterministic policy end to end; the makespan is the label."""
    sim = roller.reset(roller.M0, roller.R0)
    ctx = roller.ctx()
    actions: List[int] = []
    clock = 0.0
    while True:
        mask = roller.enabled(sim)
        cand, _, feats = roller.prior(prog, sim, ctx, mask)
        if not cand:
            return None, actions
        ctx["tick"] += 1
        for t in cand:
            ctx["fifo_first"].setdefault(t, ctx["tick"])
        a = prog.select(cand, feats)
        _, _, _, done, info = sim.step(a)
        clock += float(info.get("makespan_increment", 0.0))
        actions.append(int(a))
        if done:
            return (clock if bool(info.get("success")) else None), actions


def execute(roller: Roller, base_actions: Sequence[int], edits: Sequence[dict],
            fallback: DispatchProgram, free_after: Optional[int] = None
            ) -> Tuple[Optional[float], List[int], dict]:
    """Deterministically run ``base`` with the requested edits applied.

    ``free_after=k`` stops following the base schedule from step k onwards and lets the
    fallback rule finish.  That single control lets a proposal change *strategy* rather than
    tinkering with individual decisions, which matters when the base rule's whole ordering is
    the wrong one.
    """
    pinned: Dict[int, int] = {}
    for e in edits or []:
        try:
            pinned[int(e["step"])] = int(e["pick"])
        except (KeyError, TypeError, ValueError):
            continue
    sim = roller.reset(roller.M0, roller.R0)
    ctx = roller.ctx()
    actions: List[int] = []
    clock = 0.0
    applied: List[int] = []
    while True:
        mask = roller.enabled(sim)
        cand, _, feats = roller.prior(fallback, sim, ctx, mask)
        if not cand:
            return None, actions, {"deadlock": True, "applied": applied}
        ctx["tick"] += 1
        for t in cand:
            ctx["fifo_first"].setdefault(t, ctx["tick"])
        i = len(actions)
        if i in pinned:
            j = pinned[i]
            if not (0 <= j < len(cand)):
                return None, actions, {"bad_pick": (i, j, len(cand)), "applied": applied}
            a = cand[j]
            applied.append(i)
        elif (free_after is None or i < free_after) \
                and i < len(base_actions) and int(base_actions[i]) in cand:
            a = int(base_actions[i])
        else:
            a = fallback.select(cand, feats)
        _, _, _, done, info = sim.step(a)
        clock += float(info.get("makespan_increment", 0.0))
        actions.append(int(a))
        if done:
            ok = bool(info.get("success"))
            return (clock if ok else None), actions, {"applied": applied, "success": ok}


# ------------------------------------------------------------------ observation
def trace(roller: Roller, actions: Sequence[int], max_rows: int = 16,
          only_decision_points: bool = True) -> List[dict]:
    """Per-step view of a schedule, with the numbered alternatives the model may pick.

    Features are shown in *engineering units* (operation time, remaining critical path,
    clock advance if fired now) because z-scores are meaningless to a reader; the clock
    advance for every alternative is exact, obtained by simulating that single transition.
    """
    prog = DispatchProgram(weights={"t_cp": -1.0}, name="probe")
    sim = roller.reset(roller.M0, roller.R0)
    ctx = roller.ctx()
    rows: List[dict] = []
    clock = 0.0
    for i, want in enumerate(actions):
        mask = roller.enabled(sim)
        cand, _, feats = roller.prior(prog, sim, ctx, mask)
        if not cand:
            break
        ctx["tick"] += 1
        for t in cand:
            ctx["fifo_first"].setdefault(t, ctx["tick"])
        M = np.array(sim.M, copy=True)
        R = np.array(sim.R, copy=True)
        options = []
        for j, t in enumerate(cand):
            d, done, ok, _M2, _R2 = roller.step_at(M, R, int(t))
            op = (float(roller.pf.op_times[roller.pf.op_place_of[t]])
                  if roller.pf.op_place_of[t] >= 0 else 0.0)
            options.append({"pick": j, "action": int(t), "op": round(op, 1),
                            "cp": round(float(roller.pf.cp_after[t]), 1),
                            "delta": round(d, 1), "finishes": bool(done and ok)})
        # step_at() reuses the scratch simulator, so the state has to be restored before
        # executing the decision that was actually taken
        sim = roller.reset(M, R)
        chosen = int(want) if int(want) in cand else prog.select(cand, feats)
        _, _, _, done, info = sim.step(chosen)
        d = float(info.get("makespan_increment", 0.0))
        rows.append({"step": i, "clock_before": round(clock, 1), "delta": round(d, 1),
                     "clock_after": round(clock + d, 1),
                     "chosen_pick": cand.index(chosen) if chosen in cand else -1,
                     "options": options})
        clock += d
        if done:
            break
    if only_decision_points:
        # keep the steps where a choice existed and where the clock actually moved,
        # deepest first: those are the only ones a reader can act on
        interesting = [r for r in rows if len(r["options"]) > 1 or r["delta"] > 0]
        if len(interesting) > max_rows:
            interesting = interesting[-max_rows:]
        return interesting
    return rows[-max_rows:]


def render_trace(rows: Sequence[dict]) -> str:
    out: List[str] = []
    for r in rows:
        head = (f"step {r['step']:3d}  clock_before={r['clock_before']:6.1f}  "
                f"chose option [{r['chosen_pick']}]  caused_delta={r['delta']:.1f}")
        out.append(head)
        for o in r["options"]:
            mark = "<- chosen" if o["pick"] == r["chosen_pick"] else ""
            out.append(f"      [{o['pick']}] op={o['op']:5.1f} cp={o['cp']:6.1f} "
                       f"delta_if_fired={o['delta']:6.1f}"
                       f"{'  finishes' if o['finishes'] else ''} {mark}")
    return "\n".join(out)


# ------------------------------------------------------------------ comparison
def structural_diff(a: Sequence[int], a_ms: Optional[float],
                    b: Sequence[int], b_ms: Optional[float]) -> str:
    """First divergence plus what it cost, expressed only with simulator numbers."""
    n = min(len(a), len(b))
    first = next((i for i in range(n) if int(a[i]) != int(b[i])), None)
    if first is None:
        same = "identical action sequence" if len(a) == len(b) else \
            f"same prefix, length {len(a)} vs {len(b)}"
        return (f"{same}; makespan {_fmt(a_ms)} vs {_fmt(b_ms)}")
    return (f"first divergence at step {first} "
            f"(length {len(a)} vs {len(b)}); makespan {_fmt(a_ms)} -> {_fmt(b_ms)} "
            f"({_sign(a_ms, b_ms)})")


def _fmt(x: Optional[float]) -> str:
    return "infeasible" if x is None else f"{x:.1f}"


def _sign(a: Optional[float], b: Optional[float]) -> str:
    if a is None or b is None:
        return "feasibility changed"
    return f"{(b - a):+.1f}"


# --------------------------------------------------------------------- prompting
SYSTEM = """You improve a production schedule for a timed Petri-net job shop.

The simulator is exact and it is the only judge. A schedule is a list of decisions; the
makespan is the sum of the clock advances those decisions cause. A decision can cause a
large advance because the chosen operation leaves the resource busy while nothing else can
proceed.

You are given:
  * the labelled history (each entry is a real schedule and its measured makespan),
  * the best schedule so far, step by step, with the numbered alternatives that were
    available at each step and the exact clock advance each alternative would have caused,
  * observations already extracted from earlier comparisons,
  * edits that were already tried and what they measured.

Your job: propose a small edit to the best schedule that should lower the makespan.

Rules you must respect:
  * `pick` indexes the numbered option list printed for that step; pick an existing one.
  * `step` is the step number printed in the trace.
  * Changing one decision changes everything after it, so prefer an edit early enough to
    matter and expect the rest to be re-aligned automatically with the fallback rule.
  * Do not propose an option that only reduces the advance of this one step if it makes the
    remaining work longer; reason about the remaining jobs, not just the current step.

Answer with JSON only:
{"base": <history id>, "edits": [{"step": <int>, "pick": <int>, "why": "<short>"}],
 "fallback": "SPT|SRPT|LRPT|FIFO", "hypothesis": "<one sentence to remember>"}"""


def build_prompt(instance: str, structure: dict, history: Sequence[Trajectory],
                 best: Trajectory, best_rows: Sequence[dict], insights: Sequence[str],
                 failures: Sequence[dict], tried: int) -> List[Dict[str, str]]:
    hist_lines = ["  id | makespan | origin | note"]
    for t in sorted(history, key=lambda x: (x.makespan is None, x.makespan or 0))[:10]:
        hist_lines.append(f"  {t.id:3d} | {_fmt(t.makespan):>8s} | {t.origin:5s} | "
                          f"{t.label[:58]}")
    ins = "\n".join(f"  - {x}" for x in insights[-6:]) or "  (none yet)"
    fail = "\n".join(f"  - step {f.get('step')} pick {f.get('pick')}: measured "
                     f"{_fmt(f.get('makespan'))} ({f.get('why', '')})"
                     for f in failures[-5:]) or "  (none yet)"
    user = (
        f"instance: {instance}   structure: {json.dumps(structure)}\n"
        f"labelled trajectories so far: {len(history)} (proposals tried: {tried})\n\n"
        "HISTORY\n" + "\n".join(hist_lines) + "\n\n"
        f"BEST SCHEDULE (id {best.id}, makespan {_fmt(best.makespan)})\n"
        + render_trace(best_rows) + "\n\n"
        "OBSERVATIONS EXTRACTED FROM EARLIER COMPARISONS\n" + ins + "\n\n"
        "EDITS ALREADY MEASURED (do not repeat)\n" + fail + "\n\n"
        "Propose the edit that you expect to lower the makespan the most. JSON only."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


_JSON = re.compile(r"\{.*\}", re.S)


def parse_proposal(text: str) -> Optional[dict]:
    if not text:
        return None
    m = _JSON.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    edits = []
    for e in obj.get("edits") or []:
        try:
            edits.append({"step": int(e["step"]), "pick": int(e["pick"]),
                          "why": str(e.get("why", ""))[:160]})
        except (KeyError, TypeError, ValueError):
            continue
    if not edits:
        return None
    fb = str(obj.get("fallback", "FIFO")).strip().upper()
    if fb not in RULES:
        fb = "FIFO"
    return {"base": obj.get("base"), "edits": edits, "fallback": fb,
            "hypothesis": str(obj.get("hypothesis", ""))[:200]}


# =========================================================================== v2
# The Agent induces a *rule* from measured branch labels; the simulator then executes the
# rule to produce a whole new trajectory and its makespan.  The rule is the extracted
# information; the trajectory is the label.

FEATURE_DOC = {
    "t_op": "processing time of the operation this transition starts",
    "t_cp": "remaining processing time on this job's chain (critical path)",
    "t_ops": "number of operations left on this job's chain",
    "t_jobrem": "remaining work of this job",
    "t_delta": "clock advance caused by firing it right now",
    "t_slack": "smallest remaining time among its input tokens",
    "t_newly": "how many transitions become enabled after firing it",
    "t_block": "how many enabled transitions stay enabled after firing it",
    "t_conflict": "how many other enabled transitions share an input place with it",
    "t_queued": "tokens already waiting at its output place",
    "t_fifo": "how long it has been waiting (higher = waited longer)",
}

RULE_SYSTEM = """You are the reflection module of a scheduling loop.

You receive measured labels: for one schedule, a list of single-decision changes and the
makespan each change produced when the simulator ran it. Lower makespan is better.
Your task is to state ONE conditional rule that explains the difference, so that the
simulator can apply it at every step of a new run and produce a new schedule.

A rule has the form

    WHEN the enabled candidates differ on <gate_feature> by more than <theta>
    THEN choose the candidate with the <high|low> <action_feature>

Meaning: only step in when the state is genuinely differentiated on that feature, and
then break the decision on another feature. Theta is in standardised units: 0.5 = mild
difference, 2.0 = strong difference.

Judge the branches by their measured makespan, not by intuition. If the evidence does not
support any rule, say so with "gate_feature": null.

Answer with JSON only:
{"gate_feature": "<name or null>", "theta": 0.5|1.0|1.5|2.0,
 "action_feature": "<name>", "sign": 1|-1,
 "default_rule": "SPT|SRPT|LRPT|FIFO", "insight": "<one sentence you keep>"}"""


def branch_table(roller: Roller, actions: Sequence[int], fallback: DispatchProgram,
                 max_sites: int = 60) -> List[dict]:
    """Measure every single-decision change once; each row is a real label."""
    prog = DispatchProgram(weights={"t_cp": -1.0}, name="probe")
    rows = trace(roller, actions, max_rows=10_000, only_decision_points=False)
    out: List[dict] = []
    for r in rows:
        chosen = next((o for o in r["options"] if o["pick"] == r["chosen_pick"]), None)
        for o in r["options"]:
            if o["pick"] == r["chosen_pick"]:
                continue
            ms, _a, info = execute(roller, actions, [{"step": r["step"], "pick": o["pick"]}],
                                   fallback)
            out.append({"step": r["step"], "pick": o["pick"],
                        "option": {k: o[k] for k in ("op", "cp", "delta")},
                        "chosen": {k: chosen[k] for k in ("op", "cp", "delta")} if chosen else {},
                        "makespan": ms})
            if len(out) >= max_sites:
                return out
    return out


def render_branches(table: Sequence[dict], best_ms: Optional[float]) -> str:
    feas = [r for r in table if r["makespan"] is not None]
    bad = [r for r in table if r["makespan"] is None]
    feas.sort(key=lambda r: r["makespan"])
    lines = [f"  reference (unchanged schedule) makespan = {_fmt(best_ms)}",
             "  step | chose(op,cp,delta) | instead(pick)(op,cp,delta) | measured makespan"]
    for r in feas[:14]:
        c, o = r["chosen"], r["option"]
        lines.append(f"  {r['step']:4d} | ({c.get('op')},{c.get('cp')},{c.get('delta')}) | "
                     f"[{r['pick']}]({o.get('op')},{o.get('cp')},{o.get('delta')}) | "
                     f"{r['makespan']:.1f}"
                     + ("   <-- better" if best_ms and r["makespan"] < best_ms - 1e-9 else ""))
    if bad:
        lines.append(f"  {len(bad)} further changes made the schedule infeasible (deadlock)")
    return "\n".join(lines)


def build_rule_prompt(instance: str, structure: dict, history: Sequence[Trajectory],
                      best: Trajectory, table: Sequence[dict],
                      library: Sequence[dict], insights: Sequence[str]) -> List[Dict[str, str]]:
    hist = ["  id | makespan | origin | note"]
    for t in sorted(history, key=lambda x: (x.makespan is None, x.makespan or 0))[:8]:
        hist.append(f"  {t.id:3d} | {_fmt(t.makespan):>8s} | {t.origin:5s} | {t.label[:52]}")
    glos = "\n".join(f"  {k:10s} {v}" for k, v in FEATURE_DOC.items())
    lib = "\n".join(f"  - WHEN spread({r['gate']})>{r['theta']} THEN {r['sign_word']} "
                    f"{r['feat']}  -> measured {_fmt(r['makespan'])}"
                    for r in library[-6:]) or "  (none yet)"
    ins = "\n".join(f"  - {x}" for x in insights[-6:]) or "  (none yet)"
    user = (
        f"instance {instance}, structure {json.dumps(structure)}\n\n"
        f"FEATURES\n{glos}\n\n"
        f"LABELLED TRAJECTORIES\n" + "\n".join(hist) + "\n\n"
        f"MEASURED SINGLE-DECISION LABELS on the best schedule (id {best.id})\n"
        + render_branches(table, best.makespan) + "\n\n"
        f"RULES ALREADY TRIED (with the makespan they actually produced)\n{lib}\n\n"
        f"WHAT EARLIER COMPARISONS TAUGHT US\n{ins}\n\n"
        "State one rule that explains which of the better branches share a distinguishing "
        "feature. JSON only."
    )
    return [{"role": "system", "content": RULE_SYSTEM}, {"role": "user", "content": user}]


def parse_rule(text: str) -> Optional[dict]:
    if not text:
        return None
    m = _JSON.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    gate = obj.get("gate_feature")
    if gate in (None, "", "null", "None"):
        return {"gate_feature": None, "insight": str(obj.get("insight", ""))[:200]}
    gate = str(gate)
    feat = str(obj.get("action_feature", ""))
    if gate not in FEATURE_DOC or feat not in FEATURE_DOC:
        return None
    try:
        theta = float(obj.get("theta", 1.0))
        sign = int(obj.get("sign", 1))
    except (TypeError, ValueError):
        return None
    theta = min((0.5, 1.0, 1.5, 2.0), key=lambda t: abs(t - theta))
    if sign not in (1, -1):
        sign = 1
    fb = str(obj.get("default_rule", "LRPT")).upper()
    if fb not in RULES:
        fb = "LRPT"
    return {"gate_feature": gate, "theta": theta, "action_feature": feat, "sign": sign,
            "default_rule": fb, "insight": str(obj.get("insight", ""))[:200]}


EDIT_SYSTEM = """You improve a schedule for a timed Petri-net job shop.

You are given MEASURED LABELS: single-decision changes to the best schedule and the
makespan each one produced when the simulator executed it. Lower is better. You are also
given the numbered alternatives available at every step of that schedule, and the rules
already tried with what they measured.

Your job: propose a small set of decision changes that together should beat every label
you have seen. You may
  * copy the change that measured best, and
  * add a change at another step of the same kind (same direction in the features).

Execution is deterministic: your changes are applied at the printed step numbers; every
other decision is re-aligned automatically with the fallback rule, then the simulator
reports the makespan.

Answer with JSON only:
{"edits": [{"step": <int>, "pick": <int>, "why": "<short>"}],
 "fallback": "SPT|SRPT|LRPT|FIFO", "hypothesis": "<one sentence to remember>"}"""


def build_edit_prompt(instance: str, structure: dict, history: Sequence["Trajectory"],
                      best: "Trajectory", rows: Sequence[dict], table: Sequence[dict],
                      tried: Sequence[dict], insights: Sequence[str]) -> List[Dict[str, str]]:
    hist = ["  id | makespan | origin | note"]
    for t in sorted(history, key=lambda x: (x.makespan is None, x.makespan or 0))[:8]:
        hist.append(f"  {t.id:3d} | {_fmt(t.makespan):>8s} | {t.origin:5s} | {t.label[:50]}")
    tr = "\n".join(f"  - edits {x.get('edits')} fallback={x.get('fallback')} -> measured "
                   f"{_fmt(x.get('makespan'))}" for x in tried[-6:]) or "  (none yet)"
    ins = "\n".join(f"  - {x}" for x in insights[-5:]) or "  (none yet)"
    user = (
        f"instance {instance}, structure {json.dumps(structure)}\n\n"
        f"LABELLED TRAJECTORIES\n" + "\n".join(hist) + "\n\n"
        f"THE BEST SCHEDULE (id {best.id}, makespan {_fmt(best.makespan)}), with the "
        f"numbered alternatives at each step:\n" + render_trace(rows) + "\n\n"
        "MEASURED SINGLE-DECISION LABELS ON THAT SCHEDULE\n"
        + render_branches(table, best.makespan) + "\n\n"
        f"EDITS ALREADY TRIED\n{tr}\n\n"
        f"WHAT EARLIER COMPARISONS TAUGHT US\n{ins}\n\n"
        "Propose the edit set most likely to beat "
        f"{_fmt(best.makespan)}. JSON only."
    )
    return [{"role": "system", "content": EDIT_SYSTEM}, {"role": "user", "content": user}]
