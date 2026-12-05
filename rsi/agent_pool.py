"""Pool-driven prompting: the agent reads a replay batch and proposes a batch of schedules.

Two details this module is responsible for.

**Detail 1 -- how to replay.**  The pool is not dumped into the prompt.  `ReplayPool.sample`
returns a bounded batch with three different jobs: the elite schedules (what "good" currently
means), *contrast pairs* (two schedules that agree for many decisions and then diverge, so the
cause of the measured gap is localised), and one representative per behaviour cluster.  As the
pool grows, the batch size stays fixed and the selection is by information value, not recency.

**Detail 2 -- what to show.**  A schedule is shown as its *decisive decisions*, in engineering
units (operation time, remaining critical path, clock advance if fired now), never as z-scores
and never as a wall of 40 steps.  Each decision is accompanied by a numbered option list -- the
same numbering `rsi.agent.execute` consumes -- so the model's answer is directly executable.
On top of that the model gets a measured branch table (what each single change produced), the
contrast pairs, the aggregate feature margin, and the ledger of its own previous proposals with
the makespan each earned.

The output is a *batch* of proposals.  Each proposal is a list of `[step, pick]` edits applied
to the champion schedule; the simulator rebuilds the trajectory and returns the label.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .agent import _fmt, execute, trace
from .pool import SKIP, StepInfo, TrajectoryRecord
from .program import DispatchProgram
from .rollout import Roller

SYSTEM = """You are the improvement agent of a manufacturing scheduling loop.

Every number you receive was measured by an exact simulator; nothing is estimated.
A schedule is a sequence of decisions. The makespan is the sum of the clock advances those
decisions cause, so one decision that fires a long operation late can cost more than many
decisions that cost nothing at all.

You will be shown:
  * the labelled pool: real schedules with their measured makespan;
  * the current best schedule, as its decisive decisions only, with a numbered option list
    at each of them. Each option shows:
        op   = processing time the transition would start
        cp   = remaining processing time on that job's chain after it
        delta= clock advance caused by firing it right now
  * a measured branch table: for single decisions, the makespan that resulted when ONLY that
    decision was changed. This tells you which decisions are individually flat and which are
    individually harmful;
  * contrast pairs: two schedules that agree for k decisions and then diverge, with the
    measured makespan gap. A long agreement plus a large gap means the cause is one or two
    decisions near the divergence point;
  * the proposals you already made and the makespan each one earned.

Your job: propose a small batch of NEW schedules that should beat the current best.

Why combinations matter: the branch table prices each change *alone*. Decisions that look flat
or even harmful alone can be jointly good -- for example releasing a job earlier costs time now
but lets a long operation start before a parallel branch finishes. Look for those.

Rules:
  * `pick` must index the option list printed for that step;
  * `step` must be one of the printed steps (or a step shortly after a change, since the
    schedule re-aligns itself after each edit);
  * EVERY single-decision change of the current best has already been executed and is shown
    in the branch table. Re-proposing one of them teaches the loop nothing. Your value is in
    things the table cannot contain: two or more simultaneous edits, a strategy switch, or a
    crossover;
  * `copy_from` lets you splice another labelled schedule into this one: `{"tid": <id>,
    "start": <step>}` replaces every decision from `start` onwards by that schedule's
    decisions. Use it when the contrast pair says the other schedule got the ordering right
    after the divergence point;
  * at most 8 edits per proposal, and at most the requested number of proposals;
  * optionally set `free_after: k` and `rule: SPT|SRPT|LRPT|FIFO`: from step k onwards the
    schedule stops following the current best and is completed by that rule instead. Use it
    when the base ordering itself looks wrong rather than one decision in it;
  * do not name the instance; reason about `op`, `cp`, `delta` and remaining work;
  * if you see no way to improve, return an empty list rather than a random edit;
  * answer with JSON only.

Output schema:
{"proposals": [{"edits": [[step, pick], ...], "free_after": <int or null>,
                "rule": "SPT|SRPT|LRPT|FIFO or null",
                "copy_from": {"tid": "<pool id>", "start": <int>} or null,
                "weights": {"<feature>": <number between -3 and 3>, ...} or null,
                "why": "<one sentence, mention the numbers>"}],
 "insight": "<one sentence worth remembering for later rounds>"}"""


# ------------------------------------------------------------------ observation
def record_steps(roller: Roller, actions: Sequence[int], prog: DispatchProgram,
                 max_rows: int = 200) -> List[StepInfo]:
    """Replay a schedule and record the z-features of the action actually taken."""
    sim = roller.reset(roller.M0, roller.R0)
    ctx = roller.ctx()
    out: List[StepInfo] = []
    clock = 0.0
    for i, want in enumerate(actions):
        mask = roller.enabled(sim)
        cand, _, feats = roller.prior(prog, sim, ctx, mask)
        if not cand:
            break
        ctx["tick"] += 1
        for t in cand:
            ctx["fifo_first"].setdefault(t, int(ctx["tick"]))
        a = int(want) if int(want) in cand else int(prog.select(cand, feats))
        j = cand.index(a)
        _, _, _, done, info = sim.step(a)
        d = float(info.get("makespan_increment", 0.0))
        clock += d
        out.append(StepInfo(step=i, action=a, delta=d, clock=clock, n_enabled=len(cand),
                            feats={k: float(v[j]) for k, v in feats.items()}))
        if done or len(out) >= max_rows:
            break
    return out


def make_record(roller: Roller, tid: str, actions: Sequence[int], makespan: Optional[float],
                prog: DispatchProgram, generation: int, source: str,
                hypothesis: str = "", parent: Optional[str] = None) -> TrajectoryRecord:
    return TrajectoryRecord(tid=tid, generation=generation, source=source,
                            actions=list(actions), makespan=makespan,
                            steps=record_steps(roller, actions, prog),
                            hypothesis=hypothesis, parent=parent)


# ---------------------------------------------------------------------- render
def _opts(row: dict, limit: int = 4) -> List[dict]:
    """The option list for one step, keeping the cheapest advances and the chosen one."""
    opts = sorted(row["options"], key=lambda o: (o["delta"], -o["cp"]))[:limit]
    if not any(o["pick"] == row["chosen_pick"] for o in opts):
        ch = next((o for o in row["options"] if o["pick"] == row["chosen_pick"]), None)
        if ch:
            opts.append(ch)
    return opts


def render_steps(rows: Sequence[dict], max_steps: int = 40) -> str:
    """Every decision, one line each, so the agent can edit anywhere in the schedule."""
    lines: List[str] = []
    for r in rows[:max_steps]:
        head = (f"  s{r['step']:>3d} clk={r['clock_before']:6.1f} "
                f"chose [{r['chosen_pick']}]")
        alts = []
        for o in r["options"]:
            tag = "" if o["pick"] == r["chosen_pick"] else None
            alts.append(f"[{o['pick']}](op{o['op']:.0f},cp{o['cp']:.0f},d{o['delta']:.0f}"
                        f"{'/END' if o['finishes'] else ''})")
        lines.append(head + "  " + " ".join(a for a in alts))
    if len(rows) > max_steps:
        lines.append(f"  ... {len(rows) - max_steps} more steps")
    return "\n".join(lines) if lines else "  (no decision recorded)"


FEATURE_GLOSSARY = """RULES YOU MAY PROPOSE (a weight vector over these, positive = prefer larger):
  t_op      processing time the transition would start
  t_cp      remaining processing on that job's chain after it
  t_ops     number of operations left on that chain
  t_jobrem  remaining work of that whole job
  t_delta   clock advance caused by firing now  (negative weight = avoid long waits)
  t_slack   smallest remaining time among its input tokens
  t_newly   how many transitions become enabled after it
  t_block   how many enabled transitions stay enabled after it
  t_conflict how many enabled transitions share an input place with it
  t_queued  tokens already waiting at its output place
  t_fifo    how long it has been enabled  (positive = serve the newest)
  b_nn      0 unless a learned prior is available; leave at 0
A rule REPLACES the ordering entirely and produces a new schedule."""


def render_branches(table: Sequence[dict], champion_ms: Optional[float],
                    limit: int = 12) -> str:
    feas = [r for r in table if r["makespan"] is not None]
    dead = sum(1 for r in table if r["makespan"] is None)
    feas.sort(key=lambda r: r["makespan"])
    lines = [f"  unchanged schedule makespan = {_fmt(champion_ms)}"]
    for r in feas[:limit]:
        c, o = r.get("chosen") or {}, r["option"]
        flag = "   <-- better alone" if (champion_ms is not None
                                        and r["makespan"] < champion_ms - 1e-9) else ""
        lines.append(f"  step {r['step']:4d}: instead of [{r['chosen_pick']}]"
                     f"(op={c.get('op')},cp={c.get('cp')},delta={c.get('delta')}) "
                     f"take [{r['pick']}](op={o.get('op')},cp={o.get('cp')},"
                     f"delta={o.get('delta')}) -> makespan {r['makespan']:.1f}{flag}")
    if dead:
        lines.append(f"  {dead} other single changes deadlocked the schedule")
    if len(feas) <= 1 and not dead:
        lines.append("  every single change measured here made the schedule worse")
    return "\n".join(lines)


def render_pairs(pairs: Sequence[dict]) -> str:
    out = []
    for d in pairs:
        out.append(f"  at step {d['step']:3d} (they agree for {d['shared_prefix']} steps):"
                   f"  better {d['better']['tid']} ms={d['better']['makespan']:.1f} took "
                   f"[{d['better']['action']}]   |   worse {d['worse']['tid']} "
                   f"ms={d['worse']['makespan']:.1f} took [{d['worse']['action']}]"
                   f"   |   gap {d['gap']:.1f}")
    return "\n".join(out) if out else "  (the pool has no informative contrast yet)"


def build_messages(structure: dict, champion: TrajectoryRecord, rows: Sequence[dict],
                   table: Sequence[dict], batch: dict, history: Sequence[dict],
                   insights: Sequence[str], k: int = 5, max_steps: int = 10,
                   pool_ids: Sequence[dict] = (), rule_table: str = "",
                   rule_samples: str = ""
                   ) -> List[Dict[str, str]]:
    elites = batch.get("elites") or []
    head = [f"INSTANCE STRUCTURE: {json.dumps(structure, ensure_ascii=False)}",
            f"POOL: {len(elites)} elite shown, {batch.get('n_total', '?')} labelled "
            f"schedules stored",
            "ELITE SCHEDULES (best first):"]
    for e in elites:
        head.append(f"  {e['tid']:>10s}  makespan={_fmt(e['makespan']):>8s}  "
                    f"steps={e['n_steps']:3d}  source={e['source'][:24]}")
    for r in (batch.get("diverse") or [])[:2]:
        head.append(f"  other strategy {r['tid']}  makespan={_fmt(r['makespan'])}  "
                    f"pattern={r['fingerprint'][:50]}")

    user = "\n".join([
        "\n".join(head),
        "",
        f"CURRENT BEST SCHEDULE  {champion.tid}  makespan={_fmt(champion.makespan)}  "
        f"steps={len(champion.actions)}",
        "decisive decisions (this is the schedule you may edit):",
        render_steps(rows, max_steps=max_steps),
        "",
        "MEASURED BRANCH TABLE (change one decision only, everything else unchanged):",
        render_branches(table, champion.makespan),
        "",
        "ALL SINGLE-DECISION CHANGES ARE ALREADY IN THAT TABLE. Proposing one again is",
        "redundant; propose combinations, a strategy switch, or a crossover instead.",
        "",
        "LABELLED SCHEDULES YOU MAY SPLICE WITH `copy_from`:",
        "\n".join(f"  {p['tid']:>10s}  makespan={_fmt(p['makespan']):>8s}  "
                  f"steps={p['n_steps']:3d}" for p in pool_ids) or "  (none)",
        "",
        "MEASURED RULE TABLE (change ONE weight of the base ordering, nothing else):",
        rule_table or "  (not measured)",
        "",
        "SAMPLED MULTI-FEATURE RULES and the makespan each produced (this is where",
        "different orderings live; a rule that flips a sign AND adds several features can",
        "be much better than any single-weight move):",
        rule_samples or "  (none)",
        "",
        FEATURE_GLOSSARY,
        "If every combination you tried lands on the same makespan, the ordering itself is",
        "the limit: propose `weights` and let the simulator build the resulting schedule.",
        "Rules built from only one or two features reproduce the PDR basins you already have",
        "labels for, so span 3 to 6 features.",
        "",
        "CONTRAST PAIRS FROM THE POOL:",
        render_pairs(batch.get("pairs") or []),
        "",
        "AGGREGATE FEATURE MARGIN at first divergence, better minus worse "
        "(positive = the better schedule had a larger value):",
        "  " + (" ".join(f"{k2}={v:+.2f}" for k2, v in (batch.get("stats") or {}).items())
               or "(not enough contrasts yet)"),
        "",
        "WHAT YOU ALREADY TRIED (with the makespan it earned):",
        "\n".join(f"  {h['pid']}  "
                  + (f"weights={h['weights']}" if h.get("weights") else
                     f"edits={h['edits']}"
                     f"{' copy_from=' + str(h.get('copy_from')) if h.get('copy_from') else ''}"
                     f"{' free_after=' + str(h.get('free_after')) if h.get('free_after') is not None else ''}"
                     f"{' rule=' + str(h.get('rule')) if h.get('rule') else ''}")
                  + f"  ->  makespan {_fmt(h['makespan'])}   ({h['why'][:60]})"
                  for h in history[-10:]) or "  (nothing yet)",
        "",
        "INSIGHTS YOU ALREADY RECORDED:",
        "\n".join(f"  - {x}" for x in insights[-5:]) or "  (none yet)",
        "",
        f"Propose up to {k} new schedules. Each proposal is a list of [step, pick] edits,",
        "and may additionally set `free_after` + `rule` to switch strategy mid-schedule.",
        "Edits are applied while the schedule is rebuilt, so an edit at a later step sees the",
        "consequences of the earlier ones; combinations that are individually flat can be",
        "jointly good. If every combination keeps landing on the same makespan, the ordering",
        "itself is the limit: propose `weights` and let the simulator build the resulting",
        "schedule. JSON only.",
    ])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


# ------------------------------------------------------------------------ parse
_JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_batch(text: str, valid: Dict[int, set], tag: str, max_props: int = 5,
                max_edits: int = 6, valid_feats: Sequence[str] = ()
                ) -> Tuple[List[dict], str]:
    """Turn the model's text into executable proposals; drop anything not executable."""
    if not text:
        return [], ""
    m = _JSON_RE.search(text)
    if not m:
        return [], ""
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return [], ""
    insight = str(obj.get("insight", ""))[:220]
    out: List[dict] = []
    for i, raw in enumerate(obj.get("proposals") or []):
        if not isinstance(raw, dict):
            continue
        edits: List[List[int]] = []
        for e in raw.get("edits") or []:
            if not isinstance(e, (list, tuple)) or len(e) != 2:
                continue
            try:
                step, pick = int(e[0]), int(e[1])
            except (TypeError, ValueError):
                continue
            if step not in valid:
                continue
            if pick not in valid[step]:
                continue
            if [step, pick] not in edits:
                edits.append([step, pick])
        weights: Dict[str, float] = {}
        raw_w = raw.get("weights")
        if isinstance(raw_w, dict):
            for f, v in raw_w.items():
                if valid_feats and f not in valid_feats:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                if abs(fv) > 1e-9:
                    weights[str(f)] = max(-3.0, min(3.0, fv))
        if not edits and raw.get("free_after") is None and not weights \
                and not isinstance(raw.get("copy_from"), dict):
            continue
        if len(edits) > max_edits:
            continue
        fa = raw.get("free_after")
        try:
            fa = int(fa) if fa is not None else None
        except (TypeError, ValueError):
            fa = None
        rule = str(raw.get("rule") or "").strip().upper()
        if rule not in ("SPT", "SRPT", "LRPT", "FIFO"):
            rule = ""
        cf = raw.get("copy_from")
        copy_from = None
        if isinstance(cf, dict):
            try:
                copy_from = [str(cf.get("tid")), int(cf.get("start", 0))]
            except (TypeError, ValueError):
                copy_from = None
        out.append({"pid": f"{tag}-{i}", "edits": sorted(edits), "free_after": fa,
                    "rule": rule, "copy_from": copy_from, "weights": weights,
                    "why": str(raw.get("why", ""))[:180]})
        if len(out) >= max_props:
            break
    return out, insight
