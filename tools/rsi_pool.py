"""Your RSI loop, end to end, on one instance.

    RSI_LLM_PATH=/home/kyle/models/Qwen3-4B-Instruct-2507 \
        python tools/rsi_pool.py --instance Chen2011Big_11112 --rounds 6

The dataset is a pool of labelled schedules ``(action sequence, makespan)``.

  seed        run FIFO / SPT / SRPT / LRPT once each -> the first four labels;
  round       (1) take the current best schedule and measure every single-decision change
                  around it, so those decisions get real makespans attached;
              (2) sample a bounded replay batch from the pool (elite + contrast pairs +
                  behaviour-diverse) and ask the agent for a batch of new schedules;
              (3) execute every proposal with the simulator -> new labels;
              (4) fold the results back into the pool.

The agent never reports a score.  Every number in the transcript and in the JSON output comes
from executing a schedule on the timed Petri net.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsi.agent import _fmt, execute, trace  # noqa: E402
from rsi.agent_pool import (build_messages, make_record, parse_batch)  # noqa: E402
from rsi.features import FEATURE_NAMES  # noqa: E402
from rsi.pool import ReplayPool  # noqa: E402
from rsi.program import DispatchProgram, seed_programs  # noqa: E402
from rsi.rollout import INF, Roller  # noqa: E402

RULES = ("SPT", "SRPT", "LRPT", "FIFO")


def structure_of(roller: Roller) -> dict:
    pf = roller.pf
    return {"n_jobs": pf.n_jobs, "n_resources": int(pf.is_res.sum()),
            "n_transitions": int(pf.n_t), "n_places": int(pf.n_p),
            "cp_max": round(float(pf.cp_max), 1),
            "total_work": round(float(pf.job_work.sum()), 1)}


def measure_branches(roller: Roller, rows: List[dict], base_actions: List[int],
                     fallback: DispatchProgram, limit: int = 60) -> List[dict]:
    """Every single-decision change, executed and labelled, together with its trajectory."""
    out: List[dict] = []
    for r in rows:
        chosen = next((o for o in r["options"] if o["pick"] == r["chosen_pick"]), None)
        for o in r["options"]:
            if o["pick"] == r["chosen_pick"]:
                continue
            ms, acts, info = execute(roller, base_actions,
                                     [{"step": r["step"], "pick": o["pick"]}], fallback)
            out.append({"step": r["step"], "pick": o["pick"], "chosen_pick": r["chosen_pick"],
                        "option": {k: o[k] for k in ("op", "cp", "delta")},
                        "chosen": {k: chosen[k] for k in ("op", "cp", "delta")} if chosen else {},
                        "makespan": ms, "actions": acts})
            if len(out) >= limit:
                return out
    return out


def measure_rule_branches(roller: Roller, base: DispatchProgram, margin: Dict[str, float],
                          deltas=(0.4, -0.4, 0.9)) -> List[dict]:
    """Label what changing ONE weight of a base rule does to the whole ordering.

    The agent gets an exhaustive table for single decisions; without the same for rules it
    has no measured evidence about which feature to push, and merely guessing.  Every entry
    is a full schedule built and scored by the simulator.
    """
    feats = [f for f in margin if f != "b_nn"][:5]
    out: List[dict] = []
    for f in feats:
        for d in deltas:
            w = dict(base.weights)
            w[f] = float(w.get(f, 0.0)) + d
            prog = DispatchProgram(weights=w, name=f"probe-{f}{d:+.1f}").project()
            ms, acts, _ = execute(roller, [], [], prog)
            out.append({"feature": f, "delta": d, "makespan": ms,
                        "actions": acts, "weights": w})
    return out


def sample_rules(roller: Roller, rng, n: int = 40) -> List[dict]:
    """Label whole multi-dimensional rules.

    Single-weight probes around one base can never express the moves that matter here:
    the measured improvement on this instance flips the base rule's dominant feature sign
    AND adds five other features at once.  Sampling 5-8 features at once is the only
    channel that contains those schedules, so the pool has to hold a few.
    """
    from rsi.features import FEATURE_NAMES
    out: List[dict] = []
    for i in range(n):
        w = {"b_nn": 0.0}
        for f in FEATURE_NAMES:
            if f == "b_nn":
                continue
            if rng.random() < 0.75:
                w[f] = rng.gauss(0.0, 0.8)
        prog = DispatchProgram(weights=w, name=f"sampled{i}").project()
        ms, acts, _ = execute(roller, [], [], prog)
        if acts:
            out.append({"makespan": ms, "weights": dict(prog.weights), "actions": acts})
    out.sort(key=lambda r: (r["makespan"] is None, r["makespan"] or 1e18))
    return out


def render_rule_samples(rows: List[dict], limit: int = 5) -> str:
    lines = []
    for r in rows[:limit]:
        w = {k: round(v, 2) for k, v in r["weights"].items() if abs(v) > 1e-9 and k != "b_nn"}
        lines.append(f"  makespan {_fmt(r['makespan'])}   {w}")
    return "\n".join(lines) if lines else "  (none)"


def render_rule_table(rows: List[dict], champion_ms: Optional[float]) -> str:
    feas = [r for r in rows if r["makespan"] is not None]
    feas.sort(key=lambda r: r["makespan"])
    lines = []
    for r in feas[:10]:
        flag = "   <-- better than the champion" if (champion_ms is not None
                                                     and r["makespan"] < champion_ms - 1e-9) else ""
        lines.append(f"  add {r['delta']:+.1f} to weight '{r['feature']}' -> "
                     f"makespan {r['makespan']:.1f}{flag}")
    if not lines:
        lines.append("  every single-weight probe deadlocked")
    return "\n".join(lines)


def grid_proposals(table: List[dict], champion_ms: float, k: int = 5) -> List[dict]:
    """Two-edit combinations built from the better half of the branch table.

    The agent's value is in combinations, so when it returns nothing we still label a few
    combinations ourselves.  They enter the pool as ordinary labels (source ``grid``), which
    means the next round's agent sees two-edit results and can build on them.
    """
    feas = [t for t in table if t["makespan"] is not None and t["actions"]]
    if not feas:
        return []
    feas.sort(key=lambda t: t["makespan"])
    top = feas[:6]
    out: List[dict] = []
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            if top[i]["step"] == top[j]["step"]:
                continue
            out.append({"pid": f"grid-{len(out)}",
                        "edits": [[top[i]["step"], top[i]["pick"]],
                                  [top[j]["step"], top[j]["pick"]]],
                        "free_after": None, "rule": "", "copy_from": None,
                        "why": f"combine the two best single edits "
                               f"({top[i]['makespan']:.1f} and {top[j]['makespan']:.1f})"})
            if len(out) >= k:
                return out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="Chen2011Big_11112")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--proposals", type=int, default=5)
    ap.add_argument("--max-branches", type=int, default=60)
    ap.add_argument("--max-trace-steps", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--rule-samples", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/rsi_pool")
    args = ap.parse_args()

    from rsi.backends import from_env
    backend = from_env()
    if backend is None:
        raise SystemExit("set RSI_LLM_PATH (local model) or an OpenAI-compatible endpoint")
    print(f"backend: {backend.name}")

    roller = Roller(args.instance)
    print(f"instance {args.instance}: {structure_of(roller)}")
    gat: Optional[float] = None
    try:
        from rsi.evaluator import Evaluator
        res = Evaluator().run(args.instance, DispatchProgram(weights={"b_nn": 1.0}, name="gat"))
        gat = res.makespan if res.success else None
    except Exception:  # noqa: BLE001
        pass
    print(f"trained GAT policy: {gat if gat is not None else 'n/a'}")

    programs = {p.name: p for p in seed_programs() if p.name in RULES}
    fallback = programs["LRPT"]

    # ------------------------------------------------------------------ seed labels
    pool = ReplayPool(capacity=64, elite=4)
    print("\n[seed] classic dispatching rules -> first labels")
    for name, prog in programs.items():
        ms, acts, _ = execute(roller, [], [], prog)
        rec = make_record(roller, f"pdr-{name}", acts, ms, prog, 0, f"PDR {name}",
                          hypothesis=f"run with {name}")
        pool.add(rec)
        print(f"  {f'pdr-{name}':12s} makespan={('inf' if ms is None else f'{ms:.1f}'):>6s}"
              f"  steps={len(acts)}")
    champion = pool.best()
    print(f"  -> champion {champion.tid} makespan {champion.makespan:.1f}")

    history: List[dict] = []
    insights: List[str] = []
    curve: List[dict] = []
    proposals_seen = 0

    for r in range(args.rounds):
        t0 = time.time()
        champion = pool.best()
        print(f"\n[round {r}] champion {champion.tid} makespan {champion.makespan:.1f}")

        # ---- 1. measure the single-decision neighbourhood of the champion
        rows = trace(roller, champion.actions, max_rows=60, only_decision_points=False)
        table = measure_branches(roller, rows, champion.actions, fallback,
                                 limit=args.max_branches)
        n_better = sum(1 for t in table
                       if t["makespan"] is not None and t["makespan"] < champion.makespan - 1e-9)
        print(f"  measured {len(table)} single-decision labels "
              f"({n_better} alone beat the champion)")

        # branches are labelled schedules too: keep the best and worst few in the pool so
        # the next round has real contrast pairs
        feas = [t for t in table if t["makespan"] is not None and t["actions"]]
        feas.sort(key=lambda t: t["makespan"])
        for j, t in enumerate(feas[:4] + feas[-4:]):
            acts = t["actions"]
            rec = make_record(roller, f"br-{r}-{j}", acts, t["makespan"], fallback, r,
                              f"branch step {t['step']} pick {t['pick']}",
                              hypothesis=f"change step {t['step']} only")
            pool.add(rec)

        # ---- 1b. label single-weight probes of the base ordering
        margin = pool.stats()
        rule_rows = measure_rule_branches(roller, fallback, margin)
        for j, rr in enumerate(rule_rows):
            if rr["actions"]:
                pool.add(make_record(roller, f"rp-{r}-{j}", rr["actions"], rr["makespan"],
                                     fallback, r,
                                     f"probe {rr['delta']:+.1f} on {rr['feature']}",
                                     hypothesis="single-weight probe"))
        n_rule_better = sum(1 for x in rule_rows
                            if x["makespan"] is not None
                            and x["makespan"] < champion.makespan - 1e-9)
        print(f"  measured {len(rule_rows)} single-weight rule probes "
              f"({n_rule_better} alone beat the champion)")

        # ---- 1c. label multi-dimensional rules (a second basin in the pool)
        rule_samples = sample_rules(roller, random.Random(1000 * args.seed + r), n=args.rule_samples)
        for j, rr in enumerate(rule_samples[:12]):
            pool.add(make_record(roller, f"rs-{r}-{j}", rr["actions"], rr["makespan"],
                                 fallback, r, f"sampled rule {rr['weights']}",
                                 hypothesis="multi-feature rule sample"))
        n_rs_better = sum(1 for x in rule_samples
                          if x["makespan"] is not None and x["makespan"] < champion.makespan - 1e-9)
        print(f"  sampled {len(rule_samples)} multi-feature rules "
              f"({n_rs_better} beat the champion; best "
              f"{_fmt(rule_samples[0]['makespan']) if rule_samples else '-'})")

        # ---- 2. sample the replay batch and ask the agent
        batch = pool.sample(n_pairs=3, n_diverse=2, n_recent=2)
        batch["n_total"] = len(pool.records)
        valid: Dict[int, set] = {row["step"]: {o["pick"] for o in row["options"]} for row in rows}
        pool_ids = [{"tid": r.tid, "makespan": r.makespan, "n_steps": len(r.actions)}
                    for r in pool.ranked()[:10] if r.feasible]
        messages = build_messages(structure_of(roller), champion, rows, table, batch,
                                  history, insights, k=args.proposals,
                                  max_steps=args.max_trace_steps, pool_ids=pool_ids,
                                  rule_table=render_rule_table(rule_rows, champion.makespan),
                                  rule_samples=render_rule_samples(rule_samples))
        prompt_chars = len(messages[0]["content"]) + len(messages[1]["content"])
        text = backend.chat(messages, max_new_tokens=args.max_tokens,
                            temperature=args.temperature, json_only=True)
        props, insight = parse_batch(text, valid, tag=f"r{r}",
                                     max_props=args.proposals,
                                     valid_feats=FEATURE_NAMES)
        if insight:
            insights.append(insight)
        used_agent = bool(props)
        if not props:
            props = grid_proposals(table, champion.makespan, k=min(4, args.proposals))
        print(f"  prompt {prompt_chars} chars -> {len(props)} executable proposals"
              f" ({'agent' if used_agent else 'grid fallback'})"
              + (f"; insight: {insight[:70]}" if insight else ""))

        # ---- 3. execute and label every proposal
        improved = False
        donors = {r.tid: list(r.actions) for r in pool.records.values()}
        for p in props:
            base = list(champion.actions)
            cf = p.get("copy_from")
            if cf and cf[0] in donors:
                k_start = max(0, min(int(cf[1]), len(base)))
                base = base[:k_start] + donors[cf[0]][k_start:]
            edits = [{"step": s, "pick": pk} for s, pk in p["edits"]]
            if p.get("weights"):
                prog = DispatchProgram(weights=dict(p["weights"]),
                                       name=f"rules-{p['pid']}").project()
                ms, acts, info = execute(roller, [], [], prog)
                desc = f"rule={p['weights']}"
            else:
                fb = programs.get(p.get("rule") or "", fallback)
                ms, acts, info = execute(roller, base, edits, fb,
                                         free_after=p.get("free_after"))
                desc = (f"edits={p['edits']}"
                        f"{' copy_from=' + cf[0] + '@' + str(cf[1]) if cf else ''}"
                        f"{' free_after=' + str(p['free_after']) if p.get('free_after') is not None else ''}"
                        f"{'+' + p['rule'] if p.get('rule') else ''}")
            tag = f"{'ag' if used_agent else 'gr'}-{p['pid']}"
            if acts:
                pool.add(make_record(roller, tag, acts, ms, fallback, r, desc,
                                     hypothesis=p["why"], parent=champion.tid))
            history.append({"pid": p["pid"], "edits": p["edits"],
                            "free_after": p.get("free_after"), "rule": p.get("rule"),
                            "copy_from": cf, "weights": p.get("weights"),
                            "makespan": ms, "why": p["why"]})
            proposals_seen += 1
            better = ms is not None and ms < champion.makespan - 1e-9
            improved = improved or better
            print(f"    {p['pid']:8s} {desc[:72]:72s} -> makespan "
                  f"{('inf' if ms is None else f'{ms:.1f}'):>6s}"
                  f"{'   <-- new best' if better else ''}")

        # ---- 4. report
        new_best = pool.best()
        curve.append({"round": r, "champion": champion.tid,
                      "champion_ms": round(champion.makespan, 2),
                      "best_after": round(new_best.makespan, 2),
                      "n_proposals": len(props), "improved": improved,
                      "pool_size": len(pool.records),
                      "distinct_patterns": pool.distinct_fingerprints(),
                      "n_branch_labels": len(table),
                      "prompt_chars": prompt_chars, "insight": insight,
                      "seconds": round(time.time() - t0, 1)})
        print(f"  -> best {new_best.makespan:.1f} ({new_best.tid}); pool={len(pool.records)} "
              f"({pool.distinct_fingerprints()} patterns); {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------- report
    best = pool.best()
    print("\n[result]")
    seeds = {r.tid: r.makespan for r in pool.records.values() if r.tid.startswith("pdr-")}
    print(f"  PDR seeds     : {', '.join(f'{k[4:]}={v:.0f}' for k, v in seeds.items() if v)}")
    print(f"  agent best    : {best.tid} makespan {best.makespan:.1f}")
    if gat is not None:
        print(f"  trained GAT   : {gat:.1f}   ({(gat-best.makespan)/gat*100:+.1f}% vs agent)")
    print(f"  pool          : {len(pool.records)} labelled schedules, "
          f"{pool.distinct_fingerprints()} behaviour patterns, "
          f"{pool.n_duplicate} duplicates rejected")
    print(f"  proposals     : {proposals_seen} executed")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.instance}.json")
    with open(path, "w") as fh:
        json.dump({"instance": args.instance, "gat": gat, "seed_labels": seeds,
                   "best": {"tid": best.tid, "makespan": best.makespan,
                            "actions": best.actions, "steps": [s.to_dict() for s in best.steps]},
                   "curve": curve, "history": history, "insights": insights,
                   "pool": [r.to_dict() for r in pool.ranked()],
                   "backend": backend.name}, fh, indent=2, ensure_ascii=False)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
