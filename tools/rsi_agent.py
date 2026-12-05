"""The Agent loop.

    RSI_LLM_PATH=/home/kyle/models/Qwen3-4B-Instruct-2507 \
        python tools/rsi_agent.py --instance Chen2011Big_11112 --rounds 6

Each round, in this order:

  1. SEED / EXTEND LABELS
     Run the four classic rules once (round 0), and from the current best schedule measure
     every single-decision change: each one is executed and gets a real makespan.  Those
     are labelled branches -- the raw material the reflection reads.

  2. REFLECT (the language model)
     The model receives the labelled history, the measured branch table, the rules already
     tried with the makespan each produced, and the observations accumulated so far.  It
     must state ONE conditional rule: "when the candidates differ on X, choose by Y".

  3. EXECUTE + LABEL
     The rule is compiled into a layered dispatch policy (base rule + one conditional
     override) and the simulator runs it end to end.  The resulting action sequence and
     its makespan are appended to the dataset as a new label.

  4. COMPARE
     New label vs previous best: first divergence, length, makespan delta.  The rule is
     stored in the library together with what it actually measured, and the comparison
     enters the next prompt.

The model never reports a score.  Every number in the transcript comes from the simulator.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsi.agent import (Trajectory, branch_table, build_edit_prompt,  # noqa: E402
                       execute, parse_proposal, rollout_rule, rule_programs,
                       structural_diff, trace, render_trace)
from rsi.rollout import FAIL_PENALTY, Roller  # noqa: E402
from rsi.skills import LayeredPolicy, Prescription  # noqa: E402


def structure_of(roller: Roller) -> dict:
    pf = roller.pf
    return {"n_jobs": pf.n_jobs, "n_resources": int(pf.is_res.sum()),
            "n_transitions": int(pf.n_t), "n_places": int(pf.n_p),
            "cp_max": round(float(pf.cp_max), 1),
            "total_work": round(float(pf.job_work.sum()), 1)}


def best_of(data: List[Trajectory]) -> Trajectory:
    feas = [t for t in data if t.feasible]
    return min(feas, key=lambda t: t.makespan) if feas else data[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="Chen2011Big_11112")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--max-sites", type=int, default=60,
                    help="single-decision labels measured per round")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--out", default="runs/rsi_agent")
    args = ap.parse_args()

    from rsi.backends import from_env
    backend = from_env()
    if backend is None:
        raise SystemExit("set RSI_LLM_PATH to a local model, or an OpenAI-compatible endpoint")
    print(f"backend: {backend.name}")

    roller = Roller(args.instance)
    print(f"instance {args.instance}: {structure_of(roller)}")

    gat: Optional[float] = None
    try:
        from rsi.evaluator import Evaluator
        from rsi.program import DispatchProgram
        res = Evaluator().run(args.instance, DispatchProgram(weights={"b_nn": 1.0}, name="gat"))
        gat = res.makespan if res.success else None
    except Exception:  # noqa: BLE001
        pass
    print(f"trained GAT policy on this instance: {gat if gat is not None else 'n/a'}")

    # ---------------------------------------------------------------- seed labels
    programs = rule_programs()
    data: List[Trajectory] = []
    print("\n[1] seeding labels with classic dispatching rules")
    for name, prog in programs.items():
        ms, actions = rollout_rule(roller, prog)
        data.append(Trajectory(id=len(data), actions=actions, makespan=ms, origin="pdr",
                               label=name))
        print(f"    id {len(data)-1}  {name:5s}  makespan="
              f"{('infeasible' if ms is None else f'{ms:.1f}')}  steps={len(actions)}")

    library: List[dict] = []
    insights: List[str] = []
    curve: List[dict] = []

    # -------------------------------------------------------------------- rounds
    for r in range(args.rounds):
        t0 = time.time()
        best = best_of(data)
        base_prog = programs["LRPT"]

        # 1. measured single-decision labels around the current best
        table = branch_table(roller, best.actions, base_prog, max_sites=args.max_sites)
        n_better = sum(1 for x in table
                       if x["makespan"] is not None and best.makespan is not None
                       and x["makespan"] < best.makespan - 1e-9)
        best_branch = min((x["makespan"] for x in table if x["makespan"] is not None),
                          default=None)

        # 2. reflect: the model reads the measured labels and proposes an edit set
        rows = trace(roller, best.actions, max_rows=12)
        msgs = build_edit_prompt(args.instance, structure_of(roller), data, best, rows,
                                 table, library, insights)
        prop, text = None, ""
        for attempt in range(2):
            text = backend.chat(msgs, max_new_tokens=args.max_tokens,
                                temperature=args.temperature, json_only=True)
            prop = parse_proposal(text)
            if prop is not None:
                break
            msgs = msgs + [{"role": "assistant", "content": text[:300]},
                           {"role": "user", "content":
                            "Not the required JSON. Reply with JSON only, using step "
                            "numbers and pick indices that exist in the trace."}]

        print(f"\n  round {r}: best id {best.id} makespan {best.makespan:.1f} | "
              f"measured branches {len(table)} ({n_better} better, best "
              f"{('n/a' if best_branch is None else f'{best_branch:.1f}')})")
        if prop is None:
            print("    model produced no usable edit set")
            curve.append({"round": r, "usable": False, "raw": text[:300],
                          "n_branches": len(table), "n_better": n_better})
            continue

        # 3. execute + label
        fb = programs[prop["fallback"]]
        ms, actions, info = execute(roller, best.actions, prop["edits"], fb)
        if "bad_pick" in info:
            step, pick, n_opt = info["bad_pick"]
            library.append({"edits": prop["edits"], "fallback": prop["fallback"],
                            "makespan": None})
            print(f"    invalid pick {pick} at step {step} (only {n_opt} options)")
            curve.append({"round": r, "usable": True, "invalid": True, "n_branches": len(table),
                          "n_better": n_better})
            continue

        traj = Trajectory(id=len(data), actions=actions, makespan=ms, origin="agent",
                          label=prop["hypothesis"] or str(prop["edits"]),
                          parent=best.id, edits=prop["edits"],
                          note=f"fallback={prop['fallback']}")
        data.append(traj)
        improved = ms is not None and (best.makespan is None or ms < best.makespan - 1e-9)
        diff = structural_diff(best.actions, best.makespan, actions, ms)
        library.append({"edits": prop["edits"], "fallback": prop["fallback"],
                        "makespan": ms})
        if improved:
            insights.append(f"agent edit {prop['edits']} gave {best.makespan:.1f} -> {ms:.1f}")
        else:
            insights.append(f"agent edit {prop['edits']} gave no gain "
                            f"({('infeasible' if ms is None else f'{ms:.1f}')} vs "
                            f"{best.makespan:.1f}); the best measured branch was "
                            f"{('n/a' if best_branch is None else f'{best_branch:.1f}')}")
        print(f"    hypothesis: {prop['hypothesis']}")
        print(f"    agent edits {[(e['step'], e['pick']) for e in prop['edits']]} "
              f"fallback={prop['fallback']} -> labelled id {traj.id}: makespan="
              f"{('infeasible' if ms is None else f'{ms:.1f}')}  "
              f"{'NEW BEST' if improved else 'no gain'}")
        print(f"    comparison: {diff}")

        # 4. always add the best measured branch as a label too: it is real information,
        #    and comparing it with the model's choice is how the loop measures the model
        adopted = improved
        if not improved and best_branch is not None and best_branch < best.makespan - 1e-9:
            bsrc = next(x for x in table if x["makespan"] == best_branch)
            ms2, a2, _ = execute(roller, best.actions,
                                 [{"step": bsrc["step"], "pick": bsrc["pick"]}], fb)
            if ms2 is not None:
                data.append(Trajectory(id=len(data), actions=a2, makespan=ms2,
                                       origin="branch",
                                       label=f"best measured branch at step {bsrc['step']}",
                                       parent=best.id,
                                       edits=[{"step": bsrc["step"], "pick": bsrc["pick"]}]))
                adopted = True
                print(f"    (best measured branch also added as label "
                      f"id {len(data)-1}: {ms2:.1f})")

        curve.append({"round": r, "usable": True, "proposal": prop,
                      "base_id": best.id, "base_ms": best.makespan,
                      "new_id": traj.id, "new_ms": ms, "improved": improved,
                      "best_branch": best_branch, "adopted": adopted,
                      "n_branches": len(table), "n_better": n_better,
                      "dataset_size": len(data), "seconds": round(time.time() - t0, 1)})

    # -------------------------------------------------------------------- report
    best = best_of(data)
    print("\n[3] result")
    for t in sorted([x for x in data if x.feasible], key=lambda x: x.makespan)[:6]:
        print(f"    id {t.id:2d}  {t.makespan:7.1f}  {t.origin:5s}  {t.label[:58]}")
    print(f"  dataset: {len(data)} labelled trajectories "
          f"({len(data) - len(programs)} written by the agent)")
    print(f"  best: {best.makespan:.1f} (id {best.id}, origin {best.origin})")
    if gat is not None:
        print(f"  trained GAT: {gat:.1f}   "
              f"({(gat - best.makespan) / gat * 100:+.1f}% better than GAT)")
    print("  edit sets tried:")
    for r in library:
        got = "infeasible" if r["makespan"] is None else f"{r['makespan']:.1f}"
        print(f"    {str(r.get('edits'))[:60]:62s} -> {got}")

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f"{args.instance}.json")
    with open(out, "w") as fh:
        json.dump({"instance": args.instance, "gat": gat, "curve": curve,
                   "library": library, "insights": insights,
                   "dataset": [t.to_dict(with_actions=(t.id == best.id)) for t in data],
                   "best": best.to_dict(with_actions=True)}, fh, indent=2,
                  ensure_ascii=False)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
