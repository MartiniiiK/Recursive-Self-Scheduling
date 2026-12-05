"""Can the language model make a good *single-step* choice when the state is in front of it?

The whole "let the model generate a trajectory instead of patching one" direction rests on one
assumption: at a given decision point, shown the enabled candidates and their measured
features, the model picks one of the better ones.  If it cannot, sequential generation is
hopeless and no amount of skill-library organisation will rescue it.

This script measures that assumption directly and exactly.  For a sample of decision points on
an incumbent trajectory it enumerates *every* candidate at that state, runs the schedule to
completion for each, and records the resulting makespan.  That table is ground truth.  The
model is then asked, one decision point at a time, which candidate it would take, and its
answer is scored against the table.

Three quantities matter:

    regret      = makespan(model's pick) - makespan(best candidate at that state)
    rank        = position of the model's pick among the candidates sorted by makespan
    rule regret = the same for the incumbent rule's own choice, i.e. what the loop does today

The incumbent rule is the control, not a benchmark: it is exactly the behaviour we already
have, so "the model beats the rule in regret" means the model carries information the rule does
not, and "it ties" means it does not.

Note the caveat: a single-step choice is not a whole policy, because the rule finishes the
suffix and can partly compensate.  So low regret is necessary, not sufficient.  But high regret
is decisive against generation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

sys.path.insert(0, "/home/kyle/RSS")

from rsi.agent import execute, trace  # noqa: E402
from rsi.program import DispatchProgram, seed_programs  # noqa: E402
from rsi.rollout import Roller  # noqa: E402

RULES = ("SPT", "SRPT", "LRPT", "FIFO")

SYSTEM = """你在一个制造系统里做调度决策。系统按事件推进时钟，每个决策点上有一个候选变迁集合，
你必须选一个执行。目标是把整批工件的总完工期压到最小。

你会看到：当前总完工期的参考值、这个决策点上的所有候选，以及每个候选的三个特征：

  工序时间   执行这个变迁要花的时间
  剩余关键路径  从它的输出往后还剩的最长加工路径
  时钟推进   如果现在执行它，时钟会前进多少

只输出一个 JSON 对象，不要解释：

  {"pick": <候选序号>, "why": "一句话"}"""


def summarise(inst: str, incumbent_ms: float, step: int, rows: List[dict],
              table: Dict[int, float], rule_pick: int) -> str:
    lines = [f"系统：{inst}", f"沿当前这条路径走到决策点 {step} 时，总完工期参考值是 "
             f"{incumbent_ms:.0f}。", f"这个决策点上的候选（共 {len(rows)} 个）："]
    for r in rows:
        o = r
        lines.append(f"  [{o['pick']}] 工序时间 {o.get('op', 0):.1f}，"
                     f"剩余关键路径 {o.get('cp', 0):.1f}，"
                     f"时钟推进 {o.get('delta', 0):.1f}"
                     f"{'（当前这样做）' if o['pick'] == rule_pick else ''}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="Chen2011Big_11112")
    ap.add_argument("--points", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="/home/kyle/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--backend", default="llm", choices=("llm", "none"))
    ap.add_argument("--out", default="runs/step_policy")
    args = ap.parse_args()

    import random
    rng = random.Random(args.seed)

    roller = Roller(args.instance)
    programs = {p.name: p for p in seed_programs() if p.name in RULES}
    best = None
    for name, prog in programs.items():
        ms, acts, _ = execute(roller, [], [], prog)
        if ms is not None and (best is None or ms < best[0]):
            best = (ms, acts, name, prog)
    incumbent_ms, acts, rule_name, fallback = best
    print(f"instance {args.instance}: incumbent {rule_name} makespan {incumbent_ms:.0f}, "
          f"{len(acts)} decisions")

    backend = None
    if args.backend == "llm":
        os.environ.setdefault("RSI_LLM_PATH", args.model)
        from rsi.backends import from_env
        backend = from_env()
        if backend is None:
            raise SystemExit("no backend; use --backend none")
        print(f"backend: {backend.name}")

    rows_all = trace(roller, acts, max_rows=400, only_decision_points=False)
    picks = list(range(len(rows_all)))
    rng.shuffle(picks)
    picks = sorted(picks[: args.points])

    out: List[dict] = []
    for idx in picks:
        row = rows_all[idx]
        step = row["step"]
        rule_pick = row["chosen_pick"]
        # ground truth: every candidate at this state, completed by the same rule afterwards
        table: Dict[int, float] = {}
        for o in row["options"]:
            ms, _a, _i = execute(roller, acts, [{"step": step, "pick": o["pick"]}],
                                 fallback)
            if ms is not None:
                table[o["pick"]] = float(ms)
        if rule_pick not in table or len(table) < 2:
            continue
        best_pick = min(table, key=lambda k: table[k])
        best_ms = table[best_pick]

        rec = {"step": step, "rule_pick": rule_pick, "best_pick": best_pick,
               "ms": table, "best_ms": best_ms,
               "rule_regret": round(table[rule_pick] - best_ms, 2),
               "spread": round(max(table.values()) - best_ms, 2)}

        if backend is not None:
            user = summarise(args.instance, incumbent_ms, step, row["options"], table,
                             rule_pick)
            text = backend.chat([{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": user + "\n\n只输出 JSON。"}],
                                max_new_tokens=90, temperature=0.0, json_only=True)
            pick = _pick_from(text, {o["pick"] for o in row["options"]})
            if pick is not None and pick in table:
                order = sorted(table, key=lambda k: table[k])
                rec["llm_pick"] = pick
                rec["llm_regret"] = round(table[pick] - best_ms, 2)
                rec["llm_rank"] = order.index(pick) + 1
                rec["n_cand"] = len(order)
            else:
                rec["llm_pick"] = None
                rec["llm_regret"] = None
                rec["llm_rank"] = None
                rec["n_cand"] = len(table)
        out.append(rec)
        print(f"  step {step:3d} cand {len(table)}  spread {rec['spread']:6.1f}  "
              f"rule regret {rec['rule_regret']:6.1f}"
              + (f"  llm regret {rec['llm_regret']:6.1f} rank {rec['llm_rank']}"
                 if rec.get("llm_regret") is not None else ""), flush=True)

    def stats(key: str) -> str:
        vals = [r[key] for r in out if r.get(key) is not None]
        if not vals:
            return "n/a"
        vals_sorted = sorted(vals)
        mean = sum(vals) / len(vals)
        med = vals_sorted[len(vals) // 2]
        hit = sum(1 for v in vals if v <= 1e-9)
        return (f"n={len(vals)}  mean={mean:6.1f}  median={med:6.1f}  "
                f"exactly-best={hit}/{len(vals)}")

    print("\n[regret summary]  regret = makespan(pick) - makespan(best candidate)")
    print(f"  incumbent rule : {stats('rule_regret')}")
    if backend is not None:
        print(f"  language model : {stats('llm_regret')}")
        ranks = [r["llm_rank"] for r in out if r.get("llm_rank")]
        if ranks:
            top2 = sum(1 for k, r in zip(ranks, [r for r in out if r.get("llm_rank")])
                       if k <= min(2, r["n_cand"]))
            print(f"  model in top-2 : {top2}/{len(ranks)}")
        better = sum(1 for r in out if r.get("llm_regret") is not None
                     and r["llm_regret"] < r["rule_regret"] - 1e-9)
        worse = sum(1 for r in out if r.get("llm_regret") is not None
                    and r["llm_regret"] > r["rule_regret"] + 1e-9)
        print(f"  model < rule on {better} points, > rule on {worse} points")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.instance}-s{args.seed}.json")
    with open(path, "w") as fh:
        json.dump({"instance": args.instance, "rule": rule_name,
                   "incumbent_ms": incumbent_ms, "points": out}, fh, indent=2)
    print(f"\nwrote {path}")


def _pick_from(text: str, valid) -> Optional[int]:
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    blob = None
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
                blob = text[start:i + 1]
                break
    if not blob:
        return None
    try:
        raw = json.loads(blob)
    except Exception:  # noqa: BLE001
        return None
    try:
        p = int(raw.get("pick"))
    except (TypeError, ValueError):
        return None
    return p if p in valid else None


if __name__ == "__main__":
    main()
