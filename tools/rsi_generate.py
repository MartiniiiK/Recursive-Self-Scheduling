"""Let the language model drive a whole schedule, one decision at a time.

This is the operator the skill-library discussion points at: instead of pinning a few decisions
of an existing trajectory, the model is placed at the simulator and asked what to do next.
Each turn it sees only the candidates currently enabled and their features, chooses one, the
simulator advances, and the next state decides the next question.  The rollout ends when the
marking reaches the goal, or when no transition is enabled, which is a deadlock.

Why this is a different operator from a pinned edit.  A pinned edit chooses k decisions
*simultaneously* using the candidate sets of the trajectory being edited, so it has to guess
the states its own choices will create.  A rollout chooses each decision conditioned on the
state that actually occurred.  The first is a point in a product space evaluated at states
that will not exist; the second is a policy.

Cost is not a constraint here by instruction: every decision costs one call, which is the
inherent shape of an agent in the loop.

What is measured: the makespan of each generated trajectory, whether it deadlocks and where,
and how often the model's pick agrees with the rule that produced the incumbent.  A deadlocked
trajectory is kept as evidence and can never be returned as a solution, which mirrors the rule
that a regression must not replace the incumbent.

The prompt is kept short on purpose.  The net summary and the feature glossary live in the
system message, and each turn carries only the progress and the current candidates, so a
36-decision schedule costs 36 short calls rather than 36 full net descriptions.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Optional

sys.path.insert(0, "/home/kyle/RSS")

from rsi.features import FEATURE_NAMES  # noqa: E402
from rsi.program import DispatchProgram, seed_programs  # noqa: E402
from rsi.rollout import Roller  # noqa: E402

RULES = ("SPT", "SRPT", "LRPT", "FIFO")

SYSTEM = """你是制造系统的调度器。系统按事件推进时钟：工序完成时时钟前进，同时可能有多个变迁
可以执行。你每次只做一个决策：从当前可以执行的变迁里选一个。

系统概况：{n_p} 个库所，{n_t} 个变迁，{n_jobs} 个工件，总工时 {work:.0f}，
单工序最长 {max_op:.0f}，平均 {mean_op:.2f}，关键路径 {cp:.0f}。

每个候选给三个数字：
  剩余关键路径 —— 从它的输出往后还剩的最长加工路径，越大表示这条链越压不得
  工序时间 —— 执行它要占用的时间
  时钟推进 —— 如果现在执行它，时钟会前进多少，越小表示越不会把时钟往后推

目标：让整批工件全部完成的总完工期最小。总完工期等于每次时钟推进之和。

只输出一个 JSON 对象，不要解释：{{"pick": <候选序号>}}"""


def signature_line(r: Roller) -> str:
    pf = r.pf
    import numpy as np
    job = np.asarray(pf.job_work, dtype=float)
    return (f"{pf.n_p} 库所 / {pf.n_t} 变迁 / {pf.n_jobs} 工件 / 总工时 {job.sum():.0f}")


def system_prompt(r: Roller, principle: str = "") -> str:
    import numpy as np
    pf = r.pf
    job = np.asarray(pf.job_work, dtype=float)
    base = SYSTEM.format(n_p=pf.n_p, n_t=pf.n_t, n_jobs=pf.n_jobs,
                         work=float(job.sum()), max_op=float(pf.op_times.max()),
                         mean_op=float(pf.op_times.mean()), cp=float(pf.cp_max))
    if principle.strip():
        base += ("\n\n必须遵循的原则：\n" + principle.strip()
                 + "\n在每一个决策点都按这条原则判断，不要凭直觉。")
    return base


def render_decision(step: int, clock: float, work_done: float, work_total: float,
                    cand: List[int], feats: Dict) -> str:
    lines = [f"第 {step} 个决策点。时钟已经走到 {clock:.1f}，"
             f"已完成工序工时 {work_done:.0f} / {work_total:.0f}。",
             f"现在可以执行的候选（共 {len(cand)} 个）："]
    # `feats` maps a feature name to an array over candidates, not the other way round
    cp = feats.get("t_cp")
    op = feats.get("t_op")
    dl = feats.get("t_delta")
    for j, _t in enumerate(cand):
        lines.append(f"  [{j}] 剩余关键路径 {float(cp[j]):.1f}，"
                     f"工序时间 {float(op[j]):.1f}，"
                     f"时钟推进 {float(dl[j]):.1f}")
    return "\n".join(lines)


def rollout(roller: Roller, backend, fallback: DispatchProgram, temperature: float,
            principle: str = "", max_decisions: int = 4000) -> dict:
    """One generated schedule, decided step by step by the model."""
    sim = roller.reset(roller.M0, roller.R0)
    ctx = roller.ctx()
    acts: List[int] = []
    log: List[dict] = []
    clock = 0.0
    work_total = float(roller.pf.job_work.sum())
    work_done = 0.0
    n_invalid = 0

    while len(acts) < max_decisions:
        mask = roller.enabled(sim)
        cand, _, feats = roller.prior(fallback, sim, ctx, mask)
        if not cand:
            return {"makespan": None, "acts": acts, "log": log, "deadlock_at": len(acts),
                    "clock": clock, "n_invalid": n_invalid, "work_done": work_done}
        ctx["tick"] += 1
        for t in cand:
            ctx["fifo_first"].setdefault(t, ctx["tick"])

        rule_pick = int(fallback.select(cand, feats))
        rule_index = int(list(cand).index(rule_pick))

        user = render_decision(len(acts), clock, work_done, work_total, list(cand), feats)
        text = backend.chat([{"role": "system",
                              "content": system_prompt(roller, principle)},
                             {"role": "user", "content": user + "\n\n只输出 JSON。"}],
                            max_new_tokens=40, temperature=temperature, json_only=True)
        idx = _pick_index(text, len(cand))
        if idx is None:
            idx = rule_index
            n_invalid += 1
        a = int(cand[idx])
        log.append({"step": len(acts), "n_cand": len(cand), "pick": idx,
                    "rule_index": rule_index, "agrees": idx == rule_index,
                    "invalid": idx is None, "clock": clock})

        _, _, _, done, info = sim.step(a)
        clock += float(info.get("makespan_increment", 0.0))
        pl = roller.pf.op_place_of[a] if a < roller.pf.n_t else -1
        if pl >= 0:
            work_done += float(roller.pf.op_times[pl])
        acts.append(a)
        if done:
            ok = bool(info.get("success"))
            return {"makespan": clock if ok else None, "acts": acts, "log": log,
                    "deadlock_at": None if ok else len(acts), "clock": clock,
                    "n_invalid": n_invalid, "work_done": work_done}
    return {"makespan": None, "acts": acts, "log": log, "deadlock_at": len(acts),
            "clock": clock, "n_invalid": n_invalid, "work_done": work_done}


def _pick_index(text: str, n: int) -> Optional[int]:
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
        idx = int(raw.get("pick"))
    except (TypeError, ValueError):
        return None
    return idx if 0 <= idx < n else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="Chen2011Big_11112")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--model", default="/home/kyle/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--out", default="runs/rsi_generate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--principle", default="",
                    help="text injected into the system prompt as a rule to follow")
    args = ap.parse_args()

    import random
    import torch
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    roller = Roller(args.instance)
    programs = {p.name: p for p in seed_programs() if p.name in RULES}
    fallback = programs["LRPT"]
    seeds = {}
    for name, prog in programs.items():
        ms, _a, _i = _run_rule(roller, prog)
        seeds[name] = ms
    best_seed = min((v, k) for k, v in seeds.items() if v is not None)
    print(f"instance {args.instance}")
    print("  seed rules: " + ", ".join(f"{k}={v if v is None else round(v)}"
                                       for k, v in seeds.items()))
    print(f"  best seed {best_seed[1]} = {best_seed[0]:.0f}")

    os.environ.setdefault("RSI_LLM_PATH", args.model)
    from rsi.backends import from_env
    backend = from_env()
    if backend is None:
        raise SystemExit("no backend; set RSI_LLM_PATH")
    print(f"  backend: {backend.name}")

    results = []
    for i in range(args.samples):
        # a fresh temperature draw per sample; the seed only fixes the fallback path
        torch.manual_seed(args.seed * 1000 + i)
        res = rollout(roller, backend, fallback, args.temperature, args.principle)
        agree = sum(1 for r in res["log"] if r["agrees"])
        n = max(1, len(res["log"]))
        results.append({"sample": i, "makespan": res["makespan"],
                        "decisions": len(res["acts"]),
                        "deadlock_at": res["deadlock_at"],
                        "clock": res["clock"], "invalid": res["n_invalid"],
                        "agree_with_rule": round(agree / n, 3),
                        "work_fraction": round(res["work_done"]
                                               / float(roller.pf.job_work.sum()), 3),
                        "acts": res["acts"], "log": res["log"]})
        ms = res["makespan"]
        verdict = (f"makespan {ms:.0f}" if ms is not None
                   else f"deadlock at decision {res['deadlock_at']} "
                        f"(clock {res['clock']:.0f}, "
                        f"{res['work_done'] / float(roller.pf.job_work.sum()) * 100:.0f}% work done)")
        print(f"  sample {i}: {verdict}  decisions={len(res['acts'])}  "
              f"agrees-with-LRPT={agree}/{n}  invalid-json={res['n_invalid']}", flush=True)

    done = [r for r in results if r["makespan"] is not None]
    print(f"\n[summary] {len(done)}/{len(results)} trajectories completed")
    if done:
        best = min(done, key=lambda r: r["makespan"])
        print(f"  best generated makespan {best['makespan']:.0f} "
              f"(sample {best['sample']}, {best['decisions']} decisions)")
        print(f"  best seed rule          {best_seed[0]:.0f} ({best_seed[1]})")
    dead = [r for r in results if r["makespan"] is None]
    if dead:
        print(f"  deadlocked: {len(dead)}, one at {dead[0]['deadlock_at']} decisions "
              f"with {dead[0]['work_fraction'] * 100:.0f}% of the work done")

    os.makedirs(args.out, exist_ok=True)
    tagp = "-prin" if args.principle.strip() else ""
    path = os.path.join(args.out,
                        f"{args.instance}-t{args.temperature}-s{args.seed}{tagp}.json")
    with open(path, "w") as fh:
        json.dump({"instance": args.instance, "seed_rules": seeds,
                   "best_seed": {"name": best_seed[1], "ms": best_seed[0]},
                   "temperature": args.temperature, "samples": results}, fh,
                  indent=2)
    print(f"  wrote {path}")


def _run_rule(roller: Roller, prog: DispatchProgram):
    from rsi.agent import execute
    return execute(roller, [], [], prog)


if __name__ == "__main__":
    main()
