"""Render a timed Petri net as a complete, compact, instance-name-free description.

This is the *only* thing the model sees about the system, so it has to be complete
enough to reason about scheduling and compact enough to fit comfortably in a prompt.

What is included, and why:

* **结构摘要** -- job/resource/transition/place counts, critical-path length, total work,
  depth ratio, contention.  These are the numbers that decide which ordering principle
  is plausible; they are also the input features of any regression baseline, so the
  language model gets exactly the same information.
* **工件链** -- for every job, its lot size and the ordered list of operation durations.
  A chain is the object a dispatcher actually reasons about ("this job still has 4, 3, 8").
* **资源** -- capacity and which transitions compete for it.  Contention is where the
  makespan is won or lost.
* **变迁表** -- every transition with its inputs and outputs, marking place *kind*.
  This is what makes the description complete rather than summary: the model can
  reconstruct the flow graph.
* **初始/目标标识** -- compact, nonzero entries only.

Nothing here mentions the instance name, a previous schedule, or any score, so the model
cannot memorise an answer.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .features import PNFeatures


def _kind(pf: PNFeatures, p: int) -> str:
    if pf.is_res[p]:
        return "R"
    if pf.op_times[p] > 0:
        return "P"
    return "C"


def _num(x: float) -> str:
    return str(int(x)) if abs(x - round(x)) < 1e-9 else f"{x:g}"


def job_chains(pf: PNFeatures) -> List[dict]:
    """Ordered operation durations per job, with lot size."""
    jobs: List[dict] = []
    for j in range(pf.n_jobs):
        ts = [t for t in range(pf.n_t) if int(pf.job_of[t]) == j]
        # chain order = longest remaining path first
        ts.sort(key=lambda t: -pf.cp_after[t])
        ops = [float(pf.op_times[pf.op_place_of[t]]) for t in ts
               if pf.op_place_of[t] >= 0 and pf.op_times[pf.op_place_of[t]] > 0]
        if not ops:
            continue
        # lot size: tokens at the job's start place (a place with StartM>0, GoalM==0)
        lot = 0
        for p in range(pf.n_p):
            if pf.job_of_place[p] == j and pf.pn.StartM[p] > 0 and pf.pn.GoalM[p] == 0:
                lot = max(lot, int(pf.pn.StartM[p]))
        jobs.append({"job": j, "lot": lot or 1,
                     "ops": [_num(x) for x in ops],
                     "work": _num(float(sum(ops)))})
    return jobs


def resources(pf: PNFeatures) -> List[dict]:
    out = []
    for p in range(pf.n_p):
        if not pf.is_res[p]:
            continue
        users = [t for t in range(pf.n_t) if pf.lminus[p, t] > 0]
        out.append({"id": p, "cap": int(pf.pn.StartM[p]),
                    "used_by": users, "n_users": len(users)})
    out.sort(key=lambda r: -r["n_users"])
    return out


def transition_lines(pf: PNFeatures) -> List[str]:
    lines = []
    for t in range(pf.n_t):
        ins = [f"{p}{_kind(pf, p)}" for p in pf.pre_places[t]]
        outs = []
        for p in pf.post_places[t]:
            tag = _kind(pf, p)
            if tag == "P":
                outs.append(f"{p}P({_num(float(pf.op_times[p]))})")
            else:
                outs.append(f"{p}{tag}")
        job = int(pf.job_of[t])
        chain = f"J{job}" if job >= 0 else "-"
        lines.append(f"  t{t:<3d} {chain:>3s}  in[{' '.join(ins)}] -> out[{' '.join(outs)}]")
    return lines


def marking_lines(pf: PNFeatures) -> List[str]:
    def fmt(vec, label):
        parts = [f"{p}:{int(v)}" for p, v in enumerate(vec) if int(v) > 0]
        return f"  {label}  " + (" ".join(parts) if parts else "(empty)")
    return [fmt(pf.pn.StartM, "StartM"), fmt(pf.pn.GoalM, "GoalM")]


def describe(pf: PNFeatures) -> str:
    """Full structural description as plain text."""
    total_work = float(pf.job_work.sum())
    shared = sum(1 for p in range(pf.n_p)
                 if pf.is_res[p] and int((pf.lminus[p] > 0).sum()) > 1)
    n_res = int(pf.is_res.sum())
    lines: List[str] = []
    lines.append("== 结构摘要 ==")
    lines.append(f"  工件 {pf.n_jobs} | 资源 {n_res} | 变迁 {pf.n_t} | 库所 {pf.n_p}")
    lines.append(f"  关键路径 {_num(pf.cp_max)} | 总工作量 {_num(total_work)} | "
                 f"深度比 {pf.cp_max / max(total_work, 1e-9):.3f} | "
                 f"争用资源 {shared}/{max(n_res, 1)}")
    lots = [j["lot"] for j in job_chains(pf)]
    lines.append(f"  批量 {lots} | 每工件工序数 "
                 f"{[len(j['ops']) for j in job_chains(pf)]}")
    lines.append("")
    lines.append("== 工件链（每行一个工件：批量, 该工件各道工序的加工时长，按先后顺序） ==")
    for j in job_chains(pf):
        lines.append(f"  J{j['job']}  批量={j['lot']}  "
                     f"工序={' -> '.join(j['ops'])}  该工件总工作量={j['work']}")
    lines.append("")
    lines.append("== 资源（容量与争夺它的变迁数；按争用从高到低） ==")
    for r in resources(pf):
        ids = " ".join(f"t{t}" for t in r["used_by"][:14])
        more = f" ...(+{r['n_users'] - 14})" if r["n_users"] > 14 else ""
        lines.append(f"  R{r['id']}  容量={r['cap']}  {r['n_users']} 个变迁用它: {ids}{more}")
    lines.append("")
    lines.append("== 变迁表（J 表示该变迁属于哪个工件；P=加工库所，P(时长)表示产出托肯"
                 "带多长剩余时间；R=资源库所，C=控制库所） ==")
    lines.extend(transition_lines(pf))
    lines.append("")
    lines.append("== 初始与目标标识（只列非零） ==")
    lines.extend(marking_lines(pf))
    return "\n".join(lines)


def describe_json(pf: PNFeatures) -> dict:
    """Same content as a JSON object, for machine consumption / ablations."""
    return {"n_jobs": int(pf.n_jobs), "n_resources": int(pf.is_res.sum()),
            "n_transitions": int(pf.n_t), "n_places": int(pf.n_p),
            "cp_max": round(float(pf.cp_max), 3),
            "total_work": round(float(pf.job_work.sum()), 3),
            "depth_ratio": round(float(pf.cp_max) / max(float(pf.job_work.sum()), 1e-9), 4),
            "contention": round(sum(1 for p in range(pf.n_p) if pf.is_res[p]
                                    and int((pf.lminus[p] > 0).sum()) > 1)
                                / max(int(pf.is_res.sum()), 1), 4),
            "jobs": job_chains(pf), "resources": resources(pf),
            "start": {str(p): int(v) for p, v in enumerate(pf.pn.StartM) if int(v) > 0},
            "goal": {str(p): int(v) for p, v in enumerate(pf.pn.GoalM) if int(v) > 0},
            }
