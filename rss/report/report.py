"""Markdown reports.

Two shapes are fixed by the handoff: the per-round table (round-begin, this
round's best candidate, round-end delivery, completions over candidates, change
and source, cumulative inference / simulation) and the per-instance summary
(initial, final, rounds, rounds with a strict improvement, final trace).  The
same table is emitted for every arm so that a degraded round is visible as
``candidate_best_J > round_begin_J`` instead of disappearing into an average.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from rss.replay.ledger import InstanceLedger


def _num(x: Optional[float]) -> str:
    if x is None:
        return "—"
    return f"{x:.2f}" if abs(x - round(x)) > 1e-9 else f"{x:.0f}"


def ledger_table(led: InstanceLedger, seed: str = "") -> str:
    name = led.instance + (f" / {seed}" if seed else "")
    head = ("| 实例 / 种子 | 轮次 | 轮初最优 J | 本轮新候选最佳 J | 轮末交付 J | "
            "完工数 / 候选数 | 变更与来源 | 累计本地推理 / 仿真步数 |\n"
            "|---|---:|---:|---:|---:|---|---|---|")
    rows = []
    for r in led.rows:
        if r.feasible_gain:
            change = "首次可行（无→有）"
        elif r.improved:
            change = "严格改进"
        elif r.degraded:
            change = "尝试更慢，回退"
        elif r.n_completed == 0:
            change = "全部失败"
        else:
            change = "同分/无改进"
        src = change + ("；" + ",".join(s for s in r.sources if s) if r.sources else "")
        rows.append(f"| {name} | {r.round} | {_num(r.begin_J)} | "
                    f"{_num(r.candidate_best_J)} | {_num(r.end_J)} | "
                    f"{r.n_completed} / {r.n_candidates} | {src} | "
                    f"{r.cost['cum_decisions']} / {r.cost['cum_sim_steps']} |")
    return "\n".join([head] + rows)


def instance_summary(led: InstanceLedger) -> dict:
    s = led.summary()
    ff = s["first_feasible_J"]
    ff_round = s["first_feasible_round"]
    return {"实例": led.instance, "起点": _start_label(s),
            "起始 J": _num(s["initial_J"]),
            "首次可行": ("—" if ff is None else
                       f"{_num(ff)}（第 {ff_round} 轮）"),
            "最终 J": _num(s["final_J"]),
            "首次可行后改善": _num(s["delta_from_first_feasible"]),
            "轮数": s["rounds"],
            "严格改进轮次": ",".join(str(x) for x in s["improved_rounds"]) or "无",
            "最终轨迹 ID": s["final_trace"][:48] + ("…" if len(s["final_trace"]) > 48 else ""),
            "最终来源": s["final_source"],
            "回放通过": ("是" if led.replay_ok else
                         ("否" if led.replay_ok is False else "—"))}


def _start_label(s: dict) -> str:
    """Where the run started, including the honest ``infeasible`` case.

    When the rollout produced no feasible trajectory the start is not a makespan
    at all: it stays ``None`` and the loop's own first feasible schedule is
    reported separately, so "infeasible → feasible" is never read as a makespan
    gain.
    """
    if not s.get("started_feasible"):
        return "无可行解（rollout）"
    src = s.get("start_source") or "rollout"
    return f"rollout 库 J={_num(s.get('initial_J'))}"


def summary_table(ledgers: Sequence[InstanceLedger]) -> str:
    """Per-instance delivery, with the best rule-based makespan for calibration.

    The PDR column is a display reference only: it is computed after the fact and
    never entered a prompt, a candidate choice or a stopping decision.
    """
    from rss.baselines.pdr import reference_table
    head = ("| 实例 | 起点 | 起始 J | 首次可行 | 最终 J | 首次可行后改善 | 最佳 PDR | "
            "最终/最佳PDR | 轮数 | 严格改进轮次 | 最终轨迹 ID | 最终来源 | 回放通过 |\n"
            "|---|---|---:|---|---:|---:|---:|---:|---:|---|---|---|---|")
    rows = []
    for led in ledgers:
        s = instance_summary(led)
        try:
            ref = reference_table(led.instance)
            bp = ref.get("best_PDR")
        except Exception:
            bp = None
        ratio = ("—" if bp is None or s["最终 J"] == "—"
                 else f"{float(s['最终 J']) / bp:.3f}")
        rows.append(f"| {s['实例']} | {s['起点']} | {s['起始 J']} | {s['首次可行']} | "
                    f"{s['最终 J']} | {s['首次可行后改善']} | "
                    f"{_num(bp)} | {ratio} | "
                    f"{s['轮数']} | {s['严格改进轮次']} | {s['最终轨迹 ID']} | "
                    f"{s['最终来源']} | {s['回放通过']} |")
    return "\n".join([head] + rows)


def pdr_reference_md(instances: Sequence[str],
                     finals: Optional[Dict[str, Optional[float]]] = None) -> str:
    """Full rule breakdown, marked as a display-only reference."""
    from rss.baselines.pdr import REFERENCE_RULES, reference_table
    finals = finals or {}
    head = ("| 实例 | " + " | ".join(REFERENCE_RULES) +
            " | PPO-greedy | 最佳 PDR | 本次最终 J | 最终/最佳PDR |\n" +
            "|---|" + "---:|" * (len(REFERENCE_RULES) + 4))
    rows = []
    for name in instances:
        ref = reference_table(name)
        fin = finals.get(name)
        bp = ref.get("best_PDR")
        ratio = ("—" if bp is None or fin is None else f"{fin / bp:.3f}")
        rows.append("| " + name + " | " +
                    " | ".join(_num(ref.get(r)) for r in REFERENCE_RULES) + " | " +
                    f"{_num(ref.get('PPO-greedy'))} | {_num(bp)} | {_num(fin)} | "
                    f"{ratio} |")
    return ("### PDR 参照（仅显示，不参与 RSI 的选候选/停止/验收）\n\n" +
            "SPT 即经典贪心最短加工时间规则；PPO-greedy 是随仓库发布的 PPO 网络 argmax 解码。\n\n" +
            "\n".join([head] + rows))


def control_table(result: Dict, instance: str) -> str:
    """The agent's per-round budget decision, its source, and its reason.

    Kept separate from the per-round makespan table so the required columns stay
    comparable across arms while the controller's judgement is still auditable.
    """
    rows = [d for d in result.get("decisions", [])
            if d.get("instance") == instance]
    lines = ["### 预算控制记录", "",
             "| 轮次 | Agent 决定候选数 | 继续 | 来源 | 理由 |",
             "|---:|---:|---|---|---|"]
    for d in rows:
        lines.append(f"| {d['round']} | {d['n_candidates']} | "
                     f"{'是' if d['continue'] else '否'} | {d['source']} | "
                     f"{str(d.get('reason', ''))[:90]} |")
    stop = (result.get("stop") or {}).get(instance)
    if stop:
        lines += ["", f"停止：{'是' if stop.get('stopped') else '否'}；"
                       f"原因：{stop.get('reason', '—')}；"
                       f"已用候选：{stop.get('used_candidates', 0)}"]
    return "\n".join(lines)


def paired_table(rows: Sequence[dict], arm_a: str, arm_b: str) -> str:
    """Paired per-instance comparison of two arms at equal budget."""
    head = (f"| 实例 | {arm_a} 最终 J | {arm_b} 最终 J | Δ({arm_b}−{arm_a}) | "
            f"{arm_a} 首次改进轮 | {arm_b} 首次改进轮 | 仅 {arm_a} 解出 | "
            f"仅 {arm_b} 解出 |\n|---|---:|---:|---:|---:|---:|---|---|")
    out = []
    for r in rows:
        out.append(f"| {r['instance']} | {_num(r.get('a_J'))} | {_num(r.get('b_J'))} | "
                   f"{_num(r.get('delta'))} | {r.get('a_first', '—')} | "
                   f"{r.get('b_first', '—')} | {r.get('only_a', '')} | "
                   f"{r.get('only_b', '')} |")
    return "\n".join([head] + out)


def ops_table(result: Dict) -> str:
    """Per-round operator mix, and what each operator actually produced.

    The counts are taken from the executed candidates, not from the proposals, so
    ``gen``/``edit``/``retry``/``splice`` say how many of each really ran.  This is
    the table that distinguishes "the loop ran twelve rounds" from "the loop
    tried twelve new branches".
    """
    def _fmt(d: Dict[str, int]) -> str:
        return ", ".join(f"{k} {v}" for k, v in sorted(d.items())) or "—"

    head = ("| 实例 | 轮 | n | 生成 | 编辑 | 重启 | 拼接 | 完成（按算子） | "
            "严格改进（按算子） | 可用未试分叉 | 已知死局 | 空算子 |\n"
            "|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---|")
    rows = []
    for rec in result.get("round_ops", []):
        r = rec["round"]
        for name, a in rec["ops"].items():
            cands = [c for c in result.get("candidates", [])
                     if c["round"] == r and c["instance"] == name]
            done: Dict[str, int] = {}
            imp: Dict[str, int] = {}
            for c in cands:
                k = c.get("kind") or (c.get("source", "").split(":")[0] or "?")
                if c.get("outcome") == "completed":
                    done[k] = done.get(k, 0) + 1
                if c.get("improved"):
                    imp[k] = imp.get(k, 0) + 1
            rows.append(
                f"| {name} | {r} | {a.get('n')} | {a.get('generate')} | "
                f"{a.get('edit')} | {a.get('restart')} | {a.get('splice')} | "
                f"{_fmt(done)} | {_fmt(imp)} | {a.get('forks_available')} | "
                f"{a.get('dead_ends_known')} | "
                f"{', '.join(a.get('empty') or []) or '—'} |")
    if not rows:
        return ""
    return "\n".join(["### 每轮算子构成与实际产出", "", head] + rows)


def no_feasible_table(result: Dict) -> str:
    """Instances that ended without any verified schedule.

    A run that never reaches feasibility is a legitimate outcome of a fixed
    search budget; it is reported as such, with what was explored and why the
    loop stopped, never as a missing number.
    """
    rows = []
    for s in result.get("instances", []):
        if s.get("final_J") is not None:
            continue
        stop = (result.get("stop", {}).get(s["instance"], {}) or {})
        rows.append(f"| {s['instance']} | {s.get('rounds')} | "
                    f"{stop.get('used_candidates', '—')} | "
                    f"{(stop.get('reason') or '—')[:120]} |")
    if not rows:
        return ""
    head = ("| 实例 | 轮数 | 用掉候选 | 停止原因 |\n|---|---:|---:|---|")
    return "\n".join(["### 本次预算内未找到可行解", "", head] + rows)


def grpo_table(result: Dict) -> str:
    """Per-round policy update: what the batch contained and what it changed.

    The columns are ordered to make the credit assignment auditable.  ``table`` is how
    many concrete proposals the policy could pick from and ``decisions`` is split into
    the proposal slots and the transition steps inside the executed trajectories.  The
    two credit terms are reported separately, ``|A^J|`` and ``|A^F|``, because the whole
    question is which one is actually carrying the gradient: the makespan term compares
    an attempt with the other feasible attempts of the same round, so it can be nonzero
    on a round that did not improve the record.  ``有工期信号`` counts such groups and
    ``其中未刷新纪录`` counts the ones the old record-breaking credit would have thrown
    away, which is the direct indicator that separating delivery from learning worked.
    ``刷新贡献`` keeps the old ``B(S) - B(S \\ {i})`` as a metric, so the report still
    says which round actually improved delivery.  ``tv`` is the measured
    total-variation change on the same prompts.
    """
    rows = []
    for rec in result.get("updates") or []:
        if not rec:
            continue

        def f(x, nd=4):
            return "—" if x is None else (f"{x:+.{nd}f}" if isinstance(x, float) else str(x))

        dec = rec.get("decisions", 0)
        dp = rec.get("dec_prop")
        da = rec.get("dec_act")
        dec_txt = f"{dec}" if dp is None else f"{dec}（{dp}+{da}）"
        tv_txt = "—"
        if rec.get("tv_mean") is not None:
            tv_txt = f"{rec['tv_mean']:.3f}/{rec.get('tv_max', 0.0):.3f}"
        flip = rec.get("argmax_flip")
        sig = rec.get("make_signal")
        sig_txt = "—" if sig is None else f"{sig}"
        nr = rec.get("make_no_refresh")
        if nr is not None:
            sig_txt += f"（{nr}）"
        rows.append(
            f"| {rec.get('round')} | {rec.get('batch_success', '—')} / "
            f"{rec.get('batch_failure', '—')} | {f(rec.get('table'))} | {dec_txt} | "
            f"{rec.get('distinct_J', '—')} | {sig_txt} | "
            f"{f(rec.get('adv_make'), 3)} | {f(rec.get('adv_feas'), 3)} | "
            f"{f(rec.get('marginal'))} | {f(rec.get('mean_abs_adv'), 3)} | "
            f"{f(rec.get('pg_loss'))} | {f(rec.get('kl'))} | {tv_txt} | "
            f"{'—' if flip is None else f'{flip:.2f}'} | "
            f"{'是' if rec.get('updated') else '否'}"
            f"{'（已回滚）' if rec.get('rolled_back') else ''} | "
            f"{rec.get('reason', rec.get('skipped', ''))} |")
    if not rows:
        return ""
    head = ("| 轮 | 成功 / 失败 | 表格行 | 参与决策（提案+动作） | 不同工期 | "
            "有工期信号（未刷新纪录） | " + chr(92) + "|A^J" + chr(92) + "| | "
            + chr(92) + "|A^F" + chr(92) + "| | 刷新贡献 | 平均"
            + chr(92) + "|优势" + chr(92) + "| | pg_loss | KL | TV 均值/最大 | "
            "argmax 改 | 参数已更新 | 说明 |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    return "\n".join(["### 每轮策略更新（提案选择 + 组内工期比较）", "", head] + rows)


def proposal_table(result: Dict) -> str:
    """Which (proposal kind, continuation) combinations actually pay off.

    This is the table that separates "the candidate got better" from "the model learned
    to choose".  For every pair that was executed it reports how often it was tried, how
    often it completed, how often its edits landed, and the best makespan seen.  A pair
    that is tried often and never completes is the search's own evidence against
    itself, and the next round's scoring reads exactly these numbers.
    """
    props = result.get("proposals") or {}
    rows = []
    for inst, d in props.items():
        if not d:
            continue
        rows.append(f"**{inst}**")
        rows.append("| 提案类 | 续写 | 尝试 | 完成 | 完成率 | 编辑落地率 | 部分执行率 | 最好 J |")
        rows.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for key in sorted(d):
            v = d[key]
            kind, _, cont = key.partition("|")
            n = max(1, v.get("n", 1))
            edits = max(1, v.get("edits", 0))
            rows.append(
                f"| {kind} | {cont} | {v.get('n', 0)} | {v.get('ok', 0)} | "
                f"{v.get('ok', 0) / n:.2f} | {v.get('landed', 0) / edits:.2f} | "
                f"{v.get('partial', 0) / n:.2f} | "
                f"{'—' if v.get('best_J') is None else f'{v[chr(98) + chr(101) + chr(115) + chr(116) + chr(95) + chr(74)]:g}'} |")
    if not rows:
        return ""
    return "\n".join(["### 提案层结果（按 提案类 × 续写）", ""] + rows)


def continuation_table(result: Dict) -> str:
    """Per round: how many proposals were finished by each continuation."""
    rows = []
    for g in result.get("diagnostics") or []:
        cont = g.get("by_cont") or {}
        if not cont:
            continue
        cells = " ".join(f"{k.split('|')[-1]}:{v['ok']}/{v['n']}"
                         for k, v in sorted(cont.items()))
        rows.append(f"| {g['round']} | {g['instance']} | {g.get('rejoined', 0)} | {cells} |")
    if not rows:
        return ""
    head = ("| 轮 | 实例 | 接回的后缀步数 | 各续写方式 完成/尝试 |\n"
            "|---:|---|---:|---|")
    return "\n".join(["### 每轮续写方式分布", "", head] + rows)


def write_report(path: str, title: str, meta: Dict, ledgers: Sequence[InstanceLedger],
                 extra: Optional[List[str]] = None, seed: str = "") -> None:
    lines = [f"# {title}", ""]
    if meta:
        lines += ["## 运行配置", "", "| 项 | 值 |", "|---|---|"]
        for k, v in meta.items():
            lines.append(f"| {k} | {v} |")
        lines.append("")
    if extra:
        lines += extra + [""]
    lines += ["## 实例小结", "", summary_table(ledgers), ""]
    lines += ["## 逐轮表", ""]
    for led in ledgers:
        lines += [ledger_table(led, seed=seed), ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))


def ablation_table(result: Dict) -> str:
    """Baseline-vs-last per instance plus the per-iteration diagnostics."""
    base = result["baseline"]["held"]["per_instance"]
    base_t = result["baseline"]["train_sample"]["per_instance"]
    last = None
    for it in result["iters"]:
        if "eval" in it:
            last = it["eval"]
    lines = ["## 逐实例：SFT 起点 vs 末次评估", "",
             "| 实例 | 划分 | SFT best_of_k | 末次 best_of_k | Δ | SFT succ | "
             "末次 succ |", "|---|---|---:|---:|---:|---:|---:|"]
    if last is not None:
        for split, rows in (("held", base), ("train_sample", base_t)):
            for name, b in rows.items():
                a = last["held" if split == "held" else "train_sample"][
                    "per_instance"].get(name, {})
                jb, ja = b.get("best_of_k"), a.get("best_of_k")
                d = (ja - jb) if (ja is not None and jb is not None) else None
                lines.append(f"| {name} | {split} | {_num(jb)} | {_num(ja)} | "
                             f"{_num(d)} | {b.get('succ', 0):.2f} | "
                             f"{a.get('succ', 0):.2f} |")
        common = [k for k in base if base[k].get("best_of_k") is not None
                  and last["held"]["per_instance"].get(k, {}).get("best_of_k") is not None]
        only_base = [k for k in base if base[k].get("best_of_k") is not None
                     and last["held"]["per_instance"].get(k, {}).get("best_of_k") is None]
        only_new = [k for k in last["held"]["per_instance"]
                    if last["held"]["per_instance"][k].get("best_of_k") is not None
                    and base.get(k, {}).get("best_of_k") is None]
        if common:
            pd = sum(last["held"]["per_instance"][k]["best_of_k"]
                     - base[k]["best_of_k"] for k in common) / len(common)
            pd_txt = f"{pd:+.2f}"
        else:
            pd_txt = "—"
        lines += ["", f"共同解出 {len(common)}/{len(base)}；配对 Δ（末次−SFT）= {pd_txt}；"
                      f"仅 SFT 解出 {len(only_base)} 个；仅末次解出 {len(only_new)} 个。"]
    lines += ["", "## 逐轮诊断", "",
              "| iter | 决策数 | 非零优势组 | 全死锁率 | 不同回报数 | 不同轨迹数 | "
              "branch 状态 | top1(ref) | top1(live) | KL(old‖new) | argmax 改变 | "
              "held 解出 | 配对 Δ (n) |",
              "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for it in result["iters"]:
        up = it.get("update", {}) or {}
        ev = (it.get("eval") or {}).get("held") or {}
        agree_ref = it.get("branch_agreement_ref") or {}
        agree_live = (up.get("branch_agreement_after")
                      or it.get("branch_agreement_live") or {})
        def f(x, nd=2):
            return "—" if x is None else f"{x:.{nd}f}"
        ev_it = it.get("eval") or {}
        lines.append(
            f"| {it.get('iter')} | {it.get('n_decisions')} | "
            f"{it.get('nonzero_adv_groups')}/{len(it.get('groups', []))} | "
            f"{f(it.get('all_deadlock_frac'))} | "
            f"{f(it.get('distinct_rewards_mean'))} | "
            f"{f(it.get('distinct_traj_mean'))} | {it.get('branch_states')} | "
            f"{f(agree_ref.get('top1'))} | {f(agree_live.get('top1'))} | "
            f"{f(up.get('kl_old_new'), 4)} | {f(up.get('argmax_changed'))} | "
            f"{ev.get('solved', '—')} | "
            f"{f(ev_it.get('delta_paired'))} ({ev_it.get('paired_n', 0)}) |")
    return "\n".join(lines)


def window_table(result: Dict) -> str:
    """Resource-order windows and structural diversity, round by round.

    Two questions are answered separately.  Did a window exist and did it run to
    the end of its forced prefix (``full``), and did the round actually visit a
    different resource order (``orders``)?  A window that runs and changes nothing
    is a different finding from a window that never landed, and both are different
    from "the table offered none".
    """
    head = ("| 轮 | 构建 | 分配 | 执行 | 完成 | 前缀走完 | 交回策略步 | 尾段沿用 | "
            "结构顺序数 | 完成候选结构数 |")
    sep = "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    rows = []
    for g in result.get("diagnostics") or []:
        rows.append(
            f"| {g.get('round')} | {g.get('window_built', 0)} | "
            f"{g.get('window_allocated', 0)} | {g.get('window_ran', 0)} | "
            f"{g.get('window_ok', 0)} | {g.get('window_full', 0)} | "
            f"{_num(g.get('window_fallback_at')) if g.get('window_fallback_at') is not None else '—'} | "
            f"{g.get('window_tail_steps', 0)} | {g.get('orders_in_lib', 0)} | "
            f"{g.get('shapes_completed', 0)} |")
    if not rows:
        rows = ["| — | — | — | — | — | — | — | — | — | — |"]
    return "\n".join(["### 每轮资源顺序窗口与结构多样性", "", head, sep] + rows)


def trajectory_report(result: Dict) -> str:
    """Report for the free-rollout / trajectory-GRPO mainline.

    Four things a reader has to be able to check without rerunning anything: how the
    incumbent moved, how much of the graph was covered for the budget, what the
    groups actually contained, and whether the update was allowed to run (the ratio
    check) or was skipped because the group carried no comparison.
    """
    lines = [f"# 整轨迹递归：{result.get('instance', '')}", ""]
    cfg = result.get("config") or {}
    cost = result.get("cost") or {}
    lines += ["## 配置与成本", "",
              "| 项 | 值 |", "|---|---|",
              f"| 种子 | {result.get('seed')} |",
              f"| 轮数 / 每轮候选 / 组大小 / 波次 | "
              f"{cfg.get('rounds')} / {cfg.get('episodes_per_round')} / "
              f"{cfg.get('group_size')} / {cfg.get('rollout_batch')} |",
              f"| 温度 / 探索比例 / clip / KL | {cfg.get('temperature')} / "
              f"{cfg.get('epsilon')} / {cfg.get('clip')} / {cfg.get('kl_coef')} |",
              f"| 奖励尺度 σ | {result.get('sigma')} |",
              f"| 累计候选 / 仿真步 / 决策 / 调用 | {cost.get('episodes')} / "
              f"{cost.get('sim_steps')} / {cost.get('decisions')} / "
              f"{cost.get('calls')} |", ""]
    ff = result.get("first_feasible") or {}
    inc = result.get("incumbent")
    lines += ["## 交付", "",
              f"- 轮零起点与首次可行：{('J=%s @轮%s (%s)' % (ff.get('J'), ff.get('round'), ff.get('episode'))) if ff else '无'}",
              f"- 最终 incumbent：{inc if inc is not None else '本次预算内未找到可行解'}",
              f"- 图：{result.get('graph')}", ""]
    rows = ["| 轮 | 候选 | 完成 | 死锁 | 截断 | 本轮最佳 | incumbent | 刷新 | 新状态 | 新边 | 新路径 | 决策 | 更新 |",
            "|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|"]
    upd_by_round = {u.get("round"): u for u in (result.get("updates") or [])}
    for r in result.get("rounds") or []:
        g = r.get("graph") or {}
        u = upd_by_round.get(r.get("round")) or {}
        rows.append(f"| {r.get('round')} | {r.get('episodes')} | {r.get('completed')} | "
                    f"{r.get('deadlock')} | {r.get('truncated')} | "
                    f"{_num(r.get('candidate_best')) if r.get('candidate_best') is not None else '—'} | "
                    f"{_num(r.get('incumbent')) if r.get('incumbent') is not None else '—'} | "
                    f"{'是' if r.get('improved') else ''} | {g.get('states_new')} | "
                    f"{g.get('edges_new')} | {g.get('paths_new')} | "
                    f"{u.get('decisions')} | {'是' if u.get('updated') else (u.get('reason') or '否')} |")
    lines += ["## 逐轮", ""] + rows + [""]
    lines += ["## 策略更新", "",
              "审计列是行为律重建的自检：`max` 是采样时记录的 $\\log q$ 与重算值的最大差，"
              "`mean` 是有符号均值。bf16 的 batch 形状噪声是零均值对称的（实测 max 0.022、"
              "中位 0.012），而公式错误会让所有决策同号偏移 0.1–1，所以门禁看 `mean` 与中位。",
              "",
              "| 轮 | 轨迹数 | 决策数 | 平均\\|A\\| | pg_loss | KL | KL 样本 | clip 率 | 审计 max / 中位 / mean | 结果 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for u in result.get("updates") or []:
        chk = u.get("ratio_check") or {}
        audit = ("—" if not chk else
                 f"{_num(chk.get('max_abs_delta'))} / {_num(chk.get('median_abs_delta'))} / "
                 f"{_num(chk.get('mean_signed_delta'))}")
        verdict = "更新" if u.get("updated") else ("跳过: " + str(u.get("reason", "")))
        lines.append(
            f"| {u.get('round')} | {u.get('episodes')} | {u.get('decisions')} | "
            f"{_num(u.get('advantage_abs')) if u.get('advantage_abs') is not None else '—'} | "
            f"{_num(u.get('pg_loss')) if u.get('pg_loss') is not None else '—'} | "
            f"{_num(u.get('kl')) if u.get('kl') is not None else '—'} | "
            f"{u.get('kl_rows') if u.get('kl_rows') is not None else '—'} | "
            f"{_num(u.get('clip_frac')) if u.get('clip_frac') is not None else '—'} | "
            f"{audit} | {verdict} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Report for the record_search profile.
#
# The reader's first question is not "did the distribution move" but "which schedule is the
# deliverable, when was it found, and does it replay". So the front page states those four
# facts before anything else, and every per-round number is read back from the committed
# tables rather than recomputed from memory.
# ---------------------------------------------------------------------------

def _fmt(x, nd: int = 0) -> str:
    if x is None:
        return "NA"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def write_record_report(runner) -> None:
    """Write report.md, the chart, and the four machine-readable artefacts."""
    import json
    import os

    out = runner.cfg.out_dir
    rounds = runner.store.rounds()
    # Bootstrap witnesses live in the same table (round 0) so that resume can rebuild the
    # index, but they are not formal candidates: the budget is 48x16 model draws and the
    # proposal list must contain exactly those.
    draws = [d for d in runner.store.draws() if int(d["round"]) >= 1]
    bootstrap_rows = [d for d in runner.store.draws() if int(d["round"]) < 1]
    recs = runner.store.records()
    summary = runner.summary()

    init = {}
    ipath = os.path.join(out, "init_witness.json")
    if os.path.exists(ipath):
        with open(ipath) as f:
            init = json.load(f)
    boot = {}
    bpath = os.path.join(out, "bootstrap.json")
    if os.path.exists(bpath):
        with open(bpath) as f:
            boot = json.load(f)

    best = {}
    tpath = os.path.join(out, "best_trace.json")
    if os.path.exists(tpath):
        with open(tpath) as f:
            best = json.load(f)

    # ------------------------------------------------------------- artefacts
    with open(os.path.join(out, "proposals.jsonl"), "w") as f:
        for d in draws:
            f.write(json.dumps({
                "round": d["round"], "slot": d["slot"], "draw_id": d["draw_id"],
                "lane": d["lane"], "policy_id": d["policy_id"],
                "hypothesis_id": (d["hyp_id"] if d["lane"] == "guided" else None),
                "context_ref": d["context_sha"], "origin_reason": d["origin_reason"],
                "plan_ids": d["plan"], "actual_ids": d["actual"],
                "terminal": d["terminal"], "replay_ok": d["replay_ok"], "J": d["J"],
                "moved": d["moved"], "inserted": d["inserted"], "cache_ref": None,
                "duplicate_of": d["duplicate_of"],
                "relation": d["relation"], "evidence_id": d["evidence_id"],
            }, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "rounds.jsonl"), "w") as f:
        for r in rounds:
            f.write(json.dumps({
                "round": r["round"], "published_through": r["published_through"],
                "evidence_id": (r["evidence"] or {}).get("evidence_id"),
                "evidence_kind": (r["evidence"] or {}).get("kind"),
                "claim": r["claim"], "selector": r["selector"],
                "metrics": r["metrics"], "incumbent_before": r["incumbent_before"],
                "incumbent_after": r["incumbent_after"], "seconds": r["seconds"],
                "update": r["update"], "evidence_text_sha":
                    (r["evidence"] or {}).get("text_sha"),
            }, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "records.jsonl"), "w") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "profile": "record_search", "instance": runner.net.name,
        "entry": "tools/lab_trajectory.py --profile record_search",
        "config": runner.cfg.__dict__, "seed": runner.cfg.seed,
        "init_ckpt": runner.cfg.init_ckpt,
        "init_ckpt_sha256": (boot.get("init_sha") or ""),
        "pn": {"name": runner.net.name, "n_places": runner.net.n_p,
               "n_transitions": runner.net.n_t, "H": runner.net.H,
               "fingerprint": runner.net.fingerprint},
        "decoder": "lab.full_schedule.decode (live-set shielded, head-position rule)",
        "verifier": "lab.exec.verify_trace (independent replay from the initial marking)",
        "budget": {"rounds": runner.cfg.rounds,
                   "plans_per_round": runner.cfg.plans_per_round,
                   "guided": runner.cfg.guided_plans,
                   "update_every": runner.cfg.update_every,
                   "publish_every": runner.cfg.publish_every},
        "start": {"B0_J": boot.get("B0"), "B0_draw": boot.get("B0_draw"),
                  "registered": boot.get("registered", []),
                  "note": "B0 is the shortest replayed bootstrap witness; formal rounds "
                          "start after it"},
        "open_channel": ("the validated open channel: instance line + published makespan "
                         "summary + emit instruction; no witness pair, no claim"),
        "guided_channel": ("instance line + agent-requested historical evidence + witness pair + this round's claim + "
                           "emit instruction"),
        "policy_ids": sorted({d["policy_id"] for d in draws if d["policy_id"]}),
        "cost": summary.get("cost"), "wall_seconds": summary.get("wall_seconds"),
        "per_round_seconds": {str(r["round"]): r["seconds"] for r in rounds},
        "seed_drawn_at": ("launch (before the first sampling)" if runner.cfg.seed is not None
                          else "not recorded"),
        "historical_reference": {
            "old_formal_38": "2026-12-01 micro-round run A, round 36 open slot 9 (OLD DATA, "
                             "not loaded, not used anywhere in this run)",
            "old_frozen_eval_37": "separate 768-draw frozen evaluation (OLD DATA)",
            "known_optimal_36": "published reference only; never enters prompts, reward, "
                                "scheduling or stopping",
        },
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, default=str, ensure_ascii=False)

    # ------------------------------------------------------------------ chart
    try:
        _record_chart(rounds, os.path.join(out, "makespan_by_round.png"),
                      runner.cfg.update_every)
    except Exception as exc:
        with open(os.path.join(out, "chart_error.txt"), "w") as f:
            f.write(str(exc))

    # ------------------------------------------------------------------- text
    B0 = boot.get("B0")
    final = summary.get("final_J")
    first = recs[0] if recs else None
    cum = None
    if first is not None:
        cum = (int(first["round"]) - 1) * int(runner.cfg.plans_per_round) + int(first["slot"]) + 1
    cum_seconds = None
    if first is not None:
        cum_seconds = round(sum(float(r["seconds"] or 0.0) for r in rounds
                                if int(r["round"]) <= int(first["round"])), 1)
    L: List[str] = []
    L.append(f"# {runner.net.name} — record search report\n")
    L.append(f"- 最终交付 J = **{_fmt(final)}**（{best.get('draw_id', 'n/a')}，"
             f"{best.get('lane', 'n/a')}，第 {best.get('round', '?')} 轮）")
    L.append(f"- 轮零见证 B0 = **{_fmt(B0)}**（{boot.get('B0_draw', 'n/a')}；本次启动时可用且已重放）")
    if first is not None:
        L.append(f"- 首个新纪录：第 {first['round']} 轮 slot {first['slot']}，"
                 f"{first['draw_id']}，第 {cum} 条候选，累计墙钟 {cum_seconds}s，"
                 f"{_fmt(first['old_J'])} → **{_fmt(first['new_J'])}**")
    L.append(f"- 破纪录轮次：{summary.get('record_rounds')}")
    L.append(f"- 独立重放：{'通过' if best.get('replay_ok') else '未通过'}；"
             f"moved={best.get('moved', 0)}，inserted={best.get('inserted', 0)}")
    formal = [d["J"] for d in draws if d["J"] is not None]
    L.append(f"- 正式候选 {len(draws)} 条（{len(rounds)} 轮 × "
             f"{runner.cfg.plans_per_round}），其中完工 {len(formal)} 条；中位 "
             f"{_fmt((sorted(formal)[len(formal) // 2] if formal else None), 1)}，最好 "
             f"{_fmt(min(formal) if formal else None)}")
    L.append(f"- 轮零登记见证 {len(bootstrap_rows)} 条（不计入 48×16 预算）")
    L.append(f"- 旧数据（不参与本次运行）：2026-12-01 微轮试验 A 臂 38；另一次冻结评估 37；"
             f"公开参照最优 36\n")
    if best.get("actions"):
        L.append("## 交付排程（完整）\n")
        L.append("`" + " ".join(f"T{int(t)}" for t in best["actions"]) + "`\n")
        if best.get("deltas"):
            L.append("逐步 Δ 时钟：`" + " ".join(f"{float(d):g}" for d in best["deltas"]) + "`\n")
    L.append("## 每轮读数\n")
    L.append("| 轮 | 本轮最低 | 通道/候选 | 历史最低 | guided | open | 中位 | 完工 | 判断 | 证据 | 用时(s) |")
    L.append("|---:|---:|---|---:|---:|---:|---:|---:|---|---|---:|")
    for r in rounds:
        m = r["metrics"] or {}
        cl = r["claim"] or {}
        ev = r["evidence"] or {}
        before, after = r["incumbent_before"], r["incumbent_after"]
        move = (f"{_fmt(before)}→**{_fmt(after)}**"
                if m.get("improved") else f"{_fmt(before)}→{_fmt(after)}")
        L.append(f"| {r['round']} | {_fmt(m.get('round_best'))} | "
                 f"{m.get('round_best_lane') or '-'}/{m.get('round_best_draw') or '-'} | "
                 f"{move} | {_fmt(m.get('guided_best'))} | {_fmt(m.get('open_best'))} | "
                 f"{_fmt(m.get('round_median_completed'), 1)} | "
                 f"{m.get('n_completed', 0)}/{m.get('n_plans', 0)} | "
                 f"{cl.get('hypothesis_id', '-')} {cl.get('validity', '')} | "
                 f"{ev.get('evidence_id', '-')}({ev.get('kind', '-')}) | "
                 f"{_fmt(r['seconds'], 1)} |")
    L.append("\n![makespan by round](makespan_by_round.png)\n")
    if recs:
        L.append("## 破纪录轮：当时真正送入模型的证据\n")
        idx = {int(r["round"]): r for r in rounds}
        shown = []
        for rec in recs:
            rr = idx.get(int(rec["round"]))
            if rr is None:
                continue
            ev = rr["evidence"] or {}
            shown.append(rec["round"])
            L.append(f"### 第 {rec['round']} 轮 → J={_fmt(rec['new_J'])}"
                     f"（原 {_fmt(rec['old_J'])}）\n")
            L.append(f"- 判断：{(rr['claim'] or {}).get('short_reason', '')}")
            L.append(f"- 证据 {ev.get('evidence_id')} kind={ev.get('kind')} "
                     f"traces={ev.get('trace_ids')}")
            txt = ev.get("text") or "(evidence text not stored)"
            L.append("\n```\n" + txt.strip()[:1800] + "\n```\n")
        L.append("")
    first_ev = next((r for r in rounds if (r["evidence"] or {}).get("kind") != "unknown"), None)
    if first_ev is not None and (not recs or first_ev["round"] != recs[0]["round"]):
        L.append(f"## 首次给出可比证据的轮（第 {first_ev['round']} 轮）\n")
        L.append("```\n" + ((first_ev["evidence"] or {}).get("text") or "").strip()[:1500]
                 + "\n```\n")
    L.append("## 判断选择器（跨轮经验，未反传进 4B）\n")
    sel = summary.get("selector") or {}
    preds = sel.get("predicates") or {}
    if preds:
        L.append("| 谓词 | 采用 | 独立排程 | 可评价 | 兑现 | 最近 8 次反馈 |")
        L.append("|---|---:|---:|---:|---:|---|")
        for k, v in sorted(preds.items(), key=lambda kv: -kv[1]["adoptions"])[:20]:
            L.append(f"| `{k}` | {v['adoptions']} | {v['independent']} | {v['applicable']} | "
                     f"{v['fulfilled']} | {v['feedbacks'][-8:]} |")
    else:
        L.append("（本次没有可评价的谓词统计）")
    L.append("")
    L.append("## 每 8 轮的策略更新（plan-only GRPO）\n")
    if summary.get("blocks"):
        L.append("| 块 | 是否更新 | 审计通过 | 逐 token 中位 | 说明 |")
        L.append("|---:|---|---:|---:|---|")
        for b in summary["blocks"]:
            aud = b.get("audit") or {}
            L.append(f"| {b.get('block')} | {b.get('updated')} | {aud.get('ok')} | "
                     f"{_fmt(aud.get('median_abs_delta'), 4)} | {b.get('reason', '')} |")
    else:
        L.append("（尚未到达第一个更新边界）")
    L.append("")
    L.append("## 最后一句（实际数字）\n")
    L.append(f"本次从可用的轮零见证 J={_fmt(B0)} 出发；{len(rounds)} 轮中有 "
             f"{len(summary.get('record_rounds') or [])} 个小轮刷新，首个/最后一个新纪录在第 "
             f"{(summary.get('record_rounds') or ['NA'])[0]}/"
             f"{(summary.get('record_rounds') or ['NA'])[-1]} 轮；最低 J={_fmt(summary.get('best_all'))}"
             f"（全体候选）／{_fmt(final)}（账本交付）出现在第 "
             f"{best.get('round', 'NA')} 轮 {str(best.get('lane', 'NA'))} 通道的 "
             f"{best.get('draw_id', 'NA')}，已独立重放；是否超过此前正式结果 38："
             f"{'是' if (final is not None and final < 38) else ('否' if final is not None else 'NA')}。"
             f"从日志可追溯的上轮证据是 {((rounds[-1]['evidence'] or {}).get('evidence_id') if rounds else 'NA')}。"
             f"完整排程见 best_trace.json，逐轮曲线见 makespan_by_round.png。")
    graph_rounds = [r for r in rounds if "graph" in r["metrics"]]
    if graph_rounds:
        L.extend(["", "## 模型提案与可达图组合的逐轮工期", "",
                  "| 轮次 | 本轮模型最低 | 截至本轮最好（含起点） | 已重放的组合最低 | 本轮查询 |",
                  "|---:|---:|---:|---:|---|"])
        for row in graph_rounds:
            met = row["metrics"]
            query = met["graph_query"]
            L.append(f"| {row['round']} | {_fmt(met['round_best'])} | "
                     f"{_fmt(row['incumbent_after'])} | {_fmt(met['graph']['best_J'])} | "
                     f"{query.get('title') or '暂无历史'} |")
        if runner.graph.best is not None:
            with open(os.path.join(out, "best_graph_trace.json"), "w", encoding="utf-8") as f:
                path = runner.graph.path
                json.dump(dict(instance=runner.net.name, source="observed_graph",
                               J=runner.graph.best, replay_ok=True,
                               actions=[e.action for _, e in path], deltas=[e.delta for _, e in path],
                               edge_sources=[[e.draw, e.step] for _, e in path]), f, indent=1)
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def _record_chart(rounds: Sequence[dict], path: str, update_every: int = 8) -> None:
    """Dots = this round's own minimum, step = incumbent, thin grey = round median."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs, best, inc, med = [], [], [], []
    run = None
    for r in rounds:
        m = r["metrics"] or {}
        xs.append(int(r["round"]))
        b = m.get("round_best")
        best.append(b)
        run = b if run is None else (run if b is None else min(run, b))
        inc.append(r["incumbent_after"] if r["incumbent_after"] is not None else run)
        med.append(m.get("round_median_completed"))
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=140)
    ax.plot(xs, [x if x is not None else float("nan") for x in med], "-", color="0.75",
            lw=1.0, label="round median (completed)")
    ax.plot(xs, [x if x is not None else float("nan") for x in best], "o", ms=4,
            color="#1f77b4", label="round best")
    ax.step(xs, [x if x is not None else float("nan") for x in inc], where="post",
            color="#d62728", lw=1.6, label="best verified proposal / initial schedule")
    graph_js = [(r["metrics"].get("graph") or {}).get("best_J") for r in rounds]
    if any(j is not None for j in graph_js):
        ax.step(xs, [j if j is not None else float("nan") for j in graph_js], where="post",
                color="#38764a", lw=1.5, label="best replayed graph combination")
    for r in xs:
        if r % max(1, int(update_every)) == 0:
            ax.axvline(r, color="0.85", lw=0.8, zorder=0)
    ax.set_xlabel("round")
    ax.set_ylabel("makespan J")
    ax.set_title("per-round best, deliverable and median")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_agent_report(runner) -> None:
    """Report for the ``agent_proposal`` profile.

    The table answers exactly the questions the plan asked for: how many slots chose each
    mode, what each mode's own best was, what the round's best was, where the incumbent came
    from, how much of the graph grew, and what actually entered the update.
    """
    import json
    import os

    out = runner.cfg.out_dir
    rounds = runner.store.rounds()
    draws = [d for d in runner.store.draws() if int(d["round"]) >= 1]
    boot = [d for d in runner.store.draws() if int(d["round"]) < 1]
    recs = runner.store.records()
    summary = runner.summary() or {}
    offline = list(getattr(runner, "offline_rows", []) or [])
    B0 = summary.get("B0")
    final = summary.get("final_J")
    best = {}
    tpath = os.path.join(out, "best_trace.json")
    if os.path.exists(tpath):
        with open(tpath) as f:
            best = json.load(f)
    composed = [d for d in draws if d.get("lane") == "compose" and d["J"] is not None]
    composed.sort(key=lambda d: d["J"])
    first_rec = recs[0] if recs else None

    L: List[str] = ["# Agent 生成或组合完整排程：本次运行结果", ""]
    L.append(f"- 实例：`{runner.net.name}`（H={runner.net.H}，{runner.net.n_t} 个变迁）")
    L.append(f"- 协议：`{getattr(runner.cfg, 'protocol', 'agent_proposal/v1')}`，"
             f"{len(rounds)} 轮 × {runner.cfg.slots} 槽，每轮由模型自己选择生成或组合")
    L.append(f"- 种子：{runner.cfg.seed}")
    L.append(f"- 轮零见证 B0：{_fmt(B0)}；最终交付 J：**{_fmt(final)}**；"
             f"严格下降 {len(recs)} 次")
    if first_rec is not None:
        L.append(f"- 首个新纪录：第 {first_rec['round']} 轮 槽位 {first_rec['slot']}，"
                 f"{_fmt(first_rec['old_J'])} → **{_fmt(first_rec['new_J'])}**，"
                 f"方式 `{first_rec['source']}`，候选 {first_rec['draw_id']}")
    else:
        L.append("- 首个新纪录：无（本轮预算内没有把 incumbent 再降一次）")
    def _decision(draw_id):
        row = runner.store.con.execute(
            "select segments_json, pointer_json, prompt_shas_json from proposal_decision "
            "where draw_id = ?", (draw_id,)).fetchone()
        if row is None:
            return [], [], []
        return (json.loads(row[0] or "[]"), json.loads(row[1] or "[]"),
                json.loads(row[2] or "[]"))

    if composed:
        c = composed[0]
        segs, stages, _ = _decision(c["draw_id"])
        L.append(f"- 最好的一次组合提案：`{c['draw_id']}`，J={_fmt(c['J'])}，"
                 f"由 {len(segs)} 个片段拼成："
                 + (" + ".join(f"{s['route_id']}[{s['lo']}:{s['hi']})" for s in segs)
                    if segs else "(片段记录缺失)"))
    mode_counts = {}
    for d in draws:
        mode_counts[d.get("lane", "?")] = mode_counts.get(d.get("lane", "?"), 0) + 1
    L.append(f"- 槽位方式合计：{mode_counts}；完工 {sum(1 for d in draws if d['J'] is not None)}"
             f"/{len(draws)}；可引用路由 {summary.get('routes')} 条")
    L.append("")

    L.append("## 每轮：两种方式各自的工期与账本")
    L.append("")
    L.append("| 轮 | 生成/组合 | 生成最低 | 组合最低 | 本轮有效最低 | 截至本轮最好 | 来源 | 中位 | "
             "完工/失败/重复 | 新增边 | GRPO 入训 | 耗时 s |")
    L.append("|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    for row in rounds:
        m = row["metrics"] or {}
        g = m.get("graph") or {}
        upd = row.get("update") or {}
        L.append(f"| {row['round']} | {m.get('n_generate', 0)}/{m.get('n_compose', 0)} | "
                 f"{_fmt(m.get('generate_best'))} | {_fmt(m.get('compose_best'))} | "
                 f"{_fmt(m.get('round_best'))} | {_fmt(row['incumbent_after'])} | "
                 f"{m.get('round_best_lane') or '-'} | "
                 f"{_fmt(m.get('round_median_completed'))} | "
                 f"{m.get('n_completed', 0)}/{m.get('n_failed', 0)}/{m.get('n_duplicate', 0)} | "
                 f"{g.get('new_edges', 0)} | {upd.get('samples', 0) if upd else 0} | "
                 f"{_fmt(row.get('seconds'), 1)} |")
    L.append("")

    L.append("## 离线对照：已观察历史本可达到的最短工期")
    L.append("")
    L.append("`offline_observed_best_by_round.jsonl` 的每一行只用轮零见证与前 r 轮已提交的"
             "路由重算一次精确最短路，不进入账本、不作为停止条件。")
    L.append("")
    if offline:
        L.append("| 轮 | Agent 累计最低 | 已观察图最低 | 差值 |")
        L.append("|---:|---:|---:|---:|")
        step = max(1, len(offline) // 12)
        shown = list(offline[::step])
        if shown[-1] is not offline[-1]:
            shown.append(offline[-1])
        for r in shown:
            L.append(f"| {r['round']} | {_fmt(r['agent_best'])} | "
                     f"{_fmt(r['observed_graph_best'])} | {_fmt(r['gap'])} |")
    else:
        L.append("（尚未产生可对照的路由）")
    L.append("")

    L.append("## 证据链（真实的组合记录）")
    L.append("")
    if composed:
        c = composed[0]
        _, stages, _ = _decision(c["draw_id"])
        for st in stages:
            seg = st["segment"]
            L.append(f"- 第 {c['round']} 轮 槽位 {c['slot']} 第 {st['stage']} 段：从 "
                     f"{st['n_options']} 个合法片段（第 {st['page'] + 1}/"
                     f"{st['n_pages']} 页）中选了 {seg['route_id']}"
                     f"[{seg['lo']}:{seg['hi']})，候选来源见 "
                     f"`proposals.jsonl` 与 `proposal_decision.pointer_json`")
        L.append(f"- 展开后 {len((c.get('actual') or []))} 次发射，严格重放得到 "
                 f"J={_fmt(c['J'])}，重放通过：{c['replay_ok']}")
    else:
        failures = {}
        for d in draws:
            if d.get("lane") == "compose" and d["J"] is None:
                key = (d.get("origin_reason") or "?")[:60]
                failures[key] = failures.get(key, 0) + 1
        L.append(f"- 本次没有成功的组合提案；组合槽位失败原因分布：{failures or '无组合槽位'}")
    L.append("")

    L.append("## 每 8 轮的策略更新（只训练 `plan_tokens`）")
    L.append("")
    if summary.get("blocks"):
        L.append("| 块 | 轮 | 槽位 | 生成 | 组合 | 可训练组 | 入训 | 是否更新 | 审计中位 | 跳过 |")
        L.append("|---:|---|---:|---:|---:|---:|---:|---|---:|---|")
        for b in summary["blocks"]:
            aud = b.get("audit") or {}
            L.append(f"| {b.get('block')} | {b.get('rounds')} | {b.get('slots_total')} | "
                     f"{b.get('generated')} | {b.get('composed')} | "
                     f"{b.get('trainable_groups')} | {b.get('samples', 0)} | "
                     f"{b.get('updated')} | {_fmt(aud.get('median_abs_delta'), 4)} | "
                     f"{'; '.join(x.get('reason', '') for x in (b.get('skipped') or [])[:3]) or '-'} |")
    else:
        L.append("（尚未到达第一个更新边界）")
    L.append("")

    L.append("## 产物")
    L.append("")
    L.append("- `rounds.jsonl`：逐轮方式计数、两种方式各自的最优、账本与图增长")
    L.append("- `proposals.jsonl`：每个槽位一行，含方式、动作、验证结果、J、训练协议")
    L.append("- `proposal_decision`（`record.sqlite` 内）：方式选择的提示 sha、选项、选择；"
             "组合槽位每个指针阶段的候选、页码与选择")
    L.append("- `route`（`record.sqlite` 内）：每条可引用路由的内容 id、来源、父片段")
    L.append("- `offline_observed_best_by_round.jsonl`：离线对照")
    L.append("- `best_trace.json` / `makespan_by_round.png`：交付排程与曲线")
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    # machine-readable mirrors of the same facts
    with open(os.path.join(out, "rounds.jsonl"), "w", encoding="utf-8") as f:
        for row in rounds:
            f.write(json.dumps({"round": row["round"],
                                "published_through": row["published_through"],
                                "metrics": row["metrics"],
                                "incumbent_before": row["incumbent_before"],
                                "incumbent_after": row["incumbent_after"],
                                "seconds": row["seconds"],
                                "update": row["update"]}) + "\n")
    with open(os.path.join(out, "proposals.jsonl"), "w", encoding="utf-8") as f:
        for d in draws + boot:
            f.write(json.dumps({"round": d["round"], "slot": d["slot"],
                                "draw_id": d["draw_id"], "mode": d.get("lane"),
                                "training_protocol": d.get("training_protocol"),
                                "group_id": d.get("group_id"),
                                "plan": d["plan"], "actual": d["actual"], "J": d["J"],
                                "outcome": d["terminal"], "replay_ok": d["replay_ok"],
                                "duplicate_of": d["duplicate_of"],
                                "origin_reason": d.get("origin_reason", "")}) + "\n")

    # chart: the two modes' own minima plus the incumbent
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = [int(r["round"]) for r in rounds]
        gen = [(r["metrics"] or {}).get("generate_best") for r in rounds]
        cmp_ = [(r["metrics"] or {}).get("compose_best") for r in rounds]
        inc = [r["incumbent_after"] for r in rounds]
        fig, ax = plt.subplots(figsize=(10, 4.2), dpi=140)
        nan = float("nan")
        ax.plot(xs, [x if x is not None else nan for x in gen], "o", ms=3.5,
                color="#1f77b4", label="GENERATE best")
        ax.plot(xs, [x if x is not None else nan for x in cmp_], "s", ms=3.5,
                color="#9467bd", label="COMPOSE best")
        ax.step(xs, [x if x is not None else nan for x in inc], where="post",
                color="#d62728", lw=1.6, label="delivered best (ledger)")
        for r in xs:
            if r % max(1, int(runner.cfg.update_every)) == 0:
                ax.axvline(r, color="0.85", lw=0.8, zorder=0)
        ax.set_xlabel("round")
        ax.set_ylabel("makespan J")
        ax.set_title("agent_proposal: per-round best by mode, and the deliverable")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "makespan_by_round.png"))
        plt.close(fig)
    except Exception:
        pass


def _credited_turns(credit):
    """Only free decisions with a nonzero coefficient contribute to the PG term."""
    return [t for t in credit["turns"] if t["active"] > 0 and t["advantage"] != 0]


def _accepted_turns(rounds):
    """Index accepted policy terms by sampling round, even for multi-round blocks."""
    accepted = {}
    for row in rounds:
        update = row.get("update") or {}
        if not update.get("updated"):
            continue
        for credit in update.get("turn_credit", ()):
            turns = _credited_turns(credit)
            if turns:
                accepted.setdefault(credit["round_id"], {})[credit["draw_id"]] = len(turns)
    return accepted


def _write_turn_absorption(path, rounds):
    """One row per scored Turn, including neutral and unmeasured decisions."""
    import csv
    import json

    metrics = ("advantage_G", "advantage_U", "logp_before", "logp_after",
               "delta_logp", "mean_delta_logp", "likelihood_ratio", "M_PG", "M_G", "M_U", "free_kl")
    columns = ("round", "update_round", "block", "pg_divisor", "policy_version",
               "policy_version_after", "accepted", "status", "draw_id", "root",
               "parent_draw", "J", "outcome", "turn_index", "start", "prompt_sha",
               "action_indices", "active", "delivery_gain", "utility", "baseline",
               "residual", "advantage", "direction", *metrics)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rounds:
            update = row.get("update") or {}
            audit = update.get("turn_absorption") or {}
            for draw in update.get("turn_credit", ()):
                for turn in draw["turns"]:
                    obs = turn.get("absorption") or {}
                    writer.writerow(dict(
                        round=draw["round_id"], update_round=row["round"],
                        block=update.get("block"), pg_divisor=audit.get("pg_divisor"),
                        policy_version=update.get("policy_version"),
                        policy_version_after=update.get("policy_version_after"),
                        accepted=bool(update.get("updated")),
                        status=obs.get("status", "unavailable"),
                        draw_id=draw["draw_id"], root=draw.get("root"),
                        parent_draw=draw.get("parent_draw"), J=draw["J"],
                        outcome=draw["outcome"], turn_index=turn["index"],
                        start=turn["start"], prompt_sha=turn["prompt_sha"],
                        action_indices=json.dumps(turn["action_indices"]),
                        active=turn["active"], delivery_gain=draw["delivery_gain"],
                        utility=draw["utility"], baseline=turn["baseline"],
                        residual=turn["residual"], advantage=turn["advantage"],
                        direction=obs.get("direction", "unmeasured"),
                        **{key: obs.get(key) for key in metrics}))


def _turn_training_report(rounds):
    """Render the committed advantage ledger without recomputing rewards from draws."""
    lines = ["## 分段策略更新", ""]
    if any(t.get("utility_mode") == "min_of_two_with_replacement"
           for row in rounds for t in (row.get("update") or {}).get("turn_rounds", ())):
        lines.append(
            "辅助效用使用轮前冻结的历史工期分布。有放回地取两个工期，以较短者为参照，"
            "精确计算所有配对的平均节省量。超过轮前纪录的改善只计入交付分摊。")
    lines.extend([
        "每行对应提案生成轮。更新列标出实际执行更新的轮次和结果。"
        "轮末交付工期为 B，绝对回报为 −B。尚无交付时不填工期。",
        "仅严格改善轮前纪录的完工提案分摊工期下降量 Δ。分摊合计按提案计算，每条只计一次。"
        "段内残差的权重为 λ 除以提案数。物理死锁段的最终优势应小于或等于零。",
        "完工数和分段数来自优势账本，包含未通过更新的批次。"
        "只统计含自由采样变迁的段。每段的输入特征、基线、残差及最终优势见 "
        "`round.update_json.turn_credit`。", "",
        "| 生成轮 | 轮前 B | 轮后 B | 绝对回报 | Δ | 分摊合计 | 轮前尺度 | λ | 完工/提案 | 正/零/负优势段 | 其中死锁段正/零/负 | 更新轮及结果 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])

    def signs(credits):
        values = [t["advantage"] for c in credits for t in c["turns"] if t["active"] > 0]
        return f"{sum(a > 0 for a in values)}/{values.count(0)}/{sum(a < 0 for a in values)}"

    def show(value):
        return "—" if value is None else f"{value:.6g}"

    audit, absorption = [], []
    for row in rounds:
        update = row.get("update") or {}
        if "turn_rounds" not in update:
            continue
        verdict = "接受" if update.get("updated") else "未更新"
        if not update.get("updated") and update.get("reason"):
            verdict += " " + str(update["reason"]).replace("|", "/").replace("\n", " ")
        for item in update.get("turn_rounds", ()):
            rr = item["round_id"]
            credits = [c for c in update["turn_credit"] if c["round_id"] == rr]
            completed = sum(c["J"] is not None for c in credits)
            deadlocks = [c for c in credits if c["outcome"] == "physical_deadlock"]
            total_gain = sum(c["delivery_gain"] for c in credits)
            lines.append(f"| {rr} | {_num(item['B_before'])} | {_num(item['B_after'])} | "
                         f"{_num(item['absolute_return'])} | {_num(item['delta'])} | {_num(total_gain)} | "
                         f"{_fmt(item['scale'], 4)} | {_fmt(item['lambda'], 4)} | "
                         f"{completed}/{len(credits)} | {signs(credits)} | {signs(deadlocks)} | "
                         f"{row['round']} {verdict} |")
        if "policy_version" in update:
            median = (update.get("audit") or {}).get("median_abs_delta")
            audit.append(f"| {row['round']} | {update['policy_version']} | "
                         f"{update.get('policy_version_after', '—')} | {_fmt(median, 6)} | "
                         f"{_fmt(update.get('pg_loss'), 5)} | {_fmt(update.get('post_kl_per_token'), 6)} | "
                         f"{_fmt(update.get('target_kl_per_token'), 6)} |")
        obs = update.get("turn_absorption")
        if obs:
            counts = ("/".join(show(obs.get(key)) for key in
                               ("aligned", "opposed", "unchanged", "neutral"))
                      if obs["status"] in ("accepted", "rolled_back") else "—")
            absorption.append(f"| {row['round']} | {obs['status']} | {counts} | "
                              f"{show(obs.get('M_PG'))} | {show(obs.get('M_G'))} | "
                              f"{show(obs.get('M_U'))} | {show(obs.get('M_positive'))} | "
                              f"{show(obs.get('M_negative'))} | {show(obs.get('deadlock_delta_logp'))} | "
                              f"{show(obs.get('free_kl'))} |")
    if audit:
        lines.extend(["", "### 更新审计", "",
                      "采样偏差为重算与采样对数概率之差的绝对值中位数。"
                      "KL 列取最后一次尝试的结果，可能对应已回滚的参数。", "",
                      "| 更新轮 | 更新前策略 | 更新后策略 | 采样偏差 | 策略损失 | 每词元前向 KL | KL 上限 |",
                      "|---:|---|---|---:|---:|---:|---:|", *audit])
    if absorption:
        lines.extend([
            "", "### 更新后各段的概率变化", "",
            "用相同提示、前缀和合法动作，比较更新前后自由采样动作的对数概率。"
            "正优势段概率上升或负优势段概率下降均为同向。零优势段单列。"
            "回滚按零变化记录，未测量的指标留空。该指标只反映原上下文的当步变化。", "",
            "每个更新块的 M_PG 是各段优势乘对数概率变化的和，按块内轮数平均。"
            "M_G 和 M_U 分别为交付分摊和辅助效用对应的部分。"
            "正、负优势贡献按最终优势符号拆分同一个 M_PG。死锁 Δlogp 为死锁段对数概率变化总和。"
            "[逐段明细](turn_absorption.csv) 中的贡献尚未除以 pg_divisor，动作位置从零开始。", "",
            "| 更新轮 | 状态 | 同向/反向/不变/零优势段 | M_PG | M_G | M_U | 正优势贡献 | 负优势贡献 | 死锁 Δlogp | 自由动作 KL |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|", *absorption])
    return lines


def _start_decision_report(draws, rounds, records):
    from collections import defaultdict
    from statistics import median

    waves = defaultdict(list)
    for d in draws:
        info = (d.get("anchor") or {}).get("system") or {}
        if "start_group" in info:
            waves[d["round"], info["wave"]].append((d, info))
    if not waves:
        return []
    lines = ["", "### 自主开局与两波选点", "",
             "开局列为完工数/提案数及完工工期的最低值、中位数、最高值。空栏表示没有观测。",
             "第二波沿用第一波谱系时，以该谱系第一波的最早切点判定是否前移。收益为各自选点时冻结的同态参照减去实际工期。", "",
             "| 轮 | 无案例开局 | 读案例后开局 | 第二波重新开局 / 更早切点 / 同谱系其他 / 其他谱系 | 第二波完工 / 有参照 / 胜出 / 工期差中位数 |",
             "|---:|---|---|---|---|"]
    for rr in sorted({r for r, _ in waves}):
        first, second = waves[rr, 1], waves[rr, 2]
        starts = defaultdict(list)
        for d, info in first:
            starts[info["lineage"]].append(len(d["anchor"]["prefix"]))
        cells = []
        for with_cases in (False, True):
            ds = [d for d, info in first + second if info["root"] and bool(info["archive_cases"]) == with_cases]
            js = [d["J"] for d in ds if d["rss_proposed"] and d["J"] is not None]
            cells.append((f"{len(js)}/{len(ds)}" + (f" ({min(js):g}, {median(js):g}, {max(js):g})" if js else ""))
                         if ds else "—")
        counts = [0, 0, 0, 0]
        deltas = []
        for d, info in second:
            cuts = starts.get(info["lineage"])
            if info["root"]:
                counts[0] += 1
            elif not cuts:
                counts[3] += 1
            elif len(d["anchor"]["prefix"]) < min(cuts):
                counts[1] += 1
            else:
                counts[2] += 1
            if info["baseline"] is not None and d["rss_proposed"] and d["J"] is not None:
                deltas.append(info["baseline"] - d["J"])
        feasible = sum(d["rss_proposed"] and d["J"] is not None for d, _ in second)
        lines.append(f"| {rr} | {cells[0]} | {cells[1]} | {' / '.join(map(str, counts))} | "
                     f"{feasible} / {len(deltas)} / {sum(x > 0 for x in deltas)} / "
                     f"{_num(median(deltas) if deltas else None)} |")
    if records:
        lines += ["", "### 自产纪录的后续使用", "",
                  "按后续轮次的提案计数。末列仅统计后来从初态生成且工期不高于该纪录 105% 的排程。",
                  "", "| 纪录 | J | 读后重排 / 读后续排 / 直接继承 | 该提案进入已接受更新的轮次 | 再次接近 / 严格突破 |",
                  "|---|---:|---|---|---|"]
        for rr, ident, _, _, j in records:
            later = [(d, info) for (r, _), items in waves.items() if r > rr for d, info in items]
            read = [info for _, info in later if ident in info["archive_cases"]]
            root = sum(info["root"] for info in read)
            parent = sum(info["parent_draw"] == ident for _, info in later)
            accepted = []
            for row in rounds:
                u = row.get("update") or {}
                if "turn_credit" in u:
                    credited = any(c["draw_id"] == ident and _credited_turns(c) for c in u["turn_credit"])
                else:
                    credited = ident in u.get("system_record_credit", {}) or ident in u.get("record_retry", [])
                if u.get("updated") and credited:
                    accepted.append(str(row["round"]))
            js = [d["J"] for d, info in later if info["root"] and d["rss_proposed"] and d["J"] is not None]
            lines.append(f"| {ident} | {j:g} | {root} / {len(read)-root} / {parent} | "
                         f"{', '.join(accepted) or '—'} | {sum(x <= 1.05*j for x in js)} / {sum(x < j for x in js)} |")
    return lines + [""]


def intention_report(runner) -> str:
    """The two tables §3.3 has to be able to show.

    The first is what each round measured: which relation set was applied, how many
    proposals stood on each side, and the contrast.  The second is what the system now
    believes about each relation -- the appendix table that turns "the intention evolves"
    into numbers a reader can check.
    """
    con = runner.store.con
    try:
        rounds = list(con.execute(
            "select round_id, kind, hid, n_relations, guided, open, subgroups, delta, "
            "applicable, fulfilled, f, f_old, z, evaluable, applied, updated, reason "
            "from intention_round order by round_id"))
        rels = list(con.execute(
            "select key, alpha, beta, n_applicable, score, mean, last_round "
            "from relation_stat order by n_applicable desc, score desc"))
    except Exception:
        return ""
    if not rounds:
        return ""

    def num(x, nd=3):
        return "-" if x is None else f"{float(x):+.{nd}f}"

    evaluable = [r for r in rounds if r[13]]
    applied = [r for r in rounds if r[14]]
    L = ["## 意图与执行：每轮", ""]
    L.append(f"- 本轮意图被实际注入的轮次：**{len(applied)}/{len(rounds)}**；"
             f"可评估（两通道都有对照且关系适用）：**{len(evaluable)}**；"
             f"关系后验更新过的轮次：{sum(int(r[15] or 0) > 0 for r in rounds)}")
    if evaluable:
        ds = [float(r[7]) for r in evaluable if r[7] is not None]
        if ds:
            L.append(f"- 可评估轮次的 Δ 均值 {sum(ds) / len(ds):+.4f}"
                     f"（正值表示引导组的最高 U 更高），范围 "
                     f"{min(ds):+.4f}…{max(ds):+.4f}")
    L.append("")
    L.append("| 轮 | 类型 | 意图 | 引导/开放提案 | 子组 | Δ（U 单位） | 兑现/适用 | f"
             " | f（旧分母） | z | 可评估 | 后验更新 | 说明 |")
    L.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|")
    for r in rounds:
        L.append(f"| {r[0]} | {r[1]} | `{str(r[2])[:34] or '-'}` | {r[4]}/{r[5]} | {r[6]} | "
                 f"{num(r[7], 4)} | {r[9]}/{r[8]} | "
                 f"{'-' if r[10] is None else f'{float(r[10]):.3f}'} | "
                 f"{'-' if r[11] is None else f'{float(r[11]):.3f}'} | "
                 f"{num(r[12])} | {'是' if r[13] else '否'} | {r[15]} | {r[16] or '-'} |")
    L.append("")

    L.append("## 关系后验（系统现在相信什么）")
    L.append("")
    L.append("| 关系 | α | β | 观测轮数 | 后验均值 α/(α+β) | w = log(α/β) | 最近轮 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for k, a, b, n, sc, mean, last in rels:
        L.append(f"| `{k}` | {float(a):.2f} | {float(b):.2f} | {int(n)} | "
                 f"{float(mean):.3f} | {float(sc):+.3f} | {int(last)} |")
    if not rels:
        L.append("| - | - | - | 0 | - | - | - |")
    L.append("")
    L.append("栏位约定：Δ 是两通道最高执行效用的差（`U = 1 + W/(W+C_max)`，本身落在 "
             "[1,2]，故不另做缩放）；f 只在两个事件都出现的执行上计分母，旧分母连同未出现"
             "的执行一起算，两列并列即可看出修正量；z 只作审计，不进入任何更新。")
    L.append("")
    return "\n".join(L)


def write_agent_report_v2(runner, *, posthoc: bool = False) -> None:
    """Report for ``agent_proposal/v2``: what improved, where it came from, what trained.

    Every number is read back from the committed tables; the offline column is only present
    when ``write_offline_pass`` has already run, because that measurement is deliberately not
    part of the online loop.
    """
    import json
    import os

    out = runner.cfg.out_dir
    rounds = runner.store.rounds()
    draws = [d for d in runner.store.draws() if int(d["round"]) >= 1]
    summary = runner.summary() or {}
    B0 = summary.get("B0")
    final = summary.get("final_J")
    # Display-only references. Source and aggregation are documented in the README.
    references = {}
    if posthoc:
        references = {
            "Huang2012Fig1Revised_1111": {"PDR (LPT)": 415, "PPO (GAE, best of 3 seeds)": 350},
            "Huang2012Fig1Revised_4444": {"PDR (LPT)": 1325, "PPO (GAE, best of 3 seeds)": 1124},
        }.get(runner.net.name, {})
    records = [(row["round"], item["draw_id"], item["source"], item["old_J"], item["new_J"])
               for row in rounds for item in (row.get("metrics") or {}).get("records", [])]
    by_draw = {d["draw_id"]: d for d in draws}
    offline = list(getattr(runner, "offline_rows", []) or [])
    model_files, model_bytes = [], 0
    for base, _dirs, files in os.walk(out):
        for f in files:
            if f.endswith((".pt", ".pth", ".bin", ".safetensors")):
                p = os.path.join(base, f)
                model_files.append(os.path.relpath(p, out))
                model_bytes += os.path.getsize(p)

    L: List[str] = ["# RSS：递归自调度（生成 / 组合，来源与证据）", ""]
    L.append(f"- 协议：`{getattr(runner.cfg, 'protocol', 'agent_proposal/v2')}`；"
             f"实例 `{runner.net.name}`（H={runner.net.H}，{runner.net.n_t} 个变迁）")
    # The arm belongs in the header: two runs of the same protocol on the same instance
    # are different experiments if the replay backend differs, and a report that omits it
    # invites comparing them.
    search_policy = getattr(runner.cfg, "search_policy", "legacy")
    dispatch = search_policy == "dispatch"
    system = search_policy == "evolve"
    pure = dispatch or system
    arm = getattr(runner, "replay_backend", None)
    turnwise = False
    if system:
        history = [(row["metrics"] or {}).get("system") or {} for row in rounds]
        latest = history[-1] if history else {}
        updates = [row.get("update") or {} for row in rounds]
        turnwise = (any("turn_rounds" in u for u in updates) or
                    (not any(updates) and bool(getattr(runner.cfg, "turn_protocol", None))))
        credit = [u.get("decision_credit") or {} for u in updates if u.get("updated")]
        if turnwise:
            accepted_by_round = _accepted_turns(rounds)
            L.append("- fresh 和 replay 共用分段优势。以下仅统计已接受更新中含非零优势的自由采样段。")
            for name, root in (("fresh", True), ("replay", False)):
                counts = [count for group in accepted_by_round.values() for draw, count in group.items()
                          if by_draw[draw]["anchor"]["system"]["root"] is root]
                L.append(f"- {name} 共 {len(counts)} 条提案和 {sum(counts)} 个段进入已接受更新。")
        L.extend(_start_decision_report(draws, rounds, records))
        fresh = [(d, info) for d in draws for info in [(d.get("anchor") or {}).get("system") or {}]
                 if info.get("root") and "opportunity_target" in info]
        if fresh:
            shown = sum(any(seg.get("opportunity_card") for seg in info["segments"]) for _, info in fresh)
            evaluated = [(d, info["opportunity_target"]) for d, info in fresh if info["opportunity_target"] is not None]
            hits = sum(bool(d.get("exact") and d.get("replay_ok") and d["J"] <= target)
                       for d, target in evaluated)
            credits = [c for u in updates if u.get("updated") for c in u.get("fresh_opportunity_credit", ())]
            L.append(f"- 自由开局 {len(fresh)} 条，其中 {shown} 条在动作提示中看到同态完工对照。"
                     f"轮前已有纪录的 {len(evaluated)} 条中，{hits} 条精确完工并达到或刷新该纪录。")
            analog = sum(any(seg.get("resource_cards") for seg in info["segments"]) for _, info in fresh)
            resource = [c for u in updates if u.get("updated") for c in u.get("fresh_resource_credit", ())]
            L.append(f"- {analog} 条自主提案在动作提示中读到其他状态的资源对照。")
            if not turnwise and any(info.get("proposal_mode") == "executable_fresh" for _, info in fresh):
                trained = [c for u in updates if u.get("updated") for c in u.get("fresh_credit", ())
                           if c.get("advantage") and
                           by_draw[c["draw"]]["anchor"]["system"].get("proposal_mode") == "executable_fresh"]
                L.append(f"- 可执行 fresh 提案中有 {len(trained)} 条以非零整轨工期优势进入已接受更新。")
            if credits or resource:
                L.append(f"- 历史版本的已接受更新包含 {len(credits)} 条动作机会信用和 {len(resource)} 条资源信用。")

        revisions = [(d, d["anchor"]["system"]["revision"]) for d in draws
                     if ((d.get("anchor") or {}).get("system") or {}).get("revision")]
        if revisions:
            wins = sum(bool(d.get("exact") and d.get("replay_ok") and d["J"] < rev["draft_J"])
                       for d,rev in revisions)
            credited = [c for u in updates if u.get("updated") for c in u.get("revision_credit", ())]
            L.append(f"- Agent 选择整轨修订 {len(revisions)} 条，指定多处修订 "
                     f"{sum(len(rev['cuts']) > 1 for _,rev in revisions)} 条，"
                     f"至少两处实际采样 {sum(len(rev['sampled_edits']) > 1 for _,rev in revisions)} 条，"
                     f"精确完工且快于各自底稿 {wins} 条。")
            if credited:
                L.append(f"- 已接受更新中的同态区间对照共 {len(credited)} 段，"
                     f"其中本轮提案局部更快 {sum(c['advantage'] > 0 for c in credited)} 段，"
                     f"历史案例局部更快 {sum(c['advantage'] < 0 for c in credited)} 段。")

        L.append("- 搜索模式：`evolve`，从基础策略启动，以 Petri 网状态反馈生成自有排程。")
        L.append(f"- 初态提案 {sum(row.get('root_slots', 0) for row in history)} 条，"
                 f"早段重构 {sum(row.get('repair_slots', 0) for row in history)} 条，"
                 f"策略生成段 {sum(row.get('segments', 0) for row in history)} 段。")
        L.append(f"- 档案保留 {latest.get('openings', 0)} 条开局轨迹，"
                 f"覆盖 {latest.get('opening_families', 'NA')} 类资源占用顺序，"
                 f"累计 {latest.get('comparisons', 0)} 条同态比较。")
        L.append(f"- 自产赋时状态复放 {sum(row.get('replay_groups', 0) for row in history)} 组，"
                 f"其中 {sum(row.get('distinct_branch_groups', 0) for row in history)} "
                 f"组得到不同且精确完工的分叉。")
        if any("agent_case_pairs" in row for row in history):
            L.append(f"- Agent 主动点名两条历史轨迹的提案组数为 "
                     f"{sum(row.get('agent_case_pairs', 0) for row in history)}。")
        else:
            L.append(f"- 早期真实资源争用分叉 "
                     f"{sum(row.get('early_contention_selected', 0) for row in history)}/"
                     f"{sum(row.get('early_contention_requested', 0) for row in history)} 组，"
                     f"开局覆盖提案 {sum(row.get('coverage_slots', 0) for row in history)} 条。")
        L.append(f"- 接受的系统策略更新 "
                 f"{sum(bool(row.get('updated') and ('turn_rounds' in row or row.get('system_proposals'))) for row in updates)} 次。")
        if any(credit):
            L.append(f"- 已接受更新的局部改序信用覆盖 "
                 f"{sum(c.get('credited_proposals', 0) for c in credit)} 条提案、"
                 f"{sum(c.get('credited_tokens', 0) for c in credit)} 个变迁。")
        if any("feasibility_selected" in row for row in history):
            L.append(f"- 可行性对照重访 {sum(h.get('feasibility_selected',0) for h in history)} 组。")
            if not turnwise:
                contrasts = [c for u in updates if u.get("updated") for c in u.get("feasibility_credit", [])]
                L.append(f"- 已接受更新中，完工对照动作获正信用 {sum(c['weight']>0 for c in contrasts)} 次，"
                         f"死锁对照动作获负信用 {sum(c['weight']<0 for c in contrasts)} 次。")
        if any("fresh_quality" in row for row in history):
            losses = [c for block in credit for c in block.get("comparisons", [])
                      if c.get("source") == "replay_loss"]
            if losses:
                L.append(f"- 选点参照下的续排退化进入已接受更新 {len(losses)} 次。")
            threshold = "" if turnwise else " 训练参照 |"
            separator = "" if turnwise else "---:|"
            L.extend([
                      "", "### 自主开局提案质量", "",
                      "按轮统计从初态自主生成的提案。完工率和达标率使用相同的提案总数作为分母。",
                      "", f"| 轮次 |{threshold} 固定评价门槛 | 完工数/提案数 | 完工率 | 达标率 | 完工工期中位数 | 完工工期 P25 |",
                      f"|---:|{separator}---:|---:|---:|---:|---:|---:|"])
            def show(value, fmt):
                return "—" if value is None else format(value, fmt)

            for item, h in zip(rounds, history):
                q = h.get("fresh_quality")
                if q is None:
                    continue
                reference = "" if turnwise else f" {show(q['training'],'g')} |"
                L.append(f"| {item['round']} |{reference} {show(q['evaluation'],'g')} "
                         f"| {q['completed']}/{q['proposals']} | {show(q['completion_rate'],'.1%')} "
                         f"| {show(q['hit_rate'],'.1%')} | {show(q['median'],'g')} | {show(q.get('p25'),'g')} |")
            L.append("")
        if any("resource_proposals" in row for row in history):
            for label, field in (("Resource decisions proposed", "resource_proposals"),
                                 ("Supported by source contrast", "source_supported"),
                                 ("Matched dispatch prompts", "rule_prompts"),
                                 ("Followed in verified rollouts", "rule_followed"),
                                 ("Saved junctions revisited", "gain_junction_selected")):
                L.append(f"- {label}: {sum(row.get(field, 0) for row in history)}")
        if any("plan_offers" in row for row in history):
            L.append(f"- 新开局收到自产执行对照 {sum(row.get('plan_offers', 0) for row in history)} 次，"
                     f"采纳可核对判断 {sum(row.get('plan_adoptions', 0) for row in history)} 次，"
                     f"实际按判断开工 {sum(row.get('plan_met', 0) for row in history)} 次。"
                     "来源、计划、实测延迟与工期见 system_plan_example 和 system_plan_trial。")
    elif dispatch:
        history = [(row["metrics"] or {}).get("dispatch") or {} for row in rounds]
        latest = history[-1] if history else {}
        updates = [row.get("update") or {} for row in rounds]
        L.append("- 搜索模式：`dispatch`，使用本轮运行产生并精确重放的自有轨迹。")
        L.append(f"- 调度经验：保留 {latest.get('resource_orders', 0)} 种资源顺序，"
                 f"{latest.get('timed_states', 0)} 个赋时状态，"
                 f"{latest.get('patterns', 0)} 种资源决策条件。")
        L.append(f"- 资源竞争提案：{sum(row.get('attempts', 0) for row in history)} 条，"
                 f"精确完工 {sum(row.get('exact_attempts', 0) for row in history)} 条，"
                 f"所选动作有跨状态经验 {sum(row.get('transferred', 0) for row in history)} 条，"
                 f"打破同态最快续写 {sum(row.get('local_wins', 0) for row in history)} 次，"
                 f"刷新正式纪录 {sum(row.get('record_wins', 0) for row in history)} 次。")
        L.append(f"- 含资源菜单选择且被接受的在线更新 "
                 f"{sum(bool(row.get('updated') and row.get('dispatch_proposals')) for row in updates)} 次。")
    elif arm:
        note = {"routes": "轮次区间目录 + 交汇点组合检索（已发表结果所用的臂）",
                "tree": "可寻址前缀树 + 模型自选后缀复用",
                "none": "不检索历史（对照臂）"}.get(str(arm), "")
        L.append(f"- 回放臂：**`--replay {arm}`**{('（' + note + '）') if note else ''}")
        stats = (runner.summary() or {}).get("replay_stats") or {}
        if stats:
            L.append(f"- 回放计数：查询 {stats.get('queries', 0)} 次，展示 "
                     f"{stats.get('records_shown', 0)} 条 / 扫描 "
                     f"{stats.get('records_inspected', 0)} 条；模板选中 "
                     f"{stats.get('templates_selected', 0)} 个，执行后核验成立 "
                     f"{stats.get('reuse_verified', 0)} 个、不成立 "
                     f"{stats.get('reuse_failed', 0)} 个（跨前缀成立 "
                     f"{stats.get('cross_prefix_verified', 0)} 个）")
    L.append(f"- 种子：{runner.cfg.seed}；"
             f"起跑适配器 sha256：`{_init_sha(runner)}`")
    if str(getattr(runner.cfg, "intention", "off")) == "on":
        L.append(f"- 意图臂：**`--intention on`**（B_h {runner.cfg.relation_budget}，"
                 f"|H_r| {runner.cfg.candidate_sets}，H_fb {runner.cfg.fb_window}，"
                 f"ν {runner.cfg.fb_prior}，K {runner.cfg.subgroup_size}，"
                 f"引导通道上限 {runner.cfg.guided_slots}；两通道提案数相等，"
                 f"否则两次取最大值的比较会被样本数本身抬高）")
    elif not pure:
        L.append("- 意图臂：`--intention off`（单通道，与已发表结果同一路径）")
    chain = " → ".join(f"**{_fmt(x[4])}**（第 {x[0]} 轮 {x[2]}）" for x in records)
    L.append(f"- 初始经验 B0 {_fmt(B0)}，经验库最低 {_fmt(summary.get('archive_best_J'))}，"
             f"RSS 正式最优 **{_fmt(final)}**。")
    for method, value in references.items():
        gap = (f"，RSS 相对差距 {(final - value) / value:+.1%}" if final is not None else "")
        L.append(f"- 事后参照 {method}：{value}{gap}。")
    seed_label = "自产启动轨迹" if system else "规则种子"
    L.append(f"- {seed_label} {_fmt(summary.get('seed_best_J'))}"
             f"（`{summary.get('seed_best_source') or '-'}`），在线模型提案最优 "
             f"**{_fmt(summary.get('model_best_J'))}**"
             + (f"（第 {summary.get('model_best_round')} 轮）"
                if summary.get("model_best_round") is not None else "") )
    if chain:
        L.append(f"- RSS 正式纪录 {chain}")
    if getattr(runner.cfg, "prefix_rollouts", 0):
        cpu = [(row["metrics"] or {}).get("prefix_rollout") or {} for row in rounds]
        probes = sum(row.get("probes", 0) for row in cpu)
        firings = sum(row.get("firings", 0) for row in cpu)
        cpu_best = min((row["best_J"] for row in cpu if row.get("best_J") is not None),
                       default=None)
        L.append(f"- CPU 前缀搜索共 {probes} 次续排、{firings} 次发火，"
                 f"最好核验候选 **{_fmt(cpu_best)}**。当前纪录来源 "
                 f"`{summary.get('rss_best_source') or '-'}`。")
    if getattr(runner.cfg, "replay_distill", False) or getattr(runner.cfg, "replay_distill_from", ""):
        verified, attempted, accepted = runner.store.con.execute(
            "select count(*), count(attempted_round), coalesce(sum(accepted), 0) "
            "from edit_preference").fetchone()
        L.append(f"- 改进回放蒸馏核验 {verified} 对后缀，尝试训练 {attempted} 对，"
                 f"通过更新门限 {accepted} 对。逐轮概率和 KL 见 `round.update_json.edit_replay`。")
    if getattr(runner.cfg, "own_fork_slots", 0):
        evidence = [(row["metrics"] or {}).get("own_fork") or {} for row in rounds]
        selected = {row["selected"]["state_id"] for row in evidence if row.get("arms")}
        L.append(f"- 自有分叉搜索复查 {len(selected)} 个不同赋时状态，"
                 f"累计 {sum(row.get('selection_model_calls', 0) for row in evidence)} 次菜单调用或打分。")
        for lane, name in (("fork_guided", "带分叉证据"), ("fork_open", "无分叉证据")):
            arms = [(row.get("arms") or {}).get(lane) or {} for row in evidence]
            totals = {k: sum(arm.get(k, 0) for arm in arms) for k in
                      ("attempts", "novel_beats_history", "novel_beats_incumbent", "records")}
            L.append(f"  - {name} {totals['attempts']} 条，严格超过同态历史最快续写 "
                     f"{totals['novel_beats_history']} 条，低于轮初纪录 "
                     f"{totals['novel_beats_incumbent']} 条，正式刷新 {totals['records']} 次。")
    src = str(summary.get("rss_best_source") or "")
    if src.startswith("rule:"):
        L.append(f"- 当前最优来自**种子规则** `{src}`：模型尚未刷新它。规则只作为搜索"
                 "起点，不计作模型提案；若整轮没有模型纪录，这是负结果而不是方法结果。")
        seed = summary.get("rule_seed") or {}
        if seed.get("rules"):
            L.append("- 播种时核验通过的规则：" + "，".join(
                f"`{k}` {_fmt(v)}" for k, v in seed["rules"]))
    gen = [d["J"] for d in draws if d.get("training_protocol") in
           ("plan_tokens", "anchor_suffix", "system_tokens")
           and d["J"] is not None and d.get("replay_ok")]
    cmp_ = [d["J"] for d in draws if d.get("lane") == "compose" and d["J"] is not None]
    L.append(f"- 生成 {len(gen)} 条（中位 {_fmt(_med(gen))}，最好 {_fmt(min(gen) if gen else None)}）"
             f"；组合 {len(cmp_)} 条（中位 {_fmt(_med(cmp_))}，最好 "
             f"{_fmt(min(cmp_) if cmp_ else None)}）")
    if not pure:
        thoughts = [(row["metrics"] or {}).get("thought") or {} for row in rounds]
        ok_th = [t for t in thoughts if t.get("ok")]
        authors = sorted({t.get("written_by") or "-" for t in thoughts})
        L.append(f"- 轮级判断：{len(ok_th)}/{len(thoughts)} 轮写出了有效判断"
                 + (f"（作者：{', '.join(authors)}；判断不进梯度）" if thoughts else ""))
        if len(ok_th) < len(thoughts):
            L.append(f"- **有 {len(thoughts) - len(ok_th)} 轮没有有效判断**，这些轮次只凭证据提案，"
                     f"原文与失败原因记在 `round.claim_json` 与 `rounds.jsonl`。")
    L.append(f"- 本次运行写出的模型文件：**{len(model_files)}** 个，共 {model_bytes} 字节"
             + (f"（{model_files}）" if model_files else ""))
    boot_path = os.path.join(out, "bootstrap.json")
    if os.path.exists(boot_path):
        try:
            with open(boot_path) as f:
                boot = json.load(f)
            pool = next((x for x in boot.get("registered", [])
                         if x.get("source") == "reconstructed_pool"), {})
            sft = pool.get("sft") or {}
            probe = pool.get("post_sft_probe") or {}
            if pool:
                L.append(f"- bootstrap：采样 {pool.get('pool')} 条，最好 "
                         f"{_fmt(pool.get('J_best'))}，中位 {_fmt(pool.get('J_median'))}；"
                         f"SFT 目标 {sft.get('targets', sft.get('examples'))} 个"
                         + (f"，其中规则 {pool.get('rule_examples')} 条 × 权重 "
                            f"{pool.get('rule_weight')}" if pool.get("rule_examples") else ""))
            if probe:
                L.append(f"- **post-SFT 探测**：整计划最好 "
                         f"**{_fmt(probe.get('J_best'))}**，中位 {_fmt(probe.get('J_median'))}"
                         "。")
        except Exception:
            pass
    L.append("")

    # ---- AEPO v3 mechanism audit ------------------------------------------------
    # These are the quantities the algorithm is judged on, so they are read from the same
    # committed rows as everything else: exact execution, parent beats, which position arm
    # was chosen, and what the two structural channels produced.
    L.append("## 资源决策与在线更新" if pure else "## 进化机制读数（AEPO v3）")
    L.append("")
    budget = summary.get("slot_budget") or {}
    slot_text = (f"每轮 {runner.cfg.slots} 个槽，按可用经验分配" if pure else
                 f"锚定 {budget.get('anchor', 0)} / 组合 {budget.get('compose', 0)} / "
                 f"复用 {budget.get('replay', 0)}")
    L.append(f"- 槽位预算：{slot_text}；更新频率 `--update-every "
             f"{runner.cfg.update_every}`，KL `{runner.cfg.kl_mode}`")
    per_round = [(row.get("metrics") or {}) for row in rounds]
    n_plan = sum(int(m.get("n_plans") or 0) for m in per_round)
    n_exact = sum(int(m.get("n_exact") or 0) for m in per_round)
    n_beat = sum(int(m.get("n_beats_parent") or 0) for m in per_round)
    L.append(f"- 精确执行（写下的序列 = 跑出的序列）：**{n_exact}/{n_plan}**"
             f"（{((n_exact / n_plan) if n_plan else 0):.1%}）；"
             f"子代优于父代 **{n_beat}** 次")
    arms: dict = {}
    for m in per_round:
        a = m.get("arm")
        if a:
            arms[a] = arms.get(a, 0) + 1
    if arms:
        L.append("- 位置打分器被选中次数：" + "，".join(f"`{k}` {v}" for k, v in
                                                     sorted(arms.items())))
    bandit = summary.get("position_bandit") or {}
    if not pure and bandit.get("mean"):
        L.append("- 位置打分器后验均值：" + "，".join(
            f"`{k}` {v:.3f}" for k, v in sorted((bandit.get("mean") or {}).items())))
    edits = summary.get("edit_memory") or {}
    if not pure:
        L.append(f"- 编辑记忆：{edits.get('entries', 0)} 条，累计缩短 "
                 f"{_fmt(edits.get('total_gain'))}")
    for row in (edits.get("top") or [])[:3]:
        L.append(f"  - 第 {row.get('round')} 轮步 {row.get('position')}"
                 f"（{row.get('heuristic')}）：{_fmt(row.get('old_J'))} → "
                 f"{_fmt(row.get('new_J'))}")
    rec = summary.get("recombine") or {}
    sat = summary.get("saturation") or {}
    dead = [a for a, v in sat.items() if v.get("saturated")]
    if dead:
        L.append("- 饱和通道（其最优提案连续 "
                 f"{int((sat.get(dead[0]) or {}).get('rounds') or 0)} 轮未能胜过父代，槽位已转移）："
                 + "，".join(f"`{a}` 胜出 {int((sat.get(a) or {}).get('beats') or 0)}"
                            f"/{int((sat.get(a) or {}).get('rounds') or 0)} 轮" for a in dead))
    slots = summary.get("slots") or {}
    if int(slots.get("lost") or 0):
        L.append(f"- 空槽回补：{slots.get('lost')} 个槽位没有产出提案，其中 "
                 f"{slots.get('reclaimed')} 个改为整计划生成")
    if rec and str(rec.get("mode") or "off") != "off":
        band = rec.get("junction_band") or {}
        pf = float(rec.get("pivot_fraction") or 0.0)
        mean = rec.get("menu_size_mean")
        L.append(f"- 多周期重组（`--recombine {rec.get('mode')}`，枢纽只能落在 "
                 f"{pf:.2f}–{1 - pf:.2f}H 之间）：提案 {rec.get('proposals', 0)} 条，"
                 f"精确 {rec.get('exact', 0)} 条，最好 {_fmt(rec.get('best_J'))}"
                 f"（`{rec.get('best_draw') or '-'}`，切口步 "
                 f"{rec.get('best_position') if rec.get('best_position') is not None else '-'}）；"
                 f"菜单决策 {rec.get('menu_steps', 0)} 个"
                 + (f"，平均菜单 {mean:.1f} 项" if mean else ""))
        L.append(f"  - 切口分布：前段 {band.get('head', 0)} / 中段 {band.get('middle', 0)} / "
                 f"后段 {band.get('tail', 0)}；后段占比高说明重组退化成尾部修剪，"
                 "而不是跨周期换序")
    L.append("")
    if system:
        resource_decisions = any("resource_proposals" in s for s in history)
        plan_columns = "提议/支持/提示/执行" if resource_decisions else "对照/采纳/兑现"
        focus_column = "自选案例对照" if "agent_case_pairs" in latest else "早期争用"
        training_column = "已接受的非零优势提案/段" if turnwise else "入训提案/段"
        L.append(f"| 轮 | 初态/重构 | 初态最优 | 初态中位 | {plan_columns} | 重构最优 | 覆盖/自由开局 | {focus_column} | 同态异分叉/复放 | 最长复用前缀 | 正式纪录 | {training_column} |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row, s in zip(rounds, history):
            u = row.get("update") or {}
            if turnwise:
                counts = accepted_by_round.get(row["round"], {})
                training = f"{len(counts)}/{sum(counts.values())}"
            else:
                training = f"{u.get('system_proposals', 0)}/{u.get('system_segments', 0)}"
            portfolio = s.get("portfolio") or {}
            fields = (("resource_proposals", "source_supported", "rule_prompts", "rule_followed")
                      if resource_decisions else ("plan_offers", "plan_adoptions", "plan_met"))
            plan_counts = "/".join(str(s.get(key, "NA")) for key in fields)
            opening_counts = "/".join(str((portfolio.get(name) or {}).get("opening_families", "NA"))
                                      for name in ("coverage", "open"))
            L.append(f"| {row['round']} | {s.get('root_slots', 0)}/{s.get('repair_slots', 0)} | "
                     f"{_fmt(s.get('root_best'))} | {_fmt(s.get('root_median'), 1)} | "
                     f"{plan_counts} | "
                     f"{_fmt(s.get('repair_best'))} | "
                     f"{opening_counts} | {s.get('agent_case_pairs', s.get('early_contention_selected', 0))} | "
                     f"{s.get('distinct_branch_groups', 0)}/{s.get('replay_groups', 0)} | "
                     f"{s.get('max_reused_prefix', 0)} | {_fmt(row['incumbent_after'])} | "
                     f"{training} |")
    elif dispatch:
        L.append("| 轮 | 资源决策 | 精确完工 | 跨状态经验 | 同态胜出 | 正式纪录 | 决策入训 |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|")
        for row, d in zip(rounds, history):
            u = row.get("update") or {}
            L.append(f"| {row['round']} | {d.get('attempts', 0)} | {d.get('exact_attempts', 0)} | "
                     f"{d.get('transferred', 0)} | {d.get('local_wins', 0)} | "
                     f"{_fmt(row['incumbent_after'])} | {u.get('dispatch_proposals', 0)} |")
    else:
        L.append("| 轮 | 精确/总数 | 优于父代 | 臂 | 锚定 | 组合 | 重组 | 复用 | 纪录 |")
        L.append("|---:|---:|---:|---|---:|---:|---:|---:|---:|")
        for row in rounds:
            m = row.get("metrics") or {}
            L.append(f"| {row['round']} | {m.get('n_exact', 0)}/{m.get('n_plans', 0)} | "
                     f"{m.get('n_beats_parent', 0)} | `{m.get('arm') or '-'}` | "
                     f"{m.get('n_generate', 0)} | {m.get('n_compose', 0)} | "
                     f"{m.get('n_recombine', 0)} | "
                     f"{m.get('n_reuse', 0)} | {len(m.get('records') or [])} |")
    L.append("")

    L.append("## 每八轮完整生成的质量")
    L.append("")
    L.append("| 轮次 | 生成提案 | 验证完工 | 最低工期 | 完工中位 | 工期 ≤ B0 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    last_round = max((int(row["round"]) for row in rounds), default=0)
    for start in range(1, last_round + 1, 8):
        end = min(start + 7, last_round)
        batch = [d for d in draws if start <= d["round"] <= end
                 and d.get("training_protocol") in ("plan_tokens", "anchor_suffix", "system_tokens")]
        js = [d["J"] for d in batch if d["replay_ok"] and d["J"] is not None]
        hits = sum(j <= B0 for j in js) if B0 is not None else "NA"
        L.append(f"| {start}–{end} | {len(batch)} | {len(js)} | "
                 f"{_fmt(min(js, default=None))} | {_fmt(_med(js))} | {hits} |")
    L.append("")
    L.append("## 每 8 轮的新完整路线")
    L.append("")
    L.append("| 轮次 | 新完整路线 | 其中最低 | 严格下降 | 判断覆盖的观察项 |")
    L.append("|---|---:|---:|---:|---|")
    for start in range(1, last_round + 1, 8):
        end = min(start + 7, last_round)
        batch = [row for row in rounds if start <= int(row["round"]) <= end]
        news = [(row["metrics"] or {}).get("recap") or {} for row in batch]
        total = sum(int(n.get("new_complete_routes") or 0) for n in news)
        bests = [n.get("new_route_best") for n in news if n.get("new_route_best") is not None]
        recs = sum(len(n.get("records") or []) for n in news)
        obs = sum(1 for n in news if (n.get("observation") or {}).get("checked"))
        L.append(f"| {start}–{end} | {total} | {_fmt(min(bests) if bests else None)} | "
                 f"{recs} | {obs}/{len(news)} 轮 |")
    L.append("")

    if not pure:
        L.append("## 每轮的调度判断（事前写下，16 个槽共用）")
        L.append("")
        L.append("| 轮 | thought | 读了哪几轮的经验 | 判断 | 观察项是否可核对 | 本轮结果 |")
        L.append("|---:|---|---|---|---|---|")
        for row in rounds:
            met = row["metrics"] or {}
            th = met.get("thought") or {}
            ret = met.get("retrieval") or {}
            mats = ret.get("materials") or []
            cited = ", ".join(f"r{m['round']}/{m['route_id'][:8]}" for m in mats) or "-"
            obs = (th.get("observation") or {})
            obs_txt = ("可核对：" + str(obs.get("measured")) if obs.get("checked")
                       else (obs.get("note") or "无"))
            rc = met.get("recap") or {}
            outcome = (f"本轮新路线最低 {_fmt(rc.get('new_route_best'))}，"
                       f"累计 {_fmt(rc.get('cumulative_best'))}，"
                       f"新完整路线 {rc.get('new_complete_routes')}")
            L.append(f"| {row['round']} | `{th.get('thought_id') or '-'}` | {cited} | "
                     f"{(th.get('plan') or '-')[:90]} | {obs_txt} | {outcome} |")
        L.append("")

    if str(getattr(runner.cfg, "intention", "off")) == "on":
        L.append(intention_report(runner))
    L.append("## 每轮")
    L.append("")
    L.append("| 轮 | 生成/组合 | 生成最低 | 组合最低 | 本轮最低 | 本轮新路线最低 | 累计最低 | "
             "来源 | 首次发现轮 | 完工中位 | 完工/提案 | 组合新路线 | 被过滤的旧闭合 | "
             "重选次数 | 检索/判断/生成/组合/提交 s |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|")
    first_seen: Dict[float, int] = {float(B0): 0} if B0 is not None else {}
    running = None
    for row in rounds:
        met = row["metrics"] or {}
        t = met.get("timing") or {}
        after = row.get("incumbent_after")
        if after is not None:
            running = after if running is None else min(running, after)
            first_seen.setdefault(float(after), int(row["round"]))
        rc = met.get("recap") or {}
        L.append(f"| {row['round']} | {met.get('n_generate', 0)}/{met.get('n_compose', 0)} | "
                 f"{_fmt(met.get('generate_best'))} | {_fmt(met.get('compose_best'))} | "
                 f"{_fmt(met.get('round_best'))} | {_fmt(rc.get('new_route_best'))} | "
                 f"{_fmt(after)} | {met.get('round_best_lane') or '-'} | "
                 f"{first_seen.get(float(after), '-') if after is not None else '-'} | "
                 f"{_fmt(met.get('round_median_completed'))} | "
                 f"{met.get('n_completed', 0)}/{met.get('n_plans', 0)} | "
                 f"{met.get('n_new_routes', 0)} | {met.get('n_dropped_closures', 0)} | "
                 f"{met.get('backtracks', 0)} | "
                 f"{_fmt(t.get('retrieve'), 1)}/{_fmt(t.get('thought'), 1)}/"
                 f"{_fmt(t.get('generate'), 1)}/{_fmt(t.get('compose'), 1)}/"
                 f"{_fmt(t.get('settle'), 1)} |")
    L.append("")

    L.append("## 破纪录链（每条都从初态重放）")
    L.append("")
    if records:
        for rr, draw, lane, old, new in records:
            d = by_draw[draw]
            L.append(f"- 第 {rr} 轮：{_fmt(old)} → **{_fmt(new)}**，来源 `{lane}`，候选 `{draw}`")
            if lane == "generate":
                L.append(f"  - 计划与执行不同的位置 {d['moved']}/{len(d['actual'])}，"
                         f"插入 {d['inserted']} 次。")
                L.append("  - 原计划：" + " ".join(map(str, d["plan"])))
                L.append("  - 实际执行：" + " ".join(map(str, d["actual"])))
            else:
                L.append("  - 模型指定片段，严格重放：" + " ".join(map(str, d["actual"])))
        L.append(f"- 最终 `best_trace.json`：J={_fmt(final)}，逐步耗时见该文件。")
    else:
        L.append("- 本次没有任何严格下降；交付仍是轮零见证。")
    L.append("")

    L.append("## 一条真实的组合链")
    L.append("")
    best_cmp = [d for d in draws if d.get("lane") == "compose" and d["J"] is not None]
    best_cmp.sort(key=lambda d: d["J"])
    if best_cmp:
        d = best_cmp[0]
        row = runner.store.con.execute(
            "select pointer_json, segments_json from proposal_decision where draw_id=?",
            (d["draw_id"],)).fetchone() or ("[]", "[]")
        stages = json.loads(row[0] or "[]")
        segs = json.loads(row[1] or "[]")
        L.append(f"- 第 {d['round']} 轮 槽位 {d['slot']}：组合 J={_fmt(d['J'])}，"
                 f"用 {len(segs)} 个片段，"
                 + " + ".join(f"{x['route_id']}[{x['lo']}:{x['hi']})" for x in segs))
        for st in stages[:8]:
            if st.get("step") == "junction":
                L.append(f"  - 选交汇状态 `{st.get('state')}`（第 {st.get('depth')} 步）")
            elif st.get("step") == "interval":
                L.append(f"  - 选区间 `{st.get('interval')}`")
            elif st.get("step") == "piece":
                s2 = st.get("segment") or {}
                L.append(f"  - 选片段 {s2.get('route_id')}[{s2.get('lo')}:{s2.get('hi')}) "
                         f"本段 {_fmt(st.get('leg'))}"
                         + ("（闭合区间）" if st.get("closes") else "（留下更小区间）"))
    else:
        L.append("- 本次没有成功的组合提案。")
    L.append("")

    if turnwise:
        if any(updates):
            L.extend(_turn_training_report(rounds))
            if any(u.get("turn_absorption") for u in updates):
                _write_turn_absorption(os.path.join(out, "turn_absorption.csv"), rounds)
        else:
            L.extend(["## 分段策略更新", "", "尚无分段更新记录。"])
    else:
        L.extend(["## 策略更新", ""])
    if not turnwise and summary.get("blocks"):
        L.append("| 块 | 轮 | 槽位 | 生成 | 组合 | 组大小 | 入训 | 单例 | 跳过 | 非零优势 | "
                 "审计中位 | 更新前版本 | 更新后版本 |")
        L.append("|---:|---|---:|---:|---:|---|---:|---:|---|---:|---:|---|---|")
        for b in summary["blocks"]:
            aud = b.get("audit") or {}
            L.append(f"| {b.get('block')} | {b.get('rounds')} | {b.get('slots_total')} | "
                     f"{b.get('generated')} | {b.get('composed')} | {b.get('group_sizes')} | "
                     f"{b.get('samples', 0)} | {b.get('singletons', 0)} | "
                     f"{len(b.get('skipped') or [])} | {b.get('nonzero_advantages', 0)} | "
                     f"{_fmt(aud.get('median_abs_delta'), 4)} | {b.get('policy_version')} | "
                     f"{b.get('policy_version_after')} |")
        L.append("")
        L.append(f"- 下一块首次采样所用的策略版本：{summary['blocks'][-1].get('next_block_first_version')}")
    elif not turnwise:
        L.append("（尚未到达第一个更新边界）")
    L.append("")

    L.append("## 复用记录（每一次都要经执行核验）")
    L.append("")
    reuse_rows = []
    try:
        reuse_rows = list(runner.store.con.execute(
            "select round_id, tid, prefix_json, suffix_json, j_est, cross_prefix, "
            "verified, executed, prefix_matched, state_matched, suffix_matched, "
            "makespan, reason from replay_decision order by round_id, slot"))
    except Exception:
        reuse_rows = []
    if reuse_rows:
        L.append("| 轮 | 模板 | 已有前缀 | 复用后缀 | 记录估计 | 跨前缀 | 执行 | 前缀 | 状态 | 后缀 | 核验 | 实测 | 说明 |")
        L.append("|---:|---|---:|---:|---:|---|---|---|---|---|---|---|---|")
        for row in reuse_rows:
            _r, tid, pre, suf, est, cross, ver, exe, pm, sm, sfx, ms, why = row
            tick = {1: "✓", 0: "✗"}
            L.append(f"| {_r} | `{tid}` | {len(json.loads(pre or '[]'))} | "
                     f"{len(json.loads(suf or '[]'))} | {_fmt(est)} | "
                     f"{'是' if cross else '否'} | {tick[1 if exe else 0]} | "
                     f"{tick[1 if pm else 0]} | {tick[1 if sm else 0]} | "
                     f"{tick[1 if sfx else 0]} | **{'成立' if ver else '不成立'}** | "
                     f"{_fmt(ms)} | {why or ''} |")
        L.append("")
        L.append("「核验成立」是执行结果，不是模型的选择：前缀走完之后所在时序状态必须与锚点"
                 "完全相同，接下来的动作必须是记录的后缀。被遮蔽器重排过的候选在这里会显示"
                 "为不成立，那正是这张表存在的意义。")
    else:
        L.append("系统策略的历史复用见自主开局与两波选点。" if system else "（本次运行没有执行复用候选。）")
    L.append("")

    L.append("## 离线对照（运行结束后只读计算）")
    L.append("")
    if offline:
        L.append("| 轮 | Agent 累计最低 | 已观察图最低 | 差值 |")
        L.append("|---:|---:|---:|---:|")
        step = max(1, len(offline) // 12)
        shown = list(offline[::step])
        if shown[-1] is not offline[-1]:
            shown.append(offline[-1])
        for r in shown:
            L.append(f"| {r['round']} | {_fmt(r['agent_best'])} | "
                     f"{_fmt(r['observed_graph_best'])} | {_fmt(r['gap'])} |")
        L.append("")
        L.append("该表只由事后报告读取；离线值不是本轮交付，也不参与停止。组合复用已观察的动作边，"
                 "它可以拼出新的完整路线，但不产生新的物理边。")
    else:
        L.append("（`offline_observed_best_by_round.jsonl` 由运行结束后的只读扫描生成；"
                 "本文件写作时尚未生成。）")
    L.append("")
    if system and getattr(runner.store, "con", None) is not None:
        from rss.report.prompt_samples import write_prompt_samples
        tokenizer = getattr(getattr(runner, "policy", None), "tok", None)
        if write_prompt_samples(runner.store.con, draws, out, tokenizer):
            L.extend(["[逐阶段提示词样例](prompt_samples.md) 记录启动自蒸馏及两波提案的实际输入。", ""])
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    with open(os.path.join(out, "rounds.jsonl"), "w", encoding="utf-8") as f:
        for row in rounds:
            f.write(json.dumps({"round": row["round"],
                                "published_through": row["published_through"],
                                "metrics": row["metrics"],
                                "incumbent_before": row["incumbent_before"],
                                "incumbent_after": row["incumbent_after"],
                                "seconds": row["seconds"], "update": row["update"]}) + "\n")
    with open(os.path.join(out, "proposals.jsonl"), "w", encoding="utf-8") as f:
        for d in runner.store.draws():
            f.write(json.dumps({"round": d["round"], "slot": d["slot"],
                                "draw_id": d["draw_id"], "mode": d.get("lane"),
                                "policy_id": d.get("policy_id"),
                                "training_protocol": d.get("training_protocol"),
                                "group_id": d.get("group_id"),
                                "plan": d["plan"], "actual": d["actual"], "J": d["J"],
                                "outcome": d["terminal"], "replay_ok": d["replay_ok"],
                                "duplicate_of": d["duplicate_of"],
                                "logq": d.get("logq"),
                                "origin_reason": d.get("origin_reason", "")}) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = [int(r["round"]) for r in rounds]
        per = [(r["metrics"] or {}).get("round_best") for r in rounds]
        run_best, best_line, cum, total = None, [], [], 0
        for r, b in zip(rounds, per):
            total += (r["metrics"] or {}).get("n_plans", 0)
            cum.append(total)
            run_best = b if run_best is None else (run_best if b is None else min(run_best, b))
            best_line.append(r["incumbent_after"])
        nan = float("nan")
        fig, ax = plt.subplots(figsize=(10, 4.4), dpi=140)
        ax.plot(xs, [x if x is not None else nan for x in per], "o", ms=3.5,
                color="#1f77b4", label="round best (this round's proposals)")
        ax.step(xs, [x if x is not None else nan for x in best_line], where="post",
                color="#d62728", lw=1.7, label="delivered best (strict improvements only)")
        for (method, value), color in zip(references.items(), ("#00796b", "#7353a3")):
            ax.axhline(value, ls="--", lw=1, color=color, label=f"{method} {value}")
        for row in rounds:
            if row.get("update") is not None:
                ax.axvline(row["round"], color="0.85", lw=0.8, zorder=0)
        ax.set_xlabel("round")
        ax.set_ylabel("makespan J")
        ax.set_title("agent_proposal/v2: per-round best and the delivered best")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ticks = xs[:: max(1, len(xs) // 6)]
        ax2.set_xticks(ticks)
        ax2.set_xticklabels([str(sum((r["metrics"] or {}).get("n_plans", 0)
                                    for r in rounds[:k])) for k in ticks], fontsize=7)
        ax2.set_xlabel("cumulative proposals", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "makespan_by_round.png"))
        plt.close(fig)
    except Exception:
        pass


def _med(values: Sequence[float]):
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    return float(s[n // 2]) if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _init_sha(runner) -> str:
    import json
    import os

    path = os.path.join(runner.cfg.out_dir, "bootstrap.json")
    if os.path.exists(path):
        with open(path) as f:
            boot = json.load(f)
            for entry in boot.get("registered", []):
                trained = entry.get("sft") or {}
                if trained.get("epochs") and trained.get("adapter_after"):
                    return str(trained["adapter_after"])[:16]
            return str(boot.get("init_sha", ""))[:16] or "none (base model)"
    return "none (base model)"
