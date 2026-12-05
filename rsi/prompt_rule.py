"""The prompt used for the scheduling-expert model (GRPO stage, plan A: output = rule).

Layout:

* the **system message** carries everything that is the same for every instance -- role,
  the twelve features with exact definitions, how a rule is executed, and the output
  schema;
* the **user message** carries the complete description of one Petri net.

Keeping the invariant part in the system message means it can be cached by the inference
engine and it never has to be re-read per instance.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .features import FEATURE_NAMES, PNFeatures
from .net_desc import describe

FEATURE_GLOSSARY = """每个使能变迁会算出十二个特征，权重就作用在这十二个特征上：

  t_op       该变迁的加工时长（工序库所上的时间）
  t_cp       该变迁之后这条工序链上还剩多少加工时间（关键路径剩余）
  t_ops      该变迁之后这条链上还剩几道工序
  t_jobrem   该变迁所属工件的剩余总工作量
  t_delta    现在发射它，时钟要推进多少（等于所有输入托肯剩余时间的最大值）
  t_slack    该变迁所有输入托肯里最小的剩余时间
  t_newly    发射它之后，新变成使能的变迁个数
  t_block    发射它之后，仍然保持使能的变迁个数
  t_conflict 与它共享输入库所的其它使能变迁个数
  t_queued   它的产出库所上已经等待的托肯数
  t_fifo     它已经被使能了多久（值越大表示等得越久）
  b_nn       外部神经网络先验，默认恒为 0，不要使用"""

DECISION_RULE = """权重怎么被执行：

  1. 在每个决策步，列出当前所有使能的变迁；
  2. 对每一个使能变迁算出上面十二个特征，然后在这批候选之间做标准化
     （每个特征减去候选均值、除以候选标准差）；
  3. 每个候选的分数 = 各特征标准化值乘以对应权重再求和；
  4. 分数最高的那个变迁被发射；并列时取编号最小的。

所以权重是在"同一步的候选之间"比较，不是绝对量。正权重表示偏好该特征值大的候选，
负权重表示偏好该特征值小的候选。全部权重为 0 时，等价于永远取编号最小的使能变迁，
这几乎一定是一个很差的调度。"""

OUTPUT_SCHEMA = """只输出一个 JSON 对象，不要输出任何解释文字：

  {"t_cp": <数字>, "t_ops": <数字>, ...}

  规则：
  - 键必须是上面十二个特征名之一，可以只写一部分，没写的按 0 处理；
  - 数值范围 [-3, 3]，保留一位小数就够；
  - b_nn 请保持不写或写 0；
  - 不要写单位、不要写注释、不要用中文键名。"""

SYSTEM = """你是一个车间调度专家。给你一个时间化 Petri 网描述的制造系统，你要给出
一套派工规则的权重，让这个系统在"每一步只在当前使能的变迁里挑一个发射"的约束下，
把所有工件做完的总完工期尽可能短。

这个系统里，推进时间的方式是这样的：发射一个变迁时，时钟会前进等于该变迁所有输入
托肯剩余时间最大值的量。所以完工期不是步数，而是这一路上所有时钟推进量的总和。
在同一时刻有多个变迁可选时，先发谁后发谁，就是你能控制的全部东西。

""" + FEATURE_GLOSSARY + "\n\n" + DECISION_RULE + "\n\n" + OUTPUT_SCHEMA


def build_messages(pf: PNFeatures) -> List[Dict[str, str]]:
    user = (
        "下面是一个制造系统的完整结构描述。\n\n"
        + describe(pf)
        + "\n\n请给出一套权重，使这个系统跑出来的总完工期尽可能短。"
        + "先在心里比较工件链、资源争用和关键路径，再决定往哪个特征上放正权重。"
        + "\n只输出 JSON。"
    )
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]


def render(messages: List[Dict[str, str]]) -> str:
    out = []
    for m in messages:
        out.append(f"### {m['role']}\n{m['content']}")
    return "\n\n".join(out)


# --------------------------------------------------------------- anchor + delta (v2)
ANCHORS = {
    "SPT": {"t_op": -1.0},
    "SRPT": {"t_cp": -1.0},
    "LRPT": {"t_cp": 1.0},
    "FIFO": {"t_fifo": 1.0},
}

ANCHOR_DOC = """四条基础规则（锚点）的精确权重：

  SPT   让加工时间最短的先做        {"t_op": -1}
  SRPT  让剩余关键路径最短的先做    {"t_cp": -1}
  LRPT  让剩余关键路径最长的先做    {"t_cp": +1}
  FIFO  让等得最久的先做            {"t_fifo": +1}

你要做的是：先挑一条锚点，再给一个增量。最终权重 = 锚点权重 + 你的增量。
增量范围 [-2, 2]，只写你需要改的那几项，没写的按 0 处理。"""

OUTPUT_SCHEMA_V2 = """只输出一个 JSON 对象，不要输出任何解释文字：

  {"anchor": "SPT|SRPT|LRPT|FIFO", "delta": {"t_cp": 0.3, "t_delta": -0.2}}

  规则：
  - anchor 必须是实测可行的那几条之一；
  - delta 的键必须是十二个特征名之一，可以只写几项；
  - delta 每项范围 [-2, 2]，保留一位小数就够；
  - b_nn 请保持不写；
  - 不要写单位、不要写注释、不要用中文键名。"""


def anchor_weights(anchor: str, delta: Dict[str, float]) -> Dict[str, float]:
    w = dict(ANCHORS.get(anchor, {"t_cp": -1.0}))
    for f, v in (delta or {}).items():
        if f in FEATURE_NAMES and f != "b_nn":
            w[f] = float(w.get(f, 0.0)) + max(-2.0, min(2.0, float(v)))
    return {k: max(-3.0, min(3.0, v)) for k, v in w.items()}


def build_messages_v2(pf: PNFeatures, feasible_anchors: List[str],
                      anchor_scores: Optional[Dict[str, float]] = None
                      ) -> List[Dict[str, str]]:
    """Same net description, but the model answers with anchor + delta.

    Telling the model which anchors are *measured feasible* removes the dominant failure
    mode of the first version: most free-form weight vectors deadlock on the harder systems,
    so almost all of the reward variance was "survived / did not survive" rather than "how
    fast".  Four extra simulations buy that information and make the reward dense.
    """
    system = (SYSTEM.replace(OUTPUT_SCHEMA, OUTPUT_SCHEMA_V2)
              .replace(FEATURE_GLOSSARY, FEATURE_GLOSSARY + "\n\n" + ANCHOR_DOC))
    feas = ", ".join(feasible_anchors) if feasible_anchors else "(none)"
    scored = ""
    if anchor_scores:
        parts = [f"{k}={v:.0f}" for k, v in sorted(anchor_scores.items(),
                                                   key=lambda kv: kv[1])]
        scored = "\n这几条锚点实测跑出来的完工期：" + ", ".join(parts)
    user = ("下面是一个制造系统的完整结构描述。\n\n" + describe(pf)
            + f"\n\n在这个系统上，实测可行的锚点是：{feas}{scored}\n"
            + "请挑一条锚点，再给出它上面的增量，使总完工期尽可能短。\n只输出 JSON。")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ------------------------------------------------------- structural summary + retrieval
SIGNATURE_DOC = """结构摘要（12 个数字，按顺序：库所数 变迁数 工件数 总工时 单工序最长工时
单工序平均工时 平均剩余工序数 剩余工序数标准差 关键路径长 单工件最大工时 单工件平均工时
单工件工时标准差）："""


def signature(pf: PNFeatures) -> List[float]:
    import numpy as np
    job = np.asarray(pf.job_work, dtype=float)
    ops = np.asarray(pf.ops_after, dtype=float)
    return [float(pf.n_p), float(pf.n_t), float(pf.n_jobs), float(job.sum()),
            float(pf.op_times.max()), float(pf.op_times.mean()),
            round(float(ops.mean()), 2), round(float(ops.std()), 2), float(pf.cp_max),
            float(job.max()), round(float(job.mean()), 2), round(float(job.std()), 2)]


def build_messages_v3(pf: PNFeatures, feasible_anchors: List[str],
                      anchor_scores: Optional[Dict[str, float]] = None,
                      neighbours: Optional[List[Dict]] = None
                      ) -> List[Dict[str, str]]:
    """Anchor + delta prompt, plus the structural signature and similar solved cases.

    A 12-number structural summary is enough to retrieve a delta that improves the anchor by
    about 24 percent, so the information the model was missing is not more prose about the
    net, it is a comparable summary of *this* net and a few worked answers on structurally
    similar nets.
    """
    base = build_messages_v2(pf, feasible_anchors, anchor_scores)
    system, user = base[0]["content"], base[1]["content"]
    sig = " ".join(f"{v:g}" for v in signature(pf))
    block = [f"\n{SIGNATURE_DOC}\n  {sig}"]
    if neighbours:
        block.append("\n结构相似的历史案例（在这些系统上实测有效的增量）：")
        for nb in neighbours:
            d = nb.get("delta") or {}
            ds = ", ".join(f'"{k}": {v}' for k, v in d.items()) or "(空)"
            gain = nb.get("gain")
            block.append(f"  - 结构 {nb['sig']}\n    锚点 {nb['anchor']}，"
                         f"增量 {{{ds}}}，完工期从 {nb['anchor_ms']:.0f} 降到 "
                         f"{nb['ms']:.0f}（改进 {gain:.1f}%）")
        block.append("\n这些案例只作参考：它们的结构和你手上的系统不完全一样，"
                     "不要照抄数字，要判断哪一项在你这套系统上会产生同样的效果。")
    user = user.replace("\n只输出 JSON。", "\n" + "\n".join(block) + "\n\n只输出 JSON。")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
