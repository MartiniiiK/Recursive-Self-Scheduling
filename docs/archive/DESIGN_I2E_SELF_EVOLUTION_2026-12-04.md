# I2E 自进化：论文主张审查与代码改造方案（2026-12-04）

这份文档只处理一件事：论文 §3.3 `Intention-to-Execution Self-Evolution` 的主张是否
成立、需要改哪里，以及代码要怎么改才能真正实现它。动态回放那部分已经改完（见
`docs/REPLAY_ABLATION.md`），本文不重复。

阅读顺序建议：§1 是证据，§3 是必须改的地方，§6 是动手清单，§7 是动手前必须先算的
量级，§8 是之后的实验矩阵。

---

## 0. 一句话结论

主张的**骨架是对的**，五个环节（符号化意图 / 同轮对照 / 执行实现率 / 先验加经验
的选择 / 意图与参数分开演化）都比旧的「假设-意图-执行」自由文本循环更可核查，应当
保留。但当前文本有**四处会直接被拒的漏洞**和**两处审稿人一定会问的口径问题**，其中
漏洞 1（`w_r(h)` 定义在精确集合上）会让「意图演化」在 48 轮里根本不可能发生。四处
都修，只需改 §3.3 里的两个估计式，`π_r(h)` 那条式子可以原样保留。

---

## 1. 论文声称 vs 代码实际

| # | 论文写法 | 代码实际情况 | 证据 |
|---|---|---|---|
| E1 | §3.3 全部：关系集假设、候选集、guided/open 对照、`f_r`、`z_r`、`w_r(h)` | **产出全部论文数字的 v2 臂里一条都没有**。v2 用 `_write_thought` 写一段自由文本（EVIDENCE/OBSERVE/PLAN/FALSIFY），然后把它作为同一段证据注入**全部 16 个槽位** | `lab/agent_proposal.py::_write_thought`；全文 `grep guided lab/agent_proposal.py` 为空 |
| E2 | guided 组收到 `h_r`，open 组没有，两组共享策略/上下文/mask/decoder | v2 没有分组，所有槽位看同一段文本；`round_once` 里没有 lane 概念 | `lab/agent_proposal.py::round_once` |
| E3 | 假设是**有界关系集合** `h={ϱ_1..ϱ_b}`，可加/删/反转 | v1 只支持**单条关系**（`resource_id, event_left, event_right, guard`），没有集合 | `lab/hypothesis.py::Hypothesis` |
| E4 | `w_r(h)` 按**精确关系集**积累历史，修订后的集合历史为空 | 选择器表按**谓词**（资源＋事件对＋方向＋guard）建键，不按集合 | `lab/hypothesis.py::HypothesisDraft.key` |
| E5 | `z_r = f_r[Δ̄]_+ − [−Δ̄]_+` | v1 实现是 `weak = f · clip(Δ/δ)`，**没有负分支** | `lab/hypothesis.py::round_weak_feedback` |
| E6 | `f_r` 分母是 `|G^g_r||h_r|`（未出现的事件算失败） | v1 分母是 **applicable**（两个事件都出现才计入），并在注释里明确写了「未出现当失败是伪造的负例」 | 同上；`lab/hypothesis.py::evaluate_relation` |
| E7 | 选择 logits「depend on retrieved evidence and recent feedback」，同时 `π` 又乘 `exp(w_r(h))` | v1 的选择 prompt 只给证据与候选描述，历史只通过 `w` 进入 | `lab/record_search.py::choose_claim` |
| E8 | 子组「由槽位预先决定、大小 K、K 整除 n」 | v2 一轮所有 GENERATE 归为一组（`group_id=""`），第二项是对**全部三元组**取平均（滑窗重叠，不是划分） | `lab/agent_proposal.py::_run_generate` / `_update_block` / `lab/schedule_grpo.py::plan_advantages` |

**E1 是最严重的一条**：论文的核心主张「意图有效」，在产出数字的那个臂里没有任何
同轮测量，连引导组都没有。这与动态回放当时的问题同类：论文写的是 A，跑的是 B。

**但 E3–E8 说明 v1 里其实有一套接近论文的机制**，所以改造不是从零开始，而是把 v1
的机制按论文升级（集合化、关系级信用、补负分支、分母修正）后接进 v2。

---

## 2. 主张里应当保留的部分

1. **意图是符号化、可人工阅读、带有效性检查的。** 动机是「传统指标只说结果不说
   原因」，符号化意图正是把原因写出来的载体。审查时它可被逐条核对，这是叙事的地基，
   不能为了省事退回自由文本。
2. **同一轮内做对照，而不是跨轮比较。** 同一轮同一上下文同一解码器，只有意图有无
   之差，这是唯一能把「意图的边际价值」和「模型变强了」分开的设计。跨轮比较会被
   策略更新污染。
3. **把「是否被采纳」与「是否有用」分成两个量。** `f_r` 与 `Δ_r` 分开是对的：一个
   意图可能被完全执行但没用（`f=1, Δ≈0`），也可能被忽略却碰上好运（`f=0, Δ>0`）。
   多数工作只报后者。
4. **选择混合先验与经验。** `P_r(h)`（模型先验）与 `w_r(h)`（实测经验）相乘，是
   一个可解释的 bandit 结构，比纯 ε-greedy 或纯先验都好写。
5. **意图演化与参数演化分离，只有 LLM 采样的方案进梯度。** 这条写法是严谨的，因为
   复用/拼接出来的轨迹没有逐 token 概率，把它当策略样本就是编造。
6. **可加一条可证伪的预测**（建议新增，成本为零）：如果这套机制真的在「把意图写进
   参数」，那么 `Δ_r` 应该随轮次**衰减**——策略学会之后，同一句意图就不再提供边际
   信息。把 `Δ_r` 对轮次画出来，衰减本身就是「recursive」最直接的证据；不衰减则说明
   意图只是在压缩搜索空间，结论要照实写。

---

## 3. 必须修的四处

### 3.1 `w_r(h)` 的估计对象从「精确集合」改为「关系」（对应 D3）

**问题。** 论文写「For each exact relation set `h`, RSS retains its most recent
`H_fb` feedback scores」以及「A revised set starts with an empty history」。而 §3.3
又允许模型每轮对集合做加、删、反转。设 `B_h=3`、事件域有几十个事件，可能的集合数是
组合级的，48 轮里几乎每个集合只被测试一次。于是 `|Z|=1`、`w_r(h)=z/(ν+1)`，而绝大多数
候选集合 `w=0`，`π_r(h)` 退化成 `P_r(h)` 加一点均匀噪声。**「意图演化」这一步在数学上
不会发生。** 这是审稿人最容易打的一条，而且它与「recursive / evolving」的措辞直接
冲突。

**改法（只改 `w` 的估计式，`π_r` 原样保留）。** 把经验放在**关系**上，用 Beta 后验：

对每条关系 `ϱ`，维护 `(α_ϱ, β_ϱ)`，初值 `α=β=1`（可选：用 §3.1 蒸馏语料算出的
判别性做先验，见 §6.3）。一轮结束后，对 `h_r` 里**在该轮引导通道中被真正执行到**的
每条关系各记一次证据：

$$
\alpha_\varrho \leftarrow \alpha_\varrho + \chi_r(\varrho)\,[\bar\Delta_r]_+ ,
\qquad
\beta_\varrho \leftarrow \beta_\varrho + \bigl(1-\chi_r(\varrho)\bigr)\,[-\bar\Delta_r]_+ ,
$$

其中 `χ_r(ϱ)=1` 表示该关系在两个事件都出现的引导执行里顺序被兑现。集合分数用加性
log-odds 并做长度收缩：

$$
w_r(h)=\frac{1}{\sqrt{|h|}}\sum_{\varrho\in h}\log\frac{\alpha_\varrho}{\beta_\varrho}.
$$

于是 `π_r(h) ∝ P_r(h)\exp(w_r(h))` 一字不改，但有效观测量从「每轮 1 个标量」变成
「每轮至多 `|h_r|` 条关系」，且**经验在共享关系的不同集合之间迁移**，arm 空间不再
指数增长。同一条关系被不同集合引用时共享后验，这正是「演化」需要的统计基础。

**附带解决的两件事。** （i）「未被尝试的意图不该被惩罚」自然成立：`α/β` 只在
`χ`/`1−χ` 有定义的槽位上更新，没出现的事件不产生任何计数。（ii）`w` 有了置信含义，
可以在报告里给出后验区间，而不是一个裸分数。

**代价。** §3.3 需要改一段文字加一个式子；代码需要一张关系后验表（§6.6）。

### 3.2 `f_r` 的分母把「未适用」当成「未实现」

**问题。** 论文写 `f_r = ΣΣχ / (|G^g_r||h_r|)`。若某条关系的两个事件在这一槽的执行里
根本没同时出现，按这个式子它算 0 分。长后缀计划里事件经常不出现，于是 `f_r` 被系统性
低估，而 `f_r` 又是正反馈的乘子——结果是**好意图很难拿到正分**。代码里
`evaluate_relation` 的注释已经把这个坑写明了：「calling that 'not fulfilled' would be
a fabricated negative」，但论文没采纳。

**改法。** 把「适用」与「兑现」分开定义：

$$
a_i(\varrho)=\mathbb 1\{\text{两个事件在槽 } i \text{ 的执行中都出现}\},\qquad
f_r=\frac{\sum_{i\in G^g_r}\sum_{\varrho\in h_r}\chi_i(\varrho)}
{\sum_{i\in G^g_r}\sum_{\varrho\in h_r}a_i(\varrho)},
$$

分母为 0 的轮次记 `unevaluable`，不产生反馈。同时报告**计划级**兑现率（用采样出的
`σ̂` 而不是解码后的 `σ`），两者之差就是解码器重排造成的损失——这本身是一个值得报告的
量。

### 3.3 `P_r(h)` 与 `w_r(h)` 的双通道

**问题。** §3.3 说选择 logits「depend on retrieved evidence and recent feedback」，
而 `π_r(h)` 又乘了 `exp(w_r(h))`。如果 prompt 里已经有历史，`w` 就是第二遍，同一个
证据被数两次；如果 prompt 里没有历史，那句「recent feedback」就是错的。两句话不能同时
成立。

**改法（二选一，建议前者）。** 前者：明确写「选择 prompt 只包含检索证据与候选集合的
描述，实测历史只通过 `w_r(h)` 进入选择」，代码已经是这样。后者：删掉 `w`，把历史写进
prompt。前者统计上更干净（`w` 有明确的估计式与样本量），也与「可核查」的叙事一致。

### 3.4 负分支的归因（`z_r` 的第二项）

**问题。** `z_r = f_r[Δ̄]_+ − [−Δ̄]_+` 在 `f_r=0` 时仍然给出负分：意图根本没被执行，
却要为这一轮变差负责。审稿人会问「你怎么知道是意图造成的」。

**改法。** 采用 §3.1 的关系级更新后，这个问题自动消失：关系只在被执行的槽位上计数，
没被执行就没有证据。`z_r` 可以继续作为**每轮报告的审计分数**留在正文（它简单、可读），
但要在文字里写清：**学习信号是关系级的，`z_r` 是它的一轮汇总**。这样既保住了论文的
简洁写法，又没有把噪声当因果。

---

## 4. 建议修的两处口径（审稿人几乎一定会问）

### 4.1 guided 与 open 不是等长 prompt

guided 组比 open 组多一段意图文本，于是 `Δ_r` 里混进了「多给了一段上下文」这个因素。
**建议加一个 placebo 通道**：在 `--intention placebo` 臂里，把 guided 位置注入一个
**通过有效性检查但无信息**的关系集（例如上一轮被证伪的集合，或随机合法集合）。它
不进估计式，只作诊断：报告 `Δ_r^placebo = guided − placebo` 与 `Δ_r = guided − open`
的对比。如果两者相近，说明增益来自「多了一段结构化上下文」而不是意图内容——这个结论
必须自己先说出来，不能等审稿人替你发现。成本是每轮多一条 prompt、多一次 8 槽采样，
属于独立臂，不影响主臂。

### 4.2 统计功效必须写进正文

一轮只测**一个**假设；16 槽按 8/8 分，`K=4` 时每组只有 `m=2` 个子组，`Δ_r` 是两条
best-of-4 之差，方差很大。按 §7 的口径先算噪声，再决定 `K`、`m`、`B_h`、`H_fb` 和
`ν`。正文至少要给：每轮 `Δ_r` 的分布、`unevaluable` 轮数、每个假设被独立测试的次数、
以及 clipping 发生率（`|Δ̄_r|=1` 的轮次占比）。`δ_I` 必须写清取自哪里（初始
bootstrap 池的 `U` 的四分位距），`W_I` 必须写清等于实例总加工时间（代码里
`sigma = Σ op_time`）。

---

## 5. 现在**不要**加的机制

`DESIGN_RSS_v3_2026-12-04.md` 里的 R3（置信度驱动预算 + 关系退休）与 R4（意图内化
损失）方向正确，但它们是**第二套机制**，各自需要独立的消融和证伪条件。现在塞进
§3.3，这一节会变成「四个机制打包」，任何一条不成立整节都会塌，而且审稿人无法归因。
建议写进 future work 一句话，等意图演化这一条做实之后再谈。

---

## 6. 代码改造方案

### 6.1 现状地图

| 位置 | 现在做什么 | 处置 |
|---|---|---|
| `lab/agent_proposal.py::_write_thought` | 一段自由文本判断，注入全部 16 槽 | **保留但降级**：`--intention off` 时作为对照臂的单一 tick；`on` 时被关系集取代 |
| `lab/agent_proposal.py::_run_generate` | 一个 prompt × 全部 GENERATE 槽 | 改成按 lane 两个 prompt；`group_id` 按 lane 分开 |
| `lab/agent_proposal.py::_run_compose` | 一个 prompt × 全部 COMPOSE 槽 | 同上（compose 不进梯度，只改 prompt） |
| `lab/agent_proposal.py::round_once` | 无 lane、无反馈计算 | 插入意图选择与轮末反馈 |
| `lab/hypothesis.py::Hypothesis` | 单条关系 | 保留，作为 `Relation` 的实现底座 |
| `lab/hypothesis.py::HypothesisSelector` | 谓词级历史 + 0.9/0.1 混合 | **替换**为 `intention.py` 里的关系级后验（公式见 §3.1） |
| `lab/hypothesis.py::round_weak_feedback` | `weak = f·clip(Δ)` | **替换**：对照量保留（`Δ`、`f`），学习信号改为关系级 |
| `lab/hypothesis.py::drafts_from_evidence` | 从证据机械抽候选单关系 | **扩展**为候选**集合**生成器 |
| `lab/record_search.py`（v1） | 已有 guided/open + selector | 改成调用新模块的薄壳，避免两套分叉 |
| `lab/schedule_grpo.py::plan_advantages` | `(B+T)/2`，T 对全部三元组平均 | 不动（见 §6.7 的口径说明） |

### 6.2 目标数据流

```mermaid
flowchart LR
  A[replay 检索结果<br/>同前缀不同后继 / 同时序状态的不同前缀] --> B[证据适配器<br/>抽出成本不同的执行对]
  B --> C[候选关系集 H_r<br/>有效性与无环检查]
  C --> D[选择 h_r<br/>P_r(h)·exp(w_r(h))]
  D --> E[引导通道 8 槽<br/>prompt 含 h_r]
  D --> F[开放通道 8 槽<br/>prompt 不含 h_r]
  E --> G[解码 + 验证<br/>U_i, a_i, χ_i]
  F --> G
  G --> H[Δ_r / f_r / z_r<br/>关系后验更新]
  H --> D
  G --> I[plan-token GRPO<br/>仅 LLM 采样方案]
```

三个阶段的耦合点就在这里：§3.1 的蒸馏语料给出关系的**初始先验**（可选），§3.2 的
检索结果给出**候选关系**，执行结果回到后验，后验再影响下一轮选择。这条链把 D2 说的
「三阶段其实是一条流水线」补成闭环。

### 6.3 新模块 `lab/intention.py`

对外只暴露四件事，其余内部实现：

```python
@dataclass
class Relation:            # ϱ = (p, e_a, e_b)
    place: int
    left: Tuple[int, int]      # (transition, occurrence)
    right: Tuple[int, int]

@dataclass
class RelationSet:         # h = {ϱ_1..ϱ_b}, 1 <= b <= B_h
    relations: Tuple[Relation, ...]
    def key(self) -> str                    # 规范化、与顺序无关
    def render(self) -> str                  # 给 prompt 读的一行一条
    def to_dict(self) -> dict
```

- `validate(h, net, domain) -> (ok, reason)`：两条事件必须都在给定事件域内、都从 `p`
  取 token、两个事件必须不同、`|h| <= B_h`、合起来的偏序图**无环**。这四条和论文写的
  检查一一对应，理由写进函数 docstring。
- `candidates(evidence, current_h, net, budget) -> List[RelationSet]`：从证据里生成候选
  集合。**集合的构造方式**：先按 §6.4 抽出「成本不同的两条执行在共享资源上的顺序差异」
  得到关系池，再生成 `b ∈ {1,2,3}` 的若干集合（单个最强差异、差异最大的前 b 条、对当前
  `h` 删一条、反转一条）。候选数固定（例如 6 个）加 `abstain`，保证 label 预算稳定。
- `Posterior`：`alpha/beta` 表、`update(h_r, evidence_by_relation, delta_bar)`、
  `score(h) -> float`（§3.1 的收缩和）、`interval(h) -> (lo, hi)`（报告用）、
  `state()/load_state()`（断点续跑）。
- `select(policy, prompt_ids, candidate_sets, posterior, rng, round_idx) -> dict`：
  逐个候选打分（一次前向），`π_r ∝ P·exp(w)` 采样，返回选中的集合与全部概率、logp、
  分数，写进 `intention_choice` 表。

可选的先验（推荐，属于 1b 阶段）：用蒸馏语料的合格计划集算
`w_0(ϱ) = log((#{ξ: ϱ∈ξ, J≤q25}+½)/(#{ξ: ϱ∈ξ, J≥q75}+½))`，用它初始化
`α=1+κ[w_0]_+`、`β=1+κ[−w_0]_+`。这一步让第一轮就不是盲选，同时给「三阶段耦合」
一个具体载体；κ 取小（如 0.5），不做调参。

### 6.4 证据适配器（把 replay 与 intention 接起来）

`lab/intention.py::relations_from_replay(controller, query, view) -> RelationPool`

输入是本轮 replay 的检索结果，输出是带证据支持的关系。两种检索模式各有自然用法：

- `branch` 记录：同一前缀下的不同下一步，各自子树的最优完工时间不同。把「便宜后继
  的首个动作」与「昂贵后继的首个动作」在共享资源上的顺序差异抽成候选关系。
- `state` 记录：不同前缀到达同一时序状态，两条执行的**后缀**顺序不同。直接对两条后缀
  做逐对比较，取共享资源上顺序相反的事件对，按「便宜的那条怎么排」定向。

每条关系带上 `evidence_ids`（哪两个路线/地址、哪一轮）与 `delta_ms`（两条执行的工期差），
这让「证据驱动」可被核查：报告里可以给**证据命中率**——模型提出的关系里有多少落在
按 `delta_ms` 排序的前若干条差异集合中。

### 6.5 v2 runner 改造清单（逐函数）

1. `AgentProposalV2Config` 新增：`intention: str = "off"`（`off|on|placebo`）、
   `guided_slots: int = 8`、`relation_budget: int = 3`（`B_h`）、
   `candidate_sets: int = 6`、`fb_window: int = 8`（`H_fb`）、`fb_prior: float = 2.0`
   （`ν`）、`delta_min: float = 0.05`、`posterior_prior: str = "none|distill"`。
   `__post_init__` 里校验取值范围，非法值直接抛错（沿用 `replay` 的做法）。
2. `__init__`：`self.posterior = Posterior(...)`、`self.intention: Optional[RelationSet]`、
   `self._ensure_intention_tables()`。
3. 新方法 `_intention_select(r, query) -> dict`：调 `relations_from_replay` 造池 →
   `candidates()` → `select()` → 返回 `{"h": RelationSet|None, "choice": {...},
   "candidates": [...], "reason": ...}`。`abstain` 时 `h=None`，本轮两通道 prompt 相同
   （这本身要被记录，不能悄悄变成「引导组没引导」）。
4. `_generate_messages` / `_mode_messages` / `_pointer_messages` 各加一个
   `intention: Optional[RelationSet]` 参数，只在非空时追加 `# Scheduling intention`
   段（一条关系一行，`render()` 已产出可读文本）。**注意**：引导段的文字长度要固定
   （固定 `B_h` 行数，空行补齐），否则 §4.1 的等长问题会在代码里重现。
5. `_run_generate`：按 slot 把 GENERATE 槽分成 `guided`（slot < `guided_slots`）与
   `open`；分别 `_encode` 两个 prompt；`sample_plans` 时传 lane；每行
   `row["lane"]`、`row["group_id"] = lane`（**关键**：见 §6.7）。
6. `_run_compose`：同样的分组，`row["lane"]` 记录，`group_id` 置 None（不进梯度，沿用现状）。
7. `round_once`：在 `_sample_modes` 之前插入 `intention = self._intention_select(...)`；
   在 `_settle` 之后调用 `self._intention_feedback(rows, intention)`；把
   `metrics["intention"] = {...}` 与 `metrics["intention_stats"] = self.posterior.state()`
   写进 round 行；`_print_round_v2` 增加 `意图 h03 3条 G2/O2 兑现 5/6 Δ+0.21 z+0.18`。
8. 新方法 `_intention_feedback(rows, intention)`：算 `U_i`（用 `sigma` 作 `W_I`）、
   按 `K` 划分不相交子组、`Δ_r`、`a_i/χ_i`、`f_r`、`z_r`；调
   `posterior.update(...)`；写 `intention_round` 表；返回 dict。
9. `write_reports`：新增「每轮意图」表（轮次、集合、候选数、选中概率、`Δ_r`、`f_r`、
   `z_r`、兑现/适用、是否 abstain）与「关系后验」表（关系、`α`、`β`、观测数、区间）。
10. `--intention off` 时必须走 `_write_thought` 的老路径，保证对照臂与现在完全一致，
    两份结果可直接对比。

### 6.6 存储

```sql
create table if not exists intention_choice(     -- 每轮选了什么、为什么
  round_id integer, hid text, kind text,          -- relation_set | abstain
  key text, relations_json text, candidates_json text,
  logp_json text, bonus_json text, probs_json text, picked integer,
  prompt_sha text, created real, primary key (round_id, hid));

create table if not exists intention_round(      -- 每轮的测量结果
  round_id integer primary key,
  delta real, delta_bar real, clipped integer, scale real,
  applicable integer, fulfilled integer, f real,
  z real, evaluable integer, placebo_delta real,
  guided_best real, open_best real, guided_best_plan real,
  subgroups integer, subgroup_size integer, created real);

create table if not exists relation_stat(        -- 关系级后验
  key text primary key, place integer, left_json text, right_json text,
  alpha real, beta real, n_applicable integer, n_fulfilled integer,
  n_rounds integer, last_round integer, updated real);
```

`relation_stat` 就是要写进论文附录的那张表：它把「系统相信什么」变成了可读的数字。

### 6.7 训练不变，但比较组必须按 lane 分开

现在 v2 一轮内所有 GENERATE 行的 `group_id` 都是空串，于是在 `_update_block` 里被
并成**一个**比较组。加了 lane 之后如果不动这一行，引导组的样本会因为「赢过开放组」
而拿到正优势——那正是论文声称要单独测量的东西，混进梯度就等于自己污染自己的证据。
所以 `group_id` 必须取 lane 名，组大小从约 16 降到约 8，`K=4` 的两组划分仍然成立。

顺带把 E8 的口径对齐：代码第二项是对「i 与其余样本的任意三元组」取平均，属于对
预分配子组的 Rao-Blackwell 化，论文只需要在附录里把这句话补上（「子组由槽位预先确定，
估计时对所有大小 K 的子组取平均以降低方差」），或者把代码改成不相交划分。**建议改
论文一句话**，因为滑窗版本的方差更小。

### 6.8 CLI

`rss/cli/run_rss.py` 与 `tools/lab_trajectory.py` 增加：

```
--intention {off,on,placebo}   默认 off（与现在完全一致）
--guided-slots 8
--relation-budget 3            B_h
--candidate-sets 6
--fb-window 8                  H_fb
--fb-prior 2.0                 ν
--delta-min 0.05               δ_min
--posterior-prior {none,distill}
```

fleet 脚本沿用 `REPLAY` 的做法：`INTENTION=on ./tools/fleet_2026_12_01.sh`，输出写到
`<instance>__intention_on`，默认臂不动。

### 6.9 与 replay 臂的关系

两套机制正交，但**意图的候选来自 replay 的结果**，所以矩阵里 `--intention on` 必须
至少跑 `--replay tree` 与 `--replay routes` 各一次（证据格式不同，抽关系的路径不同）。
`--replay none` 下 `--intention on` 没有证据可抽，只能生成「无证据候选」，应直接
`abstain` 并在报告里说明——这不是异常，是「意图需要经验」的证据。

---

## 7. 动手前先算一次量级（不做任何训练）

`/memories` 里的方法论要求：先把量级算出来，再设计一次做对的实验。这里有一个必须
先算的量：**`Δ_r` 的噪声有多大**。它决定 `K`、`m`、`H_fb`、`ν` 和「多少轮之后后验
才可分」。

做法是不用 GPU，读现成的池子（`distill/d00*/pools/*.jsonl` 里已有每条计划的 `J` 与
valid 标记）：

1. 对每个算例算 `U_i = 1 + σ/(σ+J_i)`（`σ` 取 `Σ op_time`），得到 `U` 的经验分布、
   四分位距（即 `δ_I`）与 `U` 的极差。
2. **零假设模拟**：把同一批 `U` 随机分成两个 `n=8` 的通道，按 `K=4`、`m=2` 算
   `Δ = mean_j(max guided_j − max open_j)`，重复 20000 次，得到 `Δ` 在「两通道完全相同」
   下的标准差。这个数就是 `Δ_r` 的建议噪声底。
3. 由此反推：要让真实效应 `δ` 在 80% 功效下被识别，需要多少轮
   `n ≈ (1.96+0.84)²·σ_Δ²/δ²`。再用它对照 48 轮里每条关系平均能拿到的观测数
   （`48·|h|·f̄ / 关系数`），看后验能否分开。
4. 同时算 clipping 发生率：`|Δ̄_r| ≥ 1` 的比例。若超过 ~30%，说明 `δ_I` 太小，应该
   改用更宽的标度或 `tanh`。

**决策规则（先写死，避免事后解释）**：若零假设下 `sd(Δ) > 0.15`（即 `Δ̄` 的典型噪声
超过 0.15），则 16 槽不够，需要把 `K` 提到 8（`m=1`）或把引导/开放各扩到 12 槽，
否则 `z_r` 主要在测噪声，48 轮实验的结果无法解释。若 `sd(Δ) < 0.03`，则把 `H_fb`
降到 4、`ν` 降到 1，让后验更快跟上。

这一步产出一个 `runs/intention/noise.json`，之后的实验设计直接引用它，不用再猜。

---

## 8. 之后的实验矩阵（一次判掉多个假设）

固定：同一批算例、同一 SFT 锚点、同一 proposal 预算、同一评测协议（128 draws，
T=0.9，与蒸馏那套一致）。

| 臂 | 配置 | 判什么 |
|---|---|---|
| A0 | `--intention off` | 基线（= 现在的主臂） |
| A1 | `--intention on`，关系级后验 | H1：意图机制整体是否有用 |
| A2 | `--intention on --posterior-prior none` | H1b：先验是否必要（冷启动对比） |
| A3 | `--intention placebo` | H2：增益来自意图内容还是多一段上下文 |
| A4 | `--intention on` + 旧式集合级 `w`（保留一个开关 `--credit {relation,set}`） | H3：D3 的修法是否真的必要 |

一次跑完这五臂即可同时回答四个问题，不必每个假设单开一次训练。

- **H1 的判据**：`A1−A0` 的配对差（同算例同种子）在 `J_best` 与 `J_med` 上都显著，
  且 `Δ_r` 随轮次下降（§2 的第 6 点）。
- **H3 的判据**：`A4` 的关系后验在 48 轮内大多停在 `α=β`（观测数 0–1），
  `A1` 的关系有可观观测数且 `w` 与最终 `Δ` 的秩相关为正。**如果 A1 与 A4 无差别，
  说明 D3 不是问题，§3.1 的修改可以撤掉**——这条反证必须事先写下来。
- **H2 的判据**：若 `Δ^placebo ≈ Δ`（相差小于 `sd(Δ)`），则「意图内容」不成立，
  照实写「结构化上下文本身有效」。
- **H1b 的判据**：`A2` 的前 8 轮 `Δ_r` 是否显著低于 `A1`。若是，先验是必要的。

---

## 9. 验收测试（纯 CPU，与回放那两份同规格）

新增 `tools/check_intention.py`，至少覆盖：

1. 关系与集合的有效性：事件越域、不共享资源、同一事件、超 `B_h`、成环，逐条拒绝并
   给出原因。
2. 规范化键与顺序无关：`{ϱ_1,ϱ_2}` 与 `{ϱ_2,ϱ_1}` 是同一个键。
3. `π_r` 的数值：给定 logp 与后验，手算 `P·exp(w)/Σ` 与实现值一致（含 `ε` 混合）。
4. 后验更新只发生在 `a_i=1` 的槽位：构造一轮里某关系从未两个事件同时出现，断言
   `α,β` 不变。
5. `f_r` 分母：同一批数据下，按论文旧式与 `applicable` 新式各算一次，断言两者不等且
   旧式更低（把 E6 固定成回归测试）。
6. lane 隔离：断言 `group_id` 在引导与开放之间不同，且梯度样本只在各自组内比较。
7. `abstain` 轮：两通道 prompt 完全相同、无后验更新、`z` 不产生。
8. 无证据时（`--replay none`）必须 `abstain` 并记录原因。
9. 端到端冒烟：`--no-model` 跑 3 轮，断言 `intention_round` / `relation_stat` 有行、
   `metrics["intention"]` 字段齐全、报告里两张表都出现。

---

## 10. 落地顺序

| 阶段 | 内容 | 产出 | 估时 |
|---|---|---|---|
| 0 | §7 的噪声与功效计算 | `runs/intention/noise.json` + 一张分布图 | 0.5 天，纯 CPU |
| 1 | `lab/intention.py` + `tools/check_intention.py` 的 1–5 项 | 模块与单测通过 | 1 天 |
| 2 | v2 runner 接线：lane、双 prompt、`_intention_select`、`_intention_feedback`、存储、报告 | 3 轮 `--no-model` 冒烟通过，9 项验收全绿 | 1.5 天 |
| 3 | 先验（`--posterior-prior distill`）、报告两张表 | 附录可用的表 | 0.5 天 |
| 4 | 5 臂 × 5 算例 × 1 seed（§8） | 方向判断 | 一夜 GPU |
| 5 | 补种子与整批实例 | 主表与消融 | 视方向 |

阶段 0 的结论会决定阶段 1 的默认常数，所以它必须先做；阶段 1–2 不依赖 GPU，可以和
你手头对自进化其它部分的修改并行。

---

## 11. 落地记录（2026-12-04 实做，与上文计划不同的地方）

实现按 §6 做完了，`lab/intention.py`、`tools/check_intention.py`（59 项断言全绿）、
`tools/noise_intention.py`、runner 接线、CLI、报告两张表都在。下列五处与计划不同，
每处都有实测依据，宁可记下来也不要让它们变成"代码与文档不一致"。

1. **两通道等大，不是固定 8/8。** 模式（GENERATE/COMPOSE）由模型逐槽位选，生成槽位
   数量每轮不同。固定阈值会让引导组和开放组的样本数不等，而 $\Delta_r$ 是两组**最大
   值**之差，样本多的一组会被系统性地抬高。改为 `guided_count()`：取生成槽位的一半，
   再由 `--guided-slots` 封顶；`_intention_feedback` 只取两边各 $mK$ 条，落单的槽位不
   进对比。这一点在 §6.5 第 5 条里写的是"slot < guided_slots"，实现时发现那是错的。

2. **$K=2$，$H_{fb}=4$，$\nu=1$。** Phase 0 用真实池算出来的：$K=2$ 的 sd(Δ) 是 0.0141，
   $K=4$ 是 0.0236，子组数还翻倍。噪声底低于 0.03，按事先写下的判据把 $H_{fb}$ 从 8
   降到 4、$\nu$ 从 2 降到 1。见 `runs/intention/noise.json`。

3. **$\Delta$ 不除以 $\delta_I$。** $U=1+W/(W+C_{\max})$ 本身落在 $[1,2]$，$\Delta$ 已在
   $[-1,1]$。若按草稿用 $U$ 的四分位距做标度，实测 IQR 约 0.01，归一化后的对照几乎每轮
   都饱和（正是草稿里"clipping 超过 30% 说明标度太小"的症状）。保持原始 $U$ 单位。

4. **证据抽取按差距从大到小，不是"最优对比次优的 8 条"。** 真机 8 轮实证：按计划写法
   连续 7 轮 `no_evidence`，而 75 条执行之间存在 1145 处同资源顺序分歧，全都在与最优相差
   14 个单位以上的执行里。改成按差排序取前 $4\times$`--evidence-pairs` 对之后，同一批
   数据抽出 2 条关系（支持 32 对 / 11 对）。

5. **不做 placebo 臂。** 按用户要求删除，`--intention` 只有 `off|on`。§4.1 的等长问题
   在正文用一句话说明，不另跑实验。

另外两处不属于 §6 的改动，都只影响显存、不影响数值：`_release_cuda()` 在参考 KL 前向和
更新块前后回收缓存块；参考前向的 batch 限到 8（纯前向）；更新块加了 OOM 降 batch 重试
（三次真机跑均未触发，`block.stats.batch_fallback` 为空）。实测现象：8 轮跑会在第 8 轮
更新块打印一次 `CUDACachingAllocator` 的 OOM 警告，申请量 0.5–1.1 GB，分配器退缓存后
重试成功，块正常完成。

## 附录 A：`4_methodology.tex` 的逐段修改清单

| 位置 | 现在 | 改成 |
|---|---|---|
| §3.3 第 1 段 | 「derives coordinated resource-order hypotheses … adopts a selected hypothesis as a scheduling intention」 | 保留，但补一句：意图是**符号化且可核查**的，因此每轮能同时报告「是否被兑现」与「是否有用」 |
| `eq:structured_hypothesis` | `h={ϱ_1..ϱ_b}` | 保留；补一句：集合的并集偏序图必须**无环**，且每条关系的两个事件都要在给定事件域内并共享资源 |
| `eq:intention_realization` | 分母 `|G||h|` | 改成 `Σ a_i(ϱ)`（§3.2），并说明「未出现的事件不产生证据」 |
| `eq:hypothesis_feedback` | `z_r=f_r[Δ̄]_+-[−Δ̄]_+` | 保留为**报告量**；紧接着加一句：学习信号按关系分摊（§3.1），未被执行的关系不更新 |
| `eq:hypothesis_history_score` | `w_r(h)=Σz/(ν+|Z|)` | 改成 `w_r(h)=|h|^{-1/2}Σ log(α_ϱ/β_ϱ)`（§3.1），并说明经验在共享关系的集合间迁移 |
| `eq:hypothesis_selection` | `π_r(h)∝P·exp(w)/Σ+ε/|H|` | **不动** |
| `eq:hypothesis_selection` 之后的句子 | 「The logits depend on retrieved evidence and recent feedback」 | 改成「候选选择 prompt 只含检索证据与候选描述；实测历史只通过 `w_r(h)` 进入」（§3.3） |
| `eq:i2e_advantage` 后的解释 | 「pre-assigned subgroup of size K」 | 补一句估计时对所有大小 K 的子组取平均（Rao-Blackwell 化），与代码一致（§6.7） |
| 算法 1 第 6 行 | 「Formulate and revise resource-order hypotheses; select intention」 | 拆成两行：先由检索证据生成候选集合（含有效性检查），再按 `π_r` 选择 |
| 实验节 | 待写 | 至少要报：`Δ_r` 随轮次的曲线、`f_r` 分布、`unevaluable` 轮数、每个假设的独立测试次数、placebo 对照、关系后验表 |
