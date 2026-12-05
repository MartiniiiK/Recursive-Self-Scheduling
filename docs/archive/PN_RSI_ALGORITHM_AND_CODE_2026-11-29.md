# PN 递归自进化调度：现行算法、代码工作流与交接说明

> 版本：2026-11-29。写给接手的 agent。
> 仓库根目录：`/home/kyle/RSS`。仿真源码：`/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/LlamawithLora`（只读）。
> 本文描述的是**当前实际运行的代码**，不是理想设计。缺陷写在 §15，不要假设它们已经被解决。

---

## 0. 一句话目标与边界

给定一个时间 Petri 网（PN）和一个 lot size，从一个可行的初始排程出发，用本地的
Qwen3-4B 作为调度 Agent，在多轮"提案 → 仿真验收 → 账本更新 → 证据回流"的循环里，
持续产出**更短的、可从初态完整重放的**排程。

明确不做的事：

- **不追求最优性**。不要求证明最优，也不用外部最优性下界去限制 Agent。
- **A\* 不进循环**。`lab/astar.py` 只是离线诊断工具：结果不进提示、不作停止规则、
  不作主判据（见 §12.6）。
- **起点与经验都只来自本方法自己的 rollout**：有可行轨迹时取其中最好的一条作为受保护
  最优；没有时**不剔除实例**，而是把该实例的失败轨迹重放成死锁反例与重启前缀，由循环
  自己走到可行（§4、§19.4）。不从多种方法里取最小值，不用强起点。
- **PPO-greedy 与 PDR（SPT/SRPT/LRPT/FIFO）只出现在最终汇总表**。它们在一次运行
  结束之后才计算，仅作读者参照；不进起点、不进候选提案、不进证据块、不进控制器、
  不进停止规则（`lab/pdr.py` 的模块注释写死了这一条）。
- **轮数与每轮候选数不写死**。由 Agent 控制器判断并给出理由，硬上限兜底（§6）。
- **本轮不做跨实例迁移、不做 Harness/技能演化、不做学习式检索**（§15、§16）。

---

## 1. 形式化定义

状态 $s=(M,R)$：

- $M\in\mathbb{N}^{P}$：每个库所的托肯数。
- $R\in\mathbb{R}^{P\times K}$：每个库所里托肯的剩余加工时间（仿真里是 float32）。

使能集 $E(s)=\{t:\ \forall p,\ M_p \ge {}^{-}\!t_p\}$。

一次发射 $s \xrightarrow{t} s'$ 的时钟增量（与 `PN.step` 完全一致）：

$$
\delta(s,t)=\max\big(\{R_{p,\,M_p-1}:\ {}^{-}\!t_p>0,\ \mathrm{opTime}_p>0\}\cup\{0\}\big).
$$

目标状态：$M=M_G$ 且 $R\equiv 0$。无法发射且未达目标即**死锁**（终止失败，不是惩罚项）。

一条完整动作序列 $\pi=(a_0,\dots,a_{n-1})$ 的目标值 $J(\pi)=\sum_k \delta(s_k,a_k)$。

**四个必须分开报告的量**（`lab/ledger.py`）：

| 记号 | 含义 |
|---|---|
| $J^{(0)}$ | 第 0 轮经独立回放验证的首条可行解（基线） |
| $\beta^{r}$ | 第 $r$ 轮开始时受保护的最优解 |
| $c^{r}$ | 本轮所有候选里经回放验证的最小完工期（死锁不计入） |
| $\beta^{r+1}$ | $\min(\beta^{r},c^{r})$，同分保留原解 |

**成本单位**（`lab/spec.Cost`）：`sim_steps`（一次发射）、`decisions`（一次模型提示）、
`calls`（一次批量生成请求）、`candidates`（一个完整候选）。

---

## 2. 总体架构

```mermaid
flowchart TD
    A[实例列表 lab/spec] --> B[起点与经验<br/>rollout 库最优轨迹；<br/>无可行轨迹时用失败记录]
    B --> C[每实例账本 lab/ledger<br/>受保护最优 + 逐轮表]
    B --> D[前缀树 lab/tree<br/>精确状态索引 + 结局]
    C --> E{预算控制器 lab/control<br/>本轮几个候选? 是否继续? 理由}
    D --> E
    E --> F[提案<br/>从零生成 + 分类扫描编辑]
    F --> G[批量执行 lab/exec.run_jobs<br/>逐步核对使能性]
    G --> H{完成候选<br/>独立回放初态}
    H -- 通过 --> I[账本严格改进才替换<br/>树插入实际动作序列]
    H -- 失败 --> J[死锁/拒绝/截断<br/>作为反例写入树]
    I --> K[下一轮证据 lab/evidence<br/>none / frozen / tree]
    J --> K
    K --> C
    K --> F
```

模块关系：

1. `rsi/` 是被复用的引擎：确定性仿真封装、逐步记录、Qwen3-4B + LoRA 分类头、
   种子库检索、候选特征。`lab/` 不修改它们。
2. `lab/` 是实验主线：执行器、树、账本、控制器、轮级驱动、消融、报告。
3. `tools/lab_*.py` 是入口；`run_lab_suite.sh` 是串行套件（单卡显存约束）。
4. 归档/历史脚本（`tools/train_lm.py`、`tools/train_sft_grpo.py`、`rsi/evolve.py` 等）
   仍可用但**不是当前主线**，不要拿它们的结论代表当前算法。

---

## 3. 核心数据结构

### 3.1 `Trace`（`lab/exec.py`）

一次执行结果的唯一载体。关键字段：`actions`、`deltas`、`feasible`（每步的使能集）、
`states` / `state_after`（每步前/后状态）、`outcome ∈ {completed, deadlock,
truncated, rejected, verify_failed}`、`makespan`、`steps`（逐步记录，含 prompt 可
重建所需的全部物理量）、`work_total`、`rejected_at`、`proposal`、`sim_steps`。

不变量：

- `outcome=completed` 才有 `J`；死锁/拒绝/截断的 `J` 为 `None`。
- `proposal` 记录**原提案**（计划动作、锚点长度、未执行编辑），与实际执行的动作
  序列分开，树只接收实际执行的动作。

### 3.2 `Node` / `PrefixTree`（`lab/tree.py`）

- 节点身份 = 从根出发的动作前缀；边 $(u,a)$ 存实际发生的 $\delta$。
- 节点存：`state`（$M$ 元组 + $R$ 的 float32 字节，精确）、`state_payload`（可回放
  的原始值）、`g`（累计时钟）、`depth`、`visits`、`terminal`（各结局次数）、
  `best_ms`（子树最小完工期）、`protected`（受保护最优路径）。
- `state_index`：精确状态 → 多个前缀节点，用于「殊途同归」。
- 统计：`stats_current`（当前树）与 `stats_total`（全历史，剪枝不清零）。
- 剪枝：`_prune` 滞后批量（超预算才剪，剪到 90%），按效用
  $u=\log(1+\text{visits})+2|\text{终局类型}|+\log(1+|\text{children}|)+3\cdot\mathbb{1}[\text{有死锁}]$ 选叶节点；
  受保护节点、根永不被剪。

### 3.3 `InstanceLedger` / `RoundRow`（`lab/ledger.py`）

- `submit(trace, source)`：verified 的完成候选才参与比较；严格更小才替换，
  同分保留；记录降级尝试。
- `start_round()` / `end_round(...)`：生成一行，字段含 `begin_J`、`candidate_best_J`、
  `end_J`、`n_completed/n_candidates`、来源、累计成本，以及控制器的
  `decided_n / decision_source / reason / stopped_after`。
- `check_best_replay(roller)`：结束前对最终交付做一次独立回放。

### 3.4 `BudgetState` / `ControlDecision`（`lab/control.py`）

`BudgetState` 是控制器可见的全部信息：轮次、受保护最优、轮初值、连续无改进轮数、
全轮次候选/完工/死锁计数、上一轮结果、上一轮新增树节点/死锁反例/当前分歧点数、
剩余候选与剩余轮数。

`ControlDecision`：`n_candidates`、`cont`、`reason`、`source ∈ {agent,
agent_clamped, fallback, fixed}`、`raw`。

### 3.5 `Job` / `JobResult`（`lab/exec.py`）

`Job` 描述一个待执行候选：`plan`（固定动作序列）、或 `anchor + edits`（锚点编辑）、
或 `start + plan + continue_after_plan`（分支后缀，用于 H3）、`evidence`（静态证据
文本）、`proposal`（原始提案）。`JobResult` 携带 `Trace`、记录的 prompts（含采样
分布）、完成标志、rewards、决策数。

---

## 4. 一轮完整工作流（逐步）

入口：`RoundRunner.run()`（`lab/rounds.py`）。

```
seed():
  for each instance:
     _bootstrap_failures(实例): 重放库内 outcome=deadlock 的条目（只计仿真步）
         → tree.insert(死锁轨迹)；→ dead_ends（供重启算子用）
     若库内有可行条目:
         候选 = seed_from_library(本实例 rollout 库里已验证的最小 makespan 条目)
         → run_plan 从初态执行 → verify_trace → ledger.seed_baseline
         → log_seed_row(round 0)；若 arm=tree 则 tree.insert(..., protect=True)
     若没有:
         不剔除实例，不写第 0 轮行，best_J=None；
         第一轮起：从零生成 + 死局重启（_dead_end_restarts），
         begin_J 在循环里第一次完成时被填上（§19.4）

for r in 1..cfg.rounds:                      # cfg.rounds 是兜底上限，不是计划值
    active = 未停止 且 未超每实例候选上限 的实例
    states = [_budget_state(n, r) for n in active]
    decisions = decide_many(...)             # §6
    for n, d in decisions:
        ledger[n].start_round()
    对每个实例按 d.n_candidates 拆分：
        full = ceil(n/2)（或 cfg.full_generate），edits = n - full
        edits = categorical_edits(受保护最优, n_edits=edits, 证据函数)   # §7.2
    构造 jobs：full 个从零生成 + edits 个锚点编辑
                （某编辑槽为空 → 改成从零生成，保证候选数不变）
    results = run_jobs(policy, lib, jobs, temperature, rng, evidence_fn=...)  # §7.1
    for res in results:
        _submit(led, res.trace, tag, r):
            completed → verify_trace（从初态独立回放）
                失败 → 记 verify_failed，不进账本
            ledger.submit（严格改进才替换）
            tree.insert（实际执行的动作序列；结局挂末端节点）
            tree.protect(当前最优路径)
            更新 counts（completed/deadlock/total）
    更新 used_cand；计成本（仿真步、决策、调用、墙钟）
    _close(r):
        每实例生成一行 RoundRow（含 decided_n/来源/理由/是否停）
        若控制器说停 或 候选上限到 → 标记 stopped + 停止原因
        快照树计数（供下一轮控制器计算“新增证据”）
```

停止条件（当前）：**控制器 `CONTINUE: no`**，或兜底上限（`rounds`、`max_total_candidates`）。
没有任何基于最优性/外部下界的停止规则。

---

## 5. 两个提案算子

### 5.1 从零生成

`Job(instance, plan=None)`：从初态开始，每步由模型在使能集上采样；只有一个候选时
不调用模型（记为 forced move，不占推理成本）；需要模型时构造
`messages_generate`：状态 + 候选表 + 证据块，最后一行是 `Reply with one line:
CHOICE: <letter>`。模型输出一个标签，映射回动作。

### 5.2 锚点局部编辑

**为什么不是自由文本编辑**：实测该 SFT 适配器在自由文本任务上退化，`EDIT: ...`
提示得到 `54B70398` 这类 token 噪声。因此编辑算子改为**分类扫描**：

1. 取受保护最优轨迹的每个"多候选"决策点，重建当时的 prompt（状态、候选表、该步
   前缀对应的证据块）。
2. 一次前向得到每步的 $\pi(\cdot\mid s_k)$。
3. 对每个位置算「最想改的替代动作」的边际：$p(a^\*)-p(a_{\text{anchor}})$。
4. 取边际最大的前 `n_edits` 个位置作为编辑提案（每个候选只改一个位置）。
5. 执行：重放锚点前缀 → 在该步取替代动作（仍须使能）→ **之后由模型续写**（不再
   复制锚点）。若替代动作在该步失能，则由模型现场决定。

这条路径的代价记在 `decisions/calls` 里（每个候选点一次前向，批处理）。

---

## 6. 预算控制（Agent 决定，兜底强制）

`lab/control.py`。

### 6.1 控制器输入

只给**已验证**的量：受保护最优、轮初值、连续无改进轮数、全轮次候选/完工/死锁比例、
上一轮候选数/完工数/最佳候选、上一轮新增树节点/死锁反例/当前分歧点数、剩余候选、
剩余轮数。**不给** A\* 结果、最优性下界、PDR 数值。

### 6.2 输出格式

```
CANDIDATES: <整数>
CONTINUE: <yes|no>
REASON: <一句话理由>
```

### 6.3 用哪个模型

**基座 instruct 模型（关闭任务 LoRA）**。原因：任务适配器只被训练成输出一个
CHOICE token，自由生成会退化成 token 噪声（两次运行的全部回复都是
`E7556B874ABVX32089...` 这类串）。控制是"读统计量做通用推理"，不需要调度专用
适配器；动作选择仍用带适配器的分类头。

### 6.4 解析与回退

- 提示里带一个完整示例，并在生成时**预填** `CANDIDATES: `，模型只需续写数字；
  解析同时接受裸数字开头。
- 解析失败 → 回退规则：死锁比例 ≥0.5 或上一轮新增死锁/分歧 ≥阈值 → 加宽；
  连续 ≥2 轮无改进且无新增节点 → 收窄；`continue = flat_rounds < 3 且还有预算`。
  回退的理由由模板生成，`source=fallback`，报告中不得算作模型判断。
- 数值一律夹到 `[1, min(max_candidates_per_round, remaining)]`；被夹时
  `source=agent_clamped`。

### 6.5 三种控制模式

| 模式 | 行为 |
|---|---|
| `agent`（默认） | 上述控制器 |
| `fixed` | 旧常量表：每轮 `candidates_per_round`，直到 `rounds` 或候选上限 |
| （无 policy） | 回退规则，用于 CPU 自检 |

---

## 7. 执行与验收（信任边界）

`lab/exec.py`。

### 7.1 `run_jobs`

把一批 `Job` 放在一起交错推进：

- **plan 模式**：按计划动作顺序执行；第一个失能动作处停下，记 `rejected_at` 与
  已执行前缀；计划用完仍未终局 → `truncated`。
- **anchor 模式**：重放锚点；遇到编辑位置且动作使能 → 采纳并切换为模型续写；
  否则切换为模型现场决定。
- **model 模式**：每步批量提示所有活跃任务，取一次 `sample_choices`，同时记录
  prompt、候选数、采样索引与**整条行为分布**（供之后算 ratio）。
- 单候选时直接执行，不占提示成本。

### 7.2 `verify_trace`

从初态重新执行记录的动作序列，逐步比对：重放标识是否等于记录的前置标识、重放的
时钟增量是否等于记录的增量、仿真给出的后继标识是否等于记录的后继。最后核对
`sum(delta) == makespan`。全部通过才算 `completed` 进入账本/树。

**信任边界**：账本、树、报告只接受仿真器复算过的量；模型自评、模型声称的改进
一律不采信。

---

## 8. 三种证据臂

`lab/evidence.py`。

| 臂 | 证据块 | 是否随轮更新 |
|---|---|---|
| `none` | 无 | — |
| `frozen` | 固定种子库的状态条件检索（预计算向量，欧氏距离 − 0.1·quality） | 否 |
| `tree` | 本轮构建的前缀树 | 是 |

`tree_evidence` 的内容（全部来自回放过的执行）：

1. 受保护最优的后续动作（若当前前缀是它的前缀）或它与当前前缀的分歧点。
2. **当前前缀下已试动作的结局**（每个子边的最优完工期/死锁次数/访问数）。
3. 共同前缀分叉：同一前缀下两个动作的完工期差或"一个完成、一个死锁"。
4. 同一精确物理状态被多少条不同前缀到达、最优后续完工期。
5. 死锁反例（前缀 + 死锁次数）。

证据文本有字符上限；模板版本化（`PROMPT_VERSION`）以便审计。

---

## 9. 报告与评估口径

`lab/report.py`。

- **逐轮表**：实例/种子、轮次、轮初最优、本轮候选最佳、轮末交付、完工数/候选数、
  变更与来源、累计推理/仿真步数。达成可行解的那一轮标为“首次可行（无→有）”，
  与“严格改进”区分开。
- **实例小结**：起点（`rollout 库 J=…` 或 `无可行解（rollout）`）、起始 J、
  **首次可行（J + 轮次）**、最终 J、首次可行后改善、最佳 PDR、最终/最佳PDR、轮数、
  严格改进轮次、最终轨迹 ID、最终来源、回放是否通过。“从无可行到可行”与“更快”
  是两个不同的事件，不能合成一个改善数：`initial_J` 在无可行起点时保持 `None`，
  首次可行记录在 `first_feasible_J / first_feasible_round`。
- **预算控制记录**：每轮 Agent 决定的候选数、是否继续、来源、理由；以及停止原因。
- **PDR 参照表**：SPT/SRPT/LRPT/FIFO/PPO-greedy/最佳 PDR/本次最终/比值。仅显示。
- **配对比较**（`tools/lab_compare.py`）：同实例的配对差值、首次改进轮、只被一方
  解出的实例。
- **消融诊断表**：决策数、非零优势组、全死锁率、不同回报/轨迹数、branch 状态数、
  top1/Spearman、KL(old‖new)、argmax 改变、held 解出数、**共同解出实例上的配对 Δ**。

---

## 10. 文件清单（逐个说明）

### 10.1 `lab/`（主线，约 3 000 行）

| 文件 | 目的 | 关键内容 | 输入/输出 | 注意 |
|---|---|---|---|---|
| `lab/__init__.py` | 路径与小节说明 | 把仓库根加入 `sys.path` | — | 只是引导 |
| `lab/spec.py` | 实例身份与成本口径 | `list_instances`、`split_instances`（固定置换）、`system_of/lotsize_of`、`Cost`、`Budget` | 读 `PNfiles` 目录 | 实例 = `(system, lot_size)`；不要跨实例汇总做基线 |
| `lab/exec.py` | 提案执行 + 独立回放 + 分支后缀 | `Trace`、`run_plan`、`run_rule`、`run_jobs`、`verify_trace`、`state_key`、`suffix_value` | 仿真器 + 策略 → `Trace/JobResult` | 拒绝位置、truncated、行为分布都必须记录；`run_jobs` 是唯一执行路径 |
| `lab/tree.py` | 容量受限前缀树 | `Node`、`PrefixTree.insert/match/protect/divergences/counterexamples/same_state/_prune/stats` | `Trace` → 节点/边/结局/证据 | 精确状态键用 float32 字节；剪枝滞后批量；当前/累计统计分开 |
| `lab/ledger.py` | 每实例受保护最优与逐轮账本 | `RoundRow`、`InstanceLedger.submit/seed_baseline/start_round/end_round/check_best_replay` | `Trace` → 行与摘要 | 严格改进才替换；同分保留；死锁不进 makespan |
| `lab/evidence.py` | 三种证据块 | `tree_evidence`、`tree_evidence_summary`、`FrozenEvidence`、`frozen_evidence`、`PROMPT_VERSION` | 树/库 + 状态 → 文本 | 冻结检索必须用预计算矩阵（否则每决策约 0.6 s） |
| `lab/control.py` | 预算控制器 | `BudgetState`、`ControlDecision`、`control_messages`、`parse_control`、`fallback_decision`、`decide_many` | 统计量 → 决策+理由 | 用基座模型；预填 `CANDIDATES: `；解析失败必须回退并标注来源 |
| `lab/rounds.py` | 轮级驱动 + 锚点编辑算子 | `RoundConfig`、`RoundRunner.seed/step_round/_submit/_close/run`、`categorical_edits`、`parse_edits`、`seed_from_library`（唯一入口） | 实例 + 策略 + 库 → 结果 JSON/报告 | 起点只来自 rollout 库；每轮候选数来自控制器；编辑槽为空改成生成；停止=控制器+兜底 |
| `lab/ablate.py` | 三项机制消融 | `AblationConfig`、`run`、`branch_advantages`、`_live_agreement`、`distribution_diagnostics`、`_paired_delta` | 训练/评估循环 | 分支后缀必须批量；`reference_choice_logprobs` 会恢复 live 适配器，不能放进冻结块内 |
| `lab/astar.py` | 离线诊断（不进循环） | `astar` | 实例 → 证书/下界 | 结果不进提示、不作停止规则 |
| `lab/pdr.py` | PDR 显示参照 | `reference_table`、`best_pdr` | 实例 → 规则/PPO-greedy 值 | 仅显示；不参与选候选/停止/验收 |
| `lab/report.py` | 报告渲染 | `ledger_table`、`summary_table`、`pdr_reference_md`、`control_table`、`paired_table`、`ablation_table`、`write_report` | 结果 → Markdown | 表头必须保留"仅显示"标注 |

### 10.2 `tools/`（入口）

| 文件 | 目的 | 用法要点 |
|---|---|---|
| `tools/lab_selftest.py` | CPU 正确性自检 | 执行/回放/拒绝位置/树/容量/账本单调/无模型轮次；离线 A\* 单独一项。**任何改动先跑它** |
| `tools/lab_rounds.py` | 轮级三臂入口 | `--arms none,frozen,tree`、`--rounds`（兜底）、`--candidates`（初始/回退）、`--max-candidates`、`--max-total`、`--control agent|fixed`、`--control-temperature` |
| `tools/lab_ablation.py` | 单臂消融入口 | `--axis h1|h2|h3 --variant ... --iters --instances-per-iter --group --eval-k --eval-every --evidence none` |
| `tools/lab_compare.py` | 两个结果的配对比较 | `--a --b --la --lb` |
| `tools/lab_pdr.py` | 给已完成结果补 PDR 参照表 | `--json ...` |
| `tools/lab_astar.py` | 离线 A\* 诊断（默认不跑） | `--node-budget --time-budget` |
| `run_lab_suite.sh` | 串行套件 | 单卡 `flock` 单槽；只跑轮级与消融；A\* 已移出 |

### 10.3 被复用的引擎（`rsi/`、`core.py`）

| 文件 | 提供什么 | 在本项目里的角色 |
|---|---|---|
| `core.py` | `Sim` 薄封装、PPO 网络加载、rollout | 给 `rsi.rollout.Roller` 提供底层仿真；PDR 参照里的 PPO-greedy 也用 |
| `rsi/features.py` | 每个使能变迁的 11+1 个可解释特征、`job_work`、`raw_candidates` | 候选表与 A\* 启发式 |
| `rsi/program.py` | `DispatchProgram`（权重规则）、seed 规则 | 起始可行解与 PDR |
| `rsi/rollout.py` | `Roller`：确定性仿真、`step_at`、`enabled`、规则 rollout | 执行与回放的底座 |
| `rsi/traj.py` | `EpisodeTask`：唯一的逐步记录路径；`verify/verify_replay`；奖励尺度 | 记录动作前状态、候选、增量 |
| `rsi/lora_lm.py` | Qwen3-4B + LoRA、分类头 `choice_logprobs/sample_choices/choice_grpo_step`、保存/加载 | 动作选择与训练 |
| `rsi/library.py` | 轨迹库、族、检索、render | 起始解与 `frozen` 证据 |
| `rsi/propose.py` | `messages_generate`、候选表/状态渲染 | 动作提示模板 |
| `rsi/agent.py` | 四条规则 `rule_programs()` | 起始解、PDR |
| `rsi/ppo.py` | PPO 策略与 `Episode` 结构 | 历史基线、奖励定义 |

### 10.4 归档/历史（**不要**用它们的结论代表当前算法）

| 文件/目录 | 状态 |
|---|---|
| `tools/train_lm.py` | 生成 `runs/lm_v2/sft.pt` 的 SFT/GRPO 训练器；SFT 检查点仍是当前起点 |
| `tools/train_sft_grpo.py` | 早期 smoke 版，仅作参考 |
| `rsi/evolve.py`、`rsi/loop.py`、`rsi/mcts.py`、`tools/rsi_*.py` | 旧规则演化/搜索路线，已被 `lab/` 取代 |
| `runs/arm_*`、`runs/lm_*` | 旧训练/评测产物，口径与新代码不同 |

### 10.5 文档

| 文件 | 内容 |
|---|---|
| `EXPERIMENT_DESIGN_2026-11-28.md` | 设计定稿：命题、预算控制、三臂、消融、A\* 离线定位、报告字段、反证条件 |
| `LAB_STATUS.md` | 当前状态、已启动的运行、离线 A\* 参考、解读规则 |
| 本文档 | 算法 + 代码工作流 + 缺陷 + 交接清单 |

---

## 11. 运行方式

```bash
cd /home/kyle/RSS
PY=/home/kyle/anaconda3/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 0) CPU 正确性自检（任何改动后先跑）
$PY tools/lab_selftest.py

# 1) 轮级三臂，Agent 决定预算（推荐主实验）
$PY tools/lab_rounds.py --arms none,frozen,tree \
    --instances Chen2011Big_11112 Chen2011Big_33333 ChenFig6_444 new4x3_2222 \
    --rounds 12 --candidates 2 --max-candidates 8 --max-total 60 \
    --control agent --seed 0 --out runs/lab/rounds_s0_adaptive

# 2) 等预算对照（旧常量表），用来分离“证据效应”与“预算分配效应”
$PY tools/lab_rounds.py --arms none,frozen,tree \
    --instances ... --rounds 6 --candidates 4 --control fixed \
    --seed 0 --out runs/lab/rounds_s0_fixed

# 3) 单组消融
$PY tools/lab_ablation.py --axis h3 --variant branch --seed 0 \
    --iters 2 --instances-per-iter 4 --group 4 --eval-k 2 --eval-every 2 \
    --evidence none --out runs/lab/ab_h3_branch_s0

# 4) 事后 PDR 参照
$PY tools/lab_pdr.py --json runs/lab/rounds_s0_adaptive/rounds_tree_s0.json

# 5) 离线 A*（可选，不参与任何决策）
$PY tools/lab_astar.py --instances Chen2011Big_11112 --node-budget 150000 \
    --time-budget 420 --out runs/lab/astar
```

产物：每个运行目录下有 `rounds_<arm>_s<seed>.json`（完整结果，含候选日志、控制
日志、树统计、停止原因）、`report_<arm>_s<seed>.md`、以及三臂的
`compare_a_vs_b_s<seed>.md`。消融目录下有 `result.json`、`train_log.jsonl`、
`report.md`。

---

## 12. 目前结果（seed 0，单种子）

### 12.1 固定预算（6 轮 × 4 候选，96 个候选）

| 实例 | 初始 | `none` | `frozen` | `tree` |
|---|---:|---:|---:|---:|
| Chen2011Big_11112 | 46 | 46 | 45 | 46 |
| Chen2011Big_33333 | 243 | 116 | 148 | **106** |
| ChenFig6_444 | 188 | 100 | 98 | **91** |
| new4x3_2222 | 49 | 45 | 45 | **44** |

成本：`none` 4305 仿真步 / 4171 决策 / 15.2 min；`frozen` 4427/3682/30.8；
`tree` 4555/4169/19.2。三臂改进的来源不同：`none`/`frozen` 主要靠局部编辑，
`tree` 的最终最优主要来自从零生成（证据改变了生成时的选择）。

### 12.2 自适应预算（上限 12 轮 / 每轮 8 / 每实例 60）

| 实例 | `none` | `frozen` | `tree` | tree 用掉候选 |
|---|---:|---:|---:|---:|
| Chen2011Big_11112 | 46 | **44** | **44** | 35 |
| Chen2011Big_33333 | 168 | 159 | **100** | 40 |
| ChenFig6_444 | 109 | **97** | 98 | 40 |
| new4x3_2222 | 47 | 49 | **45** | 33 |

成本：`none` 3592 仿真步 / 3741 决策 / 80 候选；`frozen` 4318/4171/94；
`tree` 6894/6783/148。**全部 48 次控制决策来自 Agent，无回退**。

### 12.3 PDR 参照（仅显示）

| 实例 | SPT | SRPT | LRPT | FIFO | PPO-greedy | 最佳 PDR | tree 最终 | tree/最佳PDR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Chen2011Big_11112 | 97 | 101 | 40 | 99 | 38 | 40 | 44 | 1.100 |
| Chen2011Big_33333 | — | 243 | — | — | 85 | 243 | 100 | 0.412 |
| ChenFig6_444 | — | 188 | — | — | 83 | 188 | 98 | 0.521 |
| new4x3_2222 | 84 | 84 | 49 | 84 | 35 | 49 | 45 | 0.918 |

`PPO-greedy` 是**每实例单独训练的 checkpoint** 的 argmax 解码，属于强基线，不可
部署。**它只出现在这张表里**：不作起点、不进提示、不进控制器、不进停止规则。
它的作用是让读者看到“还剩多少空间”，不是让方法去追它。

### 12.4 三项消融（seed 0，共同解出实例上的配对 Δ，正值=更慢）

| 配置 | 共同解出 | 配对 Δ | 失去覆盖 | 诊断 |
|---|---:|---:|---:|---|
| H1 epochs1 | 3/6 | +3.00 | 3 | KL(old‖new) 0.001–0.002，TV 0.02–0.03，argmax 改变 0 |
| H1 epochs4 | 4/6 | +9.00 | 2 | KL 0.017–0.019，TV 0.08–0.09，argmax 改变 0 |
| H2 temp0.9 | 4/6 | +8.00 | 2 | — |
| H2 temp1.3 | 4/6 | +4.75 | 2 | — |
| H3 broadcast | 2/6 | +2.50 | 4 | 分支估计未使用 |
| H3 branch | 3/6 | +3.67 | 3 | top1=0、Spearman≈−0.4（分支排序与策略排序不一致） |

### 12.5 离线 A\*（不进循环）

`ChenFig5_11` 75 节点证明最优 21（种子库/PPO 最好 23）；`Chen2011Big_11112`、
`33333`、`444`、`new4x3` 在 15 万节点内均 `budget_exhausted`，开表下界 27/19/21/19。
仅作"还剩多少空间"的参照。

---

## 13. 现在这套算法到底在做什么（客观总结）

1. **它是一台"带记忆的局部搜索器"**：主要收益来自"从当前最优出发做局部扰动 + 偶尔
   从零生成 + 严格保留最优"，而不是来自模型权重更新。
2. **模型的作用是排序使能集**，不是写计划。它能稳定地在 2–40 个候选里选一个，且
   采样分布可被记录、可被训练；但它的自由生成能力被 SFT 破坏。
3. **树的作用是“改变从零生成的选择”**，不是提供更好的局部编辑起点；
   在固定预算与自适应预算两次运行里，`tree` 臂的最佳来源都是 `gen*`。注意 2026-11-29
   之前 `none`/`frozen` 臂不建树，所以“`none` 无改进”包含“没有记忆”这一混杂因素；
   现在三臂同一套记忆，仅提示不同。
4. **预算控制是"零样本推理"**：控制器用基座模型读统计量，没有为该任务训练过，也
   没有与"固定预算"做过严格对照；它的主要作用是让简单实例早停、让死锁多的实例加宽。
5. **验收是单点真理**：所有数字都来自仿真器复算；模型的话不进入任何交付物。
6. **当前瓶颈**：(a) 起点固定为 rollout 库内最好轨迹，改进空间本来就有限，且库
   的实例覆盖不全（§19.4）；(b) 证据格式对模型是“没见过的输入”，
   没有 SFT/示例支撑；(c) GRPO 在该预算下有害；(d) 单种子、无成本归一。

---

## 14. 关键不变量（改动时必须保持）

1. 交付单调：只有严格更小的、回放通过的候选才能替换受保护最优；同分保留。
2. 死锁/拒绝/截断永远不进 makespan 列；它们只作为反例。
3. 树只接收实际执行的动作；原提案另存。
4. 任何进入账本、树、报告的数字都必须经过 `verify_trace`。
5. 控制器不得看到 A\* 结果、最优性下界、PDR 数值；证据块只能来自回放过的执行。
6. `reference_choice_logprobs` 会恢复 live 适配器，不能放在 `frozen_adapter`
   块内部调用。
7. 树的精确状态键是 `(M, R.float32.bytes)`；不要改成 `int(round(R))`。
8. 剪枝必须保留受保护路径与根；当前统计与全历史统计分开维护。
9. 自适应预算下比较三臂必须同时报成本；`fixed` 模式用于等预算对照。
10. 起点只能来自 rollout 库（本方法自己的轨迹）。PPO-greedy 与 PDR 不得进入起点、
    候选、证据、控制器或停止规则，只在最终表格里出现。
11. 库内无可行轨迹的实例**不得剔除**：它们以 `best_J=None` 进循环，靠重放的失败
    记录（死锁反例 + 重启前缀）自己走到可行；报告里必须分开统计“有可行起点”与
    “无可行起点”两组。
12. 死锁轨迹只能作为反例与重启前缀使用，它的部分时钟永远不能当成完工期。
13. 起点不可行时，`begin_J` 保持 `None`，首次可行另记（`first_feasible_J/
    first_feasible_round`）；不得把首次可行当成起点而把“从无解到有解”吞掉。

---

## 15. 已知缺陷与风险（客观列表）

1. **单种子**：所有结论都没有误差棒；`none` 在固定预算下 33 轮/自适应下 168 的差异
   说明随机性很大。
2. **预算混杂**：自适应模式里 `tree` 拿到 148 个候选、`none` 只有 80 个；最终值
   不能直接比。需要 `fixed` 等预算对照或按成本归一。
3. **证据效应未分离**：`tree` 的收益可能来自"证据内容"或"更多预算"，当前数据无法
   区分。
4. **GRPO 负结果**：六组消融全部覆盖下降、共同解出实例更慢；H1 的"幅度偏小"被
   反向证伪（4 epochs 更差）。
5. **控制器是零样本**：基座模型没有为预算决策训练过；理由文本与决策的一致性未
   验证；`fallback` 比例在别的模型/提示下可能很高。
6. **任务适配器自由生成退化**：不能写编辑计划、不能写长理由；如果后续需要模型
   输出结构化计划，必须换基座模型或重新训练。
7. **起点固定为 rollout 库最优，可改进空间小**：库内中位数与最好值只差 1–4 个
   单位，而生成算子的中位输出明显更差（§19.3），所以“改进”本身很难发生。
8. **库覆盖不全**：577 条条目只覆盖 41 个实例，其中 31 个有可行轨迹；之前的
   `33333/444/new4x3` 根本没有可行 rollout，其旧起点来自 PDR 规则，按新规则已剔除
   （§19.4）。
9. **树的容量路径未在真实运行中触发**：最大 1234/4000 节点，剪枝只在合成压力测试
   里验证过。
10. **检索是规则文本**：没有学习式检索（欧氏/双曲嵌入），`frozen` 臂的检索质量
    取决于手写特征。
11. **提示截断**：`max_prompt_tokens=1600` 左截断可能把证据块切掉，导致两臂实际
    输入不同（消融里已改用 `--evidence none` 规避，但轮级实验仍有此风险）。
12. **评估成本高且 k 小**：`eval_k=2`、6 个 held 实例，覆盖数字很粗。
13. **停止规则未验证**：控制器+兜底是设计选择，没有与"固定预算"做严格对照证明它
    更好。
14. **分支后缀截断**：`suffix_steps=300`，超限按死锁处理，可能低估某些分支的 q。
15. **死锁率高的实例**（33333/444）大量候选失败，样本效率低。
16. **混合优势尺度**：H3 的分支优势换到奖励尺度后与组内标准化优势混合，尺度是否
    可比未验证。
17. **无跨实例迁移、无 Harness/技能演化、无长期库写入**：这些都还没做。
18. **历史脚本口径不同**：`runs/arm_*` 等旧结果不能与新代码直接比。

---

## 16. 建议的下一步（按优先级）

1. **等预算对照**：`--control fixed` 跑同一 seed 的三臂，先把"证据效应"从"预算
   分配效应"里分离出来；再考虑"影子控制器"（用 `none` 臂的统计决定 n，三臂共用）。
2. **成本归一**：报告"每个严格改进耗费的仿真步/决策数"，并与 PDR/PPO-greedy 的
   差距一起看。
3. **起点与失败经验**：唯一合规来源是本方法自己的 rollout 库。有可行轨迹就用最优那条；
   没有就把失败轨迹当成经验（重放成反例 + 重启前缀），让循环自己走到可行。要扩大
   选择空间，只能靠本方法自己跑出更多轨迹（增加 rollout 覆盖、把 RSI 找到的最优轨迹
   写回库），不能用 PPO-greedy 或 PDR。
4. **让模型"见过"树证据**：当前 SFT 数据只有库证据；用树证据格式做少量 SFT 或
   在提示里给一两个完整示例，检验 `tree` 臂是否因此提升。
5. **重新审视 GRPO**：在当前动作表征下它有害。可选替代：只对成功候选做离线模仿
   （行为克隆/拒样微调），或直接放弃在线 RL，把预算给轮级搜索。
6. **树容量实验**：把 `node_budget` 降到 200–500，真实触发剪枝，观察最终 J 与
   证据质量的变化。
7. **单种子流程定稿后再批量复制种子**（用户明确要求）。
8. 之后再讨论：学习式检索、跨实例技能迁移、Harness 演化、长期库写入。

---

## 17. 接手检查清单

**Do**

- 先读 `EXPERIMENT_DESIGN_2026-11-28.md` 与本文档 §1/§4/§14。
- 任何改动先跑 `tools/lab_selftest.py`。
- 新增证据类型时：只从 `Trace`（回放过的执行）生成文本，加 `PROMPT_VERSION`。
- 新增算子时：走 `Job`/`run_jobs`，保持拒绝位置、truncated、行为分布三类记录。
- 改预算逻辑时：保留 `agent/fixed/fallback` 三种来源标签，并保证兜底夹紧。
- 报结果时：同时给初始值、最终值、最佳 PDR、PPO-greedy、成本、是否回放通过。
- 比较臂时：用同一实例的配对值，禁止用不同解出集合的均值。

**Don't**

- 不要把 A\* 的下界/证书写进提示或停止规则。
- 不要把 PDR 数值或 PPO-greedy 结果喂给 Agent/控制器，也不要用它们做起点、
  候选举例或证据；它们只出现在最终汇总表。
- 不要在库内无可行轨迹时把它排除：失败记录本身就是经验，见 §19.4。
- 不要信任模型声称的改进；一切以 `verify_trace` 为准。
- 不要把死锁的部分时钟写进 makespan。
- 不要在 `frozen_adapter` 块里调用 `reference_choice_logprobs`。
- 不要用单种子下结论，也不要用不同预算的最终值直接比较。
- 不要混用旧脚本（`runs/arm_*`、`tools/train_sft_grpo.py`）的结论。

---

## 18. 术语表

| 术语 | 含义 |
|---|---|
| 受保护最优 | 每实例永久保留、只允许严格改进替换的可重放动作序列 |
| 候选 | 一次从初态执行到底（或失败）的完整提案 |
| 轮 | 一次"控制 → 提案 → 执行 → 验收 → 写账本/树 → 出新证据" |
| 证据块 | 拼进动作提示的、来自回放执行的文本摘要 |
| 三臂 | `none` / `frozen` / `tree` 三种证据来源 |
| 兜底预算 | 轮数、每轮候选数、每实例候选总数的硬上限 |
| KL(old‖new) | 同一批决策上行为分布与更新后分布的平均 KL，用于 H1 |
| 配对 Δ | 只在两次评估都解出的实例上计算的完工期差 |
| 首次可行 | 无可行起点的实例在循环中第一次得到回放通过的排程（记其 J 与轮次） |
| PDR | 优先派工规则（SPT/SRPT/LRPT/FIFO），仅显示 |
| PPO-greedy | 仓库自带、每实例单独训练的 PPO 网络 argmax 解码，强基线 |

---

## 19. 诊断：为什么自进化还不够强，以及它为什么会停（2026-11-29）

以下全部来自 `runs/lab/rounds_s0_adaptive` 与 `runs/lab/rounds_s0` 的候选日志，可复算。

### 19.1 停止归因：绝大多数是"预算耗尽"，不是过早判断

自适应运行共 12 个"实例×臂"组合，`first_cont_no`（控制器第一次说 `CONTINUE: no` 的轮次）：
**11 个等于 12**，即正好撞上轮数上限；控制器在那一轮的理由本身就写了
"rounds left are zero"。唯一真正的提前停止是 `frozen / Chen2011Big_11112` 在第 7 轮，
理由为 "no new evidence or improvement, deadlock fraction remains zero, search has
plateaued"，停在 44（PPO-greedy 是 38）。

候选总数上限（60）**从未生效**：用得最多的是 40（33333/444 的 tree 臂）。也就是说
先绑住的是**轮数**，不是候选数；而且最后几轮控制器把 n 降到 1–2，所以结束时还有
约 20 个候选预算没用掉。

结论：**不是"Agent 早停"，而是"在 12 轮、≤40 个候选内没有找到更好的轨迹"**。
若怀疑轮数是人为限制，可以调高 `--rounds`，但数据显示 444 的最后一次改进在第 3 轮、
之后 8 轮全平；33333 的最后一次在第 11 轮，之后一轮也无改进。加轮次的期望收益很低。

### 19.2 预算花在哪：一半候选花在一个几乎不成功的算子上

| 实例 | 臂 | generate 完成/总数 | edit 完成/总数 |
|---|---|---:|---:|
| 33333 | none | 0 / 17 | 9 / 11 |
| 33333 | frozen | 0 / 17 | 8 / 14 |
| 33333 | tree | 2 / 21 | 13 / 19 |
| 444 | none | 0 / 15 | 7 / 13 |
| 444 | frozen | 0 / 19 | 8 / 15 |
| 444 | tree | 3 / 21 | 9 / 19 |

在难实例上，"从零生成"的完成率是 **0–14%**，而"单点编辑"是 **47–74%**；两者却各占
约一半预算。所有严格改进按算子统计：`tree` 共 10 次（7 次编辑 + 3 次生成），
`none` 共 5 次（4 次编辑 + 1 次生成），`frozen` 共 9 次（全部编辑）。

### 19.3 能力差距：模型自己生成的轨迹远差于现有解

`tree` 臂完成候选的 J 分布（与最终交付比较）：

| 实例 | 最终交付 | generate min / median | 落在 1.05×best 内 | edit min / median | 落在 1.05×best 内 |
|---|---:|---|---:|---|---:|
| 11112 | 44 | 51 / 60.5 | 0 / 20 | 44 / 55 | 1 / 14 |
| new4x3 | 45 | 48 / 54 | 0 / 21 | 45 / 51.5 | 3 / 12 |
| 33333 | 100 | 118 / 119.5 | 0 / 2 | 100 / 115 | 2 / 13 |
| 444 | 98 | 99 / 102 | 2 / 3 | 98 / 107 | 3 / 9 |

也就是说：**生成算子不是"没找到更好的"，而是"生成的分布整体落在更差的一侧"**；
编辑算子只在一个位置的邻域里找一个替代动作，之后由同一个弱策略续写，因此中位结果
也明显差于现有解。

### 19.4 起点规则（已定稿）：只取本方法自己 rollout 里最好的那条轨迹

**规则**：每个实例的起点 = 它的 rollout 轨迹库里、经回放验证的最短完工期条目。
既不在多种方法之间取最小值，也不用更强的方法把起点抬高。理由有两条：跨方法取最小值
意味着为了得到一个起点要去跑一堆额外的方法，凭空增加开销；把起点抬高会直接缩小可优
化空间，使后面的改进失去意义。

**PPO-greedy 与 PDR（SPT/SRPT/LRPT/FIFO）只在最终表格里出现**，不进起点、不进
候选、不进证据、不进控制器、不进停止规则。`lab/pdr.py` 仍然会算它们，因为它只服务
于汇总表。

本会话中曾短暂加过 `seed_from_ppo` 与 `--seed-source auto|library|ppo|rules`
（在库 / PPO-greedy / 四条规则中取已验证最小值）。这个设计已被撤回，相关函数与
命令行参数已从代码删除，其产物 `runs/lab/_withdrawn_ppo_greedy_start` 作废，
不得引用。

**规则二（同样重要）：rollout 库的作用不是“保证有可行起点”，而是“提供试错经
验”。** SFT/GRPO 阶段交给模型的初始经验里，成功的轨迹告诉它什么样的选择能走通，
失败的轨迹告诉它什么样的选择会走进死局；两者都是自进化的依据，而不是只要成功的。
因此“库内没有可行轨迹”并不是把实例剔除的理由，那恰好是自进化最该证明自己的场合：
外部方法（PPO/GRPO/PDR）给不出可行解时，自进化仍应通过反复试错得到可用的调度。

（本会话早些时候我按“必须有可行起点”把这类实例标记为 `unavailable` 并排除，那个
判断是错的，相关行为已删除。）

当前库（`runs/full/seed_library.json`，577 条，全部 `source=ppo_seed`）覆盖 41 个
实例，其中 31 个有可行轨迹、10 个只有失败记录，另有若干实例完全没有条目。三种情形
的代码行为不同，但**没有一种会被剔除**：

| 情形 | 例子 | 起点 | 失败经验 |
|---|---|---|---|
| 有可行轨迹 | `Chen2011Big_11112`（51 条，最好 46，中位 49） | 库里最优那条，作为受保护最优 | 同实例若也有失败记录，一并重放进树 |
| 只有失败记录 | `ChenFig6_444`（7 条全死锁）、`ChenFig5_77`(6)、`ChenFig6_333`(4)、`Chen2011Big_88888`(10) | 无。`best_J=None`，第一轮起就是“从零生成 + 死局重启” | 全部重放，进树、进 `dead_ends` |
| 完全没有条目 | `Chen2011Big_33333`、`new4x3_2222` | 无 | 无，只能靠自己第一轮的失败 |

三种落地（`lab/rounds.py`）：

1. `seed()`：库内有可行轨迹 → `seed_baseline` + 第 0 轮行；没有 → 实例照常进入循
   环，不写第 0 轮行，`begin_J` 会在循环里第一次完成时被填上（`ledger.submit` 里
   `if self.begin_J is None` 分支），报告里用“起点=自进化（第 r 轮）”标出。
2. `_bootstrap_failures()`：把该实例库内 `outcome=deadlock` 且无 makespan 的条目按
   动作长度倒序重放（每个条目最多 `failure_records=12` 条，只计仿真步、不计模型调
   用），把**死锁轨迹**真正插入前缀树，并写进 `dead_ends`。这样 `tree` 臂在第 1 轮
   就有真实的死锁反例，而不是空树。
3. `_dead_end_restarts()`：还没有可行锚点时，“编辑”槽位换成重启算子——取一条失败
   轨迹的前缀（去掉最后一步）作为锚点重放，让模型在出问题的那一步重新决策。前缀上
   的每个状态都是仿真器确认可达的，所以这是“带着失败经验的分支”，不是盲猜；证据
   块会同时给出“这个前缀下 T*k* 已经试过、结果死锁”的信息。这一条与臂无关：`none`
   和 `frozen` 也能用，因为它们同样需要从失败里长出分支。

控制器也为此增加了 `feasible` 状态：还没有可行解时，提示词直接写明“本轮目标是可行
性，不是 makespan”，回退规则一律加宽到上限并继续，解析缺 `CONTINUE` 行时也不再按
`flat_rounds` 提前收。

**记账规则（容易错，务必按此）**：无可行起点时，起点就是“无可行解”，不能写成第一
个找到的 makespan。`ledger.begin_J` 保持 `None`，首次可行另记在 `first_feasible_J`
与 `first_feasible_round`，那一轮在逐轮表里标“首次可行（无→有）”；`summary` 同时
给出 `delta_from_start`（起点可行时才是 `最终−起点`）与 `delta_from_first_feasible`
（最终−首次可行）。报告表因此有两列：`起始 J`（无解时为 —）与 `首次可行（J + 轮
次）`。否则“从无解走到有解”会被误读成一个很小的 makespan 改善（早期版本的
`rounds_s0_nofeasible` 就有这个毛病，已归档为 `_nofeasible_before_accounting`）。

同时也要看到，库内已存在可行轨迹的那些实例上，“可改进空间”被两个因素压缩：起点本身
就是 rollout 最优，且中位数离最好值只有 1–4 个单位（如 `xiong98_1111` 20 对 24）。
所以两种实例集合要分开报告：**有可行起点**看“在最优 rollout 之上还能改多少”，
**无可行起点**看“能不能自己走到可行、并达到什么样的完工期”。

### 19.5 控制器的动作空间太窄

控制器只会决定"本轮几个候选、是否继续"。它看不到每种算子的历史成功率，也不能
要求"这轮全用编辑""从最优轨迹的第 k 步重新展开""换一个探索温度"。结果就是：明
知生成几乎不完成，仍按 50/50 分配；明明还有 20 个候选预算，却因为轮数上限而停。
"让 Agent 分配预算"目前只分配了**数量**，没有分配**方式**。

另外，控制器给出的**理由与它选出的数字并不总是同一件事**。在 139 条自适应决策里，
按关键词判定有 15 条（约 11%）直接自相矛盾：理由写 "must widen search" 而 n 没变
甚至变小（如 `none/444` 第 5 轮 4→2），或理由写 "narrow search" 而 n 变大
（如 `frozen/444` 第 2 轮 1→3）。这意味着理由在一定程度上是事后叙述，不能当作可靠
的预算依据；审计时需要同时看数字和实际候选产出。因为轮数上限先绑定，这一项对
本次结果的影响有限，但会限制后续“让 Agent 控制算子配额”的设计。

### 19.6 树的证据效应真实但很小

同一实例上，`tree` 的生成完成率略高（33333: 2/21 vs 0/17；444: 3/21 vs 0/15），
说明证据至少让"从零生成"少死锁；但最终最好值主要由编辑贡献，且证据格式从未出现在
SFT 数据里，模型没有学过如何使用它。另一个未验证的风险是 `max_prompt_tokens=1600`
的左截断可能把证据块整段切掉（证据在 prompt 最前面），需要记录每次决策的 token 数
来确认。

### 19.7 结论

1. 停止原因：**11/12 是轮数上限耗尽**，1/12 是真正的平台期早停；候选预算没用到。
2. 不够强的直接原因：**生成算子几乎无效、编辑算子步长太小且续写策略弱**；
   两者共用一个明显弱于现有解的策略。
3. 根本原因：**策略的能力/数据覆盖**（SFT 只学了采样轨迹，没见过树证据格式），
   加上库内轨迹中位数已接近最好值，可改进空间本身很小。
4. 优先修：先确认在合规起点（本方法 rollout 库最优）上能不能改进；再让控制器
   分配“算子配额”；再把本方法自己找到的更好轨迹写回库（而不是引入外部方法）；
   最后才是调搜索参数。
