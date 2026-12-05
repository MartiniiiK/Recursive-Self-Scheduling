# RSS 方法节改写计划：移除可达标记图索引

日期：2026-12-05
适用稿源：`/home/kyle/RSS/latex`
改动文件：`content/4_methodology.tex`、`content/7_appendix.tex`
状态：文字已定稿待替换；代码已同步；一处数字冲突待决

---

## 1 为什么要改

### 1.1 原设计

论文当前在方法节与附录中要求编译一个"目标可达标记索引"：

- 正文 `content/4_methodology.tex` 第 44–61 行：解码器只允许走入 $\mathcal{L}_G$，即那些仍能到达目标标记 $M_G$ 的后继标记，该集合由从 $M_G$ 反向遍历标记图得到。
- 附录 `content/7_appendix.tex` 第 189–267 行：`Algorithm 1` 从 $M_0$ 前向枚举全部可达标记并记录所有边，再反向扫出 $\mathcal{L}_G$；`Proposition 1` 断言连续选择 $\mathcal{L}_G$ 内后继的执行必在 $L$ 次点火内到达 $M_G$。

该设计的作用是给出"前缀不会走进死路"的安全保证，属于摘要与引言中 "reachability-structured" 表述里 safety 的那一半。

### 1.2 三处实测，说明这个设计既不可负担也不起作用

**其一，命题的前提在目标规模上无法满足。** `Proposition 1` 的前提是 "the marking graph has been completely enumerated"，而 `Algorithm 1` 的第一步成本就是 $|\mathcal{R}_M|$。实测可达标记数为：

| 测例 | 可达标记数 | 完整枚举的耗时/峰值内存 |
|---|---|---|
| `xiong98_1111` | 1,696 | < 1 s / 0.5 GB |
| `xiong98_2222` | 157,360 | 3 s / 0.8 GB |
| `xiong98_3333` | 4,032,000 | 81 s / 9.2 GB |
| `new4x3_4444` | 约 2×10⁷ | 约 5 min / 36 GB |
| `xiong98_4444` | > 10⁸（未跑完） | 28 min 后内存剩 3 GB，被守护进程终止 |

`xiong98_4444` 在 `--index-cap 35000000` 下仍未触及目标标记，`build_index` 抛出 `StructureError`。也就是说，表格里这一行按原方法在 125 GB 的机器上跑不出来。这不是实现缺陷，是设计的复杂度代价被写进了命题假设里。

**其二，屏蔽从未过滤掉任何候选。** 所有能完整枚举的实例，死标记数均为零：

| 测例 | 可达标记数 | live | dead |
|---|---|---|---|
| `xiong98_1111` | 1,696 | 1,696 | 0 |
| `xiong98_2222` | 157,360 | 157,360 | 0 |
| `xiong98_3333` | 4,032,000 | 4,032,000 | 0 |

即 $\mathcal{R}_M=\mathcal{L}_G$，"只走进 $\mathcal{L}_G$" 与"不做任何过滤"在语义上等价。

**其三，逐计划重解码零差异。** 把已完成运行中记录的 3,161 条计划分别用"带索引"和"不带索引"解码，比较逐步动作、makespan 与修复次数：`xiong98_1111` 789 条、`xiong98_2222` 792 条、`new4x3_1111` 789 条、`xiong98_3333` 791 条，**全部一致，零差异**（`tools/check_no_index_decode.py`）。

**其四，死锁从未发生。** 21 次运行共 16,459 条提案，`outcome` 全部为 `completed`，没有一条因无使能变迁而终止。

结论：索引在安全语义上是空操作，在工程上是唯一的前置障碍。移除它既恢复方法的可扩展性，也回应"依赖全状态图与搜索无异"的质疑——搜索空间从不被物化。

### 1.3 移除后正确性由什么承担

1. 生成阶段由 job-flow 投影保证工序先后，计划天然可执行；
2. 执行只解决时序，必要时仅在计划内重排；
3. 需要引入未提出变迁的计划判作 inadmissible，不计入任何上报结果，也不进入蒸馏集；
4. 每条保留的路线在模拟器上精确重放，重算 makespan 必须与记录值一致。

前三条是机制，第四条是核验。原来被命题覆盖的"保证"，现在由"上报即核验"承担。

### 1.4 代码侧已同步

- `lab/full_schedule.py`：`decode` 的活集判断改为可选（`index is None or ...`）；新增 `LiveSet`（每标记 31 字节）与 `build_live_index`（从目标反向枚举），在 1,696 与 157,360 两档与原前向索引逐状态比对一致。
- `lab/pdr_exact.py`：`safe` 分支同样允许 `index=None`。
- `rss/cli/run_rss.py`：新增 `--index-mode {forward,live,none}`；`none` 模式不编译任何状态图。
- 新增检查工具：`tools/check_no_index_decode.py`、`tools/check_live_index.py`、`tools/count_markings.py`。

论文文字必须与"无索引"这条路径一致，否则正文描述与实验配置不符。

---

## 2 改动清单

共七处。每处给出位置、原文要点、替换内容与理由。

### 改动 1 `content/4_methodology.tex` 第 44–61 行 · 解码器段

原文要点：解码器"识别 $M_G$ 可达的标记集合"，只在该集合内选候选，无候选时插入一条未提出的变迁；末尾指向索引与解码器两个附录。

理由：整段建立在 $\mathcal{L}_G$ 上；插入被描述成修补机制而非无效判据；"a feasible firing sequence" 与后文的 admissibility 判定口径不一致。

```latex
A deterministic decoder executes the proposed order in the TPN.
Generation already fixes the order of operations through the job-flow
projection, so execution only has to place them in time: at each
state the decoder fires the planned transition that occurs earliest
in the remaining plan, and advances to a later planned transition
only while every earlier one is still blocked.
This keeps the executed sequence as close to the proposal as resource
availability allows.
If no remaining planned transition is enabled, completion would
require a transition the model did not propose; such a plan is marked
inadmissible, and the decoder continues only to record a diagnostic
trajectory.
An admissible execution returns the firing sequence $\sigma$, its
trajectory $\xi$ and makespan $C_{\max}(\xi)$, and replaying
$\sigma$ from the initial marking reproduces $C_{\max}(\xi)$ exactly
(Appendix~\ref{app:deterministic_decoder}).
```

### 改动 2 `content/4_methodology.tex` 第 62–80 行 · 蒸馏池段

原文要点：三种丢弃原因，按 makespan 排序取最好的一批构成 $\mathcal{D}_{\mathrm{SD}}$。

理由：与代码实际规则不符。代码是"可采纳 → 按实际执行顺序去重 → 按 makespan 排序 → 取较快的一半 → 截到 48 条"，且监督目标是模型提出的 token 序列而非执行序列。

```latex
For each instance we sample a pool of plans and execute each one.
A plan is kept only if it is admissible and reproduces its makespan
on re-execution; plans that decode to the same firing order collapse
into a single representative, the one with the fewest insertions and
then the smallest makespan.
Ranking the representatives by makespan and retaining the faster half
gives $\mathcal{D}_{\mathrm{SD}}$, and the LLM is fine-tuned on the
proposals of the retained plans by minimizing Eq.~\ref{eq:sd_loss}.
Supervision uses the proposed order $\hat{\sigma}$ rather than the
executed sequence $\sigma$, so a reordering introduced during
execution never becomes a training target.
```

$\mathcal{L}_{\mathrm{SD}}$ 的公式 `\label{eq:sd_loss}` 原样保留。

### 改动 3 `content/4_methodology.tex` 第 508 行 · `Algorithm~\ref{alg:rss}`

原文：`\STATE Construct the job-flow mask and goal-reachable marking index.`

理由：方法总算法不应再含已删除的编译步骤。

```latex
\STATE Construct the job-flow mask.
```

### 改动 4 `content/7_appendix.tex` 第 189–267 行 · 整节删除

删除范围：`\subsection{Goal-Reachable Marking Index}` 起，至 `\subsection{Deterministic Decoding Algorithm}` 之前。含 `\label{app:goal_reachability_index}`、`Algorithm 1`（`alg:goal_index`）、`Proposition 1`（`prop:goal_reachability`）与证明，以及末尾 $O(|\mathcal{R}_M|+|E_M|)$ 的复杂度说明和"枚举被截断时不得声称完备性"的免责段。

理由：与改动 1 同一设计；该节唯一的外部引用在改动 1 的原文中，已随之移除，不产生悬空引用。附录中"枚举在大网上可能昂贵、截断后不得声称完备"这段本身已承认前提守不住，保留整节等于留下自我否定。

### 改动 5 `content/7_appendix.tex` 第 272–288 行 · 解码器定义

原文要点：候选集定义为 $\Gamma_G(s)=\{t\in\Gamma(s):M(F(s,t))\in\mathcal{L}_G\}$，优先级取计划中首次出现位置，全部缺席时插入一条并记录。

理由：去掉 $\mathcal{L}_G$；把"插入"明确定义为诊断用途与 admissibility 判据，而非修补。

```latex
Let $P_{\mathrm{rem}}$ be the remaining ordered list of unconsumed
proposed labels and
\begin{equation}
\Gamma(s)=\{t:M\ge\mathrm{Pre}(:,t)\}
\end{equation}
the marking-enabled transitions at state $s=(M,R)$.
Candidates are ordered by the position of their first occurrence in
$P_{\mathrm{rem}}$, an absent candidate ranked last, with ties broken
by transition ID, and the decoder fires the first.
Firing an absent candidate is an insertion: it keeps the trajectory
available for diagnosis when no planned transition is enabled, and
its count decides admissibility.
Decoding reads only the current marking and the remaining plan, so no
state graph is compiled and memory does not grow with the reachable
marking set; the rule uses neither a reference makespan nor an
external optimizer.
```

### 改动 6 `content/7_appendix.tex` 第 290–320 行 · `Algorithm 2`

原文要点：`\REQUIRE` 含 $\mathcal{L}_G$，循环体用 $\Gamma_G(s)$，`\ELSE` 分支只累加插入计数。

理由：与新定义对齐；把"计划 inadmissible"写成显式返回值，使作废规则在伪代码中可见。

```latex
\begin{algorithm}[t]
\caption{Deterministic execution of a proposed firing order}
\label{alg:decoder}
\begin{algorithmic}[1]
\REQUIRE Proposed order $\hat{\sigma}$, initial state $s_0$,
firing budget $L$
\STATE $s\leftarrow s_0$; $P_{\mathrm{rem}}\leftarrow\hat{\sigma}$;
$\xi\leftarrow\varnothing$; $n_{\mathrm{ins}}\leftarrow0$.
\FOR{$k=1,\ldots,L$}
    \IF{$s=s_G$}
        \STATE \textbf{break}
    \ENDIF
    \STATE $\Gamma(s)\leftarrow\{t:M\ge\mathrm{Pre}(:,t)\}$.
    \IF{$\Gamma(s)=\varnothing$}
        \STATE Mark the plan inadmissible; \textbf{break}.
    \ENDIF
    \STATE Select the candidate whose first occurrence in
    $P_{\mathrm{rem}}$ is earliest, breaking ties by transition ID;
    if no candidate occurs in $P_{\mathrm{rem}}$, select the
    smallest-ID candidate.
    \IF{the selected label occurs in $P_{\mathrm{rem}}$}
        \STATE Remove its first occurrence from $P_{\mathrm{rem}}$.
    \ELSE
        \STATE $n_{\mathrm{ins}}\leftarrow n_{\mathrm{ins}}+1$.
    \ENDIF
    \STATE Fire the selected transition; append the actual
    transition, time increment and successor state to $\xi$.
    \STATE Update $s$.
\ENDFOR
\STATE \textbf{return} $\xi$, completion status,
$n_{\mathrm{ins}}$, and makespan if completed.
\end{algorithmic}
\end{algorithm}
```

### 改动 7 `content/7_appendix.tex` 第 325–340 行 · 自蒸馏说明

原文要点：排除需插入的计划、按执行 makespan 排名、监督目标是原序列、初始回放树来自已核验执行。

理由：排除与排名规则已在改动 2 写明，此处重复；应改为补充正文没有的信息，即 token 级标签与回放树的来源。

```latex
Each retained example stores the token-level labels of the proposed
order, so supervision sees the proposal rather than the executed
sequence, and the initial replay tree is populated from these
verified executions together with the experience used to establish
$q_{\theta_0}$.
```

---

## 3 术语与一致性

- `inadmissible` 在改动 1 首次定义，改动 5、改动 6 复用，不再另用 invalid / void。
- `insertion` 在改动 5 给出操作定义；正文用 "insertions" 指同一对象。
- $\mathcal{L}_G$、$\Gamma_G(s)$、$\mathcal{R}_M$、`\ref{app:goal_reachability_index}`、`alg:goal_index`、`prop:goal_reachability` 在改动 4 之后全文不再出现，定稿时搜一遍确认。
- `\label{alg:decoder}`、`\label{eq:sd_loss}`、`\ref{app:job_flow_mask}`、`\ref{app:deterministic_decoder}` 保留，交叉引用不受影响。

---

## 4 对实验数字的影响

### 4.1 不受影响

21 行中有 20 行的最优值来自零插入的提案，包括本次要改的 `new4x3` 四行与 `xiong98` 四行。这些数字在新措辞下依然合法，不需要重跑。

插入率的分布（同一判定口径）：

| 测例族 | 需插入提案占比 |
|---|---|
| `new4x3` 四行、`xiong98` 四行 | 0% |
| `Chen2011Big_11112`、`ChenFig6_111` | 0% |
| `ChenFig6_222`、`ChenFig6_333`、`ChenFig6_444` | 1.3% / 13.6% / 18.3% |
| `ChenFig5_22`、`ChenFig5_33`、`ChenFig5_44`、`ChenFig5_55` | 36% / 48% / 56% / 57% |
| `Chen2011Big_22222` | 5.3% |

### 4.2 一处冲突待决

`ChenFig5_55` 的最优值 87 只有一个来源提案达到，而该提案带插入，按改动 1 与改动 5 的新措辞不合法。该行零插入的最优为 91。

两个选项：

1. 把该格改为 91；
2. 保留 87，并在脚注说明该行取自解码器修补后的轨迹。

未决之前不要提交含 87 的版本，否则正文规则与表格数字互相矛盾。

---

## 5 检查记录

- `ccf-common/scripts/preferences.py resolve`：`reference_style_search=on`、`extended_search=auto`、`detailed_reports=off`、`ui=zh-CN`。
- 参考原文：本文现有方法句（"allowing transitions that preserve job-precedence constraints while postponing resource feasibility checks until execution"）确定"生成定顺序、执行解时序"的骨架；NeurIPS 2024 *Self-Labeling the Job Shop Scheduling Problem* 第 4.2 节确定"采样—选优—训练"的链条写法与机制在前、目的在后的顺序。
- `ccf-paper-writer/scripts/check_prose_quality.py --scope section`：380 词，em dash 0，0 个候选问题。该检查器只定位机械信号，语义需人读复核，已按 `ccf-humanization` 的句子判定逐段检查。
- 字数：上一版 418 词 → 本版 380 词，删去的是一处重复的 `rather than` 与一句对预处理代价的二次说明，补入的是解码器机制的因果解释。

---

## 6 执行顺序

1. 改动 1、2、3 在 `content/4_methodology.tex` 内，按行号自上而下替换，注意行号在替换后会移动。
2. 改动 4 先删整节；改动 5、6、7 在同一文件后续位置。
3. 全文搜索 `mathcal{L}_G`、`Gamma_G`、`goal_reachability_index`、`alg:goal_index`、`prop:goal_reachability`，确认零命中。
4. 编译一次，确认无 undefined reference；`Algorithm 1` 与 `Proposition 1` 的编号会自动前移，检查正文中其他按编号引用的地方是否仍然指向正确对象。
5. 处理第 4.2 节的数字冲突后再投稿。
