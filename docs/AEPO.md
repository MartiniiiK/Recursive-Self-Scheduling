# AEPO v3：锚定编辑策略优化

本文写的是 `rss/evolve/` 当前跑的算法，以及它相对 v2 改了什么、为什么。所有公式在代码里都有唯一落点，列在每节末尾。

## 一句话

模型只负责一件事：**给定时态，写出更短的后缀**。决定「在哪里写」的是位置打分器和它上面的 bandit；决定「哪些 token 该拿信用」的是父代相对优势与 LCP 掩码；决定「算不算数」的是精确回放。

## 一次运行的生命周期

1. 起跑：384 条整计划采样 → 取最短的一半做 SFT → 冻结为该运行的 KL 参照。
2. 每轮：
   1. 检索（catalogue / material / position）产出一份证据。
   2. 预算分配：compose 没有交汇点、tree 没有模板时，当轮把槽位让给锚定与整计划。
   3. 位置打分器给当前最优轨迹的每个内部位置打分，bandit 选一个臂，采样 $k$ 个位置。
   4. 意图选择：在**该轮实际要编辑的赋时状态**上取同状态的不同续写作为对照，产出一个关系集合；取不到对照就 abstain，本轮不跑双通道。
   5. 每个位置采一条**窗口**（默认 8 个发火），保留父代自己的后续；guided/open 成对时各一条；剩余槽位写整计划；compose 与 replay 按预算分配。
   6. 全部候选经 TPN 精确回放；记 `exact`、`parent_J`、`lcp`、`position`、`heuristic`、`window`。
   7. 结算：验证成立且内容新的候选可以刷新最优；`exact` 只决定它是否进梯度。
   8. 每轮一次梯度步（`pg`，on-policy），KL 用 `on_policy`。
   9. 元层：bandit 按「是否优于父代」更新；成功编辑写入 `edit` 表并进入下一轮 prompt；每 4 轮做一次预算自适应。

## 位置打分

对最优轨迹的第 $i$ 个内部位置，记该位置的时态状态为 $s_i$，被选变迁为 $a_i$，使能集为 $E(s_i)$：

$$
\text{gap}_i=\delta(a_i\mid s_i)-\min_{e\in E(s_i)}\delta(e\mid s_i)
$$

$\delta(e\mid s_i)$ 是从 $s_i$ 发射 $e$ 时被强制推进的时钟。gap 大，说明这一步比当时最便宜的走法多花了时间。

$$
\text{contention}_i=\#\{(e_1,e_2)\subseteq E(s_i):\ \text{resource}(e_1)\cap\text{resource}(e_2)\neq\varnothing\}
$$

没有资源竞争的决策点是强制走法，改它没有意义。

$$
\text{slack}_i=J^\*-\big(t_i+\text{LB}(s_i)\big)
$$

$\text{LB}(s_i)$ 是从该状态起剩余工期的合法下界（每条未完成 token 的剩余加工时间 + 最便宜后续路线，取最大），所以 slack 是「从这里往后最多还能省多少」的上界。它把预算从已经贴住下界的位置挪开。

$$
z_i=\alpha_1\frac{\text{gap}_i}{\sigma}+\alpha_2\frac{\text{contention}_i}{|E(s_i)|}+\alpha_3\frac{\text{slack}_i}{J^\*},\qquad \alpha=(1,0.5,1)
$$

bandit 选中某个臂时只用该臂的分量，这样「这个臂是否在产出」是可归因的。位置按 $z_i/\tau$ 的 softmax 采样，并强制最小间隔 $\lceil L/2k\rceil$。

落点：`rss/evolve/positions.py`、`rss/core/full_schedule.py::tail_time / remaining_time_bound / feasible_deltas`。

## 窗口编辑

整后缀重写的实测：`runs/aepo_4444` 第 7–9 轮，8 条锚定后缀里 0 条优于父代，`lcp` 多为 0–1。模型不是在局部改一步，而是在重写后半段 40 多个发火，结果普遍比父代自己的后缀差。

所以默认 `--edit-window 8`：在位置 $i$ 生成至多 $W$ 个发火，然后**保留父代从 $i+W$ 起的原后缀**：

$$
\pi'=\pi^\*_{<i}\ \|\ \hat y_{i:i+W}\ \|\ \pi^\*_{\ge i+W}
$$

窗口用完整 PN 使能掩码采样，所以窗口内每一步都按序执行；尾部允许解码器修补（窗口改变后它可能需要重排或插入）。信用只记在窗口 token 上：`exact` 判定为「窗口头被原样执行」，尾部不参与梯度。`--edit-window 0` 退回整后缀模式，归档运行用它复现。

落点：`runner.py::_position_specs`（`tail_after` / `window`）、`sampling.py::sample_plans`、`runner.py::_evaluate_plan`。

## 意图证据在编辑位置

意图层原先读的是检索树返回的地址上的证据。那个地址不一定是本轮能切的位置，所以每轮都以 `no_same_state_contrast` abstain。现在位置先选，再从归档里取**真正经过该赋时状态**的所有路线：

$$
\mathcal C(s_i)=\{(\text{route},k):\ \text{state\_after}(k)=s_i\}
$$

每条给出剩余工期 $J_r-t_r(k)$ 和续写 $\pi_r[k:]$；同一状态至少两条不同续写才构成对照，交给 `anchored_relation_pool` 生成候选。取不到对照就 abstain，且 abstain 的轮次**不跑 guided/open 双通道**：两个 prompt 字节相同，跑两遍只是把不同提案的数量减半。

落点：`runner.py::_position_completions / _position_pool / _intention_select`、`_paired`。

## 优势

$$
u_i=\frac{J_{\text{parent}}-J_i}{J_{\text{parent}}},\qquad
A_i=\operatorname{clip}\!\big(u_i+0.25\,(u_i-\bar u_g),-1,1\big)
$$

- 用**相对父代的改进比例**，不用 $-J/\sigma$。$\sigma$ 是总工时，$J$ 是完工期，量级差两个数量级；$-J/\sigma$ 的组内跨度足以让 $[-1,1]$ 截断饱和，优势又退化成「快/慢」而丢掉「快多少」。除以父代之后，$J=3000$ 上省 600 就是 $0.20$。
- 不做组内跨度归一化。旧版本把增量除以 $\max|u-u_{\text{parent}}|$，使「改进 1 单位」和「改进 3000 单位」拿到同样的优势，正好抹掉最有价值的方向。
- 全组都没超过父代时，整组乘以 `fail_scale` 并夹到 $\le 0$：失败的轮次仍然教组内排序，但不能奖励任何一条。
- 组 =（轮次，通道，父代）。同一父代下不同位置的后缀共享一个基线，因此「哪个位置值得改」在梯度里是有方向的。

落点：`rss/distill/schedule_grpo.py::improvement_advantages`、`build_plan_block`。

## 信用掩码

后缀与父代后缀的最长公共前缀之前的 token 权重为 0：

$$
w_k=\mathbb 1\big[k\ge\text{lcp}\big],\qquad
\mathcal L=-\frac1N\sum_i A_i\frac{\sum_k w_k\log\pi_\theta(y_{ik})}{\sum_k w_k}
$$

按活跃 token 数取均值，而不是按计划求和：否则长后缀天然梯度更大。

落点：`sampling.py::longest_common_prefix`、`schedule_grpo.py::token_weights`、`llm.py::score_schedule_tokens(return_tokens=True)`。

## KL

生产路径用 `kl_mode="on_policy"`：

$$
\widehat{\mathrm{KL}}=\frac1N\sum_i\frac1{|M_i|}\sum_{k\in M_i}\big(\log\pi_\theta(y_{ik})-\log\pi_{\text{ref}}(y_{ik})\big)
$$

样本就是 live 策略采的，单样本差已经是 KL 的无偏估计，不需要 importance weight。这一条同时绕开了 bf16 的 logq 失配：同一权重、不同 batch 组合，采样时记的 $\log q$ 与更新时前向差约 0.01 nats/token，plan 级可放大到 1 nat，用它当 PPO 分母会让 ratio 在权重未变时就不等于 1。

`pg` 模式不再跳过 KL——旧代码在 `if update_mode == "pg": ... continue` 里把整个 KL 收集绕过了，6 个 block 全部 `kl = 0.0`。

落点：`schedule_grpo.py::plan_block_step`、`runner.py::_update_block`。

## 精确执行

默认 `--mask-mode physical`：每个解码步都用**完整标识**（含资源库所）重算使能集，因此写下的序列就是能跑的序列。另一种 `abstract` 是旧的 job-flow 投影，忽略资源；它在 Huang 4444 上实测只有 10–20% 的锚定后缀被原样执行，每轮只剩 1 条 exact 样本、分组全是单例，更新一次都不会发生。两者都保留，归档运行可以用 `abstract` 复现。

- 整计划行：`actions == plan and repairs == 0`。
- 整后缀锚定行：`prefix + decoded_suffix == executed`，且后缀本身无重排。
- 窗口锚定行：`executed[:|prefix|+W] == plan[:|prefix|+W]`；尾部由解码器补完，不参与信用。

`exact` 只拦训练，不拦搜索：被 decoder 重排过的排程仍然是合法排程，可以刷新最优，只是它的完工期不是模型写下的 token 造成的，不能拿来算优势。两件事分开，运行才不会在第一轮就因为没有 exact 样本而停摆。

落点：`sampling.py::_grammar`、`runner.py::_evaluate_plan`、`_settle`、`_update_block`。

## 元层

- `PositionBandit`：Beta-Bernoulli Thompson sampling，臂 = 三个位置分量。奖励 = 该臂产出的、`exact` 的后缀里有多少条优于父代。
- `EditMemory`：只有「exact 且缩短了最优」的编辑入库；渲染成固定 3 行进入下一轮后缀 prompt，并排除当前位置。prompt 因此是本次运行历史的函数。
- `BudgetAdapter`：某通道连续 8 轮零产出，就把一个槽位移给锚定通道；compose 无交汇点、tree 无模板时当轮直接让位。

落点：`rss/evolve/meta.py`、`runner.py::_adaptive_budget / _meta_update / _position_specs`。

## 规则播种

位置算子编辑的是**当前最优已验证排程**。如果这个父代只能是模型自己采到的最好解，那么每一次编辑都从一个已经比一行 dispatching rule 差 2.5 倍的排程出发。`runs/aepo_4444_w8` 的实测：48 轮后 2304，而 LPT 是 1325；最后 20 轮 `超父 0`，只在复制父代。

所以启动时把五条参考规则各重放一次（与循环同一个 decoder、同样要求无重排），插入 route 索引，并把 ledger 的起点设为其中最短的一条。规则是合法排程，因此是合法的父代；RSS 正式最优仍然只由模型提案刷新，报告里用 `rss_best_source` 区分。`--seed-rules off` 保留旧的「模型自举作父代」行为，机制检查用它隔离被测对象。

落点：`runner.py::_seed_rules`、`_incumbent_actions`。

## 规则监督的 bootstrap SFT（实验）

`runs/aepo_4444_rules` 的结论：模型自己采样的整计划约 3300–3500，而 LPT 是 1325；在 LPT 上做了 557 次窗口编辑，**0 次**比父代快。差距不在优化器，在提案分布——策略从没写过 1300 量级的序列。

因此 `--bootstrap-rules on` 把五条规则的发火序列加入 bootstrap SFT 目标：

- 每条规则先用同一个 decoder 重放，要求 `repairs = 0` 且 `dec.actions == plan`；
- 监督目标就是发火序列的标签 token，和 `bootstrap_pool` 采到的 draw 同构；
- 每条重复 `--bootstrap-rules-weight` 次（默认 8），与模型样本一起打乱，避免最后一批全是规则；
- SFT 之后立刻用同一 prompt 采 32 条整计划，把 `post_sft_probe.J_best / J_median` 写进 `bootstrap.json`。

**预登记判据**：`post_sft_probe.J_best` 应从 ~3500 降到 **1400 附近**。

- 达到：保留该 adapter，在它上面跑 48 轮窗口编辑；
- 达不到：说明 4B 模型在这个动作空间上拟合不了长序列，回退到 `--bootstrap-rules off`，换多段重组 / MCTS 局部枚举，而不是继续调 GRPO。

回退方式：`--bootstrap-rules off`（代码路径仍在，规则播种不受影响）；若要完全恢复旧行为，两处都可关。

## 多周期重组（LLM 驱动）

窗口算子的表达力上界是 8 个发火，而且位置打分器把切口放在第 86–101 步（H=96 之后属于父代尾部），所以它只能在尾部修剪。`runs/aepo_4444_sft_rules` 的 15 次 1325→1315 全部是 `open`、`anchor_suffix`、`window 6`，没有任何一次改动跨越两个资源周期。

如果改用「规则给出的交汇点 + 规则给出的两侧」，收益就归规则而不是模型。所以交汇点和两侧都由模型选，**每个选择都是一个菜单 token**：

$$
\pi'=\pi^{L}_{[0,k)}\ \|\ \pi^{R}_{[k,n)},\qquad \pi^L\ne\pi^R
$$

一次提案最多 3 个决策（可选 4 段：`method="multiple"`）：

1. **交汇状态**：`junctions(view,"remaining", depth_band=(⌊pH⌋, H-⌊pH⌋))`，按剩余时间跨度排序，取前 6 个。$p$ = `--pivot-fraction`（默认 0.25），把交汇点限制在 $[0.25H,0.75H]$，否则算子会退化成尾部修剪。
2. **左段**：`sides(view, s, "left")`，即经过该状态的所有真实前缀 $[0,k)$。
3. **右段**：`sides(view, s, "right", exclude_route=left.route_id)`，即 $[k,n)$，且必须来自另一条路线。

每一段都是**已核验路线的真实切片**，`compose_exact` 展开后整条重放；所以拼接结果要么完整可执行，要么明确失败（`fail_reason`），不存在「看起来像排程」的中间态。

**训练**：一次提案有 3 个 token，却共享一个完工期。所以 `PlanRow.unit = draw_id`，`build_plan_block` 先把同一 `unit` 的 token 归并成一个效用 $u_{\text{unit}}=(J_{\text{parent}}-J_{\text{unit}})/J_{\text{parent}}$，求出优势后再回填给该提案的每个 token。这样三步提案不会因为 token 多就在一个 block 里压倒一步提案，而「选对交汇点」这件事本身进了梯度。

每个 token 都有自己的 prompt（菜单 $k$ 的内容取决于前 $k$ 步的选择），所以 `logq` 逐步记录、逐步打分，一次提案不是「一个 prompt + 一个标签序列」。菜单大小写进 `choice_step.menu_size`，标签是菜单序号，与计划 token 走同一个 `score_schedule_tokens`。

**对照臂**：`--recombine random` 用同一预算、同一菜单uniformly 随机选，不训练（`training_protocol="recombine_random"`）。它回答的是「这些收益是模型选出来的，还是重组合本身就能涨」。

落点：`runner.py::_choose_menu / _run_recombine / _recombine_samples`、`schedule_grpo.py::build_plan_block`（`unit`）、`sampling.py::Store.put_choice_step`、`tools/check_recombine.py`。

**预登记判据**（相对 LPT 1325 / 规则-SFT 1315 / DQN 1195）：

- 出现 **< 1315** 的纪录，且该纪录的改动跨越 ≥ 2 个资源周期、父代是模型路线（`rss_best_source` 不以 `rule:` 开头）；
- 同一预算下 LLM 臂优于 `random` 臂；
- 报告里「切口分布」的中段占比 > 0（后段占比高说明算子又退化了）。

不满足则 `--recombine off` 回到窗口算子；`--bootstrap-rules off` 一并关掉规则监督。

## 预算

16 槽 = 锚定 10 + 组合 3 + 复用 3，按槽位比例缩放（小预算下每通道最多占四分之一）。锚定至少给整计划留 2 个槽：整计划是唯一能在所有位置编辑都失败时找到新路线的通道。`compose` 没有交汇点、`replay` 没有模板时，当轮直接让位，槽位转给锚定。

## 预登记诊断

| 观测 | 含义 |
| --- | --- |
| `exact` 率 < 0.5 | 掩码与物理使能差距过大。已在 Huang 4444 上观测到：`abstract` 只有 0.10–0.20，切到 `physical` 后为 1.00。 |
| 48 轮零次 `J < parent_J` | 单后缀表达力不足，需要跨多个时态状态的组合算子 |
| bandit 后验停在 `Beta(1,1)` | 三个位置分量在本实例上无区分度 |
| 每轮 `post_kl` ≈ 0 | 更新没有真正发生，先查 frozen reference |
| 改进全部来自 compose/replay | 锚定算子没学到东西 |
| 重组切口全在后段 / 菜单多为一两选一 | 交汇点带太窄或归档里没有第二条路线，重组没有真正跨周期 |

## 一次运行要看的数

- `report.md` 的「进化机制读数」：exact 率、优于父代次数、臂分布、bandit 后验、编辑记忆。
- `record.sqlite` 的 `draw` 表：`parent_j`、`exact`、`lcp`、`position`、`heuristic`、`delta_j`、`is_record`。
- `block` 表：每轮的 `samples`、`kl`、`post_kl_per_token`、`nonzero_advantages`。
