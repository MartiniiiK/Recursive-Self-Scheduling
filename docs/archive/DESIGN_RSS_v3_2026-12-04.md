# RSS 重设计 v3（2026-12-04）

本文档同时做两件事，且刻意分开：**工程上要测什么**，和**论文里要讲什么**。两者不
是一一对应的关系——一个机制可以有三个可测指标，一个叙事只需要一个数字支撑。

依据：`latex/content/3_background.tex`（真正的 Methodology，三段式）、
`latex/content/7_appendix.tex`（实现、证明、prompt 模板）、以及现行代码
`lab/`、`rsi/`、`tools/`。

---

## 1. 诊断：论文声称的与代码实际发生的

| # | 论文写法 | 实际情况 | 证据 |
|---|---|---|---|
| D1 | §3.1「从当前 LLM 采样计划，蒸馏最佳 K 条」 | 之前所有实验都从一个 **2026-11-27 的步级 SFT** 继续；它的父代 `runs/lm_v2/sft.pt` 已在清理中删除，现在根本无法复现 | `runs/fleet_2026_12_01/*/record_config.json` 的 `init_ckpt: runs/multi5/Chen2011Big_11112/sft.pt`；`tools/train_lm.py` 是 step-level 头，plan-level 的入口是 `tools/lab_trajectory.py --sft-only` |
| D2 | 三阶段「耦合」 | D_SD 只喂了 SFT，轨迹里的**关系级统计被丢弃**；三阶段实际是串联流水线，不是闭环 | `lab/schedule_sft.py` 只产出 (prompt, label, J)；无 relation 抽取 |
| D3 | Eq.(hypothesis_history_score) 的 `w_r(h)` 按历史反馈打分 | bandit 的 arm 是**精确关系集合 h**；任何一次修订都产生新 key、历史为空，`w_r(h)≈0`。arm 空间随轮次指数增长，有效样本永远停在 1 附近 → 选择退化为「LLM 先验 + ε」。**这是最硬的可攻击点** | 论文 §3.3 的定义 + `lab/hypothesis.py` 的 key 设计 |
| D4 | 单标量 `z_r` 评估「这个意图好不好」 | 一条 `h` 最多 `B_h` 条关系，却只回传一个标量，无法归因到具体关系；好关系与坏关系绑在一条 `h` 里会一起被奖励/惩罚 | Eq.(hypothesis_feedback) |
| D5 | guided/open 两组对照 | 槽数固定 8/8，与置信度无关；没有「关系已被内化→退休」的机制，所以「recursive」只体现在轮次编号上 | `--guided-plans 8`、`--plans-per-micro 16` |
| D6 | 主表把所有方法并列 | 预算完全不对等：RSS 1153 proposals，PPO/DQN 20000 episodes，MCTS 300 iter × 5 rules，PDR 5 次单趟。审稿人第一个问题就是这个 | `runs/paper/table_main.md` 与 `runs/INDEX.md` |
| D7 | — | 单种子。而且我们自己的数据已经自相矛盾：ChenFig5_55 上 PPO 1000 episode 有效 568/1000，20000 episode 只有 2/20000 | `runs/rl_state_1k/results.csv` vs `runs/rl_state_20k/results.csv` |

D3 和 D6 是会被直接拒的两条；D1 是「实验与论文不符」；D2/D4/D5 决定了这套方法
到底是「三个模块」还是「一个会自我改进的系统」。

---

## 2. 重设计

### R1 蒸馏从「一次性初始化」升级为「证据源」

现状：D_SD 只用来 SFT，然后扔掉。改成两份产出：

**先看实测**（base Qwen3-4B，Chen2011Big_11112，512 次采样，`distill/d001_topk/pools/`）：
`completed` 512/512、`repairs=0` 512/512、**不同计划只有 133 条**（74% 是重复）、J 分布
best 75 / p25 101 / median 104 / worst 107。三个结论直接改写论文的写法：

1. 「丢弃无法到达目标、需要插入、无法复现的计划」这一步在受保护解码器之下**几乎不丢
   任何东西**——它的真实作用是**去重与验证**，不是剔除。论文里不能把它写成 filter 的
   功劳，否则审稿人一查代码就发现 filter 是空转。
2. 采样分布高度集中在一条「默认排程」上（median 104 而 best 75），说明模型的多样性
   极低，**top-K 选择基本等于对同一条计划的 48 个副本做 SFT**。
3. 因此多样性不是锦上添花，而是让 SFT 有东西可学的前提。

1. **计划语料**（照旧，但选择规则要改）。按 makespan 取 top-K 会让 48 条目标几乎
   共享同一段前缀，SFT 实际上在重复教一条线性化。改为在「J ≤ J_best(1+slack)」的
   合格集合里，限制共享前 `ℓ` 步前缀的计划数（已实现为 `--select div`）。
2. **关系先验**。对每条关系 ϱ=(p, e_a, e_b)，统计它在 D_SD 中的**判别性**：
   $$
   w_0(\varrho)=\log\frac{\#\{\xi: \varrho\in\xi,\ J(\xi)\le q_{25}\}+1/2}
                      {\#\{\xi: \varrho\in\xi,\ J(\xi)\ge q_{75}\}+1/2},
   $$
   即以「低成本轨迹里出现得比高成本轨迹多多少」作为先验。它直接替换现在
   「新假设历史分=0」的空起点，让第 1 轮就有方向。

**可测**：`base_eval.json` 与 `eval.json` 的配对差（已有），以及「首轮 Δ̄ 是否显著
大于 0」。**证伪**：若 `div` 与 `topk` 在 128 draws 评测下的 J_best/J_med 无差异，
则多样性假设被推翻，选择规则回到 top-K。

### R2 关系级贝叶斯信用分配，替换精确集合 bandit（针对 D3/D4）

每条关系 ϱ 维护 Beta 后验 $(\alpha_\varrho,\beta_\varrho)$，初始化为
$\alpha=1+w_0^+(\varrho)$、$\beta=1+w_0^-(\varrho)$（来自 R1）。每轮观测按实现率
分摊：

$$
\Delta\alpha_\varrho=\frac{f_r}{1+|\{h_r\}|}\,[\bar\Delta_r]_+,\qquad
\Delta\beta_\varrho=\frac{f_r}{1+|\{h_r\}|}\,[-\bar\Delta_r]_+ .
$$

假设得分用加性对数几率并做长度收缩：

$$
w_r(h)=\frac{1}{\sqrt{|h|}}\sum_{\varrho\in h}\log\frac{\alpha_\varrho}{\beta_\varrho},
$$

代入原选择式 $\pi_r(h)\propto P_r(h)\exp(w_r(h))$。差别在于：**证据在共享关系的假
设之间迁移**，有效样本从「每轮 1 个标量」变成「每轮 |h_r| 条关系 × 实现率」，而
arm 空间不再是精确集合。

**可测**：合成检验——人为注入 3 条已知有益、3 条已知有害的关系，20 轮后检查后验
能否分开（AUC>0.9）。**证伪**：若 AUC≈0.5，机制无效，回到 LLM 先验。

### R3 置信度驱动的预算分配 + 退休机制（针对 D5）

- guided 槽数 $g_r=\mathrm{round}\big(G_{\max}\sigma(\kappa\,\mathbb{E}[w_r(\varrho)])\big)$，
  open 槽数 $=P-g_r$：早期置信低→多探索，后期多利用。这条让「guided/open 对照」
  本身成为一个可报告的曲线，而不只是一个 ablation 格子。
- 关系退休：当（i）后验方差低于阈值、（ii）无提示下的遵从率 $\kappa_\varrho$
  超过阈值、（iii）R4 的损失已把它写进参数，则把 ϱ 从候选集移除。**「recursive」
  由此获得可测定义：退休率曲线 + 退休后性能不塌。**

**证伪**：若退休后无提示遵从率显著下降，说明内化没发生，「递归」只是换皮。

### R4 意图内化损失：把口诀写进权重（针对 D2）

现在意图只通过 prompt 影响采样。加一项辅助损失，只作用于**已接受**的关系：

$$
\mathcal{L}_{\mathrm{int}}(\theta)=-\mathbb{E}_{\varrho\,\text{accepted}}\ \log
q_\theta\big(\text{order } e_a\prec e_b \mid \text{both enabled on } p\big),
$$

总损失 $\mathcal{L}_{\mathrm{I2E}}+\lambda\mathcal{L}_{\mathrm{int}}$，$\lambda$ 取小
（~0.1）并做 warmup，避免压掉 U 的梯度。效果：推理时无需注入 $h$，策略本身带着偏好；
这也让三阶段从「流水线」变成「证据 → 假设 → 参数」的真闭环。

**可测**：$\lambda>0$ 与 $\lambda=0$ 在**去掉 prompt 注入**后的 J 差。
**证伪**：若 $\lambda>0$ 时无提示遵从率不升，内化失败。

### R5 replay 从「检索」升级为「证据生产器」（针对 D2，与 §3.2 对齐）

用同一 timed state 的兄弟节点 $\mathcal{K}_r(s)$ 生成成对比较：对兄弟 $v,v'$ 算
$\Delta c = D_r(v)-D_r(v')$，把差异最大的前若干条关系作为 $h$ 的候选，而不是让 LLM
在自由文本里自己找。可报告指标：**证据命中率** = 提出的关系里落在 top-Δc 差异集
中的比例。

**证伪**：若 LLM 自由提出与 Δc 排序提出的 $h$ 质量无差异（同一预算下 $\bar\Delta$
相同），则「证据驱动」是包装，应改写成「LLM 自主」并诚实标注。

### R6 评测协议重做（针对 D6/D7）

1. **预算对齐**：所有方法在 $\{64,128,256,512,1024,2048\}$ 个 proposal（或 GPU-分钟）
   上报告 J，主表改为「达到目标 J 所需预算」而不是「各自跑到哪里算哪里」。
2. **多种子**：至少 5 个代表算例 × 3 seeds；其余算例 1 seed 并在表注声明。
3. **静默指标**：valid rate、deadlock rate、intention realization $f_r$、
   退休率。它们比 J 更难被调参掩盖，也正好是机制的直接证据。
4. **PPO/DQN 的口径必须写清**：它们是 per-instance 专家（单算例 20000 episode），
   与 RSS 同级比较时必须给同样预算，并同时给 deterministic greedy 与 best-of-budget
   两个数（我们已经有 `runs/rl_state_*/results.csv` 里的 `greedy` 列）。

---

## 3. 一个实验同时判掉四个假设

矩阵：2（数据集：topk / div）× 2（信用：集合 bandit / 关系 Bayes）× 2（内化：
off / on）= 8 arms，固定评测预算 128 draws、固定 proposal 预算 768。

一次 sweep 同时检验：

- **H1**（R1）多样数据更好 → 看 `base_eval` vs `eval` 的配对差，div > topk。
- **H2**（R2）关系级信用更有效 → 看同一预算下 $\bar\Delta$ 随轮次的单调性与
  $\bar\Delta$ 对后验差的秩相关。
- **H3**（R4）内化让偏好留在参数里 → 看「去提示」后的 $J$ 与 $\kappa_\varrho$。
- **H4**（交互）三者是否正交 → 若显著交互，叙事应写成「系统」；若无交互，则每条
  可独立立论，写作更安全（三个分开的 ablation 小节）。

每个假设的反证条件写在上面各节的「证伪」里；任何一条被证伪就砍掉对应机制，不写
进论文，也不保留在代码主路径上。

预算估算：8 arms × 5 算例 × 3 seeds = 120 个 run，每个 run 768 proposals。
按现行速率（ChenFig5_11 约 10 draws/s，ChenFig6_444 约 2 draws/s），单 run
3–6 分钟，加上更新开销，总计约 12–20 GPU-小时，可在一夜跑完。**先跑 5 算例 × 1 seed
的 8 arms（约 5 小时），看 H1–H3 的方向再决定是否补种子**——这样一次 sweep 就能
判掉大部分竞争假设，而不是每个假设单开一次训练。

---

## 4. 写作层面怎么改（与工程分开）

1. **主表换坐标系**：从「各方法的最好 J」换成「预算-J 曲线 + 达到某 J 的预算」。
   这一步把 D6 从致命伤变成卖点：RSS 用 1/17 的 proposal 达到同等 J。
2. **「recursive」要有定义**：用 R3 的退休率 + R4 的去提示保持率支撑，而不是只用
   「48 轮」这个数字。
3. **§3.1 的地位提升**：从「初始化技巧」改为「证据源」，因为它同时产出了 R1 的
   关系先验——三阶段的耦合有了具体载体。
4. **叙事闭环**：证据（replay，带 Δc）→ 假设（关系集，带后验）→ 参数（内化损失）
   → 退休（回到证据）。这条闭环比现在的「三阶段流水线」更像一个系统，也更容易讲
   清楚「为什么它会自己变好」。
5. **诚实边界**：单种子算例、未证最优的 4 个算例、PPO 在 ChenFig5_55 的单种子病态，
   都写进 limitation，不要藏。审稿人一定会查表注。
