# RSS-77 上的 Turn 级工期优化

## 版本和目标

RSS-77 对应代码提交 `8284b9b`，其 `rss/` 树为
`c637a33cba9476eecad3c67d0f140b895eb66b5e`，与 77 那次归档协议相同。
`70ab123` 单独恢复了这一版的 `rss/`、`tools/` 和 README，保留了后来的实验档案。
如需在另一份干净的检出中重跑原版，可以执行 `git switch --detach 70ab123`。
新旧实验各用独立目录。旧 adapter 和旧 checkpoint 不参与新运行。

对同一实例，记 $J_i$ 为验证完工的实际 makespan，$B_0$ 为自蒸馏启动库中的最低值。
$L$ 为运行前指定的轮数。交付指标是尽可能小的 $B_L$。

$$
B_r=\min\big(\{B_{r-1}\}\cup\{J_i:i\in C_r\}\big),\qquad
\Delta_r=B_{r-1}-B_r,\qquad -B_0+\sum_{r=1}^{L}\Delta_r=-B_L .
$$

$C_r$ 只含第 $r$ 轮验证完工的提案。若启动时未完工，第一份验证通过的排程建立起始值，
该轮不虚构降幅。在此之前绝对回报为空。比较两次运行直接看最终工期，
提高起始工期不会改善交付指标。启动自蒸馏沿用 RSS-77 的独立训练过程。

## 谁拿到纪录收益

固定轮前纪录 $b=B_{r-1}$。对每条验证完工的提案，令 $d_i=(b-J_i)_+$。
对其余提案令 $d_i=0$，保留空的 $J_i$。把真实下降量按各提案覆盖的区间分配。

$$
G_i=\int_0^{d_i}\frac{dx}{|\{j:d_j\ge x\}|},\qquad \sum_i G_i=\max_i d_i=\Delta_r .
$$

每一小段降幅只在到达这一工期的提案间平分，所以合计恰好等于实际降幅。
相同结果获得相同份额，顺序无关。该分配也等于最大值合作博弈的 Shapley 值。
实现只需将正降幅升序排列，扫描相邻高度差并除以仍覆盖该区间的提案数。
例如轮前为 98，当轮得到 95、91、91、101 和一次死锁，对应份额为 1、3、3、0、0。
每个份额乘本提案内的策略得分之和。统计会计时每条提案只算一次。

## 从历史拟合分段参照

1. 轮前冻结参照集合 $X_r$。首项取启动库里已验证的自产排程工期中位数。
   其余每个有完工的历史轮各放一个当轮最低值。没有完工的轮次不添值。
   保存重复值，因为它们反映各轮的实际表现。两波生成使用同一套参照。
2. 定义 $U_r(J)=|X_r|^{-1}\sum_{x\in X_r}(x-\max(J,b))_+$。
   超过纪录的降幅已分配给 $G_i$，这里截在 $b$。死锁的效用为零。
   没有可用参照时效用为零。技术故障没有训练标签。
3. 仅使用之前各轮的验证完工及物理死锁提案，用当前轮的冻结参照重算所有历史标签。
   取这些提案的效用均方根为 $\sigma_r$，每条计一次。无样本或全为零时取 1。
4. 一个 Turn 是一次已有的调度生成段，必须至少有一次自由选择。段首特征 $f_{ik}$
   依次为常数 1、已执行变迁数、已耗时、物理可用变迁数和仍在加工的作业数。
   在历史上拟合 $\beta_r$，最小化
   $\sum_i K_i^{-1}\sum_k(U_r(J_i)-f_{ik}^{\mathsf T}\beta_r)^2$。
   $K_i$ 为该提案中符合条件的段数。仅有强制动作的提案没有拟合行。
   用双精度最小二乘求解，未拟合时预测为零。预测
   $m_r(f)=\mathrm{clip}(f^{\mathsf T}\beta_r,0,U_r(b))$。
   这个基线使用执行前可观测的信息，不需要相同赋时状态或剩余工期估值。

## 从段优势到梯度

$N_r$ 是当轮所有提案数，包括失败。$\lambda_r=(L-r)/(L-1)$，单轮时为零。

$$
A_{ik}=\frac{G_i+\lambda_r\big(U_r(J_i)-m_r(f_{ik})\big)/N_r}{\sigma_r},
\qquad
\ell_r=-\sum_{i,k}A_{ik}\sum_{a\in F_{ik}}\log\pi_\theta(a\mid h_a).
$$

$F_{ik}$ 只含实际采样并执行的自由变迁。保留每个 token 生成时的条件上下文和合法菜单。
自主重采样碰巧与底稿相同也计入。复制、继承、强制变迁和档案导航均无梯度。
下游不再按段长、轨迹长度或提案数二次归一化。多轮合并时对轮取均值。
沿用启动后的冻结策略、KL 正则、梯度裁剪和更新后 KL 拒绝与回滚。
全零优势时跳过更新。独立起点奖励、可行性奖励、旧 fresh 组内奖、
同态区间奖及跨块纪录重试均不参与这一更新。

**死锁的符号约束**可直接从公式读出。$G_i=U_r(J_i)=0$ 且 $m_r\ge0$，
故 $A_{ik}=-\lambda_rm_r/(N_r\sigma_r)\le0$。生成账本和生成优化权重时各检查一次。
这条约束针对样本的任务优势。模型共享参数，其他样本的梯度及 KL 项仍可能影响同一动作的概率。

$-B_L$ 的会计等式精确成立。在线优势是使用已有数据的训练代理。
它不观测本轮决策对后续所有轮次的反事实影响，无法证明为最终目标的无偏元梯度，
也不能把某段优势解释为它单独节省的工期。该设计不增加候选排程、分支模拟或生成调用。
训练重打分工作量会随有效段数变化。

## 核对方式

在 `block.stats_json` 读取 `turn_rounds` 和 `turn_credit`。前者记录累计最优、
当轮最优、绝对回报、降幅、尺度、参照和拟合系数。后者按 `draw_id` 记录结果、
`delivery_gain`、`utility` 和每个段的 `pre_features`、`prompt_sha`、
`action_indices`、`baseline`、`residual`、`advantage`。动作下标从 0 开始。
按块的 `status` 与 `updated` 判断优化器是否接受。`round.update_json` 保存更新副本。

```bash
python tools/check_turn_objective.py docs/results/sys2_96_s1/ChenFig6_444 \
    docs/results/RSS_93ae8f9_ChenFig6_444_96r_s1/ChenFig6_444
python tools/check_turn_samples.py docs/results/sys2_96_s1/ChenFig6_444
python tools/check_turn_loop.py
python tools/check_checkpoint.py
python tools/check_turn_report.py
python -m unittest discover -s tools -p test_live_turns.py
```

历史重算只验证账本到权重的映射。`check_turn_loop.py` 使用 CPU 脚本策略在临时目录
运行主循环。模型效果需由从零开始的 Qwen 实验衡量。
