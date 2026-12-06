# RSS 进化失败：已完成与待完成（2026-12-06）

目标：让 RSS 在固定预算（48 轮 × 16 槽）内**持续缩短当前最好排程**，而不是只在一批候选里排得更好。

## 一、已完成的改动

### 1.1 目标函数：只奖励“比父代更快”

`rss/distill/schedule_grpo.py`

- 新增 `improvement_advantages(utilities, parent_utility, variant)`。一半权重保留组内相对项，另一半换成相对父代的绝对增量并按组内跨度归一；`parent_utility is None` 时退化为原 `plan_advantages`，整计划生成路径行为不变。
- `PlanRow` 新增两个字段：`parent_J`（这条提案所改写排程的完工期）、`changed`（与父代不同的决策位置）。
- `build_plan_block` 的行构造把两者从样本字典透传。
- 优势选择逻辑：组内所有行共享同一个非空 `parent_J` 时用 `improvement_advantages`，否则用 `plan_advantages`。

数值验证（纪录 39，一批候选 52/55/57/60）：

```
batch only   :  +0.087   +0.007   −0.007   −0.027     ← 52 拿到正优势（原 bug）
vs parent 39 :  −0.266   −0.378   −0.432   −0.513     ← 全部为负，正确表示“没有一条比纪录快”
```

### 1.2 `parent_J` 的产生与传递链

- `rss/evolve/sampling.py`：锚定 draw 合成时从 `spec["anchor_metadata"]` 取锚的完工期写入 `parent_J`（取不到为 `None`）。
- `rss/evolve/runner.py`：两处样本构造（约 726、3055 行）转写 `"parent_J": <row>.get("parent_J")`。

链路：`anchor_metadata["J"] → draw["parent_J"] → 样本字典 → PlanRow.parent_J → improvement_advantages`。

### 1.3 修掉的两个自身错误

1. `[r.parent_J for r in rows_in_group]` 中 `rows_in_group` 不存在，正确写法是按 `idx` 索引 `blk.rows`。不修则第一次块更新即 `NameError`。
2. `runner.py:3057` 替换时多写一个逗号导致语法错误，模块无法导入。已修正。

现状：`import rss.evolve.runner` 正常，`PlanRow` 含 `parent_J` / `changed`。

## 二、实测数字

| 配置 | B0 | 48 轮后 | 离线图最优 | 备注 |
| --- | --- | --- | --- | --- |
| 旧协议（系统 adapter） | — | 2551 | — | 历史对照 |
| 我上一版（锚定真正生效） | 2740 | **1767** | 1755 | 锚定槽参与提案 |
| A：新上游，无锚定槽 | 2660 | **2634** | 2351 | 轮内最低从未低于起点；经验里的 2351 未被采用 |
| B：新上游 + 锚位参数 | 3029 | 已停 | — | `G16/C0`，锚位未被真正分配 |
| `runs/replay_v2_4444` | — | 跑到中途 | — | 仅验证接线不破坏原路径，`parent_J` 链路刚通、选点未改，不代表新方案 |

参考线：LPT 1325、PPO 1432、DQN 1195、下界 692。

## 三、待完成（按依赖顺序）

### 3.1 `changed` 与 token 权重掩码（约 15 行）

父代与子代都是发火序列，取最长公共前缀 `lcp`：

```
changed = list(range(lcp, min(len(parent), len(child))))
```

用途：在 `plan_logps` 逐行打分之后、汇总之前，把 `lcp` 之前的 token 权重置零——那段与父代完全相同，没有信用可分配。

### 3.2 选点：以当前正式最优为父代

新上游的选点是“先挑历史地址”，没有判断该位置是否值得花预算；且旧的 `slot < anchor_slots` 判定失效，锚定槽拿不到槽位（B 组 `G16/C0` 的成因）。

改法两步：

1. **位置打分**：取当前正式最优的动作序列与逐步状态（`best_trace.json` 已有 `steps`/`states`/`deltas`），对每个内部位置 $i$ 计算
   - 等待空隙：某 token 剩余处理时间 `R[p] > 0` 而其所需资源空闲，差值即“提前它最多能省多少”；
   - 资源冲突：下一个窗口内两条使能变迁竞争同一资源且其一在关键路径上，用 `remaining_bound(state_i)` 减该位置已耗时钟作为上界。
   按加权和排序取前 $k$，并强制位置最小间隔。
2. **槽位预留在通道分配之前**：`n_anchor = min(anchor_slots, slots)` 先扣出，剩余槽位再交给 guided/open/compose；锚定槽单独走“前缀 + 后缀”。

### 3.3 验收

- 跑 9 个既有检查；
- 一次 48 轮：`--anchor-mode both --anchor-slots 8 --rounds 48 --slots 16 --update-every 8 --lr 5e-5 --target-kl 0.03 --seed 1`
- 判据：`round-48 best` < **1767**，且 `draw` 表中出现至少一次 `J < parent_J`；
- 反证：若 48 轮内一次都没有子代优于父代，说明单位置替换表达力不足，需把“跨多个赋时状态的组合改动”提为主算子。

## 四、运行与观测位置

- 代码：`/home/kyle/RSS_github`（git 仓库，`main` 分支）
- 曲线：`<out>/makespan_by_round.png`（每轮覆盖）
- 报告：`<out>/report.md`（跑完生成）
- 逐条证据：`<out>/record.sqlite` 的 `draw` 表（`lane`、`origin_reason`、`J`、`parent_J`、`inserted`）
- 监控：`python tools/watch_run.py <out> --log <out>.log --every 15`，进程消失时报 `PROCESS GONE`
- 注意：一张 24 GB 卡只能同时跑**一个** 4B 任务，双开会 `torch.OutOfMemoryError`；CPU 检查与小实例可并行。

## 五、2026-12-06 落地：AEPO v3

上面 1.1–1.3 的两个修法（`parent_J`、`changed`）经复核**当时并未生效**：
`_anchor_spec` 的 metadata 里没有 `J`，`parent_J` 恒为 `None`，`improvement_advantages`
从未被调用；`changed` 只有声明，没有计算。本轮按「一次性改完」重做了整条链路，
算法与公式见 `docs/AEPO.md`。要点：

- **奖励的序列 = 执行的序列**。新增 `exact`（`actions == plan` 且无插入/重排）；
  它只拦训练，不拦搜索——被 decoder 重排过的排程仍可刷新最优，但不进优势。
- **位置选择**：`rss/evolve/positions.py` 用 gap / contention / slack 三个下界打分，
  bandit 选臂，softmax 采样并强制最小间隔；取代 `slot // 2 % len(pool)` 的轮转与固定 0.5 切点。
- **优势**：`u_i = (J_parent - J_i) / J_parent`，`A_i = clip(u_i + 0.25 (u_i - mean_g), -1, 1)`；
  去掉组内跨度归一化；全组劣于父代时乘 `fail_scale` 并夹到 ≤ 0。`parent_J` 现在从
  `_anchor_spec` 一路写到 `draw` 表。
  - 第一次尝试仍用 `u = -J/σ`，实测 `advantage_abs` 恒等于 0.25：σ 是总工时、J 是完工期，
    量级差两个数量级，`[-1,1]` 截断把所有样本压成同一幅度，"改进多少"再次丢失。
    改成相对父代的改进比例后，实测 `advantage_abs` 0.07 / max 0.12，随改进幅度变化。
- **掩码**：新增 `--mask-mode`。默认 `physical` 用完整标识（含资源库所）逐步重算使能集，
  写下的序列就是能跑的序列。旧的 `abstract`（job-flow 投影）在 Huang 4444 上实测
  exact 只有 0.10–0.20，每轮只剩 1 条 exact 样本、分组全是单例，**更新一次都不会发生**；
  这正是预登记的反证条件，因此默认已切到 physical。
- **token 掩码**：后缀与父代后缀的 LCP 之前权重 0，按活跃 token 数取均值。
- **KL**：`pg` 模式不再跳过 KL（旧代码的 `continue` 让它恒为 0）；新增 `on_policy` 估计。
  KL 参照改为 bootstrap SFT **之后**的策略；原先参照是 base model，第一步的 post-KL
  会远超接受预算，导致每一步都被回滚。
- **更新节奏**：`--update-every 1`，48 次梯度步，不再 8 轮一次。
- **元层**：位置 bandit + 成功编辑写回 prompt + 预算自适应（`rss/evolve/meta.py`）。
- **槽位**：16 = 锚定 10 + 组合 3 + 复用 3；组合/复用无材料时当轮让位给生成。
- **分组**：`draws()` 必须返回 `parent_draw`；否则按含位置的 `anchor_label` 分组，
  每个位置被孤立成单例，全部过滤。

新增检查：`tools/check_positions.py`、`check_exact.py`、`check_token_mask.py`。
既有 9 个检查中 8 个通过；`check_no_index_decode` 依赖的
`runs/fleet_2026_12_04/...` 不在当前工作区，属环境缺件，与本次改动无关。

