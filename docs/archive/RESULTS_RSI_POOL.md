# 你提的 RSI 框架：pool + Agent 实现与实测（2026-11-23）

测例 `Chen2011Big_11112`（53 places / 38 transitions / 5 jobs），冻结 Qwen3-4B-Instruct-2507，训练好的 GAT = **38**。

复现：

```bash
RSI_LLM_PATH=/home/kyle/models/Qwen3-4B-Instruct-2507 \
  python tools/rsi_pool.py --instance Chen2011Big_11112 --rounds 8 --proposals 6 --max-branches 200
```

---

## 0. 现在的流程就是你描述的那条

```
seed:    FIFO / SPT / SRPT / LRPT 各跑一遍  ->  4 条 (轨迹, makespan) 标签
round r: 1. 给当前最好轨迹做「单位置穷举」，得到 106 条单步标签
         2. 给基础规则做「单权重探测」，得到 15 条规则标签
         3. 从 pool 抽一个有界 replay 批次 + 两张实测表 -> 交给 Agent
         4. Agent 返回一批 proposals（4 种形态，见下）
         5. 仿真器逐个执行 -> 新标签
         6. 全部折回 pool；pool 按信息价值淘汰
```

Agent 从不报告分数，**每个数字都来自在时序 Petri 网上真实执行一条调度**。

四种 proposal 形态（都在 `parse_batch` 里做合法性校验，非法直接丢弃）：

| 形态 | 含义 |
|---|---|
| `edits: [[step, pick], ...]` | 改若干个决策（组合，不是单步；单步已经穷举过） |
| `copy_from: {tid, start}` | 从 pool 里另一条**已标注**轨迹的第 `start` 步起整段搬过来（crossover） |
| `free_after: k` + `rule` | 第 k 步之后改用另一条 PDR 收尾（换策略） |
| `weights: {feat: w}` | 直接给一条新规则，仿真器用它生成一整条新轨迹 |

---

## 1. 细节一：replay pool 怎么 replay

`rsi/pool.py::ReplayPool.sample()` 每次只取固定大小的一批，**池子变大时 prompt 不变大**（实测 55 条记录时 prompt 仍是 12.6k 字符）。四类采样各自负责一种信息：

| 采样 | 数量 | 为什么 |
|---|---|---|
| elite | 4 | 定义「现在什么叫好」，永不淘汰 |
| contrast pair | 3 | 两条轨迹**共享长前缀后分叉**，带实测 gap。共享越长、gap 越大，病因越局部化，价值 = `gap × (0.2 + 0.8 × 共享比例)`。公式里那个 0.2 的地板是修 bug 加的：原来用 `gap × 共享比例`，于是**从第 0 步就分叉的两条不同规则轨迹价值恒为 0，永远采不到**，而那正是跨规则对比最有价值的情形 |
| diversity | 2 | 每种行为指纹（`fingerprint()` = 每个决策步的主导特征名）取一个代表 |
| recent | 2 | 上一轮刚产出的标签，保证 Agent 看得到自己的后果 |

淘汰策略：保留 elite、最近 1/4、以及每个行为指纹里最好的那条；牺牲的是「既冗余又差」的记录。

实测去重效果：8 轮里 **175 条重复标签被拒收**，pool 只保留 55 条互不相同的轨迹。没有这层，池子会被同一个 39.0 填满。

---

## 2. 细节二：prompt 怎么组织

`rsi/agent_pool.py::build_messages()` 生成 8 段，全部用工程量纲（`op` / `cp` / `delta`），不用 z-score：

```
INSTANCE STRUCTURE                     结构（工件数、资源数、cp 上界、总工作量）
POOL + ELITE SCHEDULES                 现存标签与最优几条
CURRENT BEST SCHEDULE                  当前最好轨迹的「决策点」清单，
   step 3   [0]op=7 cp=12 delta=3     每个决策点旁边是编号选项表，
           [1]op=0 cp=20 delta=3      Agent 用编号作答，答案可直接执行
MEASURED BRANCH TABLE                  单步穷举的实测结果（含 deadlock 计数）
LABELLED SCHEDULES YOU MAY SPLICE      copy_from 的合法目标
MEASURED RULE TABLE                    单权重探测的实测结果
FEATURE GLOSSARY                       12 个特征的中文含义与符号约定
CONTRAST PAIRS + FEATURE MARGIN        跨轨迹对比与聚合特征边际
WHAT YOU ALREADY TRIED                 自己提过的每条 proposal 及其 makespan
INSIGHTS YOU ALREADY RECORDED          自己记下的一句话经验
```

关键设计点：

- **编号选项表**让「模型说的」和「仿真器执行的」是同一个东西，不需要模型复述动作 id；
- **两张实测表**是模型的推理依据。最初只有单步表时，模型拿不到关于「规则方向」的任何证据，只能瞎猜；补上单权重规则表之后它的 proposal 才落在同一个量级（40–49 而不是 60+）；
- **自己的账本**（`WHAT YOU ALREADY TRIED`）防止重复提交，实测也从 0 条变成能识别出它在重复；
- 明确告诉模型「**单步改动已经全部穷举过，再提一遍等于没提**」，把它的搜索空间逼到组合、crossover、换策略、换规则上。

---

## 3. 实测结果

| | makespan |
|---|---|
| PDR 初始解（LRPT，最优的那条） | 40 |
| 单步穷举 + Agent 第 0 轮 | **39** |
| 第 1–7 轮 | 39（不动） |
| 训练好的 GAT | **38** |

第 0 轮里 Agent 有三个独立 proposal 都到了 39（2 编辑组合、crossover、3 编辑组合），说明它确实在做事而不是碰运气；但从第 1 轮起，39 成了死点：

- 单步穷举 **106 条标签，0 条优于 39**；
- 单权重规则探测每轮 15 条，**0 条优于 39**；
- 8 轮共 **42 条 Agent proposal，全部 ≥39**，其中很多精确落到 39.0 —— 说明存在一个很大的「同分平台」，改动被吸收掉了。

所以这一轮的真实结论是：**回路是对的，Agent 的判断力不够**。它没有从 contrast pair 里提取出跨越平台的信息，反而在 3–7 轮反复提出同样的东西（175 条重复标签就是证据）。

---

## 4. 这个瓶颈是有参照物的

同一台机器、同一个测例，早前**不用 Agent** 的两种做法：

| 方法 | makespan |
|---|---|
| 随机采 12 维权重向量（40 个样本里最好的） | 37 |
| 对当前最好轨迹做宽度 4、深度 3 的 beam 修复 | 36 |
| Qwen3-4B Agent（本轮，42 条 proposal） | 39 |

也就是说：**更好的调度确实存在，而且靠"随机采样整个规则空间"就能摸到 37**；4B Agent 提出的规则却只用了 2–5 个特征、权重都在 1–2 之间，比随机采样还窄。这不是回路的问题，是模型在「从实测表里读出该往哪个方向推权重」这件事上能力不足。

---

## 5. 下一步（按性价比排序）

1. **等量对照实验**：把 Agent 换成随机提议器，提交同样数量的 proposal（42 条），比较两者最好的 makespan。这直接回答「LLM 在这个框架里到底值不值」，也是审稿人一定会问的。
2. **换更强的模型**：GPU 现在空出来了，Inkling 2 Mini 的 `UD-Q4_K_XL` 是 17.6 GB，24 GB 卡能全上，激活只有 5.4B，延迟接近 4B 档。
3. **把规则表做成二维**：现在是「单权重」，Agent 看不到「两个权重一起推」的效果，而 37 那条规则是多特征同时起作用的。

---

## 6. 文件

| 文件 | 职责 |
|---|---|
| `rsi/pool.py` | 标签池：elite / contrast pair / diversity / recent 采样与淘汰 |
| `rsi/agent_pool.py` | 系统提示 + 8 段 prompt 组装 + 四种 proposal 的解析与校验 |
| `rsi/agent.py` | 轨迹执行（`execute`）与决策点刻画（`trace`） |
| `tools/rsi_pool.py` | 主循环：seed → 两套实测标签 → Agent → 执行 → 回池 |
| `runs/rsi_pool/Chen2011Big_11112.json` | 完整记录：曲线、42 条 proposal、55 条池内轨迹、最终轨迹 |
