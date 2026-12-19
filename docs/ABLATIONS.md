# RSS 96 轮配对消融

基准实现为 `21b2291`。主实验和消融都使用 16 个实例、每轮 16 条提案、两波生成、96 轮、同实例同种子配对。启动池 384 条，按已执行顺序去重后选较快的一半，最多 48 条。采用自蒸馏时训练 **5 个 epoch**。每次运行共 1,536 条在线提案，启动池单独计数。默认种子为 1。

## 从已有 RSS 结果开始

在独立的 RSS-V2 检出目录使用服务器原来的 Qwen 环境。等主实验完成后，将 `RSS_RESULTS` 指向那次 RSS 全任务的结果根目录。该目录下每个实例与种子应当恰好有一份符合协议的记录。支持原始数据库及 `record.sqlite.xz`，不需要复制 adapter。脚本只读主实验目录。

```bash
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_RESULTS=/path/to/finished/rss96
export OUT=/home/kyle/RSS_github/runs/rss_ablation_96_s1

python -u tools/run_ablations.py --out "$OUT" --rss-root "$RSS_RESULTS" --dry-run
python -u tools/run_ablations.py --out "$OUT" --rss-root "$RSS_RESULTS"
```

默认只新增五个变体，每个种子共 80 次运行。预览不写盘。运行前核验旧 RSS 的预算、训练协议、模型路径、关键参数、逐轮提案与更新账本。请使用与主实验相同的模型目录和 PN 文件。旧版 48 轮或 3 epoch 的结果不能作为配对组。96 轮的前 48 轮和从零开始的 48 轮具有不同的辅助效用衰减系数。

若主实验正在运行，先预览 `python tools/run_ablations.py --dry-run`，不连接主实验目录。也可以先单独运行五组，完成后再补入 RSS。

```bash
python -u tools/run_ablations.py --out "$OUT"
python -u tools/run_ablations.py --out "$OUT" --collect-only --rss-root "$RSS_RESULTS"
```

没有任何可复用的基准时，用独立的新目录和 `--arms rss no_sd no_replay no_online trajectory grpo` 从零运行全部六组。指定 `--instances` 或 `--seeds` 可限制任务。以下命令展示如何只运行某一项。各行使用不同输出目录，按需选择。

```bash
python tools/run_ablations.py --instances ChenFig6_444 --arms rss        --out runs/only_rss
python tools/run_ablations.py --instances ChenFig6_444 --arms no_sd      --out runs/only_no_sd
python tools/run_ablations.py --instances ChenFig6_444 --arms no_replay  --out runs/only_no_replay
python tools/run_ablations.py --instances ChenFig6_444 --arms no_online  --out runs/only_no_online
python tools/run_ablations.py --instances ChenFig6_444 --arms trajectory --out runs/only_trajectory
python tools/run_ablations.py --instances ChenFig6_444 --arms grpo       --out runs/only_grpo
```

建议在同一个队列中登记要比较的组，以便自动配对。新队列拒绝覆盖已有数据。再次运行时读取 `manifest.json`，已通过核验的任务跳过，中断的任务优先从自己的快照恢复，旧目录保留。默认第 48 和 96 轮保存快照，`--checkpoint-every 0` 关闭快照，未完成的任务届时只能重跑。

```bash
python -u tools/run_ablations.py --out "$OUT" --resume
python -u tools/run_ablations.py --out "$OUT" --collect-only
```

## 每个实验改变什么

| 标识 | 生成端 | 训练端 | 可检验的主张 |
|---|---|---|---|
| `rss` | 初态生成和经验回放 | 启动 5 个 epoch，在线 Turn-wise PG | 当前预算下的调度质量 |
| `no_sd` | 照常登记启动池、底稿、SFT 候选和 B0 | 启动 0 个 epoch，在线照常更新，KL 参照为进入在线阶段的策略 | 启动参数训练的贡献 |
| `no_replay` | 只有 fresh，无案例、历史提示、回放选点、底稿、复制、跨波信息 | 完整记录和在线更新，历史工期仍供训练使用 | 整套经验引导生成的贡献，无法进一步分离提示与继承的影响 |
| `no_online` | 动态入库、选点、修订均保留 | 每轮只计算影子优势，模型版本不变，实际训练和概率变化留空 | 在线策略更新在动态经验基础上增加的收益 |
| `trajectory` | 与 RSS 相同 | 保留 G、U、历史参照、衰减与尺度，同轨统一优势 | 区分同一提案内各段的价值 |
| `grpo` | 同组共享初态或回放起点及首段提示，各自独立采样 | 两条提案组内标准化、按动作概率比裁剪、按提案平均 | 训练方法整体替换的效果 |

所有组都保留现场物理状态、合法动作与即时影响。只为真正自由采样并执行的动作计算梯度。继承、强制、复制和浏览动作不计入。每组均允许自主生成新顺序。无回放组从初态独立生成，其他组让 agent 选择 fresh 或 replay，不强制两者的实际比例。

### 两种训练替换

- `trajectory` 按自由动作数加权计算 $\bar A_i=\sum_k n_{ik}A_{ik}/\sum_k n_{ik}$，回填同轨所有自由动作。检查逐提案有符号系数之和守恒。无自由动作时跳过。原始段优势、实际优势以及策略吸收量均可回查。
- `grpo` 在同轮同波共同选点的两条提案中比较。完工奖励 $1/(1+J)$，物理死锁奖励为零。组内减均值再除以总体标准差。两条有效且不同的结果得到 $+1,-1$，只反映胜负，不能表达差距。平局为零。缺少有效对手、技术故障或无自由动作的组不提供梯度。记录组员、首段提示摘要、奖励、平均数、标准差和覆盖率。
- GRPO 从实际生成分布记录每个动作的行为对数概率。逐自由动作计算 $\rho=\exp(\log\pi_\theta-\log\pi_{\rm behavior})$，最小化 $-\min(\rho A, \mathrm{clip}(\rho,1-\epsilon,1+\epsilon) A)$。先对提案内全部自由动作取均值，再对有效组中的提案取均值，平局计入分母。沿用 LoRA、冻结参照、KL 约束和每轮一次更新。裁剪率只统计非零优势自由动作，首步比值接近 1 属正常情况。GRPO 的 M_PG 仅衡量加权对数概率变化，M_G、M_U 留空。该组采用 RSS 的两波预算及 KL 验收，属于配对 GRPO 对照。

## 文件与指标

原始输出在 `OUT/INSTANCE/sSEED/ARM/`。每轮更新 `live.png` 与 `live.json`，保留 `record.sqlite`、`bootstrap.json`、`record_config.json`、`report.md`、`proposals.jsonl`、`rounds.jsonl`、`turn_absorption.csv` 等文件。运行中日志在同级 `ARM.log`，正常结束后移入运行目录并命名为 `terminal.log`。续跑路径和外部 RSS 原件以 `manifest.json` 为准。

| 队列根目录的文件 | 内容 |
|---|---|
| `comparison.md` | 可直接阅读的六组对照表、最终工期、在线最优、首次达到轮次和工期中位数 |
| `run_statistics.csv` | B0、含启动的最终工期、仅在线最优、首次达到最终值的轮次、完工率、生成成本 |
| `round_statistics.csv` | 每轮最低、交付纪录及来源、完工数、死锁数、Q25、中位数、Q75、训练与策略版本 |
| `proposal_statistics.csv` | 逐条提案的来源、父轨迹、选点、终局、自由动作、训练信用 |
| `phase_statistics.csv` | 首 16 轮及 1–32、33–64、65–96 轮，分全部、fresh 和 replay |
| `paired_statistics.csv` | 每个实例同种子相对 RSS 的差异及 Anytime Gap |
| `macro_statistics.csv` | 先对种子平均再对实例等权汇总，同时报告有效覆盖和胜平负 |
| `ablation_audit.json` | 组别、实际配置、启动库和 SFT 目标指纹、缺失任务、异常及可比性 |
| `figures/` | 每个实例每个种子一张 PNG 和 PDF，六组共用分箱及坐标范围 |

主指标为包含启动库的最终交付工期 $B_{96}$。若初始值已是最终值，首次达到轮次为 0。在线最优仅统计正式轮。工期分位数只含通过验证的完工样本。完工率的分母是所有正式提案。技术问题与物理死锁分列。无样本的指标留空。刷新来源按当轮达到最佳值的首个槽位记录，同分不重复记功。

相对变化为 $100(B_v-B_{RSS})/B_{RSS}$，正值表示移除或替换机制后工期变长。胜平负从变体角度统计。六组齐全且全部有解时，以最短最终工期 $B^*$ 为事后参照，取每轮 $100(B_r-B^*)/B^*$ 的平均值作为 Anytime Gap。缺少任一轮的可交付工期时留空。该参照不会进入模型、训练或选点。

`seconds` 累计在线轮内计时，`startup_plus_round_seconds` 加入启动池与 SFT 耗时，均不含额外的排队和环境加载开销。`model_calls` 为在线提案推理的批调用计数，单独记录打分批次和生成 token。旧归档若缺少完整启动池指纹，仅核对已注册排程、目标标签及其他可用信息，无法恢复的测量不补零。配对前检查 `ablation_audit.json` 的错误、警告和未解任务，尤其注意初始 adapter 版本差异。单种子结果无法估计跨种子稳定性。

## 本地一致性检查

```bash
python -m unittest discover -s tools -p "test_ablation*.py"
python tools/check_ablation_loop.py
python tools/test_ablation_advantages.py docs/results/RSS_21b2291_ChenFig6_444_48r_s1/ChenFig6_444
```

这些检查使用临时目录、CPU 脚本策略、小模型与旧账本。完整 Qwen 实验在服务器运行。
