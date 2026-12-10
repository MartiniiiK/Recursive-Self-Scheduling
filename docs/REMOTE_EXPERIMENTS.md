# 远程实验交接清单

当前主表共 16 个实例，包含 12 个 Chen 实例和 4 个阻塞版 Huang 实例。四个阻塞版 Huang 已替换原 Huang 的四行。当前交付物是新版 Huang 的完整对照、12 个 Chen 实例上三种学习方法的结果，以及一张 ChenFig6_111 消融表。三项都在独立的新工作目录中执行。已经启动的阻塞版 Huang RSS 是这批实验的数据来源，保持它原有的进程、检出目录、随机种子和输出目录。

## 启动和监控

1. 在远程机上从正在运行的 Huang 作业日志找到启动时打印的 `Writing to .../runs/huang-blocking-...`。它是包含 `comparison.csv` 的**该次批处理根目录**。多个运行同时存在时用启动日志确认，不能简单取最新目录。四行完成后仍可使用同一入口。
2. 使用新的 RSS-V2 检出目录，激活已有 CUDA 版 RSS/复现环境。需要 Python 3.12、RSS 的依赖和固定复现代码中的 `race_sched_reproduction/requirements.txt`。在独立环境中补缺少的依赖，避免修改正在运行的训练环境。保留旧作业的终端或会话。
3. 在新检出中，设置实际路径并启动一次队列。工作目录应稳定，供中断恢复和交班使用。

```bash
git clone --single-branch --branch RSS-V2 https://github.com/MartiniiiK/Recursive-Self-Scheduling.git RSS-paper-handoff
cd RSS-paper-handoff
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
export P3O_CHECKPOINT=/home/kyle/PNC-GAPPO/Training_result/Models/model_ep5000.pth
export HUANG_RUN=/absolute/path/from/the/existing/huang-launch-log
export PAPER_WORK="$PWD/runs/target_handoff"
mkdir -p "$PAPER_WORK"
nohup bash tools/start_experiment_handoff.sh "$HUANG_RUN" "$PAPER_WORK" >"$PAPER_WORK/launcher.log" 2>&1 &
echo $!
```

脚本会在 `$PAPER_WORK/deps` 检出指定版本的 PN 基线适配、P3O、DAN 和 RACE 源码。Huang 原作业只读。队列等待其四行结果写完后，先产出小规模消融表，再做 Huang 缺失列和原主表修订。论文端只在预定单元格完成后引用对应结果。

```bash
tail -f "$PAPER_WORK/launcher.log"
# 另一个终端可查看
tail -n 12 "$PAPER_WORK/progress.log"
cat "$PAPER_WORK/huang_results.md"
cat "$PAPER_WORK/chenfig6_111.tex"
```

远程 Agent 负责持续监控这次队列。已有 Huang 全部完成、消融表生成、四个 Huang 的对照完整、原主表修订完毕时，向发起人汇报对应路径和数字。进程异常时汇报任务名、最后一个 episode、异常日志和已保留的结果。队列每 60 秒检查作业；既有 Huang 若没有进展，先查看其原日志和进程，汇报停滞原因，保持原作业。发生可恢复的依赖或磁盘错误后，使用原参数、同一代码版本和同一工作目录再次启动队列。已发布的结果跳过，已有完整末轮权重从评估继续；没有末轮权重的中断训练新建 attempt，保留前一次记录。不要挑选多个完成的 attempt 中表现最好的一个。

## 任务 1 · 补全阻塞版 Huang 的四行

| 列 | 执行方式 |
|---|---|
| RSS | 从在跑作业的 `comparison.csv` 读取四个在线最好工期。队列没有启动 Huang RSS 的入口。 |
| FIFO、SPT、LPT | 在目标机回放仓库内的已知动作序列，核对已有结果。四行最佳 PDR 依次为 401、793、1339、1770。 |
| Opt | 每例 600 秒，仅报告经证明且回放通过的最优值，超时单独标记。 |
| DAN、IDDQN、PPO-OC、HMPSAC | 每个目标独立从随机初始化训练固定 5,000 个 episode，持久化最后一轮权重，独立进程加载，然后仅作一次贪心评估。HMPSAC 三个目标 worker 和上层控制器各 1,250 个 episode，总计 5,000。固定 seed 42。 |
| P3O | 作者指定例外。沿用原主表 `GAT + gen_pool` 的 `model_ep5000.pth`，原训练 seed 42，四个目标共享同一权重，仅做新的贪心评估。记录文件路径和 SHA-256；源权重缺失应定位或报告。 |
| RACE-Sched | 沿用原主表的原生智能体协议、原验证实例、Qwen 基础模型、每 8 步同步和 enabled 掩码。为每个新实例建独立规则库；它没有学习型调度器的末轮权重。 |

四个目标为 `Huang2012Fig1RevisedBlocking_{1111,2222,3333,4444}`。输出 `huang_results.md`，先标记 pending，随后逐格写入结果。

## 任务 2 · 补齐 12 个 Chen 实例的三种学习方法

本项只对 ChenFig5 的 5 个实例、ChenFig6 的 4 个实例和 Chen2011Big 的 3 个实例分别训练 DAN、IDDQN、PPO-OC，共 36 格。三种方法在新版 Huang 上的 12 格已归入任务 1。全程使用本实例的 init/matrix 和末轮权重。DAN 沿用固定 DAN 网络和 PN 残余车间投影，以 clipped PPO 在选定的目标上训练；IDDQN、PPO-OC 和新 Huang 上的 HMPSAC 使用固定复现代码的学习规则。Chen 的 P3O 和 HMPSAC 沿用原协议。

每个目标单元保留 `training.jsonl`、`model_ep5000.pth`、`greedy.json` 和独立回放的 `result.json`。P3O 使用外部共享 checkpoint，记录其摘要；RACE 保留模型调用和规则轨迹。完整轨迹达到目标才计 makespan，未达标且无启用变迁计 deadlock，到步数上限仍可继续计 truncated。一次失败仅描述该次固定策略评估；不能从训练中的完工轨迹替换正式评估。论文上的协议名称应区分目标内训练、固定生成池 P3O 和实例内搜索的 RSS。

学习型与 RACE 结果索引为 `baseline_results.json`，共 60 格（新版 Huang 24 格 + Chen 36 格），另有四个新版 Huang 的 Opt 证书或超时记录。

## 任务 3 · 单实例消融，到此停止扩展

只跑 `ChenFig6_111`。每个种子 1、2、3 分别运行 Full RSS、w/o Self-Distillation、w/o Trajectory Reuse 和 w/o Policy Update，共 12 个单元。每个单元使用 384 个启动候选及 48 轮 × 16 个在线候选。三项开关分别为 `--bootstrap-epochs 0`、`--trajectory-reuse off`、`--update-every 0`。完整组及其他参数沿用原主表。

队列调用 `tools/run_chenfig_ablations.py --instances ChenFig6_111 --seeds 1 2 3`。全部完成后生成单栏 LaTeX `chenfig6_111.tex`（需要 booktabs），每行报告三个种子的在线最佳工期均值和 2,304 个在线提案中的验证完工率。任一种子未找到完整调度时，工期均值显示横线；各个种子的原始结果保留在 `pilot/comparison.csv`。将表格、逐种子结果和异常情况交回，由作者决定是否扩大消融范围。
