# 远程实验交接清单

当前主表共 16 个实例，包含 12 个 Chen 实例和 4 个阻塞版 Huang 实例。四个阻塞版 Huang 已替换原 Huang 的四行。当前交付物是新版 Huang 的完整对照、12 个 Chen 实例上三种学习方法的结果，以及一张 ChenFig6_111 消融表。三项都在独立的新工作目录中执行。已经启动的阻塞版 Huang RSS 是这批实验的数据来源，保持它原有的进程、检出目录、随机种子和输出目录。

## 离线启动和监控

从原 Huang 启动日志中找到 `Writing to .../runs/huang-blocking-...`。以同一目录的 `comparison.csv`、四个实例的 `live.json` 和原进程为准。保留这个检出、进程和输出。以下命令在已经激活的原 CUDA 环境中执行。将随交接提供的增量 Git bundle 放到远程机，本地仓库需含 `60a6332` 或其后代。若已经有修复版的独立检出，直接从第二段启动。

```bash
export RSS_GITHUB="${RSS_GITHUB:-$HOME/RSS_github}"
BUNDLE="$HOME/rss-handoff-offline.bundle"
CODE="$HOME/RSS-paper-offline"
GIT_ALLOW_PROTOCOL=file git -C "$RSS_GITHUB" bundle verify "$BUNDLE" &&
GIT_ALLOW_PROTOCOL=file git -C "$RSS_GITHUB" fetch --no-tags --no-write-fetch-head "$BUNDLE" refs/heads/RSS-V2:refs/handoff/offline-v2 &&
GIT_ALLOW_PROTOCOL=file git -C "$RSS_GITHUB" worktree add --detach "$CODE" refs/handoff/offline-v2
```

使用 `HUANG_RUN` 指向原作业，`PAPER_WORK` 指向上次在下载依赖时退出的交接工作目录。运行以下代码前设置这两个绝对路径。队列每分钟检查原作业。结果发布器单独等待第一个已核验的阶段包，在此之前没有网络请求。

```bash
: "${HUANG_RUN:?set to the existing Huang batch directory}"
: "${PAPER_WORK:?set to the handoff work directory}"
cd "${CODE:-$HOME/RSS-paper-offline}"
mkdir -p "$PAPER_WORK"
nohup bash tools/start_experiment_handoff.sh "$HUANG_RUN" "$PAPER_WORK" >>"$PAPER_WORK/launcher.log" 2>&1 </dev/null &
nohup python -u tools/publish_handoff.py --watch --work "$PAPER_WORK" >>"$PAPER_WORK/publication.log" 2>&1 </dev/null &
tail -n 20 "$PAPER_WORK/launcher.log" "$PAPER_WORK/publication.log"
```

模拟器和基础模型使用原 Huang 作业的 `RSS_PN_ROOT` 和 `RSS_MODEL`。适配器会查找现成的 `race_sched_reproduction`（含 `run_pn.py`）、其 `.sources/{dan,bench,race}`、`race_weights`、`race_weights_live` 和 `PNC-GAPPO`。搜索位置包括 `RSS_github`、同级目录、其 `runs/`、`benchmarks/` 和工作目录。复现适配器也可从本地 Git 对象 `9d5676c` 提取。若文件位于其他位置，在启动前用以下变量指定真实绝对路径。源码检出应匹配复现适配器固定的版本。

| 变量 | 指向 |
|---|---|
| `RACE_REPRO` | 含 `run_pn.py`、`learning.py`、`pn_env.py`、`upstream.py` 的目录 |
| `RACE_WEIGHTS_DIR`、`RACE_WEIGHTS_LIVE_DIR` | 两个已有的权重目录，作为只读候选源 |
| `RSS_UPSTREAM_DAN`、`RSS_UPSTREAM_BENCH`、`RSS_UPSTREAM_RACE` | 已经检出的 FJSP-DRL、DynaSchedBench、RACE-Sched |
| `P3O_ROOT`、`P3O_CHECKPOINT` | 原 P3O 代码与作者指定的 GAT/gen_pool 末轮权重 |

学习基线只复用元数据与目标实例、init/matrix SHA-256、方法、5,000 episodes、seed 42、随机初始化、单实例训练及 enabled 掩码全部一致的权重。旧的通用权重或 live-mask 权重无法满足此协议时，在当前实例从头训练。P3O 沿用指定的原归档。RACE 使用本地 Qwen 模型和逐实例规则库。缺少必需的本地源码时，日志列出对应变量和查找路径；补好本地路径后用同一工作目录、同一代码重启队列。

## 阶段 02 期间并行重跑 Chen 36 格

使用原 CUDA 环境的 Python，在单独的代码检出中运行 `tools/chen_cpu.py`。`locate` 从正在运行的队列读取真实工作目录。`install` 核对活动进程、工作目录锁、阶段和提交，并从原进程继承本地模拟器及复现代码等路径。在原来的 `5c57d41` 检出中，它只原子更新 `tools/target_baseline.py` 这一子进程入口。原主队列已经加载到内存；它在后续阶段按路径启动新子进程，因此这个入口可以让旧队列参与逐格互斥。保留两份检出及这个入口，直到阶段 04 发布回执生成。

```bash
# CPU_CODE 为本次新增脚本的独立检出；LIVE 为正在跑消融的原检出。
LIVE="${LIVE:-$HOME/RSS-paper-offline}"
CPU_CODE="${CPU_CODE:-$HOME/RSS-chen-cpu}"
ENTRY="$CPU_CODE/tools/chen_cpu.py"
PAPER_WORK=$(python "$ENTRY" locate --queue-code "$LIVE")
python "$ENTRY" install --queue-code "$LIVE" --work "$PAPER_WORK"
nohup python -u "$ENTRY" run --work "$PAPER_WORK" --pilot-only \
  >>"$PAPER_WORK/chen_cpu/pilot.log" 2>&1 </dev/null &
```

首格是正式的 `DAN × ChenFig6_111`。等首格进程退出、`$PAPER_WORK/chen_cpu/ChenFig6_111.dan.json` 存在，并确认 GPU 消融仍在推进、CPU 和内存有余量后执行第二段。每个 worker 只负责一个方法，隐藏 GPU，数值库使用一个 CPU 线程。根据负载将并发设为 1、2 或 3。

```bash
nohup python -u "$ENTRY" run --work "$PAPER_WORK" --workers 3 \
  >>"$PAPER_WORK/chen_cpu/parallel.log" 2>&1 </dev/null &
python "$ENTRY" status --work "$PAPER_WORK"
```

两个调用方共享 `baselines/<实例>/<方法>/.chen-cpu.lock`。训练、评估和回放子进程继承该锁，直至对应进程退出。可复用的文件位于原有 `attempt-*` 目录；若旧队列已经创建另一 attempt，则在同一文件系统内硬链接完整产物，最后交付 `result.json`。阶段 02 快照出现后，辅助队列停止领取新格，在途单元继续。主队列独占汇总与发布职责；旧队列日志里的 `Starting ... train` 表示请求子进程，若文件已经齐全或同格正在运行，交接入口直接复用或等待。`chen_cpu/*.json` 是逐格本地回执，阶段 04 的正式结果以原发布器的提交为准。

## 每个阶段完成后推送并汇报

每个阶段完成后，将核验过的结果表、实际运行配置和对应的实例名推到 **RSS-V2**。向发起人汇报阶段、完成格数、主要结果、完整 commit SHA 和表格路径。四次交付依次为：

| 阶段 | 核验与交付 |
|---|---|
| `01-huang-rss` | 原作业四个新版 Huang 的 RSS 与已回放 PDR，逐例说明 RSS 胜、平或负 |
| `02-chenfig6-ablation` | 仅 ChenFig6_111，四组 × 三个配对种子，附单栏 `chenfig6_111.tex` |
| `03-huang-baselines` | 新版 Huang 四行 × 六个基线及四个 600 秒 Opt 搜索状态，附 `huang_results.md` |
| `04-chen-baselines` | 12 个 Chen 实例 × DAN、IDDQN、PPO-OC，共 36 格 |

发布路径为 `docs/results/target_handoff/<阶段>/`，含 `table.csv`、`configs.json`、`instances.json` 和代码版本。阶段快照先原子写入 `$PAPER_WORK/outbox/`；独立发布进程逐阶段提交，常规推送到 RSS-V2。推送失败时保留快照并退避重试，计算继续。看到 `$PAPER_WORK/published/<阶段>.json` 后，以其中的 commit 汇报；仅有 outbox 时汇报“已核验，待推送”。若发布器退出，重启上面的 publisher 命令即可。发布检出使用远程机已有的 Git 提交身份与 GitHub 推送凭证。监控 `progress.log` 和 `publication.log`，直至四个阶段都有发布回执。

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
