# RACE-Sched 与七种对照方法

对应 Cao、Yuan、Liu 的 [IJCAI 2026 论文](https://ijcai.org/proceedings/2026/684)。`run_pn.py` 在 RSS 的 timed Petri net 上调度，`run.py` 在作者公开的 GEN、MK 和 JMS 动态车间 JSONL 上调度。上游源码与权重的固定版本见 [upstream.py](upstream.py)。

## 用服务器上的 Qwen3-4B 调度 ChenFig5_22

切换到 `repro/race-sched` 分支，进入 `race_sched_reproduction` 目录。在已有 CUDA 版 PyTorch 的 Python 3.12 环境中执行。最后两行分别运行 RACE-Sched 和全部八种方法，输出目录须为新目录。

```bash
python -m pip install -r requirements.txt
python upstream.py
python run_pn.py race --race-sync-interval 8 --instance ChenFig5_22 --model-dir /home/kyle/models/Qwen3-4B-Instruct-2507 --output runs/chen22-race
python run_pn.py all --race-sync-interval 8 --instance ChenFig5_22 --model-dir /home/kyle/models/Qwen3-4B-Instruct-2507 --checkpoint-dir runs/chen22-weights --output runs/chen22-all
```

上述命令显式使用作者的强制同步模式，每 8 个决策检查一次，适合在短轨迹中实际调用 Qwen。去掉 `--race-sync-interval 8` 即使用作者发布代码的默认异步触发（间隔 500，且需满足性能条件）；24/32 步的单回合通常只有初始规则参与。两种模式须分开报告。`--interval` 只设置异步步数门限。`--no-performance-trigger` 对应作者公开的关闭性能门控选项。

**旧结果勘误。** 结果提交 `262e18e` 使用的是旧适配 `5eeefc9`。两份 JSON 中的 `[27,72]` 是两份验证实例的 makespan。两次实际派工的初始规则均为程序定义的 PN-SPT。原 JSON 保留为旧协议的执行证据。新版使用作者按样本均值、改善量、效应量和统计门限做出的验收结果；`updates[].rollouts` 给出各实例的命名实测值，`upstream` 保留作者的搜索与决策记录。`generated_rule_decisions` 只计本次新规则实际有多个候选可选的决策，单一可选变迁记为 forced。新旧运行预算和验证协议均不同。
三个语言模型方法共用一次加载的本地 Transformers 模型。程序走和 RSS 相同的基础模型目录与 chat template，无需 API 服务。无 GPU 时使用 CPU。仅检查代码时可运行 `python smoke_pn.py`，其中模型回复由确定性测试替身提供。RACE 输出中的 `model_calls`、`candidates_evaluated`、`updates` 和逐步的 `rule_version_by_decision` 可用于区分模型调用、候选实测、规则被采纳及实际参与派工。候选全部未通过时会沿用当前规则。

**环境与计分。** 八个方法在同一个 `EpisodeTask` 接口选择变迁；RSS 负责执行。每个方法的 JSON 保存算例文件哈希、从 0 开始的变迁编号、每步时钟增量、终局及独立回放结果。到达目标后的 makespan 等于时钟增量之和。死锁和截断的 makespan 为 `null`。默认使用随分支发布的 RSS 模拟器和 `pn_instances/` 中的 Chen 算例；已有完整 RSS 安装可沿用 `RSS_PN_ROOT`，或用 `--sim-dir` 和 `--pn-files` 指定目录。

**派工时可见的动作。** 默认 `--action-mask live` 用 RSS 的 `build_live_index` 过滤会进入无法到达目标标识的变迁；它在评估、训练、反思和候选规则验证中一致使用。索引只查询目标可达性，不含最优工期。输出的 `filtered_choices` 为整条轨迹被过滤的候选数之和。比较 RSS 的无索引设置时请显式使用 `--action-mask enabled`；该模式允许方法进入死锁。

| PN 适配 | 实际执行的策略 |
| --- | --- |
| RACE-Sched | 直接调用固定版本的 AsyncDualStreamAgent、异步 worker、planner、coder、critic、优先级编译器和 JMS 验收器。PN 层提供候选变迁、时钟、资源、完工吞吐量及独立回放。默认用三个不同的验证例 ChenFig5_11、33、44，目标是 ChenFig5_22。未完工时工期未定义，此次成对比较无法产生可采纳结果。规则库默认位于本次输出目录，可用 --repository 指定。 |
| GP、DAN | GP 用原有归档表达式对变迁评分；无交期的输入使用中性常数。DAN 用公开权重评分，将每条使能分支投影为当前操作及其剩余关键路径，将所需资源集合视作机器；最终仍由 RSS 决定实际时间和状态。 |
| IDDQN、PPO-OC、HMPSAC | 复用原适配的训练更新，将网络输入映射到 PN 状态，从 12 个变迁派工规则中选择。HMPSAC 下层使用时间增量、按未完成比例加权的时间增量和所选工序时长。默认在 ChenFig5_11 上每阶段训练一轮，仅用于跑通；可用 `--train-instances`、`--train-episodes` 增加训练，或用 `--train-episodes 0 --checkpoint-dir PATH` 加载已有 PN 权重。 |
| LLM-Direct、ReflecSched | Direct 让模型在当前候选中选择。ReflecSched 在候选集合变化且有决策分歧时，从当前 RSS 状态分别做长程和短程仿真，对比续排结果后让模型形成建议并选择动作。只有一个可选变迁时直接执行。 |

## 实现对应关系

| 命令 | 来源和行为 |
| --- | --- |
| `race` | 加载 [RACE-Sched 官方源码](https://github.com/cls1277/RACE-Sched)。作者的规则生成、规划器、批评器、规则库、受限编译、成对仿真和候选验收参与执行。下文列出包名及 JMS 适配。 |
| `gp` | 加载 [DynaSchedBench](https://github.com/dsbx7/DynaSchedBench) 自带的 GPAgent 和 CLI 中归档的 Java GP 最佳表达式，对候选动作打分。原论文表 1 所用表达式未独立核实。训练 GP 种群属于生成这条已有规则的上游过程。 |
| `dan` | 使用 [Wang 等的官方 DAN](https://github.com/wrqccc/FJSP-DRL) 和公开 SD2 10×5 权重。每次从当前可派工作业及其剩余工序构造静态子问题，按实际可用机器遮罩，选择官方网络评分最高的合法动作。此动态适配由本项目实现。 |
| `iddqn` | 按 [Wu 等](https://doi.org/10.1016/j.eswa.2025.128280) 的方法结构重写。五维动态状态，12 个组合派工规则，dueling 网络、在线网络选动作、目标网络估值、按 TD 误差加权回放。状态映射、缓冲区、更新频率和 makespan 回报为本适配的选择。 |
| `ppo-oc` | 按 IJCAI 表 1 的 option-based PPO 描述实现。学习选项策略、终止概率、选项内规则和价值函数；按联合决策的似然比做 PPO 更新。选项数、动作字典与网络规格由本项目指定。[原文引用的 PPO 论文](https://doi.org/10.1016/j.cor.2025.107149) |
| `hmpsac` | 提供两阶段适配。三个低层目标策略分别用 actor–critic 训练，先选工序规则，再在该规则下选机器规则。冻结低层后用离散 SAC、双 Q 和目标网络训练目标选择器。公开 JMS 数据没有逐机能耗、到期日及原始流体模型，本适配的三个低层目标为耗时、在制工件累计等待/加工时间近似值和分配加工时长，上层优化耗时。[第一作者完整原始环境和代码](https://github.com/Linshan-Ding/HMPSAC_Fluid_Model_MOMDFJSP) 同时由 upstream.py 下载，原环境的权重与这里的状态/动作空间不同。 |
| `llm-direct` | 零样本提示将可观测工况及合法工序–机器对提供给模型，一次调用选一个动作；校验返回的索引。提示词由本项目编写。 |
| `reflecsched` | 依据 [ReflecSched §5](https://arxiv.org/abs/2508.01724) 重写。初始化、可见作业到达/取消或机器故障集合变化时，先以随机派工规则做长程投影，再逐个试验短程首动作。对照最好与最差续排，提炼文字经验引导后续动作。仿真投影保留已开工操作的完成事件，屏蔽新的外源扰动。层数、时域和提示词在 language.py 中显式定义。 |

后三种可训练神经适配（IDDQN、PPO-OC、HMPSAC）提供从零训练、保存和加载权重的流程。作者的 IJCAI 仓库仅发布了主方法，未给出表 1 各基线的动态适配、训练权重和完整配置。本分支的成绩需标注相应适配版本。

## 安装和测试

使用 Git、Python **3.12**。在本目录的虚拟环境中运行。纯 CPU 机器可先从 PyTorch 的 CPU 索引安装相容版本，再安装其余依赖。

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell 使用 .\.venv\Scripts\Activate.ps1
python -m pip install "torch==2.8.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python upstream.py
python smoke.py
```

`upstream.py` 将研究依赖及公开数据下载到 .sources/，逐一验证 git 提交。若已有对应检出，可设置 RSS_UPSTREAM_BENCH、RSS_UPSTREAM_RACE、RSS_UPSTREAM_DAN、RSS_UPSTREAM_HMPSAC 指向各自根目录。默认算例是 GEN-Small 的 instance_1.jsonl。Smoke 检查实际仿真完工、神经策略训练与独立进程重载、RACE 候选验证以及后台 worker。三个语言模型方法在 smoke 中使用显式 fixture，便于无需密钥验证程序路径。

## 运行方法

```bash
python run.py gp --instance .sources/bench/data/JMS-Bench/instance_01.jsonl
python run.py dan --instance .sources/bench/data/MK-Bench/Mk01.jsonl
python run.py iddqn --train-episodes 10 --checkpoint runs/iddqn.pt
python run.py ppo-oc --train-episodes 10 --checkpoint runs/ppo.pt
python run.py hmpsac --train-episodes 10 --checkpoint runs/hmp.pt
python run.py hmpsac --checkpoint runs/hmp.pt --instance .sources/bench/data/GEN-Bench/GEN-Bench-Normal/instance_1.jsonl
```

训练使用 --instance 指定的实例；训练完会从磁盘重新加载策略并贪心评估。对 HMPSAC，N 个训练 episode 参数表示三个低层策略各 N 次，然后训练上层 N 次。如需衡量泛化，另选留出的 --instance 做评估。

设置 OPENAI_API_KEY，并使用 --model 指定服务端实际部署的模型 ID。自托管服务可指定 --base-url 或 OPENAI_BASE_URL，包括 /v1 前缀。密钥由运行环境提供。

```bash
python run.py race --model Qwen3-8B --base-url http://localhost:8000/v1 --interval 16 --output runs/race.json
python run.py race --model Qwen3-8B --base-url http://localhost:8000/v1 --interval 0 --trigger-steps 8 --output runs/race-async.json
python run.py llm-direct --model Qwen3-8B --base-url http://localhost:8000/v1
python run.py reflecsched --model Qwen3-8B --base-url http://localhost:8000/v1
python run.py race --fixture --repository runs/fixture-only.json
```

--interval 指定串行评测时每隔多少个决策尝试更新，0 开启异步执行。异步模式结束派工后等待已提交工作处理完毕再保存诊断；后到的更新不能改变已执行的动作。用于研究比较时，为各训练/测试划分指定独立的 --repository 和 --validation。夹具与模型实验也应使用不同规则库。

## RACE 与公开基准之间的适配

- 临时将作者包挂载在 dsbx.Agents 下并改写历史导入名。原仓库没有列出单独的源码许可证，因此这里通过固定提交获取它，保留上游源文件。
- 作者 JMS 路径的 env.model 为空。实例规模摘要从 JSONL 的 static_info 获取。
- 作者沙箱的动态样本生成器 toolsj.trainset.jms_like_generation 未随独立仓库提供。--validation 接受独立的公开 JSONL 验证目录，候选与旧规则使用同一批实例。默认用同目录兄弟文件做运行演示，排除当前文件。正式留出评测请显式划分验证集和测试集。该协议与论文的重采样验证协议有差异。
- 作者后台 worker 的默认验证入口要求 InputModel。适配使同步和异步路径都调用作者的 JMS 成对评估，并遵循发布代码的间隔与性能触发条件提交后台任务。运行输出记录规则与候选评价统计。
- 论文表 1 的 RPD 还依赖每个实例的参考解。本项目只输出本次运行的实测信息，测试通过表示接口、训练或回放路径可运行。
