# 连续生产中的插单、改道与滚动吞吐量

## 服务器一键运行：带中间卸料架的回流加工场景

从 RSS-V2 仓库根目录执行。使用 Python 3.12、与 GPU 匹配的 CUDA PyTorch，并确保服务器能访问依赖仓库。默认正式运行 RSS、FIFO、SPT、LPT、DAN、IDDQN、PPO-OC、HMPSAC、RACE-Sched。

```bash
git pull --ff-only origin RSS-V2
python -u "toy example/run_reentrant_suite.py" --install-deps \
  --model /home/kyle/models/Qwen3-4B-Instruct-2507 --out runs/buffered-s17
```

如有已训练的 PN 权重，追加 `--checkpoint-dir /path/to/pn-checkpoints`；RSS 的 LoRA 可通过 `--init-ckpt /path/to/adapter.pt` 指定。默认程序取固定提交的 baseline 适配，准备上游依赖，复用已有权重，并仅为缺失的三个可训练模型在独立 Chen 算例上训练（每阶段默认 100 回合）。已有适配目录可通过 `--baseline-dir /path/to/race_sched_reproduction` 指定。已配置环境可省略 `--install-deps`。程序先写入 `suite.json`；相同参数重启会复用各方法已完成写入的 `throughput.json`。单独跑一个方法可用 `run_throughput.py --scenario reentrant`。

**生产系统。** 初始订单为 4 件壳体、4 件阀体、3 件载板。铣床 M、柔性中心 F、磨床 G、清洗站 W、检验站 I、缓冲 B 各有一个工位，两套共享夹具 K。相邻工序交接时，下游被占会阻塞上游。括号内是加工时长。

- 壳体持夹具上 M(5)，选 F(11) 或 M(15) 镗削，再上 G(6)。进入 B 时释放夹具，返回 M(4)，最后经 I(4) 出站。
- 阀体持夹具经过 F(6)、W(4)、F(7)，进入 I(6) 时释放夹具。
- 载板经过 M(4)、W(5)，选 G(8) 或 F(11)，进入 B，返回 G(4)，最后经 I(4) 出站。

**扰动与决策。** 在 t=50 追加 4 件阀体，并把尚未开工的阀体精镗改为 M(11)。正在精镗的阀体按原工时占用 F 和夹具直至交接。此后 M 同时服务新阀体和从缓冲区回流的壳体。载板如果占着 B 等磨床，会影响上游工件释放设备和夹具。局部加工时间更短的分支可能让后续回流等待更久。默认 reentrant-buffered 在中间加工工序后提供可容纳该批在制品的分族卸料架：加工完成后可以先释放机器，持夹具的工件在架上继续占用 K。阀体精镗仍直接交接检验，B 仍为单容量。所有方法仅按当前物理使能派工，RSS 解码和派工均不建立可达性索引。原始阻塞版本可用 --scenario reentrant 重跑。

**输出。** `figure/rolling_throughput.pdf` 叠加各方法的滚动吞吐量；`figure/production.pdf` 并列给出完成全部 15 件的 makespan 和预先固定的 t=150 累计完工数。两图同时输出 PNG 和 SVG。`production.csv` 另记事件后至截止时刻的完工件数（含边界）、最终状态及观测截止时间。物理使能集为空且尚未抵达目标时记录 deadlock。事件前的死锁仍等到事件后重试；最终物理死锁后累计完工数固定。没有经过核验的 RSS 候选单独记录 no_verified_proposal。已登记的 incumbent 与数据库或实体回放不一致时直接报错，停止该次运行。搜索计算耗时不计入车间时钟。正式曲线来自本次服务器执行的逐件完工日志。

用 `python "toy example/check_deadlock_menu.py"` 复现旧阻塞场景的反例，检查通向死锁的 T9 仍出现在候选集中。用 `python "toy example/audit_dispatch_plan.py" RUN_DIR --phase FixtureBase` 从已有 RSS 数据库重放最优轨迹并核对真正执行的前缀，RUN_DIR 为含 throughput.json、nets/、FixtureBase/、FixtureShift/ 的 RSS 方法目录。

## 原始共享夹具场景

在 RSS-V2 仓库根目录运行。每个方法写入独立的新目录，可分别提交到服务器队列，拿回每个方法的 `throughput.json` 即可绘图。

## 准备环境

使用 Python 3.12 和适合服务器 CUDA 的 PyTorch。RSS 与三个 PDR 使用本分支自带的执行器。四个学习方法和 RACE-Sched 复用独立分支的 PN 适配。以下 Bash 命令在当前仓库旁创建对应提交的 checkout。已有该 checkout 时直接设置 `BASE`。

```bash
git clone --branch repro/race-sched --single-branch https://github.com/MartiniiiK/Recursive-Self-Scheduling.git ../rss-race
git -C ../rss-race checkout --detach 9d5676ce397a6415d4cd59f8b0334a128b565fa6
BASE="$(cd ../rss-race/race_sched_reproduction && pwd)"
python -m pip install -r "toy example/requirements.txt" -r "$BASE/requirements.txt"
python "$BASE/upstream.py"
```

设置模型目录和已训练的 PN 权重目录。DAN 使用上游发布的 SD2 权重。三个规则选择网络分别读取 `iddqn.pt`、`ppo-oc.pt` 和 `hmpsac.pt`，格式为 `rss-pn-v1`。如需生成这些 checkpoint，可用独立训练算例运行 `run_pn.py`；其训练回合数和训练实例应随结果报告。下面是训练命令格式。

```bash
MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
WEIGHTS=/path/to/pn-checkpoints
# 已有权重时跳过下面的训练循环；选择自己的训练预算。
for method in iddqn ppo-oc hmpsac; do
  python "$BASE/run_pn.py" "$method" --rss-root "$PWD" \
    --sim-dir "$PWD/toy example/runtime/env" --pn-files "$BASE/pn_instances" \
    --train-instances ChenFig5_11 ChenFig5_33 --instance ChenFig5_22 \
    --train-episodes 100 --checkpoint-dir "$WEIGHTS" --output "runs/train-$method"
done
```

## 在同一协议下运行九个方法

```bash
set -e
RUN=runs/throughput-seed17
for method in rss fifo spt lpt dan iddqn ppo-oc hmpsac race; do
  python -u "toy example/run_throughput.py" --method "$method" \
    --event-time 50 --copies 1 --seed 17 --model "$MODEL" \
    --baseline-dir "$BASE" --checkpoint-dir "$WEIGHTS" \
    --out "$RUN/$method"
done
python "toy example/plot_throughput.py" "$RUN"/*/throughput.json --window 30 --out "$RUN/figure"
```

默认 RSS 在初始和扰动后各搜索 24 轮，每轮 16 个 proposal，使用 toy 的 I2E runner 与同一个内存策略。执行当前阶段已核验记录中 makespan 最小的计划。扰动后从在制品快照生成新候选池，保留策略参数；可通过 `--init-ckpt /path/to/adapter.pt` 设置初始 LoRA。搜索与模型计算消耗墙钟时间，生产时钟只计物理加工。RACE 默认采用现有适配的异步触发条件，短轨迹可能一直使用初始规则；结果中的 `race` 字段记录规则使用和更新。用 `--race-sync-interval 8` 可另跑强制同步配置，应单独标注。实际派工和候选计划解码使用当前物理使能集。

单机检查可运行 `--method fifo`。验证 RSS 的数据流可用 `--method rss-pilot --rounds 2 --slots 8 --bootstrap-pool 12`；该模式使用脚本策略，图上单独标为 RSS pilot。P3O 尚无对应的 PN 适配。

## 事件和数据的定义

- 初始有 3 件壳体、3 件阀体、2 件载板。`--copies` 成比例增加初始订单量，设备与夹具容量固定。大批量会增大可达图和 RSS 计划长度。插单固定为两件阀体。
- 默认在仿真时刻 50 注入事件，同时新增订单并把尚未开始的阀体精镗从柔性中心（7）改接五轴铣床（11）。恰好同刻的派工排在事件之后。如果所选变迁跨过该时刻，先把在制品剩余时间推进至事件时刻，再重新调度。已经开始精镗的阀体保留原工位、剩余时间和夹具，直至进入检验。若初始批次早已完成，车间空闲等待插单。
- `throughput.json` 的 `completions` 每项含唯一工件 ID 和出站时刻。`firings` 是实际执行日志；`event` 包含插单 ID、在制品位置、占用旧路线的阀体和剩余加工时间。`nets/` 中可复核两阶段网络及事件后的完整 timed marking。相同产品在源队列中按编号取件。
- 纵轴为 `(N(t)-N(t-W))/W`，单位为件／仿真时间单位；窗口是左开右闭的 `(t-W,t]`。实验开始前完工数为零，每条线画至该方法最后观测时刻。固定窗口宽度、种子、初始批量和事件时刻后比较各方法。小批量轨迹会呈阶梯状。竖虚线为事件时刻。绘图输出 PNG、矢量 PDF 和 SVG。
- 所有方法叠加在同一坐标系中。默认显示事件前一个窗口至事件后三个窗口，传入 `--full` 可显示全程。标记表示从逐件完工日志计算出的吞吐量，相邻标记以直线连接。默认共用 5 个仿真时间单位的采样间隔（`--interval`），同时纳入事件时刻、各方法在显示范围内的观测终点、首次跌破事件前水平和首次恢复的精确时刻。
- 恢复统计使用完整事件时间戳。`recovery.csv` 包含每个方法在事件前一瞬间的吞吐量、首次低于该值及首次回到或超过该值的时刻、持续时间和观测边界。
