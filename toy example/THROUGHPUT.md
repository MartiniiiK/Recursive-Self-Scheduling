# 连续生产中的插单、改道与滚动吞吐量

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

默认 RSS 在初始和扰动后各搜索 24 轮，每轮 16 个 proposal，使用 toy 的 I2E runner 与同一个内存策略。执行当前阶段已核验记录中 makespan 最小的计划。扰动后从在制品快照生成新候选池，保留策略参数；可通过 `--init-ckpt /path/to/adapter.pt` 设置初始 LoRA。搜索与模型计算消耗墙钟时间，生产时钟只计物理加工。RACE 默认采用现有适配的异步触发条件，短轨迹可能一直使用初始规则；结果中的 `race` 字段记录规则使用和更新。用 `--race-sync-interval 8` 可另跑强制同步配置，应单独标注。所有方法在**实际派工**时使用相同的、基于当前网络的目标可达性筛选；PDR 和学习基线的结果均属于这个配置。

单机检查可运行 `--method fifo`。验证 RSS 的数据流可用 `--method rss-pilot --rounds 2 --slots 8 --bootstrap-pool 12`；该模式使用脚本策略，图上单独标为 RSS pilot。P3O 尚无对应的 PN 适配。

## 事件和数据的定义

- 初始有 3 件壳体、3 件阀体、2 件载板。`--copies` 成比例增加初始订单量，设备与夹具容量固定。大批量会增大可达图和 RSS 计划长度。插单固定为两件阀体。
- 默认在仿真时刻 50 注入事件，同时新增订单并把尚未开始的阀体精镗从柔性中心（7）改接五轴铣床（11）。恰好同刻的派工排在事件之后。如果所选变迁跨过该时刻，先把在制品剩余时间推进至事件时刻，再重新调度。已经开始精镗的阀体保留原工位、剩余时间和夹具，直至进入检验。若初始批次早已完成，车间空闲等待插单。
- `throughput.json` 的 `completions` 每项含唯一工件 ID 和出站时刻。`firings` 是实际执行日志；`event` 包含插单 ID、在制品位置、占用旧路线的阀体和剩余加工时间。`nets/` 中可复核两阶段网络及事件后的完整 timed marking。相同产品在源队列中按编号取件。
- 纵轴为 `(N(t)-N(t-W))/W`，单位为件／仿真时间单位；窗口是左开右闭的 `(t-W,t]`。实验开始前完工数为零，每条线画至该方法最后观测时刻。固定窗口宽度、种子、初始批量和事件时刻后比较各方法。小批量轨迹会呈阶梯状。竖虚线为事件时刻。绘图输出 PNG、矢量 PDF 和 SVG。
- 所有方法叠加在同一坐标系中。默认显示事件前一个窗口至事件后三个窗口，传入 `--full` 可显示全程。标记表示从逐件完工日志计算出的吞吐量，相邻标记以直线连接。默认共用 5 个仿真时间单位的采样间隔（`--interval`），同时纳入事件时刻、各方法在显示范围内的观测终点、首次跌破事件前水平和首次恢复的精确时刻。
- 恢复统计使用完整事件时间戳。`recovery.csv` 包含每个方法在事件前一瞬间的吞吐量、首次低于该值及首次回到或超过该值的时刻、持续时间和观测边界。
