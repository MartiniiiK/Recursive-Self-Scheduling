# Toy example · RSS 调度与扰动

按车间仿真时刻插单、改道并比较各方法滚动吞吐量，见[连续生产扰动实验](THROUGHPUT.md)。
服务器全方法实验入口为 `run_reentrant_suite.py`，一次运行生成回流加工场景的吞吐量曲线、总完工时间和固定时刻产量对比。

在远程服务器运行 **run_shift.py**，在绘图机上运行 **figure1.py**。两者通过一个文件 `figure1_data.json` 交接。该目录包含两套 timed Petri net、经模拟器复核的 OPT 证书和此例使用的 I2E 实现。建议从本仓库根目录执行以下命令。

## 1. 在服务器上生成结果

使用支持 CUDA 的 PyTorch 环境、NumPy 和支持 Qwen3 的 Transformers。训练依赖见 requirements.txt。正式实验默认 48 轮，每轮 16 个 proposal，8 个 guided、8 个 open。以下命令中的模型和适配器路径替换为服务器上的实际位置，输出目录取一个新名字。

```bash
python "toy example/run_shift.py" \
  --model /path/to/Qwen3-4B-Instruct-2507 \
  --init-ckpt /path/to/adapter.pt \
  --seed 17 --rounds 48 --slots 16 \
  --out runs/fixture_shift_seed17
```

省略 `--init-ckpt` 会从基座模型及零初始化 LoRA 开始，再按协议生成初始化池并自蒸馏。为与论文设置一致，请显式传入实际使用的模型和权重。可用 `--micro-batch` 调整内存开销。脚本结束时会打印候选总数及导出的文件位置。默认运行应有 768 个正式候选；重复候选和失败 slot 均保留。

- **携带至绘图机**：`runs/fixture_shift_seed17/figure1_data.json`。包含轮次、slot、阶段、策略版本、执行状态、makespan、两个 OPT、首个事后 proposal 的原始 prompt、检索证据及同轮选定意图。
- **留在服务器**：`FixtureBase/record.sqlite` 和 `FixtureShift/record.sqlite` 保存各自阶段的 prompt、拟议与执行 firing sequence、逐轮检索和更新记录。`phase.json` 记录策略跨阶段的版本。`FixtureShift/event_revalidation.json` 列出迁移并重新执行的初始化轨迹。
- **CPU 流程检查**：以下命令使用脚本策略，仅用于验证数据流。它生成与 GPU 运行相同格式的结果，图上会标记 scripted-policy pilot。

```bash
python "toy example/run_shift.py" --no-model --rounds 4 --slots 8 \
  --bootstrap-pool 12 --seed 17 --out runs/fixture_smoke
```

## 2. 拿到结果后画图

绘图机只需 Python、NumPy 和 Matplotlib。可用 `python -m pip install "numpy>=1.24" "matplotlib>=3.8"` 安装。把 JSON 下载到本地，然后执行：

```bash
python "toy example/figure1.py" ./figure1_data.json --out ./figure1
```

若还需要可编辑的 PowerPoint，安装 `python-pptx>=1.0` 后在绘图命令末尾加 `--pptx`，即可生成含原生 XY 数据系列的 `figure1.pptx`。

输出为 `figure1/figure1.png` 和可用于 LaTeX 的矢量 `figure1/figure1.pdf`。每个点对应一个已验证 proposal，横向偏移按 slot 固定，仅用于显示重叠点。实线连接各轮最小可行 makespan，允许回升。失败 slot 用轴下叉号表示，整轮失败则折线断开。两阶段使用不同颜色；分界处摘录实际输入，并显示 selector 当轮的选择，包括 Abstain。

## 系统与事件

初始订单为 3 件壳体、3 件阀体和 2 件载板。五台加工 / 检验设备各有一个工位。检验前的缓冲区容量为 1，两套同型精密夹具共享。括号内为加工时长：

- 壳体持夹具上五轴铣床 (5)，在柔性中心 (8) 或原铣床 (12) 镗削，再磨削 (9)。转入缓冲区时释放夹具，随后检验 (12)。
- 阀体持夹具在柔性中心加工 (6)、清洗 (4)、回到柔性中心精镗 (7)，直接进入检验 (9) 时释放夹具。
- 载板先铣削 (4)、清洗 (6)、磨削 (5)，再经缓冲区进入检验 (10)。

下游被占时，上游设备继续被工件占用。检验站究竟先接收缓冲区中的载板，还是来自直接路径的阀体，会影响磨床与夹具何时释放。网络有 28 个库所、19 个变迁。两个版本的可达标识数分别为 11,743 和 18,574。

第 24 轮搜索结束后，订单增加两件阀体，阀体精镗从柔性中心改接五轴铣床，工时从 7 变为 11。横轴为**规划轮次**；车间尚未执行物理计划，每阶段 proposal 都从相应初始标识排完整订单。完整 firing 数从 45 增至 55。切换时保留同一个内存 policy；最多四条不同的旧动作序列补入新工件后，在新网络重新解码、执行并核验，供下一阶段检索。重建与拓扑绑定的索引，清空旧的次序偏好和采样队列。阶段二不额外执行初始化采样或 SFT。

## OPT 与代码

两阶段的最优 makespan 分别为 **98**、**118**。对应证书保存 CP-SAT 上下界、原始网络指纹及最优 firing sequence，图表导出时会比对指纹。需要重建网络和证书时，安装 `ortools==9.15.6755` 并运行：

```bash
python "toy example/cell.py"
python "toy example/certify.py"
```

`runtime/` 为本案例与本地 pilot 共用的 I2E 代码快照，包含 TPN 执行器、策略、replay 和意图生成；模型与适配器从命令行指定。绘图程序独立于这一运行时。
