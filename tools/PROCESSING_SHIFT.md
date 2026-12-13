# Chen2011Big 系列在线工时扰动实验

在远程 GPU 的 RSS-V2 工作目录执行。将交接包中的 run_processing_shift.py 和 PROCESSING_SHIFT.md 放入 tools/。沿用包含 result/ablation/ 和 docs/results/run_records/RSS/Chen2011Big/ 的版本，基于 2a9d2ec。不用 Toy Example，不改动原始 PN 文件，不训练无扰动对照，不干扰其他队列。

## 实验范围

| 实例 | 初始候选池最优工期 | 已归档 Full RSS 最终工期 |
|---|---:|---:|
| Chen2011Big_11112 | 77 | 44 |
| Chen2011Big_22222 | 114 | 61 |
| Chen2011Big_33333 | 193 | 99 |

每个实例独立加载自己的配置与模型，独立生成 384 个初始候选并做 3 轮自蒸馏，随后在线优化 48 轮，每轮 16 个提案。共 3 组扰动实验、144 个在线轮次、2,304 个在线提案。每个实例只运行一次。无扰动曲线从 result/ablation/rounds.csv 读取 full，用 summary.csv、configs.json、原始运行配置及 PN 文件校验值对齐实例。禁止将其他批量的参考解或历史策略注入训练。

## 运行

使用已安装 RSS 依赖的环境，在仓库根目录指定可用 GPU。已设置正确路径时沿用远端的环境变量。程序自动开启 Hugging Face 和 W&B 离线模式，计算阶段不需要 GitHub。按顺序预检并启动。

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
python -u tools/run_processing_shift.py --out runs/chen2011big_shift --check-only &&
python -u tools/run_processing_shift.py --out runs/chen2011big_shift
```

预检会检查历史配置、输入哈希、模型目录和已完成结果。正式训练在工作进程中检查 CUDA。默认按 11112、22222、33333 的顺序串行执行，每个批量独立进程。不要并发启动同一目录的第二个队列。已核验完成的实例会跳过。若某个实例目录存在而没有 verified.json，先检查进程与日志，保留未完成目录。确认该进程已退出后，将其目录改名归档再补该实例。脚本不支持从半个阶段恢复。

仅补一个批量时可指定 --lot，例如

```bash
python -u tools/run_processing_shift.py --out runs/chen2011big_shift --lot 22222
```

三组完成后需要单独重新核验、汇总或绘图时执行

```bash
python tools/run_processing_shift.py --out runs/chen2011big_shift --plot-only
```

## 事件和对照

所有实例均保持拓扑、容量与原批量不变。按 1 起始的库所编号，进入 P2、P17、P34、P36 的工序申请单容量资源 P37。

| 在线轮次 | 状态 | 四个工时 |
|---|---|---|
| 1–16 | 正常 | 5, 7, 3, 7 |
| 17–32 | 共享资源降速 | 10, 14, 6, 14 |
| 33–48 | 恢复正常 | 5, 7, 3, 7 |

扰动作用于规划轮次之间，每次完整调度从初始标识出发。该设计无法验证车间实际在制品的实时重排。每个批量内部，三个阶段复用策略及优化器对象。切换时重新构建与工时相关的索引和反馈，按旧工期选取最多 48 条不同的已验证执行序列，逐条精确重放，按新工期重新确定起点。重放成本单列，不计作新提案。切换后不再自蒸馏。内部阶段的轮次编号和局部采样种子分段设置，导出时用全局轮次。

归档不含第 16 轮模型和优化器快照，故扰动组从第 1 轮开始。报告实际前 16 轮差异，不得拼接历史曲线。历史运行没有同步重建档案，仅作参考。切换时工期的突变可能由重新计时产生。评估适应性时，请比较每一阶段内从重新计时后的起点到阶段末的改善，结合实际更新次数判断是否持续学习。

## 监控与交付

逐个查看 runs/chen2011big_shift/Chen2011Big_<批量>/ 下 before、slowdown、recovered 的 audit.json 及最终 verified.json。失败先报告实例、阶段和报错，不覆盖原数据，不擅自重跑其余已完成实验。

三组核验通过后，程序在 runs/chen2011big_shift/publication/ 生成三行 summary.csv、144 行 rounds.csv、三联图 processing_shift.pdf 和 processing_shift.png，以及各实例的协议、输入哈希、逐轮对照、配置与回放记录。按既有发布授权，将 publication/ 里的内容合入 result/processing_shift/Chen2011Big/ 并向 RSS-V2 提交，汇报完整 SHA 和路径。不要打包模型、数据库或缓存。

汇报各批量的前 16 轮差异、三阶段完成率和实际策略更新次数、工时变化后的重估起点、各阶段末最优工期、恢复所需轮数、最终相对于历史参考的工期变化。rounds_to_recover 为 0 表示恢复工时并重放后已经达到扰动前的最优工期，1–16 表示恢复后用多少轮首次达到，留空表示截至第 48 轮仍未达到。final_delta_pct 为正表示工期更长。没有改善或训练更新跳过时如实报告。
