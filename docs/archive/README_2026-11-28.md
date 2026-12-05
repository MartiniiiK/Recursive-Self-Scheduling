# PN_SPIRAL RSI lab

Read-only workspace around the extracted `PN_SPIRAL` project, plus the new
recursive-self-improvement (RSI) scheduling framework.

## 2026-12-04: this tree is now `RSS`

The working tree was renamed from `pnspiral_lab` to `RSS`, and every absolute path
inside it (`/home/kyle/pnspiral_lab` -> `/home/kyle/RSS`) was rewritten, so scripts
that hard-code the tree root still resolve.  The portable release is no longer kept
as a second copy: `python tools/build_rss_release.py` regenerates it into
`/home/kyle/RSS_release` on demand from this tree plus `docs/RELEASE_README.md` and
`docs/PROMPTS.md`.

The paper source lives in [`latex/`](latex/): `aaai.tex` is the main file,
`content/` holds the sections plus `main_table.tex` (generated from
`runs/paper/table_main.tex`), and `fig/` holds the figure placeholders.

The section below describes the 2026-11-28 mainline and is kept as history; the
current loop and its results are in `runs/INDEX.md`.

## 2026-11-28 mainline: `lab/`

The active experiment is specified in
[`EXPERIMENT_DESIGN_2026-11-28.md`](EXPERIMENT_DESIGN_2026-11-28.md).  `rsi/` is
kept as the engine (simulator, recorder, Qwen3-4B LoRA categorical head, frozen
seed library); `lab/` is the new line built on it.

**接手先读**：[`PN_RSI_ALGORITHM_AND_CODE_2026-11-29.md`](PN_RSI_ALGORITHM_AND_CODE_2026-11-29.md)
——现行算法、逐文件说明、工作流、已知缺陷与交接清单。

| 文件 | 作用 |
|---|---|
| `lab/spec.py` | 实例身份（系统 × lotsize）、固定划分、预算与成本口径 |
| `lab/exec.py` | 提案执行：从零生成 / 锚点编辑 / 分支后缀；拒绝位置、独立回放 |
| `lab/tree.py` | 容量受限前缀树 Replay Buffer：精确状态索引、分叉证据、剪枝与累计计数 |
| `lab/ledger.py` | 每实例受保护最优、轮次表、回放校验 |
| `lab/evidence.py` | `none` / `frozen` / `tree` 三种证据块，模板版本化 |
| `lab/astar.py` | 预算受限 A* 与证书状态（可采纳启发式） |
| `lab/rounds.py` | 轮级递归驱动与三臂对照 |
| `lab/ablate.py` | H1 更新幅度 / H2 组内探索 / H3 优势定位 三项消融 |
| `lab/report.py` | 逐轮表、实例小结、配对比较、消融诊断表 |

```bash
# 0) CPU 正确性自检（先跑这个）
python tools/lab_selftest.py

# 1) A* 对照（CPU，预算受限）
python tools/lab_astar.py --instances Chen2011Big_11112 Chen2011Big_33333 \
    --node-budget 200000 --time-budget 600

# 2) 三项机制消融（固定库 + 共享 SFT 起点）
python tools/lab_ablation.py --axis h1 --variant epochs1 --seed 0
python tools/lab_ablation.py --axis h2 --variant temp1.3 --seed 0
python tools/lab_ablation.py --axis h3 --variant branch --seed 0

# 3) 轮级对照：无证据 / 冻结库 / 前缀树
python tools/lab_rounds.py --arms none,frozen,tree \
    --instances Chen2011Big_11112 Chen2011Big_33333 ChenFig6_444 new4x3_2222 \
    --rounds 6 --candidates 4 --seed 0 --out runs/lab/rounds_s0
```

## 旧版（保留，勿作为新结论的依据）

```
/home/kyle/PN_SPIRAL_ext/PN_SPIRAL   # extracted archive, never modified
/home/kyle/RSS
  core.py                 # thin adapter: frozen policy, Sim wrapper, rollouts
  probe_headroom.py       # how much makespan 1/2-step lookahead can recover
  rsi/
    features.py           # 12 interpretable candidate features per enabled transition
    program.py            # DispatchProgram (weights + overrides), seeds, Archive
    evaluator.py          # deterministic simulation = the only judge
    proposer.py           # EvoProposer + LLMProposer (OpenAI-compatible)
    loop.py               # the RSI loop, global memory, meta-reflection
  run_rsi.py              # CLI driver
  render_report.py        # report.json -> markdown
  DESIGN.md               # formal problem statement + framework + experiment protocol
  runs/                   # logs and reports
```

## Quick start

```bash
cd /home/kyle/RSS

# baseline makespans only
python probe_baseline.py

# full RSI run on a few instances
python run_rsi.py --instances ChenFig6_111 new4x3_2222 Chen2011Big_33333 --budget 60

# two passes: pass 2 reuses the accumulated memory, measuring whether the *improver*
# got better (gain per programme evaluation must rise)
python run_rsi.py --passes 2 --budget 60

# render a report
python render_report.py runs/<dir>/report.json
```

## Using a real LLM as the mutation operator

Export an OpenAI-compatible endpoint and the loop switches automatically:

```bash
export RSI_LLM_BASE_URL=https://api.deepseek.com/v1
export RSI_LLM_MODEL=deepseek-chat
export RSI_LLM_API_KEY=sk-...
python run_rsi.py --passes 2 --budget 40
```

If the endpoint is unreachable or returns unusable JSON, every call falls back to the
built-in evolutionary operator, so a run never stalls.

## Notes on the extracted project

The shipped checkpoints in `LlamawithLora/summary/Training_result_03/Models` were trained
*without* the LLM critic, so `Config.USE_LLM_CRITIC` is forced to `False`; otherwise
`Network.py` tries to load Llama-2-7b and fails.
