# RSS delivery package — 2026-12-03

Recursive self-scheduling (RSS) on Petri-net job shops: the code, every experiment
artefact, and the result tables.

## What is inside

| path | what it is |
|---|---|
| `code/working/` | the working tree that produced every number (`lab/`, `rsi/`, `tools/`, `config/`, `core.py`, design notes) |
| `code/release/` | the portable tree: only the modules the loop reaches, absolute paths replaced by package-relative defaults, plus `README.md` and `docs/PROMPTS.md` |
| `results/paper/` | **the tables**: `table_main.md` / `table_main.tex` (one row per instance and method), `table_pdr.md` (five rules, deadlocks included), `table_timing.md` (budget and wall clock), `table_optimum.md` (exact-optimum record), and the two convergence figures |
| `results/fleet_2026_12_01/` | the 23 RSS runs: `record.sqlite.gz` (gunzip, then sqlite3), `report.md`, `rounds.jsonl`, `bootstrap.json`, one `.log` per run |
| `results/rl_baselines/`, `results/rl_baselines_ext/` | PPO and DQN: `summary.json` (best, last-10 %, greedy, wall clock, convergence verdict), `train_log.jsonl` (per-iteration makespan, return, loss, entropy or epsilon, wall time), run log. Model weights excluded |
| `results/pdr_table.json` | the five dispatching rules per instance, with the outcome of each run (`completed` / `deadlock`) |
| `results/mcts_table.json` | Cost-MCTS: budget, per-policy seed cost, best cost |
| `results/forge/optimum_capped.json` | the exact-optimum search: value if proved, otherwise the reason it stopped |
| `weights/WEIGHTS.md` | the weight files that are **not** shipped, with size and SHA256 |
| `PROVENANCE.txt` | build time, source paths, git commit, Python version |

## The protocols behind the numbers

**RSS** — agent_proposal/v2.2, 48 rounds × 16 proposal slots, seed 1, frozen SFT
anchor `runs/multi5/Chen2011Big_11112/sft.pt` (LoRA r=16), policy update every 8
rounds. `minimal` = best over all rounds; `mean` = mean of round 48's successful
proposals (`terminal = 'completed'`, replay verified). 1152 schedule evaluations
per instance in total.

**PDR** — five classic rules, each a deterministic rollout: FIFO (the job waiting
longest, by the clock at which its token entered its place), SPT / LPT (operation
processing time), SRPT / LRPT (remaining work of the job). Ties are broken by
waiting time, then transition index. The rules are **not** shielded against
deadlock: a deadlock is recorded as an outcome, because that is what greedy
dispatching does on these nets.

**MCTS** — Cost-MCTS, 300 iterations per default policy, five default policies
tried per instance (the best PDR rule there plus the rest as fallbacks), 5-minute
wall limit per policy. It returns one deterministic schedule, so it has no mean
column.

**PPO / DQN** — the same episode loop (`rsi.traj.run_episode`), the same 12
candidate features, the same network (`rsi.ppo.CandidatePolicy`, one score per
candidate) and the same reward (per-step credit `-delta / norm`, which telescopes
to `-J / norm`). Only the update rule differs: clipped policy gradients versus
epsilon-greedy Q-learning from a replay buffer with a target network. 5000
episodes per instance; the 25 of 40 runs that had not plateaued by then were
retrained at 20000 episodes, and the extended run is the one quoted.

**Optimal makespan** — label-setting Dijkstra over the timed reachable graph, ten
minutes per instance. Fourteen of twenty are proved; six expired at the limit and
are reported as `--`, with the states expanded and the (very loose) frontier bound.

## Results at a glance

Twenty instances, five methods. The full table with row-wise minima in bold is
`results/paper/table_main.md`; `results/paper/table_optimum.md` records the
exact-optimum search, and the notes under the table explain every empty cell:

* `optimal` is empty on six instances because the proof did not finish in ten
  minutes (`Chen Fig.6 3,3,3` 1.65 M states, `Chen Fig.6 4,4,4` 1.52 M,
  `Chen 2011 Big 1,1,1,1,2` 0.48 M, `Chen 2011 Big 2,2,2,2,2` 0.34 M,
  `new4x3 2,2,2,2` 1.36 M, `xiong 98 2,2,2,2` 1.41 M);
* `PDR` is empty on `Chen Fig.6 3,3,3` and `4,4,4` because all five rules deadlock
  there;
* `mean` is empty for MCTS and PDR on every instance because both end with a single
  deterministic schedule rather than a distribution.

## Reproduce

```bash
# one RSS run
python rss/cli/run_rss.py --instance new4x3_2221 --out runs/check \
    --model /path/to/Qwen3-4B-Instruct-2507 \
    --init-ckpt runs/multi5/Chen2011Big_11112/sft.pt --seed 1 --rounds 48 --slots 16

# the baselines
python tools/pdr_table.py --all-rss
python tools/mcts_table.py --all-rss --iters 300 --minutes 5
python tools/train_rl.py --instance ChenFig6_444 --algo ppo --episodes 5000 --out runs/x
python tools/rl_extend.py --launch --episodes 20000 --parallel 8
python tools/optimum.py --instances <names> --minutes 10 --cap 20000000 \
    --out runs/forge/optimum_capped.json

# the tables and the figures
python tools/paper_table.py
python tools/paper_figures.py

# rebuild this package
python tools/build_package.py --tar
```

## Provenance

Python 3.14, torch 2.13.0+cu130, transformers 5.23.0. One RTX 4090 (24 GB) for the
RSS runs; the learning baselines ran 12-way parallel on CPU (32 cores), 1.9 h
sequential-equivalent for the 5000-episode protocol plus the 20000-episode
extensions. Every aggregate can be recomputed from `results/`.
