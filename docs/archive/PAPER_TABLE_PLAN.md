# Plan: the comparison table, its baselines, and the timing claim

Status: 2026-12-03. This file fixes the definitions, lists what is missing, and
records the cost of each step, so that the table can be built once with no
rework.

## 1. The table

| # | column | definition | source of truth |
|---|---|---|---|
| 1 | Petri-net model | the net family (Chen Fig.5 / Fig.6 / 2011 Big, xiong98, new4x3) | instance name prefix |
| 2 | lot size | the digit string of the instance, i.e. the initial token count at each job-entry place | instance name suffix |
| 3 | Optimal makespan | exact optimum of the timed reachable graph, label-setting Dijkstra over `(M, R)`; `-` if not yet proven | `runs/forge/optimum.json`, written by `tools/optimum.py` |
| 4 | Minimal makespan | best schedule the method produced **within its budget** | see below |
| 5 | Mean makespan | average makespan of the method's schedules **at the end of training** | see below |

Per-method definition of columns 4 and 5:

* **PDR (SPT / SRPT / LRPT / FIFO)**: one deterministic rollout per rule, so
  columns 4 and 5 coincide. A rule that deadlocks is reported as `deadlock`, not
  as a number, and is excluded from the "best PDR" row.
* **PPO / DQN**: column 4 is the best makespan over all training episodes
  (comparable to RSS's best-over-rounds: both are "best found within budget");
  column 5 is the mean over the last 10 % of episodes. A footnote also gives the
  deterministic greedy evaluation of the final policy, because a reviewer will
  ask whether column 4 is a lucky sample or a property of the policy.
* **RSS**: column 4 is the best value over all 48 rounds; column 5 is the mean
  over the **successful proposals of round 48 only** (the terminal policy), taken
  from the `draw` table where `terminal = 'completed'` and `J` is not null.

Red background: in each row, the cell with the lowest value in column 4 and the
cell with the lowest value in column 5. Ties are all marked.

Asymmetry to keep in mind: every method gets its "best found" for column 4 and its
"terminal policy quality" for column 5, which is the only definition that is
parallel across methods. Mixing "best over training" with "single greedy rollout"
would silently favour RSS.

## 2. What already exists, and what does not

Measured today:

| item | state |
|---|---|
| PDR SPT / SRPT / LRPT / FIFO | implemented (`lab/pdr.py` → `lab/exec.py::run_rule`); **not recorded** in any run report of the fleet; recomputed for all 20 instances today in `runs/fleet_2026_12_01/baseline_table.json` |
| PPO with the shipped pretrained weights (`PPO-greedy`) | implemented and evaluable (`rsi.rollout.make_nn_policy`); not recorded |
| PPO trained by us | trainer exists (`tools/train_ppo.py`, `rsi/ppo.py`, dense reward $-J/W$), never run on this instance list |
| DQN | **absent**, must be written |
| exact optimum | 7 of 20 instances (`ChenFig5_11/22/33/44/55`, `ChenFig6_111/222`); 13 missing |
| RSS min / mean | available in every fleet `record.sqlite`, extracted today |
| convergence curves | absent for PPO/DQN |
| timing | RSS per-round seconds recorded; RL not run yet |

## 3. Work items

1. **PDR table** — done for all 20 instances (`tools/baseline_table.py`,
   `--json`). Includes the deadlock flags. Cost: seconds.
1b. **Deadlock-safe PDR** — today's numbers are unfairly weak: the plain rules
   fire any enabled transition and 20 of the 80 (instance, rule) cells deadlock
   (`SPT`/`LRPT`/`FIFO` on `ChenFig5_22…55`, `ChenFig6_333/444`,
   `Chen2011Big_22222`), which a reader will read as a bad baseline rather than a
   property of greedy dispatching. The standard fix is to dispatch only over
   transitions that keep the marking inside the live set (the same shielding the
   RSS decoder already uses via `Index.live`), which makes every rule
   deadlock-free by construction. Report the safe variant as the PDR row and keep
   the naive variant as a footnote. Cost: one `Index` build per instance plus the
   rollouts; minutes.
2. **Exact optimum for the remaining 13** — `tools/optimum.py --cap N` per
   instance with a per-instance node budget; append to `runs/forge/optimum.json`
   only entries with `exact: True`. Known hard cases: `ChenFig6_333/444`,
   `new4x3_*`, `xiong98_*`, `Chen2011Big_11112/22222`. Expect several to exceed
   any sane budget; those cells stay `-` and the paper reports the best proven
   lower bound instead of a false optimum.
3. **PPO, 5000 episodes per instance** — reuse `tools/train_ppo.py`, add a
   `--episodes` budget that maps to `max-iters = ceil(episodes / episodes-per-iter)`.
   Outputs `train_log.jsonl` (reward, makespan, entropy, losses per iteration)
   and `summary.json` (convergence verdict). 20 runs on CPU.
4. **DQN, 5000 episodes per instance** — new `rsi/dqn.py` + `tools/train_dqn.py`
   reusing the *same* candidate-feature scorer, the *same* reward $-J/W$ and the
   same episode loop, so the only difference is the learning rule (replay buffer
   + target network + ε-greedy instead of on-policy GAE). 20 runs on CPU.
5. **Table generator** — extend `tools/baseline_table.py` with the PPO/DQN
   columns and emit LaTeX (`tools/paper_table.py`) with the red cells
   (`\cellcolor`), one row per (instance, method).
6. **Convergence figure** — one figure per algorithm with reward and loss in a
   single image (2 rows × 2 columns: PPO/DQN × reward/loss), the last-10 % window
   shaded, and a plateau marker; plus a 2×2 grid of four representative instances
   for the paper body and the remaining 16 in the appendix.

## 4. The timing claim

Raw wall clock is not a fair single number here: RSS evaluates a schedule with a
4B-parameter LLM on a GPU while PPO/DQN evaluate one with a small MLP on the CPU,
so a per-evaluation cost comparison would be apples to oranges in both
directions. Three measurements are recorded instead.

1. **Schedule evaluations to reach the reported minimal makespan.** RSS: the
   number of proposals evaluated up to the round in which the best first
   appeared (bootstrap pool 384 + 16 per round). PPO/DQN: the episode index at
   which their best was first reached. This is the sample-efficiency claim and it
   is hardware-independent.
2. **Wall clock to reach it**, measured on this machine for both, reported with
   the hardware in the caption. RSS: cumulative `round.seconds`; RL: cumulative
   iteration time interpolated by episode index.
3. **Total budget**, plus the amortisation note: the RSS anchor is one shared SFT
   adapter trained once, whereas every PPO/DQN number requires training from
   scratch per instance. That, not the per-instance wall clock, is the honest
   form of "RSS is fast"; the plan therefore also reports the one-off anchor cost.

## 5. Cost estimate

| step | unit cost | total |
|---|---|---|
| PDR, 20 instances | < 1 s each | done |
| optimum, 13 instances | 0.3 s – 2 min each for easy ones; unbounded for hard ones | ≤ 1 h with per-instance caps |
| PPO 5000 episodes × 20 | 2–15 min each on CPU (one core) | 1.5–4 h, parallelisable over cores |
| DQN 5000 episodes × 20 | 2–15 min each on CPU | 1.5–4 h, parallelisable |
| table + figure generation | seconds | — |

The GPU stays free for the RSS runs; all baselines are CPU jobs and can run in
parallel with each other.

## 6. Decisions taken by default (override on request)

* Column 4 for the learning baselines is "best over the 5000 episodes", with the
  greedy final-policy value in a footnote.
* Column 5 for the learning baselines uses the episodes as trained, i.e. with the
  exploration that was in force; a greedy-evaluation mean over 16 fresh rollouts
  is reported as a footnote so both readings are available.
* If 5000 episodes do not satisfy the existing convergence criteria
  (windowed makespan drift < 0.5 %, success-rate drift < 1 %, entropy not still
  collapsing), the run is extended and both the extension and the verdict are
  reported rather than claiming convergence.
* Instances whose exact optimum remains unproven are marked `-` in column 3 and
  excluded from "gap to optimum" statistics; they are never filled with the best
  known value under an "optimal" heading.
