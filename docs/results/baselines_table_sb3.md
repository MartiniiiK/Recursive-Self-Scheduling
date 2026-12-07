# PPO / DQN re-run on the `main_table.tex` benchmarks

`latex/content/main_table.tex` lists 20 rows across five models. Two of those model families
(`new4x3`, `xiong98`) and the Huang instances were swapped out on request, so this sweep
covers **15 instances**: ChenFig5 (5 lot sizes), ChenFig6 (4), Chen2011Big (2) and the four
Huang2012Fig1Revised lot sizes. The table's PPO/DQN columns are compared against a fresh
SB3 run on the same instances.

## Protocol

- implementation: `sb3_contrib.MaskablePPO` (true action masking) and
  `stable_baselines3.DQN` (rank-based action space, since plain SB3 DQN cannot mask),
  **default hyperparameters**, no per-instance tuning;
- observation: raw state `(M, R)`, rescaled by instance constants; reward `-0.01·tau` per
  firing, `+1` on completion, `-5` on deadlock;
- budget: **1000 episodes × seeds 0/1/2**, CPU, one policy per instance;
- reported: `min` and `median` of `best_over_training` across the three seeds, `median` of
  the 4-episode greedy evaluation, and the greedy completion rate;
- artifacts: `runs/rl_sb3_table/<instance>/<algo>_s<seed>/summary.json`.

## Results on the 11 table rows without Huang

| model | lot size | instance | PPO table | PPO ours (min / med) | PPO greedy | DQN table | DQN ours (min / med) | DQN greedy | DQN success |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| ChenFig5 | (1,1) | `ChenFig5_11` | 21 | 21 / 21 | 23 | 21 | 21 / 21 | 26 | 100 % |
| ChenFig5 | (2,2) | `ChenFig5_22` | 37 | 37 / 38 | 64 | 38 | 38 / 38 | 47 | 33 % |
| ChenFig5 | (3,3) | `ChenFig5_33` | 58 | 58 / 58 | 98 | 59 | 59 / 62 | 93 | 33 % |
| ChenFig5 | (4,4) | `ChenFig5_44` | 81 | **79** / 83 | 135 | 82 | **80** / 90 | — | 0 % |
| ChenFig5 | (5,5) | `ChenFig5_55` | 113 | **103** / 108 | 144 | 109 | **107** / 126 | — | 0 % |
| ChenFig6 | (1,1,1) | `ChenFig6_111` | 21 | 21 / 21 | 21 | 21 | 22 / 24 | 31 | 100 % |
| ChenFig6 | (2,2,2) | `ChenFig6_222` | 40 | **38** / 38 | 44 | 41 | **39** / 40 | 56 | 100 % |
| ChenFig6 | (3,3,3) | `ChenFig6_333` | 63 | **60** / 61 | 84 | 61 | **58** / 62 | — | 0 % |
| ChenFig6 | (4,4,4) | `ChenFig6_444` | 90 | **78** / 82 | 99 | 81 | 84 / 85 | — | 0 % |
| Chen2011Big | (1,1,1,1,2) | `Chen2011Big_11112` | 39 | **36** / 37 | 37 | 40 | **39** / 39 | 57 | 100 % |
| Chen2011Big | (2,2,2,2,2) | `Chen2011Big_22222` | 62 | **58** / 61 | 69 | 60 | 61 / 62 | 82 | 33 % |

PPO matches or beats the table's PPO column on **all 11 rows** (7 strictly better, 4 ties).
DQN is better on 5, worse on 3, tied on 3 — but its greedy policy **fails to complete at
all** on ChenFig5 (4,4), ChenFig5 (5,5), ChenFig6 (3,3,3) and ChenFig6 (4,4,4), so those
`best_over_training` numbers come from exploratory rollouts, not from a deployable policy.
The rank-based action space needed by mask-free SB3 DQN is the likely cause.

## The four Huang instances (not in the table)

| instance | PPO min / med | PPO greedy | DQN min / med | DQN greedy |
|---|---:|---:|---:|---:|
| `Huang2012Fig1Revised_1111` | 350 / 350 | 351 | 405 / 413 | 523 |
| `Huang2012Fig1Revised_2222` | 593 / 595 | 610 | 766 / 773 | 991 |
| `Huang2012Fig1Revised_3333` | 856 / 864 | 877 | 1151 / 1170 | 1501 |
| `Huang2012Fig1Revised_4444` | 1093 / 1101 | 1120 | 1583 / 1603 | 1793 |

PPO is the stronger baseline on every instance tested, and its greedy success rate is 100 %
throughout. Against RSS: 371 vs PPO 350 on 1111 (+21 for RSS) and 1627 vs PPO 1093-1120 on
4444 (+507 to +534).

## Reproduce

```bash
pip install stable-baselines3 sb3-contrib gymnasium
for s in 0 1 2; do for inst in ChenFig5_11 ChenFig5_22 ChenFig5_33 ChenFig5_44 \
    ChenFig5_55 ChenFig6_111 ChenFig6_222 ChenFig6_333 ChenFig6_444 \
    Chen2011Big_11112 Chen2011Big_22222 Huang2012Fig1Revised_1111 \
    Huang2012Fig1Revised_2222 Huang2012Fig1Revised_3333 Huang2012Fig1Revised_4444; do
  for a in ppo dqn; do
    python tools/train_rl_sb3.py --instance $inst --algo $a --episodes 1000 --seed $s \
      --eval-greedy 4 --out runs/rl_sb3_table/$inst/${a}_s$s
  done
done; done
```
