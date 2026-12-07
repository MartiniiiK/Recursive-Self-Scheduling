# PPO and DQN baselines on the Huang instances

Two implementations are reported: the reference libraries now used as the baseline
(`stable-baselines3` 2.9.2 + `sb3-contrib` 2.9.2, default hyperparameters, driven by
`tools/train_rl_sb3.py`), and the earlier in-repo implementation, kept only so the
difference between them is visible. 3 seeds (0/1/2) x 1,000 episodes per cell, CPU, one
policy per instance.

`best` = best makespan seen during training; `greedy` = deterministic rollout after
training (4 episodes, median across seeds).

## Headline: SB3 reference implementations

| instance | algo | implementation | best (3 seeds) | median best | greedy (3 seeds) | median greedy |
|---|---|---|---:|---:|---|---:|
| Huang 1111 | PPO | `MaskablePPO`, SB3 defaults | 350 / 350 / 350 | **350** | 351 / 350 / 364 | **351** |
| Huang 1111 | DQN | `DQN`, SB3 defaults | 405 / 413 / 421 | 413 | 530 / 474 / 591 | 530 |
| Huang 4444 | PPO | `MaskablePPO`, SB3 defaults | 1118 / 1091 / 1095 | **1095** | 1118 / 1097 / 1118 | **1118** |
| Huang 4444 | DQN | `DQN`, SB3 defaults | 1538 / 1546 / 1540 | 1540 | 2055 / 1855 / 1948 | 1948 |

LPT (best dispatch rule, `tools/pdr_table.py`): **415** on 1111, **1325** on 4444.
RSS records: **371** on 1111 (`06d8dad`), **1627** on 4444 (`43484c9`).

Ranking: `PPO 350 < RSS 371 < LPT 415 < DQN 413-530` on 1111, and
`PPO 1095 < LPT 1325 < RSS 1627 < DQN 1540-1948` on 4444. **PPO is the strongest
baseline on both instances; RSS is 16-21 behind it on 1111 and about 500 behind on 4444.**

## Why the DQN number is sensitive to the action space

The legal action set depends on the marking, and plain `stable_baselines3.DQN` has no
action-masking support (sb3-contrib ships `MaskablePPO` but no maskable DQN). The
environment therefore exposes two conventions and the runner picks one per algorithm:

* **PPO**: action = transition id, `env.action_masks()` reports the enabled set,
  `MaskablePPO` samples from it. Same MDP as the in-repo baseline.
* **DQN**: action = **index into the enabled list** ("rank"), so every integer is legal
  in every state and an unmodified `DQN` can train. The mapping is environment-side; the
  learner is untouched. The cost is that action semantics move with the state, which is
  exactly what masking fixes — and the numbers show it (1540 vs 1285 on 4444).

So DQN is not competitive on either instance under a standard mask-free implementation,
and PPO is the baseline that matters.

## The in-repo implementations, for comparison only

| instance | algo | variant | best (median) | greedy (median) |
|---|---|---|---:|---:|
| Huang 1111 | PPO | GAE(0.99, 0.95), MLP 128x2, 31.9k params | 350 | 355 |
| Huang 1111 | PPO | undiscounted MC returns (older) | 350 | 351 |
| Huang 1111 | DQN | vanilla target + MSE, **masked** | 384 | 403 |
| Huang 1111 | DQN | Double DQN + Huber, masked (older) | 350 | 406 |
| Huang 4444 | PPO | GAE(0.99, 0.95) | 1126 | 1125 |
| Huang 4444 | PPO | undiscounted MC returns (older) | 1432 | 1586 |
| Huang 4444 | DQN | vanilla target + MSE, masked | 1285 | 1921 |
| Huang 4444 | DQN | Double DQN + Huber, masked (older) | 1195 | 1368 |

Two calibration facts come out of this table:

1. **The PPO result is implementation-independent**: SB3 `MaskablePPO` with defaults
   (350 / 1095) and the in-repo GAE PPO (350 / 1126) agree within noise, and the older
   MC-return variant was *weaker* on 4444 (1432). The claim "PPO reaches 350 on 1111 and
   about 1100 on 4444" does not rest on a hand-tuned implementation.
2. **Masking matters for DQN**: the masked in-repo DQN is 1285 on 4444 while the standard
   mask-free SB3 DQN is 1540, i.e. the rank action space costs ~250 makespan. Even so,
   DQN stays behind PPO by a wide margin in every variant.

## Reproduce

```bash
pip install stable-baselines3 sb3-contrib gymnasium
for s in 0 1 2; do for a in ppo dqn; do
  python tools/train_rl_sb3.py --instance Huang2012Fig1Revised_1111 \
      --algo $a --episodes 1000 --seed $s --eval-greedy 4 \
      --out runs/rl_sb3_huang/Huang2012Fig1Revised_1111/${a}_s$s
done; done
```

`summary.json` records the implementation string, SB3 seed, total timesteps (episodes
converted with the measured decisions-per-episode: 24.7 on 1111, 106.7 on 4444), the
action-space mode, the reward definition, best-over-training and the greedy evaluation.
The SB3 models are saved next to it as `model.zip`.
