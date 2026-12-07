# PPO and DQN baselines on the Huang instances (textbook versions)

These are the two RL references used for comparison, restricted to the plain
implementations: **PPO with GAE**, **DQN with the vanilla TD target and an MSE loss**.
3 seeds x 1,000 episodes per cell, seed 0/1/2, CPU, per-instance training.

## What was removed

Two earlier settings were stronger than the textbook algorithms and have been removed
from the defaults (they remain available behind flags so the old numbers stay
reproducible):

| item | before | now | flag to restore |
|---|---|---|---|
| PPO return estimate | undiscounted Monte-Carlo returns, `gamma=1.0` | bootstrapped **GAE** with `gamma=0.99`, `lambda=0.95` | `--returns mc --gamma 1.0` |
| DQN target | Double DQN (`argmax` from the online net) | vanilla `r + gamma * max_a Q(s', a)` from the target net | `--dqn-variant double` |
| DQN loss | Huber / smooth-L1 (`beta=1.0`) | **MSE** | `--huber 1.0` |

Also fixed while touching the DQN target: the bootstrap `argmax` is now masked to the
enabled transitions of the next state (it previously argmaxed over all transitions,
including disabled ones, which is simply wrong for a state-dependent action space).
This is a correctness fix, not a strengthening.

## Numbers

`best` = best makespan seen during training; `greedy` = deterministic rollout after
training. Both are reported because they answer different questions.

| instance | algo | best (3 seeds) | median best | greedy (3 seeds) | median greedy |
|---|---|---:|---:|---|---:|
| Huang 1111 | PPO | 350 / 350 / 374 | **350** | 355 / 350 / 377 | **355** |
| Huang 1111 | DQN | 371 / 391 / 384 | 384 | 360 / 403 / 444 | 403 |
| Huang 4444 | PPO | 1124 / 1126 / 1126 | **1126** | 1147 / 1125 / 1125 | **1125** |
| Huang 4444 | DQN | 1285 / 1327 / 1251 | 1285 | 2049 / 1815 / 1921 | 1921 |

LPT (best dispatch rule, recomputed with `tools/pdr_table.py`): 415 on 1111, 1325 on 4444.

## What this changes

1. **The "PPO with MC returns is an enhancement" hypothesis is wrong on 4444.** Switching
   from MC/`gamma=1.0` to textbook GAE *improved* PPO there from 1432 best to **1124**
   (−308), and greedy from 1586 to **1147**. On 1111 the two variants are equivalent
   (350 either way). GAE is a variance-reduction device for credit assignment, not a
   free win; here it helps a lot on the long-horizon instance.
2. **Removing Double DQN + Huber did weaken DQN**, as intended: on 4444 greedy went from
   1368 to ~1921 (median), best from 1195 to 1285; on 1111 greedy improved
   (406 -> 403 median, but seed 0: 406 -> 360) while best got worse (350 -> 384).
3. **PPO is now the strongest baseline on both instances**, not DQN:

| instance | best baseline | RSS record | gap |
|---|---|---:|---:|
| Huang 1111 | PPO 350 (greedy 350-355) | 371 (`06d8dad`) | **+16 to +21 worse** |
| Huang 4444 | PPO 1124-1147 (greedy 1125) | 1627 (`43484c9`) | **+480 worse** |

So the honest summary is: on these two instances RSS is still behind a well-implemented
PPO, and the earlier claim that RSS beats the RL baselines does not survive the
restriction to plain PPO/DQN.

## Reproduce

```bash
export LD_LIBRARY_PATH=/home/kyle/anaconda3/lib:$LD_LIBRARY_PATH   # this server
for s in 0 1 2; do
  for a in ppo dqn; do
    python tools/train_rl_state.py --instance Huang2012Fig1Revised_1111 \
        --algo $a --episodes 1000 --seed $s --out runs/rl_plain_huang/1111/$a_s$s
  done
done
```

Each run writes `train_log.jsonl`, `summary.json` and `policy.pt`. `summary.json`
records `algorithm: {gamma, returns, gae_lambda, dqn_variant, dqn_loss, huber_beta}`
so the version of each number is in the artifact.
