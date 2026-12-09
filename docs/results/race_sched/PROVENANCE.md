# RACE-Sched and four baselines on `ChenFig5_22` and `ChenFig6_222`

Five methods per instance, executed on the RSS timed Petri net by
`race_sched_reproduction/run_pn.py` from branch `repro/race-sched` at commit
[`5eeefc9`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/5eeefc93a992617370873e6e0a689d94e84f7b17).
`race`, `llm-direct` and `reflecsched` drive the local Qwen3-4B-Instruct-2507; the four
added here (`dan`, `iddqn`, `ppo-oc`, `hmpsac`) do not touch the language model.

| instance | method | makespan | decisions | Σ increments | replay verified | mask | filtered |
|---|---|---:|---:|---:|---|---|---:|
| `ChenFig5_22` | **dan** | 43.0 | 24 | 43.0 | True | `live` | 9 |
| `ChenFig5_22` | **iddqn** | **35.0** | 24 | 35.0 | True | `live` | 6 |
| `ChenFig5_22` | **ppo-oc** | 37.0 | 24 | 37.0 | True | `live` | 5 |
| `ChenFig5_22` | **hmpsac** | 38.0 | 24 | 38.0 | True | `live` | 6 |
| `ChenFig5_22` | race | 48.0 | 24 | 48.0 | True | `live` | 4 |
| `ChenFig6_222` | **dan** | **42.0** | 32 | 42.0 | True | `live` | 8 |
| `ChenFig6_222` | **iddqn** | 50.0 | 32 | 50.0 | True | `live` | 0 |
| `ChenFig6_222` | **ppo-oc** | 51.0 | 32 | 51.0 | True | `live` | 0 |
| `ChenFig6_222` | **hmpsac** | 51.0 | 32 | 51.0 | True | `live` | 0 |
| `ChenFig6_222` | race | 68.0 | 32 | 68.0 | True | `live` | 1 |

Every run completed, every transition list is 0-based, and in all ten records the clock
increments sum exactly to the reported makespan.

Exact commands (branch defaults: `--seed 7`, `--interval 8`, `--action-mask live`,
`--train-episodes 1`, `--train-instances ChenFig5_11`):

```bash
# ChenFig5_22 - instance files ship with the branch
for m in dan iddqn ppo-oc hmpsac; do
  python -u run_pn.py "$m" --instance ChenFig5_22 --output runs/four/ChenFig5_22/$m
done

# ChenFig6_222 - instance files come from the RSS PNfiles directory
for m in dan iddqn ppo-oc hmpsac; do
  python -u run_pn.py "$m" --instance ChenFig6_222 \
    --pn-files /home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles \
    --output runs/four/ChenFig6_222/$m
done
```

## What each of the four actually is

| method | what ran |
|---|---|
| `dan` | Wang et al.'s released FJSP-DRL code (`wrqccc/FJSP-DRL`) at its pinned commit, imported live: `dan.py` puts the checkout on `sys.path` and constructs the official `FJSPEnvForSameOpNums` with the released SD2 10×5 PPO weights. Each dispatch projects the residual visible shop onto that static sub-problem and takes the highest-scoring legal branch; RSS still executes the transition and supplies the clock. |
| `iddqn` | Re-implementation in `learning.py` (dueling network, online and target heads, TD-error-weighted replay, 12 composite dispatch rules as the action set). **Not** the authors' code. Trained one episode per stage on `ChenFig5_11` before the measured episode, which is the branch default. |
| `ppo-oc` | Re-implementation in `learning.py` (learned option policy, termination probability, in-option rule, value head; PPO on the joint decision likelihood). **Not** the authors' code. Same one-episode-per-stage training. |
| `hmpsac` | Re-implementation in `learning.py` (three actor–critic lower-level objective workers, frozen, plus a discrete-SAC upper selector; lower-level objectives are elapsed time, a WIP waiting/processing proxy and allocated processing time). **Not** the authors' code. Same one-episode-per-stage training. |

Because `iddqn`, `ppo-oc` and `hmpsac` are re-implementations trained for **one episode**
on **one** instance, these numbers are a smoke-level comparison, not a tuned baseline. The
branch README says as much and points at `--train-instances` / `--train-episodes` for
anything stronger. `dan` is different in kind - it runs the released network and weights -
and it is the strongest of the four on both rows (43 and 42).

## Comparison with RSS on the same two rows

RSS numbers come from `docs/results/main_table_31b0561/` (branch `RSS-V2`, commit
`31b0561`, same instances, 48 rounds x 16 slots, seed 1):

| instance | RSS best | best of the four | race |
|---|---:|---:|---:|
| `ChenFig5_22` | **35** | **35** (iddqn) | 48 |
| `ChenFig6_222` | 44 | 42 (dan) | 68 |

On `ChenFig5_22` the strongest baseline here ties RSS at 35; on `ChenFig6_222` `dan` is 2
better than RSS's 44. Both statements compare a single episode of a one-episode-trained
policy against a 768-proposal search, so they are not equal-budget comparisons.

## Environment and provenance

- branch `repro/race-sched`, commit `5eeefc9`, checked out as a separate git worktree
  (`/home/kyle/RSS_race`) so the `RSS-V2` tree was not disturbed.
- upstream sources pinned by `upstream.py`:

| key | repository | pinned commit | used by |
|---|---|---|---|
| `bench` | `dsbx7/DynaSchedBench` | `08975bf4a0473c5dff9177393bc6743db9ddc946` | `activate()`, `gp` |
| `race` | `cls1277/RACE-Sched` | `e44c3aa92f29d93208c3942d6d704216c1d06e62` | `race` |
| `dan` | `wrqccc/FJSP-DRL` | `2cf81b13f5044451e78cf780f8fb3e7eeac054c1` | `dan` |
| `hmpsac` | `Linshan-Ding/HMPSAC_Fluid_Model_MOMDFJSP` | `43f625d6e12e0123ed58999c059f4f12feab479e` | reference only; the PN adaptation is local |

  `iddqn`, `ppo-oc` and `hmpsac` need no upstream checkout at run time. The `hmpsac`
  repository is documented by the branch README as the source of the original environment
  and weights, whose state and action space do not transfer to the PN.
- **Disclosure:** the host's egress measured 18-45 KiB/s (confirmed against a non-GitHub
  endpoint at 43 KiB/s), so `bench`, `race` and `dan` were fetched through the
  `ghfast.top` GitHub mirror at 360-884 KiB/s. Because that is third-party transit, every
  pinned revision was re-verified with `git rev-parse HEAD` after the fetch and all match
  `upstream.py`.
- Stack: Python 3.14.4, numpy 2.5.2, torch 2.13.0+cu130, transformers 5.23.0.
  `requirements.txt` pins `numpy<2` and two older scipy/matplotlib versions that have no
  Python 3.14 wheels, so the remaining requirements were installed without touching numpy
  or torch. `pymoo` is absent, so the MOO and hybrid calibrator warnings appear in the
  logs; neither is used by these four methods.

## Files

`docs/results/race_sched/<instance>/<method>.json`, ten records in total. Each carries
`outcome`, `makespan`, `transitions`, `deltas`, `decisions`, `action_mask`,
`filtered_choices`, `instance`, `pn_sha256`, `seed`, `method`, `replay_verified`, and -
for the three learned policies - `train_episodes_per_stage` and `training_instances`.

| file | sha256 |
|---|---|
| `ChenFig5_22/race.json` | `ad00340c024c7f133f587a8e71db7ce0064f0de3a0b7e683b3719375e6487e62` |
| `ChenFig5_22/dan.json` | `4822fdf73c0a0e3d8011da04bb4a1e7830ee27b63743dffcd0207028371a2630` |
| `ChenFig5_22/iddqn.json` | `43959079d9e5f62de1380c3a7e8d771fd8e06ff837feac25c4e67dcd4f493e95` |
| `ChenFig5_22/ppo-oc.json` | `d7a6a412f16b0bfc2d75611d254c0997dc76cec9feeba53f730ee139be2fb8fd` |
| `ChenFig5_22/hmpsac.json` | `df9513765f719a7a6eba425d8c185733af2d3aa98e7dbf12e5bd3175736d5daa` |
| `ChenFig6_222/race.json` | `7580e36d1e9dc13e56e25c95c74c02cd74559f143647fb6da51ea6898b94919d` |
| `ChenFig6_222/dan.json` | `b473dde0ee131c3dc5ab6b6181da7539fb4105d43e0ead1ee88970f68664d09f` |
| `ChenFig6_222/iddqn.json` | `54855f833332aa9e6642d2cc0ef18f68251d19e509dbee68826f96e6e2ff76ce` |
| `ChenFig6_222/ppo-oc.json` | `b855859ef9401c7f2aa973cc244fd0e880b3d03a4547fb080309a66138a8b207` |
| `ChenFig6_222/hmpsac.json` | `b3627661335957c25189771cc68a747bbf0bdd48fd1c82844f03a221329ec5da` |

## The RACE runs, unchanged from the previous record

`race` on `ChenFig5_22` reported 48.0 and on `ChenFig6_222` 68.0, both verified. Both
submitted two candidate rules (at decisions 0 and 8) and both were rejected on the
validation pair `ChenFig5_11` / `ChenFig5_33`, so `rule_version_by_decision` stays `0` for
every decision: the schedules come from the initial zero-shot priority function, not from
an adopted rule.
