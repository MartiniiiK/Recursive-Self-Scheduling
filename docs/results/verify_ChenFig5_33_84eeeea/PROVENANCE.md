# Provenance — `runs/verify/ChenFig5_33_84eeeea`

Verification run for [`84eeeea`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/84eeeea)
(*Let the scheduling agent choose replay cases, comparisons and starting states*),
the newest code commit on `RSS-V2`. Same instance, seed and budget as the four earlier
`ChenFig5_33` runs.

| | |
|---|---|
| commit | `84eeeea` (`Let the scheduling agent choose replay cases, comparisons and starting states`) |
| branch | `RSS-V2` |
| instance | `ChenFig5_33`, Sys1-Chen 21x14x10, lot size (3,3), H=36, 14 transitions |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive (`B0=None`) |
| seed | 1 |
| budget | 48 rounds x 16 slots = 768 proposals, `--update-every 1` |
| wall clock | 1872 s (~39 s per round), the fastest of the five |
| checkpoints | none (`--checkpoint-every 0`) and **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/verify_84eeeea.sh`, log in `terminal.log`):

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
python -u -m rss --search-policy evolve \
  --instance ChenFig5_33 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 0 \
  --out runs/verify/ChenFig5_33_84eeeea
```

The commit hands two decisions to the agent (`rss/evolve/agent_archive.py`): whether to
start from the initial marking or to read up to two of its own earlier traces, and
whether to restart from the initial marking afterwards or resume from one of the
multi-action decision points of a trace it read. The programme-side early-contention
quota, the odd/even round priority and the forced sibling proposals are removed.
`tools/check_system_training.py` and `tools/check_coordination.py` both report OK on this
commit before the run.

## Result

- **58** (round 13) — the best committed makespan of the five versions.
  Chain: 72 (r3) -> 66 (r8) -> 65 (r11) -> **58** (r13), then 35 rounds without a record.
- `offline_best = 57`, gap 1.
- 408 / 768 proposals feasible and exactly replayed (53.1 %), 360 deadlocks, 43 accepted
  update blocks; 265 self-produced replays of which 55 produced a different and exactly
  completed branch; decision credit on 226 proposals / 2,562 transitions.
- **The first seven rounds produce no record at all**: 0, 0, 1, 0, 0, 0, 0 feasible
  proposals. From round 8 the agent starts reading its own history, and by round 10 all
  16 slots are agent-selected replays (see the mix below).

### Five commits, same instance and budget

| | `9371f8d` | `bc8869a` | `f2b71b4` | `cdeb393` | `84eeeea` |
|---|---:|---:|---:|---:|---:|
| committed best | 59 | 59 | 59 | 60 | **58** |
| offline observed-graph best | 59 | **54** | 58 | 56 | 57 |
| offline gap | 0 | 5 | 1 | 4 | 1 |
| feasible proposals | 274 (35.7 %) | 405 (52.7 %) | 514 (66.9 %) | **534 (69.5 %)** | 408 (53.1 %) |
| deadlocks | 494 | 363 | 254 | **234** | 360 |
| accepted updates | 33 | 46 | **47** | **47** | 43 |
| feasible, rounds 1-16 / 17-32 / 33-48 (of 256) | 49 / 98 / 127 | 57 / 160 / 188 | 78 / 201 / 235 | 70 / **232 / 232** | 69 / 119 / 220 |
| round 48 | 7 / 16, best 65 | 8 / 16, best 63 | 14 / 16, best 61 | 13 / 16, best 68 | **15 / 16**, best 70 |
| same-state comparisons | 42 | 52 | **59** | 58 | 32 |
| replays yielding a different exact branch | 66 / 180 | 95 / 186 | 102 / 185 | **114 / 185** | 55 / 265 |
| decision credit (proposals / transitions) | - | 49 / 475 | 106 / 1,010 | 195 / 1,892 | **226 / 2,562** |
| wall clock | 1424 s | 1968 s | 2378 s | 2451 s | **1872 s** |

**58 is the first improvement over the original 59** and the run is the fastest of the
five. It ties PPO (58) and still trails MCTS (53), Opt (51) and the table's RSS entry of
52.

The gain comes with a lower overall feasibility rate: 53.1 % against the 66.9 % and
69.5 % of the two previous commits, with the middle third dropping to 119 of 256 against
232. What improves instead is the tail: 15 of 16 proposals feasible in round 48, the best
of all five runs. So the agent is trading broad coverage for concentrated work on its own
history - which is exactly what the commit enables, and it pays off in the best value,
not in the average.

The `system_resource_*` channel effectively stops: 2 `system_resource_proposal` rows
against 372 under `cdeb393`, and 0 `system_resource_use` against 758.

## The agent's own choices, from the ledger

`draw.anchor_json["system"]` records, for every proposal, `archive_cases`,
`archive_choices` (one `prompt_sha` + chosen label per menu the agent saw),
`archive_contrast`, `replay_kind`, `parent_draw` and `baseline`.

| | |
|---|---:|
| draws starting from the initial marking (`replay_kind = root`) | 238 |
| draws using an agent-selected case (`replay_kind = agent_selected`) | **530** |
| menu entries seen in those draws | 4,588 |
| cases read | 1,008 |
| draws with an explicit contrast string | 346 |
| menu prompts that do not resolve to a stored prompt | **0** |
| choices outside the menu | **0** |
| agent-selected draws that started from a case they read | **530 / 530** |
| agent-selected draws that read two cases and started from one of them | 478 |

Per-round mix (`root` / `agent_selected`): r1-r7 are 16/0, r8 is 14/2, r9 is 2/14, and
from r10 onward every slot is agent-selected. The switch at r8-r9 is where feasibility
jumps from 1/16 to 11-12/16.

An example of a recorded choice (r9):

```
archive_cases    = ["r07-system-9", "r03-system-2"]
archive_contrast = "Same marking: r07-system-9[9] T8 deadlocked later;
                    r03-system-2[9] T6 completed"
parent_draw      = "r03-system-2"      replay_kind = "agent_selected"
```

So the agent can read a failing and a completing trace from the same marking, and the
draw that follows starts from the completing one - reading does not force the prefix of
the case it read.

`baseline` is `arrival + best known remaining time at the entered state`, not the recorded
makespan of the parent or of the evidence case; that is why it differs from both (e.g. a
draw starting inside `r03-system-2`, whose own makespan is 72, carries `baseline = 67`).
The chosen - possibly slow - case therefore never enters the reward: the score compares
against the predicted finish from the state the draw actually entered. All 530
agent-selected draws were checked to carry a resolvable menu, an in-range label and a
parent that is one of the cases they read.

## Audits

`tools/check_failure_ledger.py` on the final database:

```
{'fresh_deadlocks': 176, 'replay_deadlocks': 184, 'negative': 216, 'positive': 135}
```

176 + 184 = 360 matches the 360 deadlocks in `draw`, with the same per-step re-stepping
and credit-resolution assertions as the earlier runs.

## Files

- `README.md` (exporter summary), `summary.json`, `rounds.csv`, `report.md`,
  `record_config.json`, `live.png`, `terminal.log`, `record.sqlite.gz`
  (5,650,847 B, sha256
  `0620dbf37ed1ba26449b3c774e439a0d2256924445ec31c2023680f1d886bb98`;
  verified after gunzip: `pragma integrity_check` ok, 48 rounds, 768 draws, 408 exact,
  768 `proposal_decision`, 768 `system_outcome`, 8,871 `system_free_choice`,
  1,053 `system_retained_interval`, 279 `system_replay_loss`,
  12,198 `system_feas_visit`, 336 `system_feas_pair`, 4 records, final 58).
- No model file is kept: `weight_files=0`, `--save-final-adapter` was not passed.
