# Provenance — `runs/verify/ChenFig5_33_f2b71b4`

Verification run for [`f2b71b4`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/f2b71b48327718f72e8d05023953f8ed56f39b22)
(*Revisit voluntary errors and learn retained timing gains from prior completions*),
on the same instance, seed and budget as `table_rss_ChenFig5_33` (`9371f8d`) and
`verify_ChenFig5_33_bc8869a`, so all three are directly comparable.

| | |
|---|---|
| commit | `f2b71b4` (`Revisit voluntary errors and learn retained timing gains from prior completions`) |
| branch | `RSS-V2` |
| instance | `ChenFig5_33`, Sys1-Chen 21x14x10, lot size (3,3), H=36, 14 transitions |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive (`B0=None`) |
| seed | 1 |
| budget | 48 rounds x 16 slots = 768 proposals, `--update-every 1` |
| wall clock | 2378 s (~50 s per round) |
| checkpoints | none (`--checkpoint-every 0`) and **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/verify_f2b71b4.sh`, log in `terminal.log`):

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
python -u -m rss --search-policy evolve \
  --instance ChenFig5_33 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 0 \
  --out runs/verify/ChenFig5_33_f2b71b4
```

## Result

- **514 / 768 proposals feasible and exactly replayed (66.9 %)**, 254 deadlocks,
  **47 accepted update blocks of 48 rounds**.
- **59** (round 43), chain 66 (r1) -> 63 (r8) -> 61 (r8) -> **59** (r43).
- `offline_best = 58`, i.e. a gap of **1** to the committed record (offline value over
  the graph of already observed action edges; never read online, not part of stopping).
- 59 same-state comparisons, 185 self-produced replays of which **102 produced a
  different and exactly completed branch**, decision credit on 106 proposals / 1,010
  transitions, 24 retained openings over 24 distinct occupancy orders.

### Three commits, same instance and budget

| | `9371f8d` | `bc8869a` | `f2b71b4` (this run) |
|---|---:|---:|---:|
| committed best | 59 | 59 | 59 |
| offline observed-graph best | 59 | **54** | 58 |
| offline gap | 0 | 5 | **1** |
| feasible proposals | 274 / 768 (35.7 %) | 405 / 768 (52.7 %) | **514 / 768 (66.9 %)** |
| deadlocks | 494 | 363 | **254** |
| accepted updates | 33 | 46 | **47 / 48** |
| feasible, rounds 1-16 / 17-32 / 33-48 (of 256) | 49 / 98 / 127 | 57 / 160 / 188 | **78 / 201 / 235** |
| round 48 | 7 / 16 feasible, best 65 | 8 / 16 feasible, best 63 | **14 / 16 feasible, best 61** |
| same-state comparisons | 42 | 52 | 59 |
| replays yielding a different exact branch | 66 / 180 | 95 / 186 | **102 / 185** |
| decision credit (proposals / transitions) | - | 49 / 475 | **106 / 1,010** |
| wall clock | 1424 s | 1968 s | 2378 s |

Feasibility, terminal quality and the update rate improve monotonically across the three
commits: 35.7 -> 52.7 -> 66.9 % feasible, 494 -> 363 -> 254 deadlocks, round 48 goes from
7/16 to 14/16 feasible with best 65 -> 63 -> 61, and the update loop now runs in 47 of 48
rounds. The **best committed makespan stays 59 in all three**, so on this instance and
this seed the published 52 is still not reached, and 59 still ties DQN and trails PPO
(58), MCTS (53) and Opt (51).

One number moves the wrong way: the offline observed-graph ceiling was 54 under
`bc8869a` and is 58 here. More of the budget now goes into feasible but ordinary
schedules, so the graph of observed action edges no longer contains the particular
recombination that yielded 54. The gap to the committed record did narrow from 5 to 1,
but that is because the offline value got worse, not because the online run got closer to
the offline one.

## Audits

`tools/check_failure_ledger.py` on the final database:

```
{'fresh_deadlocks': 136, 'replay_deadlocks': 118, 'negative': 149, 'positive': 248}
```

136 + 118 = 254 matches the 254 deadlocks in `draw`; every failing step was re-stepped
against `net.enabled`/`net.delta` and every credit entry resolved to its
`system_feas_visit` source row, with the same assertions as in
`verify_ChenFig5_33_bc8869a`.

`tools/check_coordination.py` (run before the experiment, against the archived
`verify_ChenFig5_33_bc8869a/record.sqlite.gz`): `check_coordination OK`, including
`preserved_intervals(r47-system-6, r27-system-0) == [(5, 5, 33, 33, 40.0, 40.0)]` and a
historical-interval credit of 1 on `(cut 5, rival r27-system-0, retained 40)`.

Replaying the revisit-suspension rule over the recorded free choices of this run
(`system_free_choice`, 12,542 rows over 604 markings):

| | |
|---|---:|
| contrast pairs | 48 |
| suspended (>= 4 free choices, >= 2 rounds, 0 risk picks) | **25** |
| still live at the end | 23 |
| suspension detected in rounds | 3 .. 47 |
| pairs where the risk arm was chosen at least once | 45 |

The retained-interval ledger (`system_retained_interval`, 2,430 rows) holds its stated
invariants with no violation: `retained <= lead` in 2,430 / 2,430 rows, `|credit| <=
retained` in all 169 credited rows, and **0** rows where a nonzero credit falls on an
action the trajectory did not sample voluntarily.

## Files

- `README.md` (exporter summary), `summary.json`, `rounds.csv`, `report.md`,
  `record_config.json`, `live.png`, `terminal.log`, `record.sqlite.gz`
  (6,945,791 B, sha256
  `aeb74f10900eb34a4ea859fe29bed13237efffe7aadbbe85a38a1fc93c50a33e`;
  verified after gunzip: `pragma integrity_check` ok, 48 rounds, 768 draws, 514 exact,
  768 `proposal_decision`, 768 `system_outcome`, 12,542 `system_free_choice`,
  2,430 `system_retained_interval`, 17,321 `system_feas_visit`, 254 `system_feas_pair`,
  4 records, final 59).
- No model file is kept: this run was started without `--save-final-adapter` and it
  reports `weight_files=0`.
