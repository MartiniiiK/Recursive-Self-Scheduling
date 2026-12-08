# Provenance — `runs/verify/ChenFig5_33_cdeb393`

Verification run for [`cdeb393`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/cdeb39316fd8ca5fb072a4a61ed070d5e28bbec9)
(*Anchor fresh policy credit to prior schedules and localize replay regressions*),
the newest code commit on `RSS-V2`. Same instance, seed and budget as
`table_rss_ChenFig5_33` (`9371f8d`), `verify_ChenFig5_33_bc8869a` and
`verify_ChenFig5_33_f2b71b4`.

| | |
|---|---|
| commit | `cdeb393` (`Anchor fresh policy credit to prior schedules and localize replay regressions`) |
| branch | `RSS-V2` |
| instance | `ChenFig5_33`, Sys1-Chen 21x14x10, lot size (3,3), H=36, 14 transitions |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive (`B0=None`) |
| seed | 1 |
| budget | 48 rounds x 16 slots = 768 proposals, `--update-every 1` |
| wall clock | 2451 s (~51 s per round) |
| checkpoints | none (`--checkpoint-every 0`) and **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/verify_cdeb393.sh`, log in `terminal.log`):

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
python -u -m rss --search-policy evolve \
  --instance ChenFig5_33 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 0 \
  --out runs/verify/ChenFig5_33_cdeb393
```

The commit adds `rss/evolve/fresh_quality.py` (anchors fresh policy credit to already
completed schedules), localizes replay regressions into a new `system_replay_loss` table,
and extends `retained_intervals.py`, `system_training.py` and `report.py`. Both
`tools/check_system_training.py` (`check_system_training OK: exact branch masks, verified
references, and paired credit`) and `tools/check_coordination.py`
(`check_coordination OK`) pass on this commit before the run.

## Result

- **534 / 768 proposals feasible and exactly replayed (69.5 %)**, 234 deadlocks,
  47 accepted update blocks of 48 rounds.
- **60** (round 31), chain 66 (r1) -> 65 (r10) -> 62 (r11) -> 61 (r11) -> **60** (r31).
- `offline_best = 56`, gap 4 to the committed record.
- 58 same-state comparisons, 185 self-produced replays of which **114 produced a
  different and exactly completed branch**, decision credit on 195 proposals / 1,892
  transitions, 24 retained openings over 24 distinct occupancy orders.

### Four commits, same instance and budget

| | `9371f8d` | `bc8869a` | `f2b71b4` | `cdeb393` (this run) |
|---|---:|---:|---:|---:|
| committed best | **59** | **59** | **59** | 60 |
| offline observed-graph best | 59 | **54** | 58 | 56 |
| offline gap | 0 | 5 | 1 | 4 |
| feasible proposals | 274 / 768 (35.7 %) | 405 / 768 (52.7 %) | 514 / 768 (66.9 %) | **534 / 768 (69.5 %)** |
| deadlocks | 494 | 363 | 254 | **234** |
| accepted updates | 33 | 46 | 47 | 47 / 48 |
| feasible, rounds 1-16 / 17-32 / 33-48 (of 256) | 49 / 98 / 127 | 57 / 160 / 188 | 78 / 201 / 235 | 70 / 232 / 232 |
| round 48 | 7 / 16 feasible, best 65 | 8 / 16 feasible, best 63 | **14 / 16 feasible, best 61** | 13 / 16 feasible, best 68 |
| same-state comparisons | 42 | 52 | 59 | 58 |
| replays yielding a different exact branch | 66 / 180 | 95 / 186 | 102 / 185 | **114 / 185** |
| decision credit (proposals / transitions) | - | 49 / 475 | 106 / 1,010 | **195 / 1,892** |
| wall clock | 1424 s | 1968 s | 2378 s | 2451 s |

The support machinery keeps improving: feasibility 35.7 -> 52.7 -> 66.9 -> 69.5 %,
deadlocks 494 -> 363 -> 254 -> 234, decision credit 49/475 -> 106/1,010 -> 195/1,892,
and the number of replays that yield a different exactly completed branch
66 -> 95 -> 102 -> 114 (out of 185).

**The committed best regresses for the first time: 60 instead of 59.** The chain also
arrives later (r31 against r43 under `f2b71b4` and r33 under `bc8869a`) and the best
round-48 proposal is 68 rather than 61. Two of the four feasible-third figures are also
slightly worse than `f2b71b4` (70 and 232/232 against 78 and 201/235), so the extra
support is not buying better schedules here - it is buying better-behaved proposals.

On this instance and seed the ranking across commits is therefore: `9371f8d`,
`bc8869a`, `f2b71b4` tie at 59; `cdeb393` is 1 worse. All four remain behind PPO (58),
MCTS (53), Opt (51) and the table's RSS entry of 52.

## Audits

`tools/check_failure_ledger.py` on the final database:

```
{'fresh_deadlocks': 131, 'replay_deadlocks': 103, 'negative': 154, 'positive': 281}
```

131 + 103 = 234 matches the 234 deadlocks in `draw`, with the same per-step re-stepping
and credit-resolution assertions as the earlier runs.

`system_replay_loss` (215 rows, the "localize replay regressions" half of the commit)
holds its invariants with no violation:

| check | violations |
|---|---:|
| `loss > 0` | 0 |
| `loss == min(\|retained\|, \|finish\|)` | 0 |
| `\|retained\| <= \|lead\|` | 0 |
| `retained <= 0` and `finish <= 0` | 0 |

`system_retained_interval` (2,025 rows, 166 credited) keeps `retained <= lead`,
`|credit| <= retained`, and never credits an action the trajectory did not sample
voluntarily - 0 violations on all three.

## Files

- `README.md` (exporter summary), `summary.json`, `rounds.csv`, `report.md`,
  `record_config.json`, `live.png`, `terminal.log`, `record.sqlite.gz`
  (7,077,783 B, sha256
  `d2953e2a024e9febfe45f6e7b2caa9741f8a79c0f59101fe48ff0463ce8127ab`;
  verified after gunzip: `pragma integrity_check` ok, 48 rounds, 768 draws, 534 exact,
  768 `proposal_decision`, 768 `system_outcome`, 12,925 `system_free_choice`,
  2,025 `system_retained_interval`, 215 `system_replay_loss`,
  18,043 `system_feas_visit`, 234 `system_feas_pair`, 5 records, final 60).
- No model file is kept: `weight_files=0`, `--save-final-adapter` was not passed.
