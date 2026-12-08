# Provenance — `runs/verify/ChenFig5_33_8c20ffa`

Phase-0 self-distillation restored
([`8c20ffa`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/8c20ffa),
*Restore self-generated trajectory distillation before online evolution*), on
`ChenFig5_33` (Sys1-Chen 21x14x10, lot size (3,3), H=36, 14 transitions). Same instance,
seed and budget as `table_rss_ChenFig5_33` (`9371f8d`), `verify_ChenFig5_33_bc8869a`,
`verify_ChenFig5_33_f2b71b4`, `verify_ChenFig5_33_cdeb393` and
`verify_ChenFig5_33_84eeeea`.

| | |
|---|---|
| commit | `8c20ffa` (`Restore self-generated trajectory distillation before online evolution`) |
| branch | `RSS-V2` |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B-Instruct-2507 → **384 bootstrap proposals → SFT 3 epochs** → online |
| seed | 1 |
| budget | 384 bootstrap proposals + 48 rounds x 16 slots online |
| wall clock | 1447 s online (~30 s per round); bootstrap 82.3 s sampling + 3.3 s SFT |
| checkpoints | none (`--checkpoint-every 0`) and **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/run_33_8c20ffa.sh`, log in `terminal.log`):

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
python -u -m rss --search-policy evolve \
  --instance ChenFig5_33 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --bootstrap-pool 384 --bootstrap-keep 48 --bootstrap-epochs 3 \
  --bootstrap-fraction 0.5 \
  --checkpoint-every 0 \
  --out runs/verify/ChenFig5_33_8c20ffa
```

## Phase 0, exactly as recorded in `bootstrap.json`

```
[rss] self-distillation: 384 proposals, 49 verified orders, 25 targets, 3 epochs; B0=70.0
```

| | |
|---|---:|
| proposals requested / sampled | 384 |
| completed and independently verified | 217 |
| best / median bootstrap makespan | **70** / 89 |
| distinct verified firing orders | 49 |
| kept after the 0.5 fraction + fastest-half rule | **25** SFT targets |
| SFT | 3 epochs, lr 2e-4, batch 4, 7 steps per epoch |
| SFT NLL by epoch | 0.2594 → 0.1936 → 0.1548 |
| adapter | `1e1aed6c9cd511578c124366` → `24de7a2554fc2afe619fd2f6` |
| online optimizer | reset, lr 5e-5 |
| best bootstrap trace | `boot-pool-best`, **B0 = 70** |

## Result — and the problem with it

- **B0 = 70 → online best 61 (round 1) → final 61.** One record in 48 rounds, set in the
  first round, never improved again.
- Feasibility **719 / 817 draws (88.0 %)**, deadlocks **98**, 39 accepted updates.
- `offline_best = 61`, **gap 0**: the graph of observed action edges contains nothing
  better than the record either.

### The online loop collapses

| rounds | feasible (of 16 per round) | distinct makespans per round |
|---|---|---|
| 1-16 | 160 / 256 | 1-16 |
| 17-32 | **256 / 256** | 1-4 |
| 33-48 | **254 / 256** | 1-4 |

From round 17 the policy completes essentially every proposal, but 16 proposals per round
collapse onto 1-4 distinct makespans, mostly 71. Across the whole run the 719 feasible
draws take only **34 distinct makespan values** (4.7 % of them), against 37 of 408
(9.1 %) under `84eeeea` and 47 of 534 (8.8 %) under `cdeb393`.

### Against the five earlier runs, same instance and seed

| | `9371f8d` | `bc8869a` | `f2b71b4` | `cdeb393` | `84eeeea` | `8c20ffa` |
|---|---:|---:|---:|---:|---:|---:|
| B0 | - | - | - | - | - | **70** |
| committed best | 59 | 59 | 59 | 60 | **58** | 61 |
| offline observed-graph best | 59 | **54** | 58 | 56 | 57 | 61 |
| offline gap | 0 | 5 | 1 | 4 | 1 | 0 |
| feasible proposals | 274 | 405 | 514 | 534 | 408 | **719** |
| feasibility rate | 35.7 % | 52.7 % | 66.9 % | 69.5 % | 53.1 % | **88.0 %** |
| deadlocks | 494 | 363 | 254 | 234 | 360 | **98** |
| accepted updates | 33 | 46 | 47 | 47 | 43 | 39 |
| round 48 | 7 / 16, best 65 | 8 / 16, best 63 | 14 / 16, best 61 | 13 / 16, best 68 | 15 / 16, best 70 | **16 / 16**, best 71 |
| replays, different exact branch | 66 / 180 | 95 / 186 | 102 / 185 | 114 / 185 | 55 / 265 | 53 / 378 |
| decision credit (prop / transitions) | - | 49 / 475 | 106 / 1,010 | 195 / 1,892 | 226 / 2,562 | 157 / 623 |
| wall clock | 1424 s | 1968 s | 2378 s | 2451 s | 1872 s | 1447 s |

Phase 0 does exactly what it is designed to do: the very first online round already
beats B0 by 9 (70 → 61) and the terminal feasibility rate is 88 % with 98 deadlocks,
against 53 % and 360 without it. It also removes the seven dead rounds that the cold-start
`84eeeea` run wasted (there, rounds 1-7 produced 0, 0, 1, 0, 0, 0, 0 feasible proposals).

What it also does is remove the diversity that let the cold-start run keep improving.
On this instance and seed the ranking of committed best is therefore
**`84eeeea` 58 < `9371f8d`/`bc8869a`/`f2b71b4` 59 < `cdeb393` 60 ≈ `8c20ffa` 61**, i.e. adding
phase 0 costs 3 makespan units here even though every process metric improves, and the
offline ceiling equals the record so there is no headroom left in the observed graph.

The mechanism is consistent: the failure-contrast machinery feeds on deadlocks, and
samples went from 360 deadlocks to 98, so `system_feas_pair` drops from 336 to 74 and the
same-state comparisons from 32 to 28. The SFT also narrows the policy: `system_free_choice`
falls from 8,871 to 3,436 recorded voluntary choices, so the agent has far fewer distinct
decision points to choose between.

This is a single instance and a single seed, and it does not show that phase 0 is wrong -
it shows that on (3,3) the SFT-initialised policy is good at writing admissible schedules
and poor at exploring alternatives to them. Whether the trade is worth it must be decided
on the instances where validity, not diversity, is the binding constraint - (4,4) and
(5,5), where the cold-start runs only ever managed 1.3 % and 1.2 % feasible.

## Audits

`tools/check_failure_ledger.py`:

```
{'fresh_deadlocks': 11, 'replay_deadlocks': 87, 'negative': 27, 'positive': 290}
```

11 + 87 = 98 matches the 98 deadlocks in `draw`, with the same per-step re-stepping and
credit-resolution assertions as the earlier runs.

`tools/check_checkpoint.py` reports `check_checkpoint OK: uninterrupted and resumed
decisions and records match` on this commit before the run.

## Files

- `README.md`, `summary.json`, `rounds.csv`, `report.md`, `record_config.json`,
  `live.png`, `terminal.log`, `bootstrap.json` (the phase-0 record above),
  `record.sqlite.gz`
  (4,100,424 B, sha256
  `0054f3c6002d398a482561c624f4ff2d29b37dc5233aa266043c7363dd72ca16`;
  verified after gunzip: `pragma integrity_check` ok, 48 online rounds plus the round-0
  bootstrap pool, 817 draws, 719 exact, 768 `proposal_decision`, 817 `system_outcome`,
  3,436 `system_free_choice`, 1,079 `system_retained_interval`, 179
  `system_replay_loss`, 9,417 `system_feas_visit`, 74 `system_feas_pair`, 1 record,
  final 61).
- No model file is kept: `weight_files=0`, `--save-final-adapter` was not passed.
