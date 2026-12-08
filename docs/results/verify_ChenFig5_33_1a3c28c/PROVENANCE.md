# Provenance — `runs/verify/ChenFig5_33_1a3c28c`

Multi-interval draft revision
([`1a3c28c`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/1a3c28c3ad41e4a68743ae35561923896fbb1b33),
*Let the scheduling policy revise multiple draft intervals and learn from local timing*),
on `ChenFig5_33`. Same instance, seed, warm-up config and online budget as
`verify_ChenFig5_33_44aaa28`, so the only difference is the commit.

| | |
|---|---|
| commit | `1a3c28c` (`Let the scheduling policy revise multiple draft intervals and learn from local timing`) |
| branch | `RSS-V2` |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B → 384 bootstrap proposals → SFT 3 epochs → online |
| seed | 1 |
| budget | 384 bootstrap proposals + 48 rounds x 16 slots, each revision consumes one slot |
| wall clock | 2505 s online (~52 s per round) |
| checkpoints | none (`--checkpoint-every 0`), **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/run_33_1a3c28c.sh`, log in `terminal.log`):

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
  --out runs/verify/ChenFig5_33_1a3c28c
```

Phase 0 reproduced exactly:
`self-distillation: 384 proposals, 49 verified orders, 25 targets, 3 epochs; B0=70.0`.

## Result — the best committed makespan of the eight runs

- **B0 = 70 -> online best 57 (round 16) -> final 57.** Chain: 65 (r1) -> 61 (r2) ->
  58 (r15) -> **57 (r16)**, and 57 is still the best round-48 proposal, so the record was
  not a lucky early hit that the policy then lost.
- `offline_best = 57`, gap 0.
- 556 / 817 draws feasible (68.1 %), 261 deadlocks, **48 of 48 rounds accepted an
  update** - the first run of the series that never skips one.
- 50 distinct makespan values, online feasible thirds 87 / 169 / 251 of 256.

57 beats PPO (58), the strongest classical baseline on this row, and is the first result
of the whole series to do so. It remains above Opt (51), the table's RSS entry (52) and
MCTS (53).

### Against the seven earlier runs, same instance and seed

| | `9371f8d` | `bc8869a` | `f2b71b4` | `cdeb393` | `84eeeea` | `8c20ffa` | `44aaa28` | `1a3c28c` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | - | - | - | - | - | 70 | 70 | **70** |
| committed best | 59 | 59 | 59 | 60 | 58 | 61 | 61 | **57** |
| offline observed-graph best | 59 | 54 | 58 | 56 | 57 | 61 | 59 | **57** |
| offline gap | 0 | 5 | 1 | 4 | 1 | 0 | 2 | 0 |
| feasible rate | 35.7 % | 52.7 % | 66.9 % | 69.5 % | 53.1 % | 88.0 % | 59.7 % | 68.1 % |
| deadlocks | 494 | 363 | 254 | 234 | 360 | 98 | 329 | 261 |
| accepted updates | 33 | 46 | 47 | 47 | 43 | 39 | 37 | **48 / 48** |
| round 48 | 7/16, 65 | 8/16, 63 | 14/16, 61 | 13/16, 68 | 15/16, 70 | 16/16, 71 | 14/16, 63 | 14/16, **57** |
| distinct makespans | 28 | 39 | 45 | 47 | 37 | 34 | 43 | **50** |
| wall clock | 1424 s | 1968 s | 2378 s | 2451 s | 1872 s | 1447 s | 2654 s | 2505 s |

## What the revision mechanism actually did

`draw.anchor_json["system"]["revision"]` records, for each revising proposal, the draft it
started from, the cut list it chose, the cuts it actually re-sampled, and the stretches it
copied from the draft.

| | |
|---|---:|
| proposals that revise a complete draft | **296** |
| of those, more than one cut chosen | 228 |
| of those, at least two cuts actually re-sampled | 126 |
| total cuts chosen | 698 |
| firings copied from the draft | 2,480 |
| `system_revision_interval` rows (local timing contrasts) | 472 |
| proposals that completed exactly and beat their own draft | 4 |
| accepted updates carrying local re-ordering credit | **162 proposals / 1,792 transitions** |

The stitching rule is visible in the ledger. Take `r04-system-3`: draft `r02-system-7`,
`cuts = [0, 16, 23]`, re-sampled at cuts 0 and 16, and

```
actual            = [8, 0,1,4,5, 0,1,0,2,4,9,6,5,7,8,10, 11,3,5,10, 9,6,7]
segments          = [(0,1), (16,19), (19,22), (22,27)]
revision.copied   = [{start: 1, stop: 16, source_cut: 1}]
```

Firings 1-15 were produced by the new order at cut 0, every one of them landed back on a
`(marking, clock)` the draft also visits, so the run followed the draft until the next
chosen cut at 16. Across all 296 revision draws, the sampled segments plus the copied runs
tile the executed suffix exactly (0 gaps, 0 overlaps) and each copied run reproduces the
draft's actions at its cut verbatim (0 mismatches on 2480 copied firings). Copied firings
carry no segment, which is what keeps them out of the policy loss.

## A checker that had to be updated

`tools/check_failure_ledger.py` asserted
`sum(segment lengths) == len(actual) - len(prefix)`, which is no longer true once a
proposal can copy a draft stretch: on this run it failed for 22 deadlock draws, and all 22
were revision draws. The equality is not a bug in the engine but an outdated assumption in
the audit tool, so this commit also changes the check to require that
*segments plus copied runs* tile the executed suffix contiguously from the prefix. After
the change the audit passes on this run (192 fresh + 69 replay = 261 deadlocks) and still
gives identical counts on the three earlier runs it was re-run against.

## Audits

```
python tools/check_failure_ledger.py runs/verify/ChenFig5_33_1a3c28c/record.sqlite ChenFig5_33
{'fresh_deadlocks': 192, 'replay_deadlocks': 69, 'negative': 199, 'positive': 129}
```

192 + 69 = 261 matches the 261 deadlocks in `draw`. `tools/check_system_training.py`,
`tools/check_checkpoint.py` and `tools/check_coordination.py` all report OK on this commit
before the run.

## Files

- `README.md`, `summary.json`, `rounds.csv`, `report.md`, `record_config.json`,
  `live.png`, `terminal.log`, `bootstrap.json`, `record.sqlite.gz`
  (7,270,323 B, sha256
  `b9c0254c43ed8b3f6498a99b5dbf793a551c2f85dad201b39d757c9fb705b647`;
  verified after gunzip: `pragma integrity_check` ok, 48 rounds, 817 draws, 556 exact,
  768 `proposal_decision`, 817 `system_outcome`, 472 `system_revision_interval`,
  11,209 `system_free_choice`, 2,225 `system_retained_interval`, 139
  `system_replay_loss`, 18,824 `system_feas_visit`, 261 `system_feas_pair`, 4 records).
- No model file is kept: `weight_files=0`.
