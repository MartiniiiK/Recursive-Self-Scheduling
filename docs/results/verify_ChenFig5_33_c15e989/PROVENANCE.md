# Provenance — `runs/verify/ChenFig5_33_c15e989`

Fresh proposals trained on their terminal outcomes
([`c15e989`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/c15e989),
*Execute fresh schedule proposals and train on their terminal outcomes*, on top of
[`5ac0c72`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/5ac0c72)
*Teach fresh scheduling from witnessed opportunities and resource tradeoffs*), on
`ChenFig5_33`. Same instance, seed, warm-up config and online budget as
`verify_ChenFig5_33_1a3c28c`, so only the code differs.

| | |
|---|---|
| commit | `c15e989`, parent `5ac0c72` |
| branch | `RSS-V2` |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B → 384 bootstrap proposals → SFT 3 epochs → online |
| seed | 1 |
| budget | 384 bootstrap proposals + 48 rounds x 16 slots |
| wall clock | 2406 s online (~50 s per round) |
| checkpoints | none (`--checkpoint-every 0`), **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/run_33_c15e989.sh`, log in `terminal.log`):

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
  --out runs/verify/ChenFig5_33_c15e989
```

Phase 0 reproduced exactly:
`self-distillation: 384 proposals, 49 verified orders, 25 targets, 3 epochs; B0=70.0`.

## Result

- **B0 = 70 -> online best 58 (round 37) -> final 58.** Chain: 65 (r2) -> 63 (r9) ->
  62 (r16) -> 60 (r24) -> 59 (r34) -> **58 (r37)**, and 58 is still the best round-48
  proposal.
- `offline_best = 56`, gap 2 - the best observed-graph value of the whole series.
- 572 / 817 draws feasible (70.0 %), 245 deadlocks, 44 accepted updates.
- 48 distinct makespan values, online feasible thirds 87 / 189 / 247 of 256,
  round 48 with **16 of 16 feasible**.

### Against `1a3c28c`, same instance and budget

| | `1a3c28c` | `c15e989` |
|---|---:|---:|
| committed best | **57** r16 | 58 r37 |
| offline observed-graph best | 57 | **56** |
| offline gap | 0 | 2 |
| feasible rate | 68.1 % | **70.0 %** |
| deadlocks | 261 | **245** |
| accepted updates | **48 / 48** | 44 |
| feasible thirds (of 256) | 87 / 169 / 251 | 87 / **189** / 247 |
| round 48 | 14 / 16, best 57 | **16 / 16**, best 58 |
| distinct makespans | **50** | 48 |
| revisions of a complete draft | 296 | 280 |
| `system_revision_interval` rows | 472 | **607** |
| wall clock | 2505 s | 2406 s |

So the commit trades one makepan unit of committed best (57 -> 58) for a better observed
graph (56 against 57), a slightly higher feasibility rate, fewer deadlocks and a round 48
in which every proposal completes. It also reaches its record much later (r37 against
r16) and accepts one fewer update.

### Record of the fresh-proposal work

| | |
|---|---:|
| proposals that read another state's resource contrast in their action prompt | 376 |
| proposals that revise a complete draft | 280 |
| of those, more than one cut chosen | 240 |
| of those, at least two cuts actually re-sampled | 130 |
| revisions that completed exactly and beat their own draft | 5 |

### All nine runs, same instance and seed

| | `9371f8d` | `bc8869a` | `f2b71b4` | `cdeb393` | `84eeeea` | `8c20ffa` | `44aaa28` | `1a3c28c` | `c15e989` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| committed best | 59 | 59 | 59 | 60 | 58 | 61 | 61 | **57** | 58 |
| offline observed-graph best | 59 | 54 | 58 | 56 | 57 | 61 | 59 | 57 | **56** |
| feasible rate | 35.7 % | 52.7 % | 66.9 % | 69.5 % | 53.1 % | 88.0 % | 59.7 % | 68.1 % | **70.0 %** |
| deadlocks | 494 | 363 | 254 | 234 | 360 | 98 | 329 | 261 | **245** |
| accepted updates | 33 | 46 | 47 | 47 | 43 | 39 | 37 | **48** | 44 |
| wall clock | 1424 s | 1968 s | 2378 s | 2451 s | 1872 s | 1447 s | 2654 s | 2505 s | 2406 s |

`1a3c28c` still holds the best committed makespan (57); `c15e989` holds the best observed
graph (56) and the best terminal feasibility (16 / 16 in round 48). Both beat PPO (58) or
tie it; Opt 51, the table's RSS entry 52 and MCTS 53 remain ahead on committed best.

## Audits

```
python tools/check_failure_ledger.py runs/verify/ChenFig5_33_c15e989/record.sqlite ChenFig5_33
{'fresh_deadlocks': 166, 'replay_deadlocks': 79, 'negative': 155, 'positive': 141}
```

166 + 79 = 245 matches the 245 deadlocks in `draw`, under the checker that now requires
sampled segments plus copied draft runs to tile the executed suffix (see
`verify_ChenFig5_33_1a3c28c`). `check_system_training` (now asserting *terminal proposal
credit*), `check_checkpoint` and `check_coordination` all report OK on this commit before
the run.

## Files

- `README.md`, `summary.json`, `rounds.csv`, `report.md`, `record_config.json`,
  `live.png`, `terminal.log`, `bootstrap.json`, `record.sqlite.gz`
  (7,502,787 B, sha256
  `1adeab23492226d7f87813d235d37808f466d31bdcd65123ac4f1190bc076ca1`;
  verified after gunzip: `pragma integrity_check` ok, 48 rounds, 817 draws, 572 exact,
  768 `proposal_decision`, 817 `system_outcome`, 607 `system_revision_interval`,
  11,634 `system_free_choice`, 1,955 `system_retained_interval`, 178
  `system_replay_loss`, 18,624 `system_feas_visit`, 243 `system_feas_pair`, 6 records).
- No model file is kept: `weight_files=0`.
