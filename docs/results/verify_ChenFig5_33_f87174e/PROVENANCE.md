# Provenance — `runs/verify/ChenFig5_33_f87174e`

Grouped fresh comparisons against frozen history
([`f87174e`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/f87174e),
*Compare fresh completions within their start group against frozen history*), on
`ChenFig5_33`. Same instance, seed, warm-up config and online budget as
`verify_ChenFig5_33_c15e989`, so only the code differs.

| | |
|---|---|
| commit | `f87174e` (`Compare fresh completions within their start group against frozen history`) |
| branch | `RSS-V2` |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B → 384 bootstrap proposals → SFT 3 epochs → online |
| seed | 1 |
| budget | 384 bootstrap proposals + 48 rounds x 16 slots |
| wall clock | **2128 s online (~44 s per round), the fastest of the nine runs** |
| checkpoints | none (`--checkpoint-every 0`), **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/run_33_f87174e.sh`, log in `terminal.log`):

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
  --out runs/verify/ChenFig5_33_f87174e
```

Phase 0 reproduced exactly:
`self-distillation: 384 proposals, 49 verified orders, 25 targets, 3 epochs; B0=70.0`.

## Result

- **B0 = 70 -> online best 57 (round 39) -> final 57.** Chain: 65 (r2) -> 63 (r14) ->
  61 (r17) -> 59 (r25) -> 58 (r35) -> **57 (r39)**, and 57 is still the best round-48
  proposal.
- `offline_best = 54`, gap 3 — **the best observed-graph value of the whole series**,
  tied with `bc8869a` and never reached online by any run.
- **576 / 817 draws feasible (70.5 %)** and **241 deadlocks**, both the best of the nine
  runs; 43 accepted updates; 49 distinct makespan values.
- Online feasible thirds 97 / 185 / 245 of 256 — the strongest opening third of the
  series — and round 48 is **16 / 16 feasible with 57 as its best proposal**.

### The three most recent commits, same instance and budget

| | `1a3c28c` | `c15e989` | `f87174e` |
|---|---:|---:|---:|
| committed best | **57** r16 | 58 r37 | **57** r39 |
| offline observed-graph best | 57 | 56 | **54** |
| offline gap | 0 | 2 | 3 |
| feasible rate | 68.1 % | 70.0 % | **70.5 %** |
| deadlocks | 261 | 245 | **241** |
| accepted updates | **48** | 44 | 43 |
| feasible thirds (of 256) | 87 / 169 / 251 | 87 / 189 / 247 | **97** / 185 / 245 |
| round 48 | 14/16, 57 | 16/16, 58 | **16/16, 57** |
| distinct makespans | **50** | 48 | 49 |
| wall clock | 2505 s | 2406 s | **2128 s** |

`f87174e` is the best run of the three on almost every axis: it matches the best
committed makespan (57), has the best observed graph (54), the best feasibility rate,
the fewest deadlocks, the strongest opening third, a fully feasible round 48 whose best
proposal is the record itself, and the shortest wall clock. It is the only run that
combines the record and the fully feasible terminal round.

### Fresh work recorded in this run

| | |
|---|---:|
| fresh proposals starting from the initial marking | 352 |
| of those, saw a same-state completion contrast in the action prompt | **302** |
| of the 352, completed exactly and matched or beat the pre-round record | 4 |
| proposals that read another state's resource contrast | 323 |
| proposals that revise a complete draft | 330 |
| of those, more than one cut chosen | 294 |
| of those, at least two cuts actually re-sampled | 165 |
| revisions that completed exactly and beat their own draft | 7 |

Compared with `c15e989`, the grouped comparison makes the same-state contrast reach far
more fresh proposals (302 of 352 against the ungrouped behaviour) and the revision
channel gets busier (330 draft revisions, 165 with at least two re-sampled cuts, against
280 / 130).

### All ten runs, same instance and seed

| | `9371f8d` | `bc8869a` | `f2b71b4` | `cdeb393` | `84eeeea` | `8c20ffa` | `44aaa28` | `1a3c28c` | `c15e989` | `f87174e` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| committed best | 59 | 59 | 59 | 60 | 58 | 61 | 61 | **57** | 58 | **57** |
| offline observed-graph best | 59 | **54** | 58 | 56 | 57 | 61 | 59 | 57 | 56 | **54** |
| feasible rate | 35.7 % | 52.7 % | 66.9 % | 69.5 % | 53.1 % | 88.0 % | 59.7 % | 68.1 % | 70.0 % | **70.5 %** |
| deadlocks | 494 | 363 | 254 | 234 | 360 | 98 | 329 | 261 | 245 | 241 |
| accepted updates | 33 | 46 | 47 | 47 | 43 | 39 | 37 | **48** | 44 | 43 |
| distinct makespans | 28 | 39 | 45 | 47 | 37 | 34 | 43 | **50** | 48 | 49 |
| wall clock | 1424 s | 1968 s | 2378 s | 2451 s | 1872 s | 1447 s | 2654 s | 2505 s | 2406 s | 2128 s |

Committed best is now 57 for two of the ten runs; 54 remains the best observed graph and
has still never been committed by an online run. Opt 51, the table's RSS entry 52 and
MCTS 53 remain ahead on committed best.

## Audits

```
python tools/check_failure_ledger.py runs/verify/ChenFig5_33_f87174e/record.sqlite ChenFig5_33
{'fresh_deadlocks': 155, 'replay_deadlocks': 86, 'negative': 142, 'positive': 140}
```

155 + 86 = 241 matches the 241 deadlocks in `draw`. `check_system_training` (terminal
proposal credit, including the new grouped-comparison assertions),
`check_checkpoint` and `check_coordination` all report OK on this commit before the run.

## Files

- `README.md`, `summary.json`, `rounds.csv`, `report.md`, `record_config.json`,
  `live.png`, `terminal.log`, `bootstrap.json`, `record.sqlite.gz`
  (6,522,650 B, sha256
  `84743aa018e5a64a6b22c326928908a4f47a1c03d039f983a475efdaa6728aec`;
  verified after gunzip: `pragma integrity_check` ok, 48 rounds, 817 draws, 576 exact,
  768 `proposal_decision`, 817 `system_outcome`, 487 `system_revision_interval`,
  10,154 `system_free_choice`, 2,123 `system_retained_interval`, 168
  `system_replay_loss`, 17,076 `system_feas_visit`, 241 `system_feas_pair`, 6 records).
- No model file is kept: `weight_files=0`.
