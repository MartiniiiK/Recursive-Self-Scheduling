# Provenance — `runs/verify/ChenFig5_44_31b0561`

Second of the four-instance chain run on
[`31b0561`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/31b0561)
(*Show measured replay handoffs and remaining times in fresh dispatch prompts*).

| | |
|---|---|
| commit | `31b0561` |
| branch | `RSS-V2` |
| instance | `ChenFig5_44`, H=48, 14 transitions |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B → 384 bootstrap proposals → SFT 3 epochs → online |
| seed | 1 |
| budget | 384 bootstrap proposals + 48 rounds x 16 slots |
| wall clock | 2461 s |
| checkpoints | none (`--checkpoint-every 0`), **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/chain_31b0561.sh`, log in `terminal.log`):

```bash
python -u -m rss --search-policy evolve \
  --instance ChenFig5_44 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --bootstrap-pool 384 --bootstrap-keep 48 --bootstrap-epochs 3 \
  --bootstrap-fraction 0.5 --checkpoint-every 0 \
  --out runs/verify/ChenFig5_44_31b0561
```

Phase 0: 384 proposals → **178** completed and verified → 40 distinct orders → 20 SFT
targets, `B0 = 92`.

## Result

- **B0 = 92 -> online best 83 (round 7) -> final 83.** Chain: 91 (r2) -> 90 (r4) ->
  87 (r5) -> 86 (r6) -> **83 (r7)**, then 41 rounds without a record.
- `offline_best = 77`, gap 6.
- **584 / 808 draws feasible (72.3 %)**, 224 deadlocks, 47 accepted updates, 58 distinct
  makespans, online feasible thirds 115 / 184 / 245 of 256, round 48 with 16 / 16
  feasible whose best proposal is 83 - the record itself.
- Revision work: 386 proposals revised a complete draft, 338 chose more than one cut,
  189 re-sampled at least two, and **11 completed exactly and beat their own draft**;
  `system_revision_interval` holds 599 rows. 294 fresh proposals started from the initial
  marking, 290 of them saw a same-state completion contrast, and **0** matched or beat the
  pre-round record.

### Against the earlier runs on this instance

| | `9371f8d` (no warm-up) | `84eeeea` (no warm-up) | `31b0561` |
|---|---:|---:|---:|
| B0 | - | - | 92 |
| committed best | 104 | **81** | 83 |
| offline observed-graph best | 100 | **77** | 77 |
| feasible rate | 1.3 % | 47.8 % | **72.3 %** |
| deadlocks | 758 | 401 | **224** |
| accepted updates | 2 | 42 | **47** |
| round 48 | 2/16, 104 | 14/16, 107 | **16/16, 83** |
| revisions beating their own draft | - | - | 11 |
| wall clock | 959 s | 1795 s | 2461 s |

Against the from-scratch `9371f8d` configuration this is 21 makespan units better with
56 times the feasibility rate. Against the cold-start `84eeeea` run - the best previous
result on this instance - it is 2 units **worse** on the committed best (83 against 81)
while improving almost everything else: feasibility 47.8 -> 72.3 %, deadlocks 401 -> 224,
updates 42 -> 47, and a fully feasible round 48 whose best is the record.

The record arrives very early (r7 of 48) and then never moves again, which on this
instance is the same pattern as the cold-start run; what changed is how much of the
budget lands on feasible schedules afterwards.

## Audits

```
python tools/check_failure_ledger.py runs/verify/ChenFig5_44_31b0561/record.sqlite ChenFig5_44
{'fresh_deadlocks': 127, 'replay_deadlocks': 97, 'negative': 165, 'positive': 143}
```

127 + 97 = 224 matches the 224 deadlocks in `draw`.

## Files

- `README.md`, `summary.json`, `rounds.csv`, `report.md`, `record_config.json`,
  `live.png`, `terminal.log`, `bootstrap.json`, `record.sqlite.gz`
  (8,673,390 B, sha256
  `6c3029b21ce27590d2c78fd27a765909d320df44b18f5582639864dbf2c46caa`;
  verified after gunzip: `pragma integrity_check` ok, 48 rounds, 808 draws, 584 exact,
  599 `system_revision_interval`, 5 records).
- No model file is kept: `weight_files=0`.
