# Provenance — `runs/verify/ChenFig5_33_31b0561`

Part of a four-instance chain run on
[`31b0561`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/31b0561)
(*Show measured replay handoffs and remaining times in fresh dispatch prompts*).
See also `verify_ChenFig5_44_31b0561`, `verify_Huang2012Fig1Revised_3333_31b0561` and
`verify_Huang2012Fig1Revised_4444_31b0561`, which ran back to back in the same batch.

| | |
|---|---|
| commit | `31b0561` |
| branch | `RSS-V2` |
| instance | `ChenFig5_33`, H=36, 14 transitions |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B → 384 bootstrap proposals → SFT 3 epochs → online |
| seed | 1 |
| budget | 384 bootstrap proposals + 48 rounds x 16 slots |
| wall clock | 2349 s |
| checkpoints | none (`--checkpoint-every 0`), **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/chain_31b0561.sh`, log in `terminal.log`):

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
  --out runs/verify/ChenFig5_33_31b0561
```

Phase 0: 384 proposals → 217 completed and verified → 49 distinct orders → 25 SFT
targets, `B0 = 70`.

## Result

- **B0 = 70 -> online best 59 (round 25) -> final 59.** Chain: 65 (r4) -> 64 (r5) ->
  62 (r14) -> **59 (r25)**.
- `offline_best = 56`, gap 3.
- **653 / 817 draws feasible (79.9 %)**, 164 deadlocks, 46 accepted updates, 46 distinct
  makespans, online feasible thirds 136 / 215 / 253 of 256, round 48 with 16 / 16
  feasible whose best proposal is the record.
- Revision work: 324 proposals revised a complete draft, 296 chose more than one cut,
  184 re-sampled at least two, 4 completed exactly and beat their own draft;
  `system_revision_interval` holds 581 rows. 348 fresh proposals started from the initial
  marking and 341 of them saw a same-state completion contrast in the action prompt, of
  which 4 matched or beat the pre-round record.

### Against the two previous commits on this instance

| | `84eeeea` | `f87174e` | `31b0561` |
|---|---:|---:|---:|
| committed best | 58 | **57** | 59 |
| offline observed-graph best | 57 | **54** | 56 |
| feasible rate | 53.1 % | 70.5 % | **79.9 %** |
| deadlocks | 360 | 241 | **164** |
| accepted updates | 43 | 43 | **46** |
| round 48 | 15/16, 70 | 16/16, 57 | 16/16, 59 |
| wall clock | 1872 s | **2128 s** | 2349 s |

On this instance `31b0561` keeps the trend in feasibility and deadlocks but gives back
2 makespan units against `f87174e` (59 against 57) and 2 on the observed graph (56
against 54). Its record also lands earlier and then stops: 59 is reached at round 25 and
no proposal beats it in the remaining 23 rounds.

## Audits

```
python tools/check_failure_ledger.py runs/verify/ChenFig5_33_31b0561/record.sqlite ChenFig5_33
{'fresh_deadlocks': 104, 'replay_deadlocks': 60, 'negative': 108, 'positive': 177}
```

104 + 60 = 164 matches the 164 deadlocks in `draw`.

## Files

- `README.md`, `summary.json`, `rounds.csv`, `report.md`, `record_config.json`,
  `live.png`, `terminal.log`, `bootstrap.json`, `record.sqlite.gz`
  (7,409,448 B, sha256
  `c35cec2b654821163bba0908a93e6e0505550faaf83874467b5ed6b6c0e72a94`;
  verified after gunzip: `pragma integrity_check` ok, 48 rounds, 817 draws, 653 exact,
  581 `system_revision_interval`, 4 records).
- No model file is kept: `weight_files=0`.
