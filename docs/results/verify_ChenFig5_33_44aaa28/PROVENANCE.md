# Provenance — `runs/verify/ChenFig5_33_44aaa28`

Two waves per round and start-point credit
([`44aaa28`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/44aaa287986aaf3593bdc874ee3388218763222c),
*Connect scheduling waves and train agent-selected replay starts*), on `ChenFig5_33`.
Same instance, seed, warm-up config and online budget as
`verify_ChenFig5_33_8c20ffa`, so the only difference is the commit.

| | |
|---|---|
| commit | `44aaa28` (`Connect scheduling waves and train agent-selected replay starts`) |
| branch | `RSS-V2` |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B → 384 bootstrap proposals → SFT 3 epochs → online |
| seed | 1 |
| budget | 384 bootstrap proposals + 48 rounds x 16 slots, split 8 + 8 per round |
| wall clock | 2654 s online (~55 s per round, roughly double `8c20ffa`) |
| checkpoints | none (`--checkpoint-every 0`), **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/run_33_44aaa28.sh`, log in `terminal.log`):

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
  --out runs/verify/ChenFig5_33_44aaa28
```

Phase 0 reproduced exactly as under `8c20ffa`:

```
[rss] self-distillation: 384 proposals, 49 verified orders, 25 targets, 3 epochs; B0=70.0
```

## Result

- **B0 = 70 -> online best 61 (round 4) -> final 61.** One record, in round 4; the
  rounds 1-3 before it were all dead (0 / 16 feasible each).
- `offline_best = 59`, **gap 2** — up from `8c20ffa`, where the offline ceiling equalled
  the record (61) and left no headroom.
- 488 / 817 draws feasible (59.7 %), 329 deadlocks, 37 accepted updates.

### The diversity collapse is fixed

| | `8c20ffa` | `44aaa28` |
|---|---:|---:|
| feasible rate | 88.0 % | 59.7 % |
| deadlocks | 98 | 329 |
| distinct makespans over all draws | 34 | **43** |
| distinct makespans per round, r22-48 | 1-4 | **5-12** |
| online feasible thirds (of 256) | 160 / 256 / 254 | 38 / 165 / 236 |
| round 48 | 16 / 16, best 71 | 14 / 16, best 63 |
| offline best / gap | 61 / 0 | **59 / 2** |

The previous run finished every proposal and collapsed onto a handful of makespans. This
one gives up 28 points of feasibility and gets the spread back: 5-12 distinct makespans
per round in the second half instead of 1-4, and the observed-edge graph now holds a
59 that the online run never committed. The committed best is unchanged at 61.

### How the three changes actually behaved

**Two waves.** The split is real and exact: 384 draws in wave 1 and 384 in wave 2.
Wave-2 start choices over the 48 rounds:

| wave-2 decision | count |
|---|---:|
| restart from the initial marking | **354** |
| resume at an earlier cut of the same lineage | 10 |
| resume at another point of the same lineage | 10 |
| resume on another lineage | 10 |

So in 92 % of the second waves the agent looked at the first wave's results and chose to
start over rather than continue from a historical decision point. When it did resume, the
outcome was poor: of 218 completed wave-2 proposals, 17 carried a frozen same-state
reference and **none of them beat it**; the 10 rounds with a measurable gap have median
-12.5 (8 slower, 2 tied, 0 faster). The intra-round feedback therefore mostly works as a
*diagnostic that restarting is better*, not as a way to improve a continuation.

**Start-point credit.** Live and separated from action credit: 162 `start_credit` entries
across the run (2-8 per round), and the report records
`选点参照下的续排退化进入已接受更新 46 次` - 46 accepted updates carry a start-point
regression credited on the reference rather than on the executed action.

**Record-refresh retry.** **Never triggered.** No round has a `record_retry` or a
`deferred_records` entry, so no record-bearing update exceeded the KL cap and the
shrink-twice-then-retry path was not exercised by this run. It remains untested here.

### Against the six earlier runs, same instance and seed

| | `9371f8d` | `bc8869a` | `f2b71b4` | `cdeb393` | `84eeeea` | `8c20ffa` | `44aaa28` |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 | - | - | - | - | - | 70 | **70** |
| committed best | 59 | 59 | 59 | 60 | **58** | 61 | 61 |
| offline observed-graph best | 59 | **54** | 58 | 56 | 57 | 61 | 59 |
| offline gap | 0 | 5 | 1 | 4 | 1 | 0 | 2 |
| feasible rate | 35.7 % | 52.7 % | 66.9 % | 69.5 % | 53.1 % | 88.0 % | 59.7 % |
| deadlocks | 494 | 363 | 254 | 234 | 360 | **98** | 329 |
| accepted updates | 33 | 46 | 47 | 47 | 43 | 39 | 37 |
| round 48 | 7/16, 65 | 8/16, 63 | 14/16, 61 | 13/16, 68 | 15/16, 70 | **16/16**, 71 | 14/16, 63 |
| wall clock | 1424 s | 1968 s | 2378 s | 2451 s | 1872 s | 1447 s | 2654 s |

Committed best ranking: `84eeeea` 58 < `9371f8d`/`bc8869a`/`f2b71b4` 59 < `cdeb393` 60 ~
`8c20ffa` 61 ~ `44aaa28` 61. The two-wave run costs nearly twice the wall clock of
`8c20ffa` and does not move the committed best; what it recovers is the exploration that
phase 0 had suppressed, visible in the offline ceiling (59 against 61) and in the
per-round spread.

On this instance the binding constraint is no longer validity (that was solved by phase 0)
and is not yet schedule quality: the online loop samples widely but only commits what it
happened to hit in round 4. The 59 sits in the observed graph, uncommitted, which is the
same gap that all the earlier runs show in one form or another.

## Audits

`tools/check_failure_ledger.py`:

```
{'fresh_deadlocks': 263, 'replay_deadlocks': 66, 'negative': 153, 'positive': 260}
```

263 + 66 = 329 matches the 329 deadlocks in `draw`. `tools/check_checkpoint.py` reports
`check_checkpoint OK: uninterrupted and resumed decisions and records match` on this
commit before the run.

## Files

- `README.md`, `summary.json`, `rounds.csv`, `report.md` (including the per-round
  two-wave table), `record_config.json`, `live.png`, `terminal.log`, `bootstrap.json`,
  `record.sqlite.gz`
  (6,661,291 B, sha256
  `c21e6d9c5ac9f75fcbf480e214447b81cc2330e86784ee9d914b730f440d0de5`;
  verified after gunzip: `pragma integrity_check` ok, 48 rounds, 817 draws, 488 exact,
  768 `proposal_decision`, 817 `system_outcome`, 14,129 `system_free_choice`,
  2,219 `system_retained_interval`, 67 `system_replay_loss`, 20,006
  `system_feas_visit`, 329 `system_feas_pair`, 1 record, final 61).
- No model file is kept: `weight_files=0`.
