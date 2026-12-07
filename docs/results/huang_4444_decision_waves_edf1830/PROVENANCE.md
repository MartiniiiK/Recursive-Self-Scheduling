# Provenance — `runs/huang_decision_waves_s1`

| | |
|---|---|
| commit | `edf1830` (`Use timed decision feedback between waves of self-generated schedules`) |
| branch | `RSS-V2` |
| search policy | `evolve` (two-wave proposals with same-state decision feedback) |
| online update | `--update-every 1` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive |
| machine | RTX 4090 24 GB, conda `base`, Python 3.14.4, torch 2.13.0+cu130 |
| instance | `Huang2012Fig1Revised_4444`, H=96, 38 transitions, `--index-mode none` |
| seed | 1 |
| wall clock | 7228 s (48 rounds, ~150 s per round; 1.6x the previous evolve runs) |

## Command

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507

python -m rss --search-policy evolve \
  --instance Huang2012Fig1Revised_4444 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 8 --save-final-adapter \
  --out runs/huang_decision_waves_s1
```

## Result

- 48 rounds x 16 slots, **768 / 768 proposals executed exactly**, 48 / 48 update blocks.
- **18 records, all `source = system`.**
- Record path: 3132 -> 2692 (r1, five records inside the first round) -> 2442 (r2) ->
  2351 (r4) -> 2207 (r6) -> 2031 (r9) -> 1903 (r14) -> 1847 (r15) -> 1801 (r18) ->
  **1745 (r20)**, then **28 rounds without a single new record**.
- **`offline_best = 1620`**, first observed at round 31 and held to the end: the run
  generated a 1620 schedule but never committed it, leaving 125 units on the table.
- Best retained opening 1745, worst 2177; 24 openings, 24 resource-opening families.

## The two waves, as measured

| quantity | value |
|---|---|
| `system_lesson` (same-state slower/faster pairs after wave 1) | **580** rows |
| paired same-state comparisons | 302 cumulative |
| all evidence comparisons / won | 1,326 / 605 (45.6 %) |
| replay groups per round | 4 (2 `early_contention`, 1 `winning_state`, 1 `archive`) |
| replay group-rounds completing distinct branches | 188 / 188 |
| proposals receiving local decision credit | 82 of 768 |
| segments written per round | 122 at the end (85 in `4e0ce3b`) |
| max reused prefix | 47 firings |

The lesson table is the concrete artefact of the wave mechanism. Example (round 1,
state `fa192c3a…`): slower `r01-system-2` chose `[T3 T2 T1 T3]` with first wait 75 and
window 150; faster `r01-system-1` chose `[T1 T3 T0 T33]` with first wait 69 and window 99;
observed completion gap 401.

## Where the records came from

Cut = firings inherited from the parent before the rewritten action:

```
[0, 0, 0, 0, 0, 0, 0, 24, 2, 24, 6, 0, 8, 24, 12, 24, 13, 13]
```

This is an improvement over `4e0ce3b` (`[0,0,0,16,20,0,24,16,20,43,47,14,18,15,25,0,0,27,32]`):
4 records now diverge within the first 8 firings (cuts 2, 6, 8 and three at 0), against
none before, and 7 of 18 are full regenerations. The deep-cut records that do appear are
mostly 24, which is where the retained openings sit.

## Where it stops

| round | `43484c9` | `4e0ce3b` | `edf1830` |
|---:|---:|---:|---:|
| 1 | 2984 | 2895 | **2652** |
| 2 | 2984 | 2632 | **2442** |
| 4 | 2621 | 2626 | **2351** |
| 6 | 2543 | 2539 | **2207** |
| 8 | 2430 | 2443 | **2184** |
| 10 | 2430 | 2443 | **2031** |
| 14 | 2034 | 2196 | **1903** |
| 18 | 2034 | 2196 | **1801** |
| 20 | 1892 | 2196 | **1745** |
| 24 | 1739 | 2095 | 1745 |
| 28 | **1627** | 1980 | 1745 |
| 48 | **1627** | 1726 | 1745 |

It is the fastest configuration to 2000 by a wide margin — it reaches 2031 by round 10,
where `43484c9` needs 32 rounds to get past 2034 — and then it stops dead at 1745 for the
remaining 28 rounds. Final: 118 worse than `43484c9` (1627), 19 worse than `4e0ce3b`
(1726). Its own `offline_best` (1620) is *better* than both, so the failure in the second
half is in **what gets committed**, not in what gets generated.

## Files

- `README.md` (exporter summary), `summary.json`, `rounds.csv`, `report.md`,
  `record_config.json`, `live.png`, `terminal.log` (ends with
  `[rss] done: final=1745.0 offline_best=1620.0 weight_files=7 7228s`).
- `record.sqlite.gz` — full database, gzip level 9, **20,628,505 bytes**, sha256
  `ecbb499cad86a702cd6ad6334d3dadc09d43951cf717f65de7c32b4d42593577`; verified after
  compression (`integrity_check` ok, 18 tables, 48 rounds, 768 draws, 768 exactly
  executed, 18 records, final 1745).
- `final_adapter.pt` (64 MB) stays on the server in `runs/huang_decision_waves_s1/`.
