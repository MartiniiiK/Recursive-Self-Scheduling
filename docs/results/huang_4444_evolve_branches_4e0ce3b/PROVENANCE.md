# Provenance — `runs/huang_evolve_branches_s1`

| | |
|---|---|
| commit | `4e0ce3b` (`Replay verified resource states to evolve paired scheduling decisions`) |
| branch | `RSS-V2` |
| search policy | `evolve` (now with same-state branch replay) |
| online update | `--update-every 1` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive (no `--init-ckpt`) |
| machine | RTX 4090 24 GB, conda `base`, Python 3.14.4, torch 2.13.0+cu130 |
| instance | `Huang2012Fig1Revised_4444`, H=96, 38 transitions, `--index-mode none` |
| seed | 1 |
| wall clock | 4323 s (48 rounds, 85-95 s per round) |

## Command

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507

python -m rss --search-policy evolve \
  --instance Huang2012Fig1Revised_4444 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 8 --save-final-adapter \
  --out runs/huang_evolve_branches_s1
```

Startup line specific to this commit:
`[rss] replay: own verified prefixes, same-state continuations and resource decision
evidence in each round`.

## Result

- 48 rounds x 16 slots, **768 / 768 proposals executed exactly**, 48 / 48 update blocks.
- **19 records, all `source = system`** (two more than `43484c9`, but a worse record).
- Record path: 3295 -> 2895 (r1) -> 2632 (r2) -> 2626 (r3) -> 2539 (r6) -> 2443 (r7) ->
  2423 (r11) -> 2249 (r12) -> 2196 (r13) -> 2095 (r21) -> 2060 (r25) -> 1980 (r28) ->
  1932 (r29) -> 1819 (r30) -> 1806 (r33) -> 1804 (r36) -> **1726 (r44)**.
- `offline_best = 1706` (20 shorter than the committed record, never read online).
- Best retained opening 1726, worst 2443; 24 openings, 24 distinct resource-opening
  families.

## Same-state branch replay, as measured

| quantity | value |
|---|---|
| replay groups per round | 3 (constant, 8 repair slots split 2-3 per group) |
| distinct completed branches per group-round | 8 of 8, every round (141/141 groups over the run) |
| paired comparisons (same state, two actions, both completed) | 323 cumulative |
| of those, the alternate finished shorter | 147 |
| all evidence comparisons / won | 1,567 / 711 (45.4 %) |
| proposals that received local decision credit | 116 of 768 |
| `system_state_witness` rows (state, action, remaining, draw, cut) | 53,592 over 50,952 distinct states |
| `system_focus` rows (states chosen for branch replay) | 32, of which 4 produced a record |
| max reused prefix per round | 21-51 firings of 96 |

## Where the records came from (this is the important negative)

Cut = number of firings inherited from the parent before the rewritten action.

```
[0, 0, 0, 16, 20, 0, 24, 16, 20, 43, 47, 14, 18, 15, 25, 0, 0, 27, 32]
```

- 6 records are full regenerations from the initial marking (cut 0);
- the other 13 diverge at cut **14-47** — i.e. in the second half of the schedule;
- **not a single record diverges within the first 8 firings**, against 8 of 16 in
  `43484c9` (`[0,0,0,0,3,3,24,3,3,0,49,4,4,4,4,16]`).

The same-state channel is therefore concentrating on states that the archive already
reaches late, and it leaves the early resource order alone. That matches the outcome:
where `43484c9` broke through at r14 (2327 -> 2034) and r26 (1739 -> 1627), this run
keeps making 5-60 unit steps in the same depth band.

## Comparison with `43484c9` (same instance, seed, budget, start state)

| round | `43484c9` | `4e0ce3b` | difference |
|---:|---:|---:|---:|
| 1 | 2984 | 2895 | **-89** |
| 3 | 2678 | 2626 | **-52** |
| 7 | 2430 | 2443 | +13 |
| 12 | 2340 | 2249 | **-91** |
| 14 | 2034 | 2196 | +162 |
| 19 | 1892 | 2196 | +304 |
| 22 | 1739 | 2095 | +356 |
| 26 | 1627 | 2060 | +433 |
| 36 | 1627 | 1804 | +177 |
| 48 | **1627** | 1726 | +99 |

The branch-replay commit is ahead for the first ~12 rounds and then falls behind
permanently; it never reproduces the r14 and r26 breakthroughs. Final 1726 vs 1627:
**99 worse**, with offline_best 1706 vs 1620.

Positive readings that are still true: records keep arriving much later (r28, r29, r30,
r33, r36, r44) instead of stopping at r26, so the plateau is delayed rather than removed;
and 45.4 % of comparisons now favour the alternate action, against 35.2 % in `43484c9`.

## Files

- `README.md` (exporter summary), `summary.json`, `rounds.csv` (per-round: fresh / repair
  slots, segments, max reused prefix, replay groups, distinct branches, paired
  comparisons, cumulative comparisons and wins), `report.md`, `record_config.json`,
  `live.png`, `terminal.log` (ends with
  `[rss] done: final=1726.0 offline_best=1706.0 weight_files=7 4323s`).
- `record.sqlite.gz` — the complete database, gzip level 9, **13,337,669 bytes**,
  sha256 `7f2e3cb236d795dee877aa304e86f268bb9bd4254aaf11773a13ac455af5e074`.
  Verified after compression: `pragma integrity_check` = ok, 17 tables, 48 rounds,
  768 draws, 768 exactly executed, 19 records, final 1726.
- `final_adapter.pt` (64 MB) stays on the server in `runs/huang_evolve_branches_s1/`.

## Note on the reference correction

The message accompanying `4e0ce3b` states that the round-26 reference was corrected from
2230 to 2129. In this run, round 26 has 16 `system_outcome` rows whose `reference_J` spans
2060-2578, and the committed record at that round is 2060, so a single 2230/2129 pair is
not reproducible from the published database alone. The CPU check that produced those two
numbers is `tools/check_system_training.py`, which passes here.
