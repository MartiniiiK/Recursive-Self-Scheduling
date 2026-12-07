# Provenance — `runs/huang1111_role_s1`

| | |
|---|---|
| commit | `3c1cc7b` (`Learn role-conditioned dispatch policies from measured timed-state rejoins`) |
| branch | `RSS-V2` |
| search policy | `evolve` + role-conditioned dispatch from measured rejoin pairs |
| online update | `--update-every 1` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive |
| instance | `Huang2012Fig1Revised_1111`, H=24, 38 transitions, `--index-mode none` |
| seed | 1 |
| wall clock | 3682 s (48 rounds, ~77 s per round) |
| launcher | `bash tools/run_huang1111.sh runs/huang1111_role_s1` |

## Result — new best on this instance

- 48 rounds x 16 slots, **768 / 768 proposals executed exactly**, 47 / 48 update blocks.
- **12 records, all `source = system`.** Path: 675 -> 636 -> 511 -> 475 (all r1) ->
  449 (r8) -> 442 (r9) -> 434 (r13) -> 432 (r15) -> 426 (r16) -> 412 (r26) ->
  406 (r29) -> **351 (r38)**, then 10 rounds without a record.
- `offline_best = 351`: the offline channel found nothing better than the committed record.
- Best retained opening 351, worst 559.

**All four versions on Huang 1111, same seed and budget:**

| commit | what it adds | final |
|---|---|---:|
| `06d8dad` | reference run | 371 |
| `3a28b2a` + `08a0537` | plan experience from first-start outcomes | 411 |
| `f404e65` | two-check verification + splice replay | 412 |
| **`3c1cc7b`** | matched rejoin pairs, role-conditioned dispatch | **351** |

That is **20 shorter than the previous best (371)** and within 1 of the strongest baseline
on this instance (PPO `MaskablePPO` 350, greedy 351) — i.e. RSS is now level with PPO here
after being 21 behind it.

The decisive records are late: 426 -> 412 (r26), 412 -> 406 (r29), and **406 -> 351 (r38,
cut 2)** — a shallow rewrite at the second firing of the schedule, which is the kind of
early rearrangement the earlier versions never reached.

## The rejoin machinery, as measured

| table | rows | meaning |
|---|---:|---|
| `system_coordination` | **8,372** | one row per (trace, rival, cut) pair: the shared timed state, the lead at the rejoin, the lead at completion, the credit, and the facts |
| `system_coordination_junction` | **435** | the rejoin states themselves: `terminal = 1` when the two traces only meet at completion |
| `system_coordination_support` | **1,942** | per-guard success/failure counts backing the role conditions |

- of the 435 junctions, **189 rejoin before completion** and **246 only at completion**;
- of the 8,372 pairs, **7,722 keep the rejoin lead exactly to the end** (`lead == finish`)
  and 650 do not — the "lead preserved" family the design uses for attribution;
- 68 pairs carry non-zero local credit.

The clean-attribution pattern the design relies on is therefore the majority case, not a
rare one: when two traces reach the same timed state and then follow a common suffix, the
lead measured at the rejoin is the lead at the finish (e.g. `lead = finish = 75` appears in
many pairs from round 1 onward). This is what separates "this stretch of coordination saved
time" from "this whole trajectory happened to be shorter".

## Other mechanism readings

| quantity | value |
|---|---|
| proposals from the initial marking | 418 of 768 |
| max reused prefix | 22 firings of 24 |
| replay group-rounds with distinct branches | 175 / 175 |
| same-state evidence comparisons | 55 (all won) |
| proposals with local decision credit | 64 of 768 |
| record cuts | `[0,0,0,0,22,5,5,21,0,8,8,2]` — 4 full regenerations, 1 mid-schedule, 4 shallow (2-8), 2 deep (21-22) |

## Notes

- The launcher still writes `--checkpoint-every 8`; the 2.2 GB `checkpoints/` directory was
  removed after the run per the standing instruction. `record.sqlite`, `report.md` and
  `final_adapter.pt` were kept.
- Files: `README.md` (exporter summary), `summary.json`, `rounds.csv`, `report.md`,
  `record_config.json`, `live.png`, `terminal.log`, `record.sqlite.gz`
  (7,515,050 B, sha256 `386b19636f035163be7de6862f0e74d1972b07ec4b7bef326e9b739f889fb130`;
  verified: 26 tables, 48 rounds, 768/768 exact, 12 records, 8,372 coordination pairs,
  435 junctions, final 351).
