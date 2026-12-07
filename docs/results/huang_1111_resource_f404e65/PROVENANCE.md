# Provenance — `runs/huang1111_resource_s1`

| | |
|---|---|
| commit | `f404e659c97fccffa7f84d612374971e05abd8fa` (`Ground dispatch advice in verified resource choices and replay the measured splice`) |
| branch | `RSS-V2` |
| search policy | `evolve` + verified resource advice + splice replay |
| online update | `--update-every 1` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive |
| instance | `Huang2012Fig1Revised_1111`, H=24, 38 transitions, `--index-mode none` |
| seed | 1 |
| wall clock | 3375 s (48 rounds, ~70 s per round) |
| launcher | `bash tools/run_huang1111.sh` (out dir `runs/huang1111_resource_s1`) |

## Result

- 48 rounds x 16 slots, **768 / 768 proposals executed exactly**, 48 / 48 update blocks.
- **10 records, all `source = system`.** Path: 675 -> 636 -> 598 -> 495 (all r1) ->
  482 (r5) -> 480 (r8) -> 469 (r9) -> 438 (r12) -> 419 (r15) -> **412 (r22)**, then 26
  rounds without a record.
- `offline_best = 407` (5 shorter than the committed record, never read online).
- Best retained opening 412, worst 610.

**Three versions on the same instance, seed and budget:**

| commit | what it adds | final |
|---|---|---:|
| `06d8dad` | nothing (reference run) | **371** |
| `3a28b2a` + `08a0537` | plan experience from first-start outcomes | 411 |
| `f404e65` | two-check verification + splice replay | **412** |

So the verification and the replay selector did not recover the 371: this run is 41 worse
than the no-experience version and 1 worse than the previous plan version.

## The two checks, as measured

`system_resource_contrast` — 192 same-state contrasts extracted from self-generated traces
(which transitions were ready, how many slots the resource had, the measured wait on the
fast and slow side).

`system_resource_proposal` — 396 advice attempts written by the agent inside the ordinary
planning call:

| verdict | count | meaning |
|---|---:|---|
| `unsupported_order` | **272** | the originating trace did not actually start A before B (the first check failed) |
| `unparsed` | 46 | the text did not parse into a rule |
| `unobserved_capacity` | 11 | the trace never observed that capacity (the first check failed) |
| `supported` | **67** | passed both checks and was eligible for a prompt |

So **283 of 396 (71 %) were rejected before reaching the model**, and only 67 (17 %) were
shown. The filtering works as designed; there is simply very little left to show.

`system_resource_use` — 293 rows where a supported advice met a later decision point:
43 distinct states, `followed = 1` in 183, `followed = 0` in 110.

Realised makespans for the 243 draws that met an advice:

| | draws | faster than their round reference | median J |
|---|---:|---:|---:|
| followed the advice | 174 | **0** | 587 |
| ignored the advice | 69 | **0** | 638 |

None of them beat the round reference — the advice is shown to draws that are already
slower than the incumbent, so this comparison cannot show an effect; it can only show that
following the advice is not what makes a draw a record. The records themselves came from
the ordinary channel (cuts 0, 0, 0, 0, 0, 8, 8, 6, 19, 17).

## Splice replay

The selector did find the profitable splice: the 412 record's cut is **17**, the same depth
as the 411 trace's cut (`r17-system-15`, arrive at clock 262, 149 remaining, 14 saved over
its parent). Verified independently against the previous database by replaying its first
17 actions: `clock = 262.0`, `411 - 262 = 149.0`, `425 - 411 = 14`. So the replay target is
correct — the run simply could not improve on it afterwards (26 record-free rounds).

## Other mechanism readings

| quantity | value |
|---|---|
| proposals from the initial marking | 412 of 768 |
| max reused prefix | 22 firings of 24 |
| replay group-rounds with distinct branches | 178 / 178 |
| same-state comparisons / won | 2,116 / 836 (39.5 %) |
| proposals with local decision credit | 47 of 768 |
| `system_continuation_failure` rows | 308 |
| `system_lesson` rows | 646 |

## Notes

- The launcher still passes `--checkpoint-every 8`; the 2.1 GB `checkpoints/` directory was
  deleted after the run, per the standing instruction. `record.sqlite`, `report.md` and
  `final_adapter.pt` were kept.
- Files: `README.md` (exporter summary), `summary.json`, `rounds.csv`, `report.md`,
  `record_config.json`, `live.png`, `terminal.log`, `record.sqlite.gz`
  (6,523,371 B, sha256 `a399d7fcbb772632c74d31a0724a7f487dbd48a36c277c1acd8afb9198a21a2d`;
  verified: 23 tables, 48 rounds, 768/768 exact, 10 records, 192 contrasts, 396 proposals,
  293 uses, final 412).
