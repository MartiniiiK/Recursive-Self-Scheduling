# Provenance — `runs/huang1111_plan_s1`

| | |
|---|---|
| commit | `a959781` (HEAD when the run started; it contains the feature commits `3a28b2a` "Ground fresh scheduling plans in measured outcomes from prior rollouts" and `08a0537` "Report current PPO training best only after the RSS run"; `a959781` itself only changes the RL baselines and does not touch the main loop) |
| branch | `RSS-V2` |
| search policy | `evolve` + plan experience (`system_plan_example`, `system_plan_trial`) |
| online update | `--update-every 1` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive |
| instance | `Huang2012Fig1Revised_1111`, H=24, 38 transitions, `--index-mode none` |
| seed | 1 |
| wall clock | 3767 s (48 rounds, ~78 s per round) |
| launcher | `bash tools/run_huang1111.sh` (the repository script) |

## Result

- 48 rounds x 16 slots, **768 / 768 proposals executed exactly**, 48 / 48 update blocks.
- **12 records, all `source = system`.** Path: 669 -> 517 (r1) -> 504 (r4) -> 498 (r5)
  -> 471 (r6) -> 448 (r9) -> 439 (r12) -> 437 (r13) -> 425 (r15) -> **411 (r17)**,
  then 31 rounds without a record.
- `offline_best = 407` (4 shorter than the committed record, never read online).
- Best retained opening 411, worst 595.

**Against the previous version on the same instance, seed and budget this is 40 worse:**

| round | `06d8dad` (no plan experience) | this run | difference |
|---:|---:|---:|---:|
| 1 | 517 | 517 | 0 |
| 4 | 494 | 504 | +10 |
| 6 | 443 | 471 | +28 |
| 12 | 425 | 439 | +14 |
| 17 | 418 | **411** | **-7** |
| 24 | 407 | 411 | +4 |
| 32 | **371** | 411 | +40 |
| 48 | **371** | 411 | +40 |

The plan version is ahead only around r17 (-7) and never reaches the r31 breakthrough
(407 -> 371) that the no-plan run had.

## The plan channel, as measured

| table | rows | meaning |
|---|---:|---|
| `system_plan_example` | **192** | same-state "start opportunity" contrasts extracted from self-generated traces: trigger operation, the operation that could start, the measured delay/released resources, and the source trace |
| `system_plan_trial` | **402** | draws that carried a plan: the agent's decision, threshold, the plan text, whether the condition appeared, the realised timing and makespan |

Trials by agent decision: `within` 364, `atleast` 3, **`unparsed` 35** (the model's plan
text did not parse into a threshold).

Trials by outcome: `met` 193, **`absent` 88** (the trigger never appeared),
**`displaced` 86** (something else took the opportunity), `missed` 24, `started` 11.

Realised makespan of a plan-carrying draw versus its round reference:

| | count |
|---|---:|
| planned draw faster than the reference | **198** |
| planned draw slower than the reference | **199** |

That is a coin flip. So on this instance the plans are faithfully recorded, executed and
scored, but they do **not** predict a faster schedule: half the trials that follow a plan
end up slower than the same-round reference. The counterexample path the design relies on
is therefore not a rare correction, it is half of the data.

## Mechanism readings (unchanged channels)

| quantity | value |
|---|---|
| proposals from the initial marking | 418 of 768 |
| max reused prefix | 20 firings of 24 |
| replay group-rounds with distinct branches | 175 / 175 |
| same-state comparisons / won | 2,218 / 778 (35.1 %) |
| proposals with local decision credit | 71 of 768 |
| `system_continuation_failure` rows | present (same schema as `b3383d9`) |
| record cuts | `[0,0,0,17,0,16,8,8,0,20,14,17]` — 5 full regenerations, the rest shallow |

## Notes

- `tools/run_huang1111.sh` passes `--checkpoint-every 8`, which contradicts the standing
  instruction not to keep checkpoints. The run was launched exactly as requested and the
  `checkpoints/` directory (2.1 GB) was deleted afterwards; `record.sqlite`,
  `report.md` and `final_adapter.pt` were kept.
- Files: `README.md` (exporter summary), `summary.json`, `rounds.csv`, `report.md`,
  `record_config.json`, `live.png`, `terminal.log`, `record.sqlite.gz`
  (6,938,714 B, sha256 `7ac5006b8a9c91cd1b9bdd43b0d4a8d1a3c1d4ef0ccee4550f4db7dd412d6d8e`,
  verified: 22 tables, 48 rounds, 768 draws, 768 exact, 12 records, 192 plan examples,
  402 plan trials, final 411).
