# Provenance — `runs/huang1111_s1_continued`

| | |
|---|---|
| commit | `06d8dad` (`Run the 4090 workflow on Huang1111 with instance-specific post-run references`) |
| branch | `RSS-V2` |
| search policy | `evolve` (failure revisits + branch replay + decision waves) |
| online update | `--update-every 1` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive |
| instance | `Huang2012Fig1Revised_1111`, H=24, 38 transitions, `--index-mode none` |
| seed | 1 |
| wall clock | 1172 s for rounds 33-48 (the first 32 rounds ran in the crashed first attempt) |

## Instance name

`PNfiles` contains `Huang2012Fig1Revised_1111`, `_2222`, `_3333`, `_4444` — there is no
`_111` instance, and the commit's own `tools/run_huang1111.sh` uses
`Huang2012Fig1Revised_1111`. The run therefore uses **1111** (H=24 firings), not 4444
(H=96).

## Command

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507

# first attempt (rounds 1-40, interrupted by a full disk while writing round-40 checkpoint)
python -u -m rss --search-policy evolve --instance Huang2012Fig1Revised_1111 \
  --index-mode none --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 8 --save-final-adapter --out runs/huang1111_s1

# resume from the round-32 checkpoint into a fresh directory (documented workflow)
python -u -m rss --resume-from runs/huang1111_s1/checkpoints/round-0032 \
  --rounds 48 --save-final-adapter --out runs/huang1111_s1_continued
```

The database in `runs/huang1111_s1_continued/record.sqlite` contains all **48** rounds
(1-32 restored from the checkpoint, 33-48 computed after the resume), so the exported
numbers are run-complete.

## Result

- 48 rounds x 16 slots, **768 / 768 proposals executed exactly**, 48 / 48 update blocks.
- **11 records, all `source = system`.**
- Record path: 669 -> 517 (r1) -> 494 (r3) -> 443 (r5) -> 437 (r9) -> 425 (r11) ->
  418 (r15) -> 407 (r24) -> 398 (r30) -> **371 (r31)**, then 17 rounds without a record.
- `offline_best = 371`: the offline observation channel found nothing better than the
  committed record (gap 0).
- Best retained opening 371, worst 607; 24 openings, 24 resource-opening families.

## Post-run references for this instance (the commit added these to `report.md`)

| reference | makespan | RSS (371) vs it |
|---|---:|---:|
| PDR / LPT | 415 | **-10.6 %** |
| RL baseline (PNC-MLPPO) | 431 | **-13.9 %** |

This is the first instance in this project where RSS's own self-generated record is
**shorter than both baselines**, and the report's reference block is instance-specific
(it does not reuse the Huang 4444 numbers).

## Mechanism readings

| quantity | value |
|---|---|
| proposals from the initial marking | 406 of 768 |
| max reused prefix | 22 firings of 24 |
| replay group-rounds with distinct branches | 181 / 181 |
| same-state comparisons / won | 2,131 / 773 (36.3 %) |
| proposals with local decision credit | 55 of 768 |
| `system_continuation_failure` rows | 303 |
| records with cut <= 8 firings | 7 of 11 (six at cut 0, one at cut 8) |

Record cuts: `[0, 0, 0, 0, 17, 0, 22, 0, 8, 21, 12]` — on this instance the improvements
are mostly full reconstructions from the initial marking, with two mid-schedule rewrites
(cut 17, 22) and three shallow ones (8, 21, 12).

## Incident: disk full during the first attempt

The first attempt died at round 40 with
`sqlite3.OperationalError: database or disk is full` while writing the round-40
checkpoint; the root filesystem was at 100 % (24 MB free) because every run keeps a full
database snapshot per checkpoint (6 checkpoints ~ 2.5 GB per run, 21 GB accumulated).
Space was recovered by deleting the checkpoints of four already-exported/completed runs
(`huang_evolve_s1`, `huang_evolve_branches_s1`, `huang_decision_waves_s1`,
`chen_fig5_11_evolve_s1`) and the local `deliver/` bundle; every `record.sqlite`,
`report.md` and `final_adapter.pt` was kept. `terminal_first_attempt.log` is the complete
first-attempt stdout ending in that traceback.

## Files

- `README.md` (exporter summary), `summary.json`, `rounds.csv`, `report.md`,
  `record_config.json`, `live.png`,
  `terminal.log` (resumed run, ends with
  `[rss] done: B0=None final=371.0 offline_best=371.0 weight_files=3 1172s`),
  `terminal_first_attempt.log` (rounds 1-40 and the disk-full traceback).
- `record.sqlite.gz` — full database, gzip level 9, **6,860,144 bytes**, sha256
  `54fb057900f22dbfaf92d369faa0cfa74443edc56f829b56d9edbb7d3e2357ea`; verified after
  compression (`integrity_check` ok, 20 tables, 48 rounds, 768 draws, 768 exactly
  executed, 11 records, 303 failure rows, final 371).
- `final_adapter.pt` stays on the server in `runs/huang1111_s1_continued/`.
