# Runs on Huang 2012 Fig 1 (4444), 48 rounds x 16 slots

Every number here is derived from the run's `record.sqlite` by `tools/export_run.py`; the
database stays out of git (70 MB), the exported artifacts are a few hundred KB.

| run | what changed | records | gradient steps | positive samples / round | edits beating their parent | whole-plan median |
|---|---|---:|---:|---:|---:|---|
| `aepo_4444_mcr_baseline` | AEPO v3 before this change set | **1** (1325 -> 1315) | 10 / 48 | 0 (38 blocks all-zero) | 1 / 513 (0.2%) | 3744 -> 3762 |
| `aepo_4444_abc` | A+B+C, every anchored slot on a sampled parent | 0 | **47 / 48** | **0-14 (median 3)** | **98 / 501 (19.6%)** | 3725 -> 3608 |
| `aepo_4444_mix_partial` | as above, 25% of slots still edit the record | 0 (11 rounds) | 11 / 11 | 2-13 | in progress | in progress |

## What the change set actually did

The measured failure was **not** a weak optimiser, it was an empty learning signal: one
record in 48 rounds, ten gradient steps, and 38 of 48 update blocks whose every advantage
was zero.  After A (parents sampled by J rank, group keys fixed, KL anchored to the last
record-producing policy, saturation detection) and B (window bound, state-joined segments,
slot reclamation, two ledgers, per-cut credit):

- the update runs in **47 of 48** blocks instead of 10;
- **98 of 501** anchored edits beat the schedule they edited, against 1 of 513 before;
- `singletons` is **0** in every block (the whole-plan channel was silently dropped before);
- groups are `2 | 7..11` rows instead of `1 | 5 | 6`.

## What it did not do

**No record.**  With every anchored slot on a sampled parent, the run never edited the
record itself, so it could not beat it (the record stayed at the seeded 1325).  That is why
`--parent-mode mixed` exists: it keeps a share of the slots on the record.  The mix run is
the test of that, and it is still running.

**The whole-plan sampler barely moved**: median 3725 -> 3608, best 2802.  The decision
dossier (C) did not change what the model writes from scratch; it changed what it can be
told, not what a 4B model can solve in one pass.  A 96-firing order is still out of reach;
this is the strongest evidence yet that the useful operator is the edit, not the rewrite.

## Files

- `README.md` (this file per run), `report.md` (the run's own report, Chinese),
  `live.png` (the live figure at the last round), `rounds.csv` (per-round table),
  `summary.json` (aggregates), `bootstrap.json`, `record_config.json`.
