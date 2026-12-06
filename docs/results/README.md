# Runs on Huang 2012 Fig 1 (4444), 48 rounds x 16 slots

Every number here is derived from the run's `record.sqlite` by `tools/export_run.py`; the
database stays out of git (70 MB), the exported artifacts are a few hundred KB.

| run | setting | record | gradient steps | positive samples | edits beating their parent | recombination mean |
|---|---|---:|---:|---:|---:|---:|
| `aepo_4444_mcr_baseline` | AEPO v3 before this change set | **1325 -> 1315** | 10 / 48 | 1 in the whole run | 1 / 513 (0.2%) | 1386 |
| `aepo_4444_abc` | A+B+C, every anchored slot on a sampled parent | none (1325) | **47 / 48** | 0-14, median 3 | **98 / 501 (19.6%)** | 1995 |
| `aepo_4444_mix` | as above, 25% of slots edit the record | **1325 -> 1315** | **47 / 48** | 0-14, median 0 | 37 / 499 (7.4%) | **1425** |

## What the change set actually did

The measured failure was **not** a weak optimiser, it was an empty learning signal: one
record in 48 rounds, ten gradient steps, and 38 of 48 update blocks whose every advantage
was zero.  After A (parents sampled by J rank, group keys fixed, KL anchored to the last
record-producing policy, saturation detection) and B (window bound, state-joined segments,
slot reclamation, two ledgers, per-cut credit):

- the update runs in **47 of 48** blocks instead of 10;
- `singletons` is **0** in every block (the whole-plan channel used to be dropped as two
  singletons in every round); groups are `2 | 4..8 | 13` rows instead of `1 | 5 | 6`;
- the all-sampled-parent run beats its own parent **98 of 501** times against **1 of 513**
  before, and the mixed run **37 of 499** while still editing the record every round;
- the saturation detector fires: both `anchor` and `recombine` are declared saturated after
  the record reaches 1315, which matches the offline finding that the splice ceiling over
  the final archive *is* the incumbent.

## What it did not do

**It did not go below 1315.**  All three runs converge to the same schedule: one tail edit at
the end of the record (round 19, `open`, 1325 -> 1315), then nothing.  Recombination reaches
1315 by splicing the 1315 route with itself, i.e. it reproduces the incumbent instead of
improving it.  This is structural rather than a training problem: the measured best possible
splice over the baseline archive is exactly 1315.

**The whole-plan sampler barely moved**: median 3585 -> 3761 -> 3662 across thirds, best
2696.  The decision dossier (C) changed what the model is told, not what a 4B model can write
in one pass.  A 96-firing order from scratch stays out of reach; the useful operator is the
edit, not the rewrite.

**Positive samples decay to zero once the record is good**: after round 19 the sampled
parents sit near 1315 and an edit of them has no headroom, so the advantage is zero again
from round 24 onward.  Sampling parents by rank keeps the signal alive while the archive is
diverse; once it collapses onto one good schedule, it does not.

## Files

- `README.md` (this file per run), `report.md` (the run's own report, Chinese),
  `live.png` (the live figure at the last round), `rounds.csv` (per-round table),
  `summary.json` (aggregates), `bootstrap.json`, `record_config.json`.
