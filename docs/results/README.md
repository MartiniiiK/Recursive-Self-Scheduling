
## Sixteen-task table (all methods)

`docs/results/MAIN_TABLE.md` is the single table for the sixteen main tasks and
all seven methods (RSS, RACE, DAN, IDDQN, PPO-OC, HMPSAC, PNC-GAPPO), including
the action-space protocol, the RACE token and acceptance statistics, and the
PNC-GAPPO checkpoint caveat.  The runs themselves live under `runs/<METHOD>/<family>/<index>/`.
# Runs on Huang 2012 Fig 1 (4444), 48 rounds x 16 slots

Every number here is derived from the run's `record.sqlite` by `tools/export_run.py`; the
exported artifacts are a few hundred KB. Each run directory carries a `PROVENANCE.md` with
the exact commit, command, environment and artifact list.

The four newest runs (`43484c9`, `d92929a`, `ab4545f` online, `ab4545f` frozen) also ship
the full database as `record.sqlite.gz` (2.7-9.1 MB compressed, 54-75 MB restored), so
every record can be traced to its parent trace, its chosen resource action and the
experience the run had at that moment:

```bash
gunzip -c docs/results/huang_4444_evolve_43484c9/record.sqlite.gz > /tmp/record.sqlite
sqlite3 /tmp/record.sqlite "select draw_id, round_id, cut, local_gain, global_gain
  from system_outcome where global_gain > 0 order by global_gain desc;"
```

| run directory | `record.sqlite.gz` | sha256 |
|---|---:|---|
| `huang_4444_role_3c1cc7b` | 26,454,191 B | `932558cec051bf02f70f27d624964a583692af5d8614bb8e083c01b6a31820dd` |
| `huang_1111_role_3c1cc7b` | 7,515,050 B | `386b19636f035163be7de6862f0e74d1972b07ec4b7bef326e9b739f889fb130` |
| `huang_1111_resource_f404e65` | 6,523,371 B | `a399d7fcbb772632c74d31a0724a7f487dbd48a36c277c1acd8afb9198a21a2d` |
| `huang_1111_plan_08a0537` | 6,938,714 B | `7ac5006b8a9c91cd1b9bdd43b0d4a8d1a3c1d4ef0ccee4550f4db7dd412d6d8e` |
| `huang_1111_evolve_06d8dad` | 6,860,144 B | `54fb057900f22dbfaf92d369faa0cfa74443edc56f829b56d9edbb7d3e2357ea` |
| `huang_4444_revisit_b3383d9` | 27,711,144 B | `7736b5941c097ac4d8e4445b45ba3ae084764032049152cd483a416354691552` |
| `huang_4444_decision_waves_edf1830` | 20,628,505 B | `ecbb499cad86a702cd6ad6334d3dadc09d43951cf717f65de7c32b4d42593577` |
| `huang_4444_evolve_branches_4e0ce3b` | 13,337,669 B | `7f2e3cb236d795dee877aa304e86f268bb9bd4254aaf11773a13ac455af5e074` |
| `huang_4444_evolve_43484c9` | 9,148,686 B | `c529f26fc896b73054f2c6bf1392bef9846e5d006e924ecd339eca6439f4ff35` |
| `huang_4444_dispatch_d92929a` | 5,306,562 B | `b4133565a5f7280fff3f2b38705dc440ac0739a9c06e1c4a122e332c154e6b37` |
| `huang_4444_own_fork_ab4545f_online` | 2,898,753 B | `6285371909802b8b4e0c09a311b7bda9242c2d63d804093962dd1f7cf910e8a8` |
| `huang_4444_own_fork_ab4545f_frozen` | 2,772,619 B | `c6d68b9b041b7d88504f6f29c86bc7c240346ac9b7ab7f73ad0ffd762291bdcc` |

Each archive was gunzipped again and checked with `pragma integrity_check` (ok) and its
row counts before being committed: 48 rounds, 768 draws, 768 exactly executed, and the
record count stated in the table below. `runs/` stays out of git only for the 64 MB
`final_adapter.pt` files.

## Which code produced which run

| run directory | commit | code state | search policy | update |
|---|---|---|---|---|
| `huang_4444_role_3c1cc7b` | [`3c1cc7b`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/3c1cc7b) | role-conditioned dispatch from measured rejoins | `evolve` + coordination | every round |
| `huang_1111_role_3c1cc7b` | [`3c1cc7b`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/3c1cc7b) | role-conditioned dispatch from measured rejoins | `evolve` + coordination | every round |
| `huang_1111_resource_f404e65` | [`f404e65`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/f404e659c97fccffa7f84d612374971e05abd8fa) | verified resource advice + splice replay | `evolve` + resource trials | every round |
| `huang_1111_plan_08a0537` | [`a959781`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/a959781) (features [`3a28b2a`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/3a28b2a), [`08a0537`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/08a0537)) | plan experience from self-generated traces | `evolve` + plan trials | every round |
| `huang_1111_evolve_06d8dad` | [`06d8dad`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/06d8dad) | `Run the 4090 workflow on Huang1111 with instance-specific post-run references` | `evolve` | every round |
| `huang_4444_revisit_b3383d9` | [`b3383d9`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/b3383d9) | `Revisit failed continuations with their original timed-state reference` | `evolve` + failure revisits | every round |
| `huang_4444_decision_waves_edf1830` | [`edf1830`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/edf18301c5e72b27e562237c050f6916cce7974d) | `Use timed decision feedback between waves of self-generated schedules` | `evolve` + two waves | every round |
| `huang_4444_evolve_branches_4e0ce3b` | [`4e0ce3b`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/4e0ce3b) | `Replay verified resource states to evolve paired scheduling decisions` | `evolve` + same-state branch replay | every round |
| `huang_4444_evolve_43484c9` | [`43484c9`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/43484c9) | `Evolve diverse self-generated schedules from timed resource feedback` | `evolve` (state-segment channel, no adapter) | every round |
| `huang_4444_dispatch_d92929a` | [`d92929a`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/d92929ab6d386ab5f72bf38e6ed522b64e18b8ac) | `Learn dispatch strategies from RSS rollouts` | `--search-policy dispatch` | every round |
| `huang_4444_own_fork_ab4545f_online` | [`ab4545f`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/ab4545f474f4125ddf7b2f8fb1d730fbd5f2520e) | `Improve RSS self-discovery and make online runs resumable` | `legacy` (AEPO v3 + own forks) | every round |
| `huang_4444_own_fork_ab4545f_frozen` | [`ab4545f`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/ab4545f474f4125ddf7b2f8fb1d730fbd5f2520e) | same code, control arm | `legacy` | **never** |
| `aepo_4444_mcr_baseline` | [`a508d48`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/a508d48) | A/B/C change set, pre-split anchored budget | `legacy` | every round |
| `aepo_4444_abc` | [`a508d48`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/a508d48) | A/B/C, all anchored slots on sampled parents | `legacy` | every round |
| `aepo_4444_mix` | [`2ca8b84`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/2ca8b84) | A/B/C + `--parent-record-frac` | `legacy` | every round |

`b3383d9` descends from `edf1830`, which descends from `4e0ce3b`; `4e0ce3b` from
`43484c9`; `43484c9` from `d92929a`; and `d92929a`/`ab4545f` from `2ca8b84`. All the runs
share the same instance, seed (1), 48 rounds x 16 slots and 768 proposals. They differ in
the code, the starting point and the update rule:

- `b3383d9`, `edf1830`, `4e0ce3b` and `43484c9` (evolve) start from **base Qwen with a
  fresh zero-initialised LoRA** and an empty experience archive;
- `ab4545f` starts from the SFT adapter `huang_base_4444.pt` (lora=252,
  `e12ff60a7536206050e5e441`).

### The seven newest runs side by side

| | `b3383d9` revisit | `edf1830` waves | `4e0ce3b` branches | `43484c9` evolve | `d92929a` dispatch | `ab4545f` online | `ab4545f` frozen |
|---|---:|---:|---:|---:|---:|---:|---:|
| final makespan | 1695 | 1745 | 1726 | **1627** | 2512 | 2435 | 2725 |
| offline observed best (never read online) | 1669 | 1620 | 1706 | 1620 | 2512 | 2236 | 2430 |
| records | 17 | 18 | 19 | 16 | **26** | 23 | 18 |
| rounds to 2200 / 2000 / 1800 | **4** / 17 / 28 | 8 / 12 / **20** | 13 / 28 / 44 | 14 / 19 / 22 | never | never | never |
| exactly executed | 768 / 768 | 768 / 768 | 768 / 768 | 768 / 768 | 768 / 768 | 768 / 768 | 768 / 768 |
| update blocks run | 48 / 48 | 48 / 48 | 48 / 48 | 48 / 48 | 48 / 48 | 47 / 48 | 0 / 48 |
| wall clock | 8132 s | 7228 s | 4323 s | 4553 s | 1418 s | 1700 s | 1269 s |

Reading of that table:

- **`b3383d9` is the best of the three post-`43484c9` commits** (1695 vs 1745 and 1726),
  with the strongest first four rounds of any configuration (2102 at r4) and a record path
  that keeps moving late (1890 at r18, 1781 and 1695 at r28).
- It still does not beat `43484c9` (1627): it stalls from r4 to r15 and loses 322 by r20,
  recovering only through two more records at r28.
- Its own `offline_best` is 1669 against 1695 committed (a 26-unit commitment gap), versus
  125 for `edf1830` — the commitment problem narrowed.
- The failure table is the concrete new artefact: 304 rows, all completed, over 139 timed
  states, `overrun` median 338 (max 1160). 243 of 304 diverge on the **first** firing after
  the join point (`shared = 0`), and 303 within four firings; the four-step wait windows
  differ by a median of 0, so the damage is in the resource choice, not in the waiting.
- **`43484c9` remains the best RSS result (1627)**: 808 shorter than any RSS run before
  it, and still above LPT 1325, FIFO 1539 and LRPT 1586. It is **not** competitive with
  PPO: `sb3_contrib.MaskablePPO` with default hyperparameters reaches 1095-1118 on the
  same instance, see `baselines_ppo_dqn.md`.
- `4e0ce3b` is the one configuration whose mechanism ran exactly as described — 3 groups
  per round, 8 of 8 draws completing distinct branches in all 141 group-rounds, 323
  paired comparisons at a 45.4 % win rate — yet none of its 19 records diverged within
  the first 8 firings. It delayed the plateau (records at r28, r29, r30, r33, r36, r44
  instead of stopping at r26) without moving the early resource order, and finished 99
  worse than its parent.
- Against the frozen control, **online update is worth 290** on the `ab4545f` code
  (2435 vs 2725) and produces more records (23 vs 18).
- The **dispatch policy at `d92929a` is 77 worse than the `ab4545f` online arm**
  (2512 vs 2435) while producing *more* records (26 vs 23): it gains faster early and
  then stalls, and it has no separate whole-plan channel to fall back on (best one-pass
  plan 3551 vs 3299). Its final 2512 is also exactly its `offline_best`, i.e. the offline
  observation channel found nothing the committed record did not already have.
- So on this instance the dispatch rewrite is **not yet an improvement over
  `ab4545f`**; the honest reading is that it changes where the gains come from (24 of 26
  records are now attributable to a single resource decision) without yet beating the
  earlier record.

## Huang 1111 (lot size 1111, H=24)

A different instance of the same system, run with the same 48 rounds x 16 slots, seed 1
and per-round online update, starting from base Qwen with a fresh LoRA and an empty
archive.

### `06d8dad` — no plan experience: 371

| | `huang_1111_evolve_06d8dad` |
|---|---:|
| final makespan | **371** |
| offline observed best | 371 (gap 0) |
| records | 11 |
| exactly executed | 768 / 768 |
| PPO (SB3 MaskablePPO, 3 seeds) | **350 / 351** |
| DQN (SB3 DQN, 3 seeds) | 413 / 530 |
| LPT (best rule) | 415 |

**Honest ranking on this instance: PPO 350/351 < RSS 371 < LPT 415 < DQN 413/530.**
RSS beats the dispatch rules and DQN, but it is 16-21 worse than PPO. The run's own
`report.md` reports "-10.6 % vs LPT, -13.9 % vs RL"; that RL line is PNC-MLPPO (431),
not PPO, so it must not be quoted as an RL win. The improvements are mostly full
reconstructions from the initial marking (6 of 11 records at cut 0), with two
mid-schedule rewrites at cuts 17 and 22.

Baseline provenance: rules recomputed here with `tools/pdr_table.py`; PPO is
`sb3_contrib.MaskablePPO` and DQN is `stable_baselines3.DQN`, both with default
hyperparameters, trained on the raw state `(M, R)` for 1,000 episodes x seeds 0/1/2 in
`runs/rl_sb3_huang/<instance>/<algo>_s<seed>/summary.json`. Protocol, the action-masking
caveat for DQN, and the in-repo variants: `baselines_ppo_dqn.md`.

Operational note: the first attempt died at round 40 with `database or disk is full`
(the volume was at 100 %, because each run keeps a full database snapshot per
checkpoint). Checkpoints of four already-exported runs were deleted, and the run was
resumed from `round-0032` into `runs/huang1111_s1_continued`; that database contains all
48 rounds. Both logs are in the directory.

### `3a28b2a` + `08a0537` — plan experience from self-generated traces: 411

`huang_1111_plan_08a0537` (launched with `bash tools/run_huang1111.sh` on `a959781`).

| | value |
|---|---:|
| final makespan | 411 |
| offline observed best | 407 |
| records | 12 |
| exactly executed | 768 / 768 |
| plan examples extracted | 192 |
| plan trials | 402 |
| plans whose window was met / trigger absent / opportunity displaced | 193 / 88 / 86 |
| plan-carrying draws faster / slower than their round reference | **198 / 199** |
| plan text that failed to parse into a threshold | 35 |

**40 worse than the version without plan experience** (411 vs 371), and it never reaches
the r31 breakthrough (407 -> 371) that the earlier run had. The channel itself works: the
contrasts are extracted from self-generated traces, the plans are carried into fresh
builds, the condition is checked against the simulation, and preemption is recorded. But
the plans do not predict a faster schedule — half the plan-carrying draws end up slower
than the same round's reference, so the counterexample path is half the data rather than
a rare correction. See `huang_1111_plan_08a0537/PROVENANCE.md` for the per-round
comparison and the plan tables.

### `f404e65` — two-check verification + splice replay: 412

`huang_1111_resource_f404e65`.

| | value |
|---|---:|
| final makespan | 412 |
| offline observed best | 407 |
| records | 10 |
| exactly executed | 768 / 768 |
| contrasts extracted | 192 |
| advice attempts (proposals) | 396 |
| rejected by the two checks (`unsupported_order` + `unobserved_capacity`) | **283 (71 %)** |
| parsed but unreadable (`unparsed`) | 46 |
| passed both checks and were shown | **67 (17 %)** |
| decision points where an advice was evaluated | 293 over 43 states |
| of those, the advised action was actually taken | 183 |
| draws that met an advice and beat their round reference | **0 of 243** |

**41 worse than `06d8dad`'s 371 and 1 worse than the plan-only version's 411.** The
verification works — 71 % of the agent's advice is thrown out before it reaches a prompt,
and only 17 % survives — and the splice selector does find the profitable cut (the 412
record diverges at cut 17, the same depth as the 411 trace: 17 inherited actions, clock
262, 149 remaining, 14 saved). But the run still cannot improve after r22.

### `3c1cc7b` — role-conditioned dispatch from measured rejoins: 351 (best)

`huang_1111_role_3c1cc7b`.

| | value |
|---|---:|
| final makespan | **351** |
| offline observed best | 351 (gap 0) |
| records | 12 |
| exactly executed | 768 / 768 |
| coordination pairs measured | 8,372 |
| rejoin junctions (mid-way / only at completion) | 435 (**189 / 246**) |
| pairs whose rejoin lead survives to the finish | 7,722 of 8,372 |
| pairs carrying local credit | 68 |
| PPO `MaskablePPO` reference (3 seeds) | 350 / greedy 351 |

**20 shorter than the previous best (371) and level with PPO on this instance.** The last
two records are the ones that matter: 412 -> 406 at r29 and **406 -> 351 at r38 with cut 2**,
i.e. a shallow rewrite at the second firing. Earlier versions never rewrote that early.

The rejoin measurement is the majority case rather than a rare one — 7,722 of 8,372 pairs
keep the lead measured at the rejoin exactly to the end, which is the evidence that
separates "this coordination saved time" from "this trajectory happened to be shorter".

### `3c1cc7b` on Huang 4444 — does not transfer: 1735

`huang_4444_role_3c1cc7b`. Same commit, same seed, same budget, H=96.

| | value |
|---|---:|
| final makespan | 1735 |
| offline observed best | 1728 |
| records | 15 |
| exactly executed | 768 / 768 |
| coordination pairs | 8,864 |
| rejoin junctions | **164** (vs 435 on 1111) |
| wall clock | 7047 s (~147 s per round) |

**108 worse than the best RSS result on this instance (`43484c9` = 1627)**, and far from
PPO (1093-1120). The mechanism that produced the 351 best on 1111 does not carry over: the
longer schedule yields four times fewer rejoin junctions for the same 768 proposals (164 vs
435), so the role conditions have much less measured evidence to work with.

## A/B/C change set (`a508d48`, `2ca8b84`)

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

---

# Table benchmark runs: `ChenFig5` (Sys1-Chen 21x14x10, 14 transitions)

These are the rows of `latex/content/main_table.tex` (panel a, `Ours` column), run
**independently and from scratch**: each instance starts from the base
Qwen3-4B-Instruct-2507 with a fresh zero-initialised LoRA and an empty experience
archive, seed 1, 48 rounds x 16 slots = 768 proposals, no checkpoints written. The
five runs were executed back to back on one RTX 4090, one after another, so nothing
is carried over between rows.

| row | run directory | final | offline best | feasible / 768 | updates | wall clock |
|---|---|---:|---:|---:|---:|---:|
| (1,1) | `table_rss_ChenFig5_11` | **21** | 21 | 704 (91.7 %) | 46 | 1977 s |
| (2,2) | `table_rss_ChenFig5_22` | **35** | 35 | 201 (26.2 %) | 36 | 1326 s |
| (3,3) | `table_rss_ChenFig5_33` | 59 | 59 | 274 (35.7 %) | 33 | 1424 s |
| (4,4) | `table_rss_ChenFig5_44` | 104 | 100 | 10 (1.3 %) | 2 | 959 s |
| (5,5) | `table_rss_ChenFig5_55` | 112 | 112 | 9 (1.2 %) | 4 | 1025 s |

Against the other columns of the same table:

| row | Opt | LRPT | MCTS | PPO | DQN | RSS (published) | RSS (these runs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| (1,1) | 21 | 21 | 21 | 21 | 21 | 21 | **21** (ties best) |
| (2,2) | 35 | deadlock | 41 | 37 | 38 | 35 | **35** (ties best) |
| (3,3) | 51 | 87 | 53 | 58 | 59 | 52 | 59 (beats DQN only) |
| (4,4) | 67 | 110 | 69 | 81 | 82 | 70 | 104 (beats LRPT only) |
| (5,5) | 83 | 133 | 85 | 113 | 109 | 87 | 112 (beats LRPT only) |

**The from-scratch configuration reproduces the table only on the two small rows.**
From (3,3) upward the base model's feasibility rate collapses (91.7 % -> 26.2 % ->
35.7 % -> 1.3 % -> 1.2 %), and because RSS trains only on positive-advantage samples a
low feasibility rate starves the update loop: (4,4) and (5,5) accept 2 and 4 updates in
48 rounds. The published 52 / 70 / 87 were not produced by this configuration and are
not reproduced here; the numbers above are what a plain
`--search-policy evolve --rounds 48 --slots 16 --seed 1` run from the base model
actually attains.

`record.sqlite.gz` checksums (gunzipped and re-checked with `pragma integrity_check` ok,
48 rounds, 768 draws, 768 `proposal_decision`, 768 `system_outcome` each):

| run directory | `record.sqlite.gz` | sha256 |
|---|---:|---|
| `table_rss_ChenFig5_11` | 3,330,053 B | `c2514e5f4c5254c650381a60fc89796bb37955ed1435c66c48f7e27885fb5a62` |
| `table_rss_ChenFig5_22` | 3,251,551 B | `7e6e07b6ec3be228761d80d4be0ecee9611a00b22e2a0236dac31191f2012b11` |
| `table_rss_ChenFig5_33` | 3,796,554 B | `9fe3613d5eaea0b69dc102b121ac2035f61d38fd3cdb3d8e46b62db4befaca65` |
| `table_rss_ChenFig5_44` | 2,551,525 B | `5daecfc7f4beb6a4328765eb4082087f10c88e86ce58e8b0a3db28534a661dec` |
| `table_rss_ChenFig5_55` | 2,422,818 B | `7d1942501b01c949e0c3949a065071aabb0bc90dda857d16197ae22959cee1b1` |

Each directory has its own `PROVENANCE.md` with the exact command, the commit, the
record chain and the deadlock statistics of that run.

---

# Verification run for `bc8869a`: learning from executed completion contrasts

`verify_ChenFig5_33_bc8869a` is the same instance, seed and budget as
`table_rss_ChenFig5_33`, run on
[`bc8869a`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/bc8869aaac371d5eda786ab54f0dfc38bef193f3)
(*Learn from executed completion contrasts and constrain Qwen policy proposals*).
The commit records every executed step of a failing schedule, contrasts the failures
with completed traces leaving the same marking, and lets Qwen pick one supported policy
label per planning call. Nothing else changed: same `evolve` search, same 16 slots, no
extra rollouts, no checkpoints, and no adapter written (`weight_files=0`).

| | `9371f8d` (`table_rss_ChenFig5_33`) | `bc8869a` (this run) | change |
|---|---:|---:|---|
| committed best | 59 | 59 | tie |
| offline observed-graph best | 59 | **54** | **-5** |
| feasible proposals | 274 / 768 (35.7 %) | **405 / 768 (52.7 %)** | **+131** |
| deadlocks | 494 | 363 | -131 |
| accepted updates | 33 | **46** | +13 |
| feasible, rounds 1-16 / 17-32 / 33-48 (of 256) | 49 / 98 / 127 | **57 / 160 / 188** | +8 / +62 / +61 |
| round 48 | 7 / 16 feasible, best 65 | 8 / 16 feasible, best 63 | +1 |
| same-state comparisons | 42 | 52 | +10 |
| replays yielding a different exact branch | 66 / 180 | **95 / 186** | +29 |
| record chain | 66 -> 65 -> 61 -> 59 (r17) | 66 -> 60 (r4) -> 59 (r33) | earlier |

The mechanism works: middle and late rounds stop deadlocking so often, the update loop
no longer starves, and the archive holds better material. The published number does not
move. 59 ties the previous code, ties DQN (59), and stays behind PPO (58), MCTS (53),
Opt (51) and the table's RSS entry of 52. The 54 is an offline value over the graph of
already observed action edges; the run marks it as never read online and it does not
participate in stopping, so it is reported here as a ceiling and not as a result.

Audits shipped with the run:

- `tools/check_failure_ledger.py` on the final database gives
  `{'fresh_deadlocks': 232, 'replay_deadlocks': 131, 'negative': 187, 'positive': 235}`,
  with 232 + 131 = 363 matching the deadlock count in `draw`. Every failing step was
  re-checked against `net.enabled` and `net.delta`, and every credit entry resolved back
  to its `system_feas_visit` source row.
- `tools/check_qwen_policy_menu.py` on the earlier `table_rss_ChenFig5_33` ledger
  resolved all 8 evidence cards as `supported`, none as `PASS`, with the shuffled
  indices spread across the menu.
- `record.sqlite.gz`: 5,368,168 B, sha256
  `acb57471a945e54bb52ece37d56e75475b7f53275e601497413263727d06ee81`
  (`pragma integrity_check` ok; 48 rounds, 768 draws, 405 exact, 14,868
  `system_feas_visit`, 363 `system_feas_pair`, 3 records).

`PROVENANCE.md` in that directory carries the exact command and the full comparison.

---

# Verification run for `f2b71b4`: voluntary-error revisits and retained timing gains

`verify_ChenFig5_33_f2b71b4` repeats the `ChenFig5_33` experiment on
[`f2b71b4`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/f2b71b48327718f72e8d05023953f8ed56f39b22)
(*Revisit voluntary errors and learn retained timing gains from prior completions*).
Two mechanisms are added on top of `bc8869a`, both inside the existing replay quota and
rollout budget:

- a risk/known-completable contrast only counts as evidence when both arms were actually
  offered in the sampled menu; after at least 4 free choices across at least 2 rounds all
  avoiding the risk arm, revisiting that contrast is paused and the quota goes to states
  that still disagree downstream;
- a newly completed trace is aligned with an older slower continuation from the same
  timed marking, common actions are skipped, and leads that disappear midway are not
  credited to the interval in which they vanish; the prompt then shows both durations,
  waits, overlap and the retained lead, and local credit lands only on actions the
  trajectory sampled itself, capped by the best same-state history.

Same instance, seed 1, 48 rounds x 16 slots, base model, empty archive, no checkpoints,
no adapter written.

| | `9371f8d` | `bc8869a` | `f2b71b4` (this run) |
|---|---:|---:|---:|
| committed best | 59 | 59 | 59 |
| offline observed-graph best | 59 | **54** | 58 |
| offline gap | 0 | 5 | **1** |
| feasible proposals | 274 / 768 (35.7 %) | 405 / 768 (52.7 %) | **514 / 768 (66.9 %)** |
| deadlocks | 494 | 363 | **254** |
| accepted updates | 33 | 46 | **47 / 48** |
| feasible, rounds 1-16 / 17-32 / 33-48 (of 256) | 49 / 98 / 127 | 57 / 160 / 188 | **78 / 201 / 235** |
| round 48 | 7 / 16 feasible, best 65 | 8 / 16 feasible, best 63 | **14 / 16 feasible, best 61** |
| same-state comparisons | 42 | 52 | 59 |
| replays yielding a different exact branch | 66 / 180 | 95 / 186 | **102 / 185** |
| decision credit (proposals / transitions) | - | 49 / 475 | **106 / 1,010** |
| wall clock | 1424 s | 1968 s | 2378 s |

Feasibility, terminal quality and the update rate improve monotonically across the three
commits, and the update loop now fires in 47 of 48 rounds. The best committed makespan
stays 59 in all three, so the table's 52 is still not reached on this instance and seed,
and 59 ties DQN, trailing PPO 58, MCTS 53 and Opt 51.

The one number that moves the wrong way is the offline observed-graph ceiling: 54 under
`bc8869a`, 58 here. More of the budget goes into feasible but ordinary schedules, so the
graph of observed action edges no longer contains the recombination that produced 54. The
gap to the committed record narrowed from 5 to 1 because the offline value got worse, not
because the online run got closer to it.

Audits:

- `tools/check_failure_ledger.py` on the final database gives
  `{'fresh_deadlocks': 136, 'replay_deadlocks': 118, 'negative': 149, 'positive': 248}`,
  with 136 + 118 = 254 matching the deadlock count in `draw`.
- `tools/check_coordination.py` reports `check_coordination OK` against the archived
  `verify_ChenFig5_33_bc8869a` ledger, including a retained lead of 40 on the interval
  cut 5 -> 33 for `r47-system-6` versus `r27-system-0`.
- Replaying the suspension rule over the 12,542 recorded free choices (604 markings, 48
  contrast pairs) suspends 25 pairs and leaves 23 live; 45 pairs had the risk arm chosen
  at least once somewhere, which is what re-enables a contrast.
- In the 2,430 `system_retained_interval` rows, `retained <= lead` holds everywhere,
  `|credit| <= retained` holds in all 169 credited rows, and no credit falls on an action
  the trajectory did not sample voluntarily.
- `record.sqlite.gz`: 6,945,791 B, sha256
  `aeb74f10900eb34a4ea859fe29bed13237efffe7aadbbe85a38a1fc93c50a33e`
  (`pragma integrity_check` ok; 48 rounds, 768 draws, 514 exact, 12,542
  `system_free_choice`, 2,430 `system_retained_interval`, 17,321 `system_feas_visit`,
  254 `system_feas_pair`, 4 records).

`PROVENANCE.md` in that directory carries the exact command and the full comparison.

---

# Verification run for `cdeb393`: anchored fresh credit and localized replay regressions

`verify_ChenFig5_33_cdeb393` repeats the `ChenFig5_33` experiment on the newest code
commit,
[`cdeb393`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/cdeb39316fd8ca5fb072a4a61ed070d5e28bbec9)
(*Anchor fresh policy credit to prior schedules and localize replay regressions*). The
commit anchors fresh policy credit to already completed schedules, records replay
regressions in a new `system_replay_loss` table, and extends the retained-interval and
report paths. `tools/check_system_training.py` and `tools/check_coordination.py` both
report OK on this commit before the run.

Same instance, seed 1, 48 rounds x 16 slots, base model, empty archive, no checkpoints,
no adapter written.

| | `9371f8d` | `bc8869a` | `f2b71b4` | `cdeb393` |
|---|---:|---:|---:|---:|
| committed best | **59** | **59** | **59** | 60 |
| offline observed-graph best | 59 | **54** | 58 | 56 |
| offline gap | 0 | 5 | 1 | 4 |
| feasible proposals | 274 / 768 (35.7 %) | 405 / 768 (52.7 %) | 514 / 768 (66.9 %) | **534 / 768 (69.5 %)** |
| deadlocks | 494 | 363 | 254 | **234** |
| accepted updates | 33 | 46 | 47 | 47 / 48 |
| feasible, rounds 1-16 / 17-32 / 33-48 (of 256) | 49 / 98 / 127 | 57 / 160 / 188 | 78 / 201 / 235 | 70 / 232 / 232 |
| round 48 | 7 / 16 feasible, best 65 | 8 / 16 feasible, best 63 | **14 / 16 feasible, best 61** | 13 / 16 feasible, best 68 |
| same-state comparisons | 42 | 52 | 59 | 58 |
| replays yielding a different exact branch | 66 / 180 | 95 / 186 | 102 / 185 | **114 / 185** |
| decision credit (proposals / transitions) | - | 49 / 475 | 106 / 1,010 | **195 / 1,892** |
| wall clock | 1424 s | 1968 s | 2378 s | 2451 s |

The support machinery keeps improving - feasibility 35.7 -> 52.7 -> 66.9 -> 69.5 %,
deadlocks 494 -> 363 -> 254 -> 234, decision credit 49/475 -> 106/1,010 -> 195/1,892,
and replays that yield a different exactly completed branch 66 -> 95 -> 102 -> 114 of
185 - but **the committed best regresses for the first time, to 60**. The record also
arrives later (r31 against r33 and r43) and the best round-48 proposal is 68 rather than
61, so the extra support is buying better-behaved proposals, not better schedules, on
this instance and seed.

Ranking across the four commits: `9371f8d`, `bc8869a` and `f2b71b4` tie at 59; `cdeb393`
is 1 worse. All four remain behind PPO (58), MCTS (53), Opt (51) and the table's RSS
entry of 52.

Audits:

- `tools/check_failure_ledger.py` gives
  `{'fresh_deadlocks': 131, 'replay_deadlocks': 103, 'negative': 154, 'positive': 281}`,
  with 131 + 103 = 234 matching the deadlock count in `draw`.
- The 215 `system_replay_loss` rows violate none of `loss > 0`,
  `loss == min(|retained|, |finish|)`, `|retained| <= |lead|`, `retained <= 0`.
- The 2,025 `system_retained_interval` rows (166 credited) violate none of
  `retained <= lead`, `|credit| <= retained`, and credit always lands on an action the
  trajectory sampled voluntarily.
- `record.sqlite.gz`: 7,077,783 B, sha256
  `d2953e2a024e9febfe45f6e7b2caa9741f8a79c0f59101fe48ff0463ce8127ab`
  (`pragma integrity_check` ok; 48 rounds, 768 draws, 534 exact, 12,925
  `system_free_choice`, 2,025 `system_retained_interval`, 215 `system_replay_loss`,
  18,043 `system_feas_visit`, 234 `system_feas_pair`, 5 records).

`PROVENANCE.md` in that directory carries the exact command and the full comparison.

---

# Verification run for `84eeeea`: the agent chooses replay cases and start states

`verify_ChenFig5_33_84eeeea` repeats the `ChenFig5_33` experiment on
[`84eeeea`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/84eeeea)
(*Let the scheduling agent choose replay cases, comparisons and starting states*). The
commit hands two decisions to the agent: which at most two of its own earlier traces to
read (or none, starting from the initial marking), and whether to restart from the
initial marking afterwards or resume from a multi-action decision point of a trace it
read. The programme-side early-contention quota, the odd/even round priority and the
forced sibling proposals are removed.

Same instance, seed 1, 48 rounds x 16 slots, base model, empty archive, no checkpoints,
no adapter written.

| | `9371f8d` | `bc8869a` | `f2b71b4` | `cdeb393` | `84eeeea` |
|---|---:|---:|---:|---:|---:|
| committed best | 59 | 59 | 59 | 60 | **58** |
| offline observed-graph best | 59 | **54** | 58 | 56 | 57 |
| offline gap | 0 | 5 | 1 | 4 | 1 |
| feasible proposals | 274 (35.7 %) | 405 (52.7 %) | 514 (66.9 %) | **534 (69.5 %)** | 408 (53.1 %) |
| deadlocks | 494 | 363 | 254 | **234** | 360 |
| accepted updates | 33 | 46 | **47** | **47** | 43 |
| feasible, rounds 1-16 / 17-32 / 33-48 (of 256) | 49 / 98 / 127 | 57 / 160 / 188 | 78 / 201 / 235 | 70 / **232 / 232** | 69 / 119 / 220 |
| round 48 | 7 / 16, best 65 | 8 / 16, best 63 | 14 / 16, best 61 | 13 / 16, best 68 | **15 / 16**, best 70 |
| same-state comparisons | 42 | 52 | **59** | 58 | 32 |
| replays yielding a different exact branch | 66 / 180 | 95 / 186 | 102 / 185 | **114 / 185** | 55 / 265 |
| decision credit (proposals / transitions) | - | 49 / 475 | 106 / 1,010 | 195 / 1,892 | **226 / 2,562** |
| wall clock | 1424 s | 1968 s | 2378 s | 2451 s | **1872 s** |

**58 is the first improvement over the original 59**, and the run is the fastest of the
five. It ties PPO (58) and still trails MCTS (53), Opt (51) and the table's RSS entry of
52.

The gain costs overall feasibility: 53.1 % against 66.9 % and 69.5 % for the two previous
commits, and the middle third falls from 232 to 119 of 256. What improves is the tail -
15 of 16 proposals feasible in round 48, the best of all five runs. The agent trades broad
coverage for concentrated work on its own history, and that pays off in the best value
rather than the average. The `system_resource_*` channel effectively stops as well
(2 proposals against 372, 0 uses against 758).

The first seven rounds produce no record at all (feasible counts 0, 0, 1, 0, 0, 0, 0);
from r8 the agent starts reading its own traces, and from r10 all 16 slots are
agent-selected replays, where feasibility is 11-12 of 16.

The recorded choices were checked from `draw.anchor_json["system"]`:

| | |
|---|---:|
| draws from the initial marking | 238 |
| draws using an agent-selected case | **530** |
| menu entries seen | 4,588 |
| cases read | 1,008 |
| draws carrying an explicit contrast string | 346 |
| menu prompts that do not resolve to a stored prompt | **0** |
| labels outside the menu | **0** |
| agent-selected draws starting from a case they read | **530 / 530** |
| of those, read two cases and started from one of them | 478 |

`baseline` is the predicted finish from the state the draw actually entered
(`arrival + best known remaining`), not the recorded makespan of the parent or of the
evidence case, so a chosen slow case never enters the reward - e.g. a draw starting
inside `r03-system-2` (own makespan 72) carries `baseline = 67`.

`tools/check_failure_ledger.py` gives
`{'fresh_deadlocks': 176, 'replay_deadlocks': 184, 'negative': 216, 'positive': 135}`,
with 176 + 184 = 360 matching the deadlock count in `draw`.

`record.sqlite.gz`: 5,650,847 B, sha256
`0620dbf37ed1ba26449b3c774e439a0d2256924445ec31c2023680f1d886bb98`
(`pragma integrity_check` ok; 48 rounds, 768 draws, 408 exact, 8,871
`system_free_choice`, 1,053 `system_retained_interval`, 279 `system_replay_loss`,
12,198 `system_feas_visit`, 336 `system_feas_pair`, 4 records).

`PROVENANCE.md` in that directory carries the exact command and the full comparison.

---

# `ChenFig5_44` on `84eeeea`: 81 instead of 104

`verify_ChenFig5_44_84eeeea` applies the current code
([`84eeeea`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/84eeeea)) to
the row that the from-scratch `9371f8d` configuration handled worst - Sys1-Chen 21x14x10,
lot size (4,4), H=48 - where the earlier run reached only 104 with 10 of 768 proposals
feasible.

Same protocol: base model, fresh zero-initialised LoRA, empty archive, seed 1, 48 rounds
x 16 slots, no checkpoints, no adapter written.

| | `9371f8d` (`table_rss_ChenFig5_44`) | `84eeeea` (this run) | change |
|---|---:|---:|---|
| committed best | 104 | **81** | **-23** |
| offline observed-graph best | 100 | **77** | -23 |
| feasible proposals | 10 / 768 (1.3 %) | **367 / 768 (47.8 %)** | **+357** |
| deadlocks | 758 | 401 | -357 |
| accepted updates | 2 | **42** | +40 |
| feasible, rounds 1-16 / 17-32 / 33-48 (of 256) | 1 / 2 / 7 | **52 / 126 / 189** | +51 / +124 / +182 |
| round 48 | 2 / 16 feasible, best 104 | 14 / 16 feasible, best 107 | +12 |
| same-state comparisons | 0 | 42 | +42 |
| replays yielding a different exact branch | 0 / 141 | 53 / 277 | +53 |
| wall clock | 959 s | 1795 s | +836 s |

Record chain: 92 (r1) -> 89 (r9) -> 87 (r10) -> 82 (r22) -> **81** (r22).

Against the published row (4,4) - Opt 67, LRPT 110, MCTS 69, PPO 81, DQN 82, RSS 70 -
this run **ties PPO**, beats DQN by 1 and LRPT by 29, and stays 11 above the table's own
RSS entry of 70 and 14 above Opt.

The old run died from feasibility: 1.3 % valid proposals starved the update loop to 2
updates in 48 rounds. At 47.8 % the same budget produces 42 updates, five record moves,
and feasibility rises through the run (1 / 2 / 7 -> 52 / 126 / 189) instead of stalling.

Agent choices recorded in `draw.anchor_json["system"]`: 214 draws from the initial
marking against **554 agent-selected**, 4,540 menu entries all resolving to stored prompts
with in-range labels, 1,088 cases read, 426 draws with an explicit contrast string, and
**554 / 554** agent-selected draws starting from a case they had read (534 of them read
two cases and started from one).

`tools/check_failure_ledger.py` gives
`{'fresh_deadlocks': 190, 'replay_deadlocks': 211, 'negative': 237, 'positive': 114}`,
with 190 + 211 = 401 matching the deadlock count in `draw`.

`record.sqlite.gz`: 5,897,574 B, sha256
`dca65fb8f49e0e9074af2471767da2619374828db91a36a80d9c937c56e8039d`
(`pragma integrity_check` ok; 48 rounds, 768 draws, 367 exact, 9,678
`system_free_choice`, 843 `system_retained_interval`, 278 `system_replay_loss`,
12,874 `system_feas_visit`, 375 `system_feas_pair`, 5 records).

`PROVENANCE.md` in that directory carries the exact command and the full comparison.

---

# Verification run for `8c20ffa`: phase-0 self-distillation restored

`verify_ChenFig5_33_8c20ffa` runs `ChenFig5_33` on
[`8c20ffa`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/8c20ffa)
(*Restore self-generated trajectory distillation before online evolution*), which puts the
missing first phase back into `evolve`: 384 self-generated proposals, independently
verified, distilled into the LoRA with 3 epochs, and handed to round 1 together with the
experience archive and `B0`.

Same protocol as the five earlier runs, plus the bootstrap:
`--bootstrap-pool 384 --bootstrap-keep 48 --bootstrap-epochs 3 --bootstrap-fraction 0.5`,
no checkpoints, no adapter written.

**Phase 0 as recorded** (`bootstrap.json`):

```
[rss] self-distillation: 384 proposals, 49 verified orders, 25 targets, 3 epochs; B0=70.0
```

384 sampled, 217 completed and verified, best 70 / median 89, 49 distinct firing orders,
25 kept as SFT targets, NLL 0.2594 -> 0.1936 -> 0.1548 over 3 epochs, adapter
`1e1aed6c...` -> `24de7a25...`, online optimizer reset to lr 5e-5.

| | `9371f8d` | `bc8869a` | `f2b71b4` | `cdeb393` | `84eeeea` | `8c20ffa` |
|---|---:|---:|---:|---:|---:|---:|
| B0 | - | - | - | - | - | **70** |
| committed best | 59 | 59 | 59 | 60 | **58** | 61 |
| offline observed-graph best | 59 | **54** | 58 | 56 | 57 | 61 |
| offline gap | 0 | 5 | 1 | 4 | 1 | 0 |
| feasible proposals | 274 | 405 | 514 | 534 | 408 | **719** |
| feasibility rate | 35.7 % | 52.7 % | 66.9 % | 69.5 % | 53.1 % | **88.0 %** |
| deadlocks | 494 | 363 | 254 | 234 | 360 | **98** |
| accepted updates | 33 | 46 | 47 | 47 | 43 | 39 |
| round 48 | 7 / 16, best 65 | 8 / 16, best 63 | 14 / 16, best 61 | 13 / 16, best 68 | 15 / 16, best 70 | **16 / 16**, best 71 |
| replays, different exact branch | 66 / 180 | 95 / 186 | 102 / 185 | 114 / 185 | 55 / 265 | 53 / 378 |
| decision credit (prop / transitions) | - | 49 / 475 | 106 / 1,010 | 195 / 1,892 | 226 / 2,562 | 157 / 623 |
| wall clock | 1424 s | 1968 s | 2378 s | 2451 s | 1872 s | 1447 s |

**B0 = 70 -> online best 61 in round 1 -> final 61**, with one record in 48 rounds and
`offline_best = 61` (gap 0, so the observed-edge graph holds nothing better either).

Phase 0 does what it is for: round 1 already beats B0 by 9, terminal feasibility is 88 %
with 98 deadlocks against 53 % and 360 without it, and the seven dead rounds that the
cold-start `84eeeea` run wasted (0, 0, 1, 0, 0, 0, 0 feasible proposals in rounds 1-7)
disappear entirely.

It also removes the diversity that the cold-start run kept improving with:

| rounds | feasible of 256 | distinct makespans per round |
|---|---|---|
| 1-16 | 160 | 1-16 |
| 17-32 | **256** | 1-4 |
| 33-48 | **254** | 1-4 |

From round 17 essentially every proposal completes, but 16 proposals collapse onto 1-4
distinct makespans, mostly 71. The 719 feasible draws take only **34 distinct makespan
values** (4.7 %), against 37 of 408 (9.1 %) under `84eeeea` and 47 of 534 (8.8 %) under
`cdeb393`. The failure-contrast machinery also loses its fuel: `system_feas_pair` falls
from 336 to 74 and `system_free_choice` from 8,871 to 3,436.

Ranking of committed best on this instance and seed:
`84eeeea` 58 < `9371f8d`/`bc8869a`/`f2b71b4` 59 < `cdeb393` 60 ~ `8c20ffa` 61. Adding
phase 0 costs 3 makespan units here while improving every process metric. That is a
single instance and a single seed: it says the SFT-initialised policy on (3,3) is good at
writing admissible schedules and poor at exploring alternatives, not that phase 0 is
wrong. Whether the trade pays must be decided where validity is the binding constraint -
(4,4) and (5,5), which the cold-start runs could only satisfy on 1.3 % and 1.2 % of
draws.

`tools/check_failure_ledger.py` gives
`{'fresh_deadlocks': 11, 'replay_deadlocks': 87, 'negative': 27, 'positive': 290}`, with
11 + 87 = 98 matching the deadlock count in `draw`. `tools/check_checkpoint.py` reports
`check_checkpoint OK` on this commit.

`record.sqlite.gz`: 4,100,424 B, sha256
`0054f3c6002d398a482561c624f4ff2d29b37dc5233aa266043c7363dd72ca16`
(`pragma integrity_check` ok; 817 draws including the round-0 bootstrap pool, 719 exact,
3,436 `system_free_choice`, 1,079 `system_retained_interval`, 179 `system_replay_loss`,
9,417 `system_feas_visit`, 74 `system_feas_pair`, 1 record). The phase-0 record itself is
shipped as `bootstrap.json`.

`PROVENANCE.md` in that directory carries the exact command and the full comparison.

---

# Verification run for `44aaa28`: two waves per round and start-point credit

`verify_ChenFig5_33_44aaa28` runs `ChenFig5_33` on
[`44aaa28`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/44aaa287986aaf3593bdc874ee3388218763222c)
(*Connect scheduling waves and train agent-selected replay starts*), with the same
warm-up config and online budget as `verify_ChenFig5_33_8c20ffa`, so the only difference
is the commit. Phase 0 reproduced exactly:
`self-distillation: 384 proposals, 49 verified orders, 25 targets, 3 epochs; B0=70.0`.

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

B0 = 70 -> online best 61 in round 4 -> final 61, with `offline_best = 59` (gap 2).

**The diversity collapse of `8c20ffa` is fixed.** That run finished 88 % of proposals and
collapsed onto 1-4 distinct makespans per round; this one gives up 28 points of
feasibility and gets the spread back:

| | `8c20ffa` | `44aaa28` |
|---|---:|---:|
| distinct makespans over all draws | 34 | **43** |
| distinct makespans per round, r22-48 | 1-4 | **5-12** |
| online feasible thirds (of 256) | 160 / 256 / 254 | 38 / 165 / 236 |
| offline best / gap | 61 / 0 | **59 / 2** |

The committed best does not move (61 in both), and the wall clock nearly doubles
(1447 s -> 2654 s).

How the three changes behaved:

- **Two waves.** The split is exact (384 draws in each wave). Wave-2 start choices over
  48 rounds: **354** restart from the initial marking, 10 resume at an earlier cut of the
  same lineage, 10 at another point of the same lineage, 10 on another lineage. So 92 % of
  second waves start over after reading the first wave. When it did resume, of 218
  completed wave-2 proposals only 17 carried a frozen same-state reference and **none beat
  it**; the 10 measurable gaps have median -12.5 (8 slower, 2 tied, 0 faster).
- **Start-point credit.** Live and separated from action credit: 162 `start_credit`
  entries (2-8 per round), and 46 accepted updates carry a start-point regression
  credited on the reference instead of the executed action.
- **Record-refresh retry. Never triggered.** No round has `record_retry` or
  `deferred_records`; no record-bearing update hit the KL cap, so the
  shrink-twice-then-retry path is untested by this run.

Committed-best ranking: `84eeeea` 58 < `9371f8d`/`bc8869a`/`f2b71b4` 59 < `cdeb393` 60 ~
`8c20ffa` 61 ~ `44aaa28` 61.

`tools/check_failure_ledger.py` gives
`{'fresh_deadlocks': 263, 'replay_deadlocks': 66, 'negative': 153, 'positive': 260}`, with
263 + 66 = 329 matching the deadlock count in `draw`. `tools/check_checkpoint.py` reports
`check_checkpoint OK` on this commit.

`record.sqlite.gz`: 6,661,291 B, sha256
`c21e6d9c5ac9f75fcbf480e214447b81cc2330e86784ee9d914b730f440d0de5`
(`pragma integrity_check` ok; 817 draws, 488 exact, 14,129 `system_free_choice`,
2,219 `system_retained_interval`, 67 `system_replay_loss`, 20,006 `system_feas_visit`,
329 `system_feas_pair`, 1 record).

`PROVENANCE.md` in that directory carries the exact command, the two-wave table and the
full comparison.

---

# Verification run for `1a3c28c`: multi-interval draft revision — 57

`verify_ChenFig5_33_1a3c28c` runs `ChenFig5_33` on
[`1a3c28c`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/1a3c28c3ad41e4a68743ae35561923896fbb1b33)
(*Let the scheduling policy revise multiple draft intervals and learn from local timing*),
with the same warm-up config and online budget as `verify_ChenFig5_33_44aaa28`. Phase 0
reproduced exactly (`384 proposals, 49 verified orders, 25 targets, 3 epochs, B0 = 70`).

| | `9371f8d` | `bc8869a` | `f2b71b4` | `cdeb393` | `84eeeea` | `8c20ffa` | `44aaa28` | `1a3c28c` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | - | - | - | - | - | 70 | 70 | **70** |
| committed best | 59 | 59 | 59 | 60 | 58 | 61 | 61 | **57** |
| offline observed-graph best | 59 | 54 | 58 | 56 | 57 | 61 | 59 | **57** |
| offline gap | 0 | 5 | 1 | 4 | 1 | 0 | 2 | 0 |
| feasible rate | 35.7 % | 52.7 % | 66.9 % | 69.5 % | 53.1 % | 88.0 % | 59.7 % | 68.1 % |
| deadlocks | 494 | 363 | 254 | 234 | 360 | 98 | 329 | 261 |
| accepted updates | 33 | 46 | 47 | 47 | 43 | 39 | 37 | **48 / 48** |
| round 48 | 7/16, 65 | 8/16, 63 | 14/16, 61 | 13/16, 68 | 15/16, 70 | 16/16, 71 | 14/16, 63 | 14/16, **57** |
| distinct makespans | 28 | 39 | 45 | 47 | 37 | 34 | 43 | **50** |
| wall clock | 1424 s | 1968 s | 2378 s | 2451 s | 1872 s | 1447 s | 2654 s | 2505 s |

B0 = 70 -> online best 57 in round 16 -> final 57, with 57 also the best round-48
proposal, so the record is still reachable at the end of the run rather than an early hit
the policy lost. This is the first result of the series to beat PPO (58) on this row; Opt
(51), the table's RSS entry (52) and MCTS (53) remain ahead. It is also the first run in
which all 48 rounds accepted an update.

Revision behaviour recorded in `draw.anchor_json["system"]["revision"]`:

| | |
|---|---:|
| proposals that revise a complete draft | **296** |
| more than one cut chosen | 228 |
| at least two cuts actually re-sampled | 126 |
| total cuts chosen | 698 |
| firings copied from the draft | 2,480 |
| `system_revision_interval` rows | 472 |
| revisions that completed exactly and beat their own draft | 4 |
| local re-ordering credit in accepted updates | 162 proposals / 1,792 transitions |

The stitching rule, from `r04-system-3` (draft `r02-system-7`, cuts 0/16/23):

```
actual          = [8, 0,1,4,5, 0,1,0,2,4,9,6,5,7,8,10, 11,3,5,10, 9,6,7]
segments        = [(0,1), (16,19), (19,22), (22,27)]
revision.copied = [{start: 1, stop: 16, source_cut: 1}]
```

Firings 1-15 were produced by the new order at cut 0, landed back on a `(marking, clock)`
the draft also visits, so the run followed the draft to the next chosen cut. Over all 296
revision draws the segments plus the copied runs tile the executed suffix exactly (0 gaps,
0 overlaps) and every copied run reproduces the draft verbatim (0 mismatches over 2,480
copied firings). Copied firings carry no segment, which is what keeps them out of the
policy loss.

**`tools/check_failure_ledger.py` had to be updated.** Its assertion
`sum(segments) == len(actual) - len(prefix)` no longer holds once copying exists; it failed
for 22 deadlock draws here, all of them revision draws. The equality was an outdated
assumption in the audit tool, not an engine bug, so the check now requires that segments
plus copied runs tile the suffix contiguously from the prefix. It passes on this run and
gives identical counts on the three earlier runs it was re-verified against.

```
{'fresh_deadlocks': 192, 'replay_deadlocks': 69, 'negative': 199, 'positive': 129}
```

192 + 69 = 261 matches the deadlock count in `draw`. `check_system_training`,
`check_checkpoint` and `check_coordination` all report OK on this commit.

`record.sqlite.gz`: 7,270,323 B, sha256
`b9c0254c43ed8b3f6498a99b5dbf793a551c2f85dad201b39d757c9fb705b647`
(`pragma integrity_check` ok; 817 draws, 556 exact, 472 `system_revision_interval`,
11,209 `system_free_choice`, 2,225 `system_retained_interval`, 139
`system_replay_loss`, 18,824 `system_feas_visit`, 261 `system_feas_pair`, 4 records).

`PROVENANCE.md` in that directory carries the exact command and the full comparison.

---

# Verification run for `c15e989`: fresh proposals trained on terminal outcomes

`verify_ChenFig5_33_c15e989` runs `ChenFig5_33` on
[`c15e989`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/c15e989)
(*Execute fresh schedule proposals and train on their terminal outcomes*, on top of
[`5ac0c72`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/5ac0c72)
*Teach fresh scheduling from witnessed opportunities and resource tradeoffs*), with the
same warm-up config and online budget as `verify_ChenFig5_33_1a3c28c`. Phase 0 reproduced
exactly (`384 proposals, 49 verified orders, 25 targets, 3 epochs, B0 = 70`).

| | `9371f8d` | `bc8869a` | `f2b71b4` | `cdeb393` | `84eeeea` | `8c20ffa` | `44aaa28` | `1a3c28c` | `c15e989` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| committed best | 59 | 59 | 59 | 60 | 58 | 61 | 61 | **57** | 58 |
| offline observed-graph best | 59 | 54 | 58 | 56 | 57 | 61 | 59 | 57 | **56** |
| offline gap | 0 | 5 | 1 | 4 | 1 | 0 | 2 | 0 | 2 |
| feasible rate | 35.7 % | 52.7 % | 66.9 % | 69.5 % | 53.1 % | 88.0 % | 59.7 % | 68.1 % | **70.0 %** |
| deadlocks | 494 | 363 | 254 | 234 | 360 | 98 | 329 | 261 | **245** |
| accepted updates | 33 | 46 | 47 | 47 | 43 | 39 | 37 | **48** | 44 |
| distinct makespans | 28 | 39 | 45 | 47 | 37 | 34 | 43 | **50** | 48 |
| round 48 | 7/16, 65 | 8/16, 63 | 14/16, 61 | 13/16, 68 | 15/16, 70 | 16/16, 71 | 14/16, 63 | 14/16, 57 | **16/16**, 58 |
| wall clock | 1424 s | 1968 s | 2378 s | 2451 s | 1872 s | 1447 s | 2654 s | 2505 s | 2406 s |

B0 = 70 -> online best 58 in round 37 -> final 58, with 58 still the best round-48
proposal and `offline_best = 56` (gap 2), the best observed graph of the series.

Against `1a3c28c` directly: one makespan unit worse on the committed best (58 against 57)
and a much later record (r37 against r16), but better on everything else - observed graph
56 against 57, feasibility 70.0 % against 68.1 %, deadlocks 245 against 261, feasible
middle third 189 against 169 of 256, and a round 48 in which all 16 proposals complete.
Diversity is slightly lower (48 distinct makespans against 50) and one fewer update block
is accepted (44 against 48).

Fresh-proposal work recorded in this run:

| | |
|---|---:|
| proposals that read another state's resource contrast in the action prompt | 376 |
| proposals that revise a complete draft | 280 |
| of those, more than one cut chosen | 240 |
| of those, at least two cuts actually re-sampled | 130 |
| revisions that completed exactly and beat their own draft | 5 |

```
{'fresh_deadlocks': 166, 'replay_deadlocks': 79, 'negative': 155, 'positive': 141}
```

166 + 79 = 245 matches the deadlock count in `draw`. `check_system_training` (now
asserting terminal proposal credit), `check_checkpoint` and `check_coordination` all
report OK on this commit.

`record.sqlite.gz`: 7,502,787 B, sha256
`1adeab23492226d7f87813d235d37808f466d31bdcd65123ac4f1190bc076ca1`
(`pragma integrity_check` ok; 817 draws, 572 exact, 607 `system_revision_interval`,
11,634 `system_free_choice`, 1,955 `system_retained_interval`, 178
`system_replay_loss`, 18,624 `system_feas_visit`, 243 `system_feas_pair`, 6 records).

`PROVENANCE.md` in that directory carries the exact command and the full comparison.

---

# Verification run for `f87174e`: grouped fresh comparisons — 57 with the best observed graph

`verify_ChenFig5_33_f87174e` runs `ChenFig5_33` on
[`f87174e`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/f87174e)
(*Compare fresh completions within their start group against frozen history*), with the
same warm-up config and online budget as `verify_ChenFig5_33_c15e989`. Phase 0 reproduced
exactly (`384 proposals, 49 verified orders, 25 targets, 3 epochs, B0 = 70`).

| | `9371f8d` | `bc8869a` | `f2b71b4` | `cdeb393` | `84eeeea` | `8c20ffa` | `44aaa28` | `1a3c28c` | `c15e989` | `f87174e` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| committed best | 59 | 59 | 59 | 60 | 58 | 61 | 61 | **57** | 58 | **57** |
| offline observed-graph best | 59 | **54** | 58 | 56 | 57 | 61 | 59 | 57 | 56 | **54** |
| offline gap | 0 | 5 | 1 | 4 | 1 | 0 | 2 | 0 | 2 | 3 |
| feasible rate | 35.7 % | 52.7 % | 66.9 % | 69.5 % | 53.1 % | 88.0 % | 59.7 % | 68.1 % | 70.0 % | **70.5 %** |
| deadlocks | 494 | 363 | 254 | 234 | 360 | 98 | 329 | 261 | 245 | **241** |
| accepted updates | 33 | 46 | 47 | 47 | 43 | 39 | 37 | **48** | 44 | 43 |
| distinct makespans | 28 | 39 | 45 | 47 | 37 | 34 | 43 | **50** | 48 | 49 |
| round 48 | 7/16, 65 | 8/16, 63 | 14/16, 61 | 13/16, 68 | 15/16, 70 | 16/16, 71 | 14/16, 63 | 14/16, 57 | 16/16, 58 | **16/16, 57** |
| wall clock | 1424 s | 1968 s | 2378 s | 2451 s | 1872 s | 1447 s | 2654 s | 2505 s | 2406 s | **2128 s** |

B0 = 70 -> online best 57 in round 39 -> final 57, with 57 still the best round-48
proposal. `offline_best = 54`, tied with `bc8869a` for the best observed graph of the
series and still never committed by an online run.

Against the two neighbouring commits on the same budget:

| | `1a3c28c` | `c15e989` | `f87174e` |
|---|---:|---:|---:|
| committed best | **57** r16 | 58 r37 | **57** r39 |
| offline observed-graph best | 57 | 56 | **54** |
| feasible rate | 68.1 % | 70.0 % | **70.5 %** |
| deadlocks | 261 | 245 | **241** |
| feasible thirds (of 256) | 87 / 169 / 251 | 87 / 189 / 247 | **97** / 185 / 245 |
| round 48 | 14/16, 57 | 16/16, 58 | **16/16, 57** |
| wall clock | 2505 s | 2406 s | **2128 s** |

`f87174e` matches the best committed makespan, holds the best observed graph, has the
best feasibility rate and the fewest deadlocks, and is the only run of the three that
combines the record with a fully feasible terminal round. It is also the fastest of the
nine.

Fresh work recorded:

| | |
|---|---:|
| fresh proposals starting from the initial marking | 352 |
| of those, saw a same-state completion contrast in the action prompt | **302** |
| of those 352, completed exactly and matched or beat the pre-round record | 4 |
| proposals that read another state's resource contrast | 323 |
| proposals that revise a complete draft | 330 |
| of those, more than one cut chosen | 294 |
| of those, at least two cuts actually re-sampled | 165 |
| revisions that completed exactly and beat their own draft | 7 |

Grouping the comparison by start point lets the same-state contrast reach far more fresh
proposals than under `c15e989` and keeps the revision channel busier (330 revisions and
165 multi-cut re-samples against 280 and 130).

```
{'fresh_deadlocks': 155, 'replay_deadlocks': 86, 'negative': 142, 'positive': 140}
```

155 + 86 = 241 matches the deadlock count in `draw`. `check_system_training` (which now
asserts the grouped-comparison credit), `check_checkpoint` and `check_coordination` all
report OK on this commit.

`record.sqlite.gz`: 6,522,650 B, sha256
`84743aa018e5a64a6b22c326928908a4f47a1c03d039f983a475efdaa6728aec`
(`pragma integrity_check` ok; 817 draws, 576 exact, 487 `system_revision_interval`,
10,154 `system_free_choice`, 2,123 `system_retained_interval`, 168
`system_replay_loss`, 17,076 `system_feas_visit`, 241 `system_feas_pair`, 6 records).

`PROVENANCE.md` in that directory carries the exact command and the full comparison.

---

# Chain run on `31b0561`: ChenFig5 33 / 44 and Huang 3333 / 4444

Four instances were run back to back on
[`31b0561`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/31b0561)
(*Show measured replay handoffs and remaining times in fresh dispatch prompts*), same
protocol for each: base Qwen3-4B, 384 bootstrap proposals, SFT 3 epochs, then 48 rounds x
16 slots of `evolve` with `--index-mode none`, seed 1, no checkpoints, no adapter written.

| instance | B0 | committed best | offline best | feasible | deadlocks | updates | wall clock |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ChenFig5_33` | 70 | 59 (r25) | 56 | 653 / 817 (79.9 %) | 164 | 46 | 2349 s |
| `ChenFig5_44` | 92 | 83 (r7) | 77 | 584 / 808 (72.3 %) | 224 | 47 | 2461 s |
| `Huang2012Fig1Revised_3333` | 2053 | **1106** (r33) | 1106 | **1095 / 1095 (100 %)** | **0** | **48 / 48** | 6380 s |
| `Huang2012Fig1Revised_4444` | 2888 | **1543** (r33) | **1484** | **1112 / 1112 (100 %)** | **0** | **48 / 48** | 7705 s |

Directory names: `verify_<instance>_31b0561`. Each carries `PROVENANCE.md`,
`record.sqlite.gz`, `report.md`, `rounds.csv`, `live.png`, `terminal.log`,
`bootstrap.json`, `summary.json`, `record_config.json`, `live.json`.

## The Huang results

**`Huang2012Fig1Revised_4444` at 1543 is a new best for the largest instance**, 84 better
than the previous best (`1627` under `43484c9`):

| run | committed best |
|---|---:|
| `huang_4444_dispatch_d92929a` | 2512 |
| `huang_4444_own_fork_ab4545f_online` | 2435 |
| `huang_4444_decision_waves_edf1830` | 1745 |
| `huang_4444_role_3c1cc7b` | 1735 |
| `huang_4444_evolve_branches_4e0ce3b` | 1726 |
| `huang_4444_revisit_b3383d9` | 1695 |
| `huang_4444_evolve_43484c9` | 1627 |
| **`verify_Huang2012Fig1Revised_4444_31b0561`** | **1543** |

`Huang2012Fig1Revised_3333` is the first RSS run recorded on that instance and reaches
1106 from a bootstrap best of 2053.

Both Huang runs are **100 % feasible with zero deadlocks**: every one of the 384 bootstrap
proposals completed, and all 1095 / 1112 online draws carry a makespan. That makes the
deadlock-driven half of the design inert there - `system_feas_pair` is empty - and the
48 / 48 accepted updates come entirely from terminal fresh credit, start-point credit and
local revision credit. The revision channel is also far more productive on the big
instances: on Huang 4444, 68 of 300 draft revisions completed exactly and beat their own
draft, against 4-11 on the Chen instances.

## The Chen results, against their best previous runs

| | previous best | `31b0561` | change |
|---|---:|---:|---:|
| `ChenFig5_33` | 57 (`f87174e`) | 59 | +2 |
| `ChenFig5_44` | 81 (`84eeeea`, cold start) | 83 | +2 |

Both regress by 2 makespan units while improving the process metrics:

| | `ChenFig5_33` `f87174e` | `ChenFig5_33` `31b0561` | `ChenFig5_44` `84eeeea` | `ChenFig5_44` `31b0561` |
|---|---:|---:|---:|---:|
| committed best | **57** | 59 | **81** | 83 |
| feasible rate | 70.5 % | **79.9 %** | 47.8 % | **72.3 %** |
| deadlocks | 241 | **164** | 401 | **224** |
| accepted updates | 43 | **46** | 42 | **47** |
| round 48 | 16/16, 57 | 16/16, 59 | 14/16, 107 | **16/16, 83** |

On both Chen instances the record now arrives early and then stops: 59 at round 25 of 48
on (3,3), 83 at round 7 of 48 on (4,4). The budget after that point is spent entirely on
feasible but non-improving proposals, which is the same trade the two-wave commit made
and is now the dominant behaviour on the small instances.

## Audits

- `ChenFig5_33`: `{'fresh_deadlocks': 104, 'replay_deadlocks': 60, 'negative': 108, 'positive': 177}`, 104 + 60 = 164 deadlocks.
- `ChenFig5_44`: `{'fresh_deadlocks': 127, 'replay_deadlocks': 97, 'negative': 165, 'positive': 143}`, 127 + 97 = 224 deadlocks.
- `Huang2012Fig1Revised_3333` and `_4444`: `{}` - no deadlocks to audit, all draws carry a makespan.

Archive checksums (each gunzipped and re-checked with `pragma integrity_check` ok):

| run directory | `record.sqlite.gz` | sha256 |
|---|---:|---|
| `verify_ChenFig5_33_31b0561` | 7,409,448 B | `c35cec2b654821163bba0908a93e6e0505550faaf83874467b5ed6b6c0e72a94` |
| `verify_ChenFig5_44_31b0561` | 8,673,390 B | `6c3029b21ce27590d2c78fd27a765909d320df44b18f5582639864dbf2c46caa` |
| `verify_Huang2012Fig1Revised_3333_31b0561` | 30,020,833 B | `31da3b3b5ca40639ab888bf233f4dfe42d2cc5cb0daeaabecfc95c7120bcb4b2` |
| `verify_Huang2012Fig1Revised_4444_31b0561` | 41,787,899 B | `e388f9f346618d7b8649f54522c9c3adfb2310da4b0dc3b3cdc60c1e08bb8a5d` |

The four runs were chained by `/tmp/chain_31b0561.sh`; per-instance logs are also kept as
`terminal.log` inside each directory.

---

# RACE-Sched on `ChenFig5_22` and `ChenFig6_222`

Two single-episode RACE-Sched runs on the RSS timed Petri net, executed by
`race_sched_reproduction/run_pn.py` from branch `repro/race-sched` at commit
[`5eeefc9`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/5eeefc93a992617370873e6e0a689d94e84f7b17),
driving the local Qwen3-4B-Instruct-2507. Artifacts live in
`docs/results/race_sched/<instance>/race.json`, with the full environment and
provenance record in `docs/results/race_sched/PROVENANCE.md`.

| | `ChenFig5_22` | `ChenFig6_222` |
|---|---:|---:|
| outcome | completed | completed |
| **makespan** | **48.0** | **68.0** |
| decisions / increments | 24 | 32 |
| sum of increments equals makespan | yes | yes |
| replay verified | **True** | **True** |
| action mask / filtered choices | `live` / 4 | `live` / 1 |
| seed | 7 | 7 |
| model calls / candidates evaluated | 6 / 2 | 6 / 2 |
| rule versions used | `[0]` | `[0]` |

Both runs proposed two candidate rules and rejected both, so
`rule_version_by_decision` stays `0` for every decision and the schedules come from
the initial zero-shot priority function:

| instance | decision | incumbent (makespan / flow) | candidate | verdict |
|---|---:|---|---:|---|
| `ChenFig5_22` | 0 | 27.0 / 72.0 | 37.0 / 98.0 | reject (+37 %) |
| `ChenFig5_22` | 8 | 27.0 / 72.0 | 35.0 / 92.0 | reject (+30 %) |
| `ChenFig6_222` | 0 | 27.0 / 72.0 | 35.0 / 92.0 | reject (+30 %) |
| `ChenFig6_222` | 8 | 27.0 / 72.0 | 35.0 / 81.0 | reject (+12 % flow) |

Acceptance is decided by re-running both rules on the validation instances
`ChenFig5_11` and `ChenFig5_33` with independent replay, which is why the incumbent
column reads 27.0 / 72.0 in both runs.

For reference on the same two rows, RSS on `31b0561` reached **35** on `ChenFig5_22`
and **44** on `ChenFig6_222` (see `main_table_31b0561/`).

## Provenance notes

- `pn_instances/` on the branch only ships `ChenFig5_11/22/33`; `ChenFig6_222` was run
  with `--pn-files /home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles`, and the executed files
  are pinned by the `pn_sha256` recorded inside each JSON.
- Upstream sources are pinned by `upstream.py`; only `bench`
  (`08975bf4a0473c5dff9177393bc6743db9ddc946`) and `race`
  (`e44c3aa92f29d93208c3942d6d704216c1d06e62`) were fetched, because those are the only
  two the `race` path loads.
- **Disclosure:** the host's egress measured 18-45 KiB/s (confirmed against a non-GitHub
  endpoint at 43 KiB/s), so the two checkouts were fetched through the `ghfast.top`
  GitHub mirror at 360-884 KiB/s. Because that is third-party transit, the pinned
  revisions were re-verified with `git rev-parse HEAD` after the fetch; both match
  `upstream.py`.
- Stack: Python 3.14.4, numpy 2.5.2, torch 2.13.0+cu130, transformers 5.23.0.
  `requirements.txt` pins `numpy<2` and two older scipy/matplotlib versions that have no
  wheels for Python 3.14, so the remaining requirements were installed without touching
  numpy or torch. `pymoo` is absent, so both logs carry the MOO and hybrid calibrator
  warnings; these runs did not use them.

### Four additional baselines on the same two instances

`dan`, `iddqn`, `ppo-oc` and `hmpsac` were run on the same two instances with the branch
defaults (`--seed 7`, `--interval 8`, `--action-mask live`, `--train-episodes 1`,
`--train-instances ChenFig5_11`). All ten records (these four plus `race` per instance)
are in `docs/results/race_sched/<instance>/<method>.json`, and
`docs/results/race_sched/PROVENANCE.md` records their environment, provenance and the
per-file checksums.

| instance | method | makespan | decisions | Σ increments | verified |
|---|---|---:|---:|---:|---|
| `ChenFig5_22` | **iddqn** | **35.0** | 24 | 35.0 | True |
| `ChenFig5_22` | **ppo-oc** | 37.0 | 24 | 37.0 | True |
| `ChenFig5_22` | **hmpsac** | 38.0 | 24 | 38.0 | True |
| `ChenFig5_22` | **dan** | 43.0 | 24 | 43.0 | True |
| `ChenFig5_22` | race | 48.0 | 24 | 48.0 | True |
| `ChenFig6_222` | **dan** | **42.0** | 32 | 42.0 | True |
| `ChenFig6_222` | **iddqn** | 50.0 | 32 | 50.0 | True |
| `ChenFig6_222` | **ppo-oc** | 51.0 | 32 | 51.0 | True |
| `ChenFig6_222` | **hmpsac** | 51.0 | 32 | 51.0 | True |
| `ChenFig6_222` | race | 68.0 | 32 | 68.0 | True |

`dan` imports the released FJSP-DRL environment and the published SD2 10x5 PPO weights
(`dan.py` inserts the pinned checkout on `sys.path`), so it is a genuine reference
implementation; `iddqn`, `ppo-oc` and `hmpsac` are re-implementations inside
`learning.py` and were trained for one episode per stage on `ChenFig5_11`, which makes
these a smoke-level comparison rather than a tuned baseline.

Against RSS on the same rows (`main_table_31b0561/`): RSS reaches **35** on `ChenFig5_22`
and **44** on `ChenFig6_222`. So `iddqn` ties RSS on the first and `dan` is 2 better on
the second.
