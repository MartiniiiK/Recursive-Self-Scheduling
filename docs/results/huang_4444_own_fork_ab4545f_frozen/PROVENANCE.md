# Provenance — `runs/huang_own_fork_s1_frozen`

| | |
|---|---|
| commit | `ab4545f474f4125ddf7b2f8fb1d730fbd5f2520e` |
| subject | `Improve RSS self-discovery and make online runs resumable` |
| branch | `RSS-V2` |
| commit date | 2026-12-06 17:19:36 +0800 |
| search policy | `legacy` (default AEPO v3 loop; `--search-policy dispatch` did not exist yet) |
| online update | `--update-every 0` (the **control** arm — same budget, no policy update) |
| machine | RTX 4090 24 GB, conda `base`, Python 3.14.4, torch 2.13.0+cu130 |
| model | `/home/kyle/models/Qwen3-4B-Instruct-2507` |
| start adapter | `huang_base_4444.pt`, lora=252, version `e12ff60a7536206050e5e441` |
| instance | `Huang2012Fig1Revised_4444`, H=96, 38 transitions, `--index-mode none` |
| seed | 1 |
| wall clock | 1269 s |

## Command

Identical to the online arm except `--update-every 0` and `--out
runs/huang_own_fork_s1_frozen`. Both arms share the initial LoRA, seed and proposal
budget, so the only difference is whether the policy is updated between rounds.

## Result

- 48 rounds x 16 slots, **768 / 768 proposals executed exactly**, 0 / 48 update blocks.
- **18 records** (`fork_guided` 2, `fork_open` 3, `generate` 10, `guided` 1, `open` 2).
- Record path: 3803 -> ... -> 2896 (r11) -> 2871 (r24) -> 2804 (r31) -> **2725** (r44).
- Best whole plan written in one pass: 3618. Best anchored edit: **2725**.
- Offline observation: `observed_graph_best = 2430`, gap 295.

## Fork discovery

| arm | attempts | exact | novel unique | beats same-state history | beats incumbent | records |
|---|---:|---:|---:|---:|---:|---:|
| `fork_guided` | 47 | 47 | 22 | 2 | 3 | 2 |
| `fork_open` | 47 | 47 | 23 | 1 | 5 | 3 |

## Files

- `README.md` — exporter summary, `summary.json` — aggregates,
  `rounds.csv` — per-round table behind `live.png`,
  `report.md` — the run's own Chinese report,
  `record_config.json` — full config, `live.png` — figure at the last round,
  `terminal.log` — complete original stdout (21 KB, ends with
  `[rss] done: final=2725.0 offline_best=2430.0 weight_files=7 1269s`).
- `record.sqlite` (55 MB) and `final_adapter.pt` (64 MB) are not in git.
