# Provenance — `runs/huang_own_fork_s1`

| | |
|---|---|
| commit | `ab4545f474f4125ddf7b2f8fb1d730fbd5f2520e` |
| subject | `Improve RSS self-discovery and make online runs resumable` |
| branch | `RSS-V2` |
| commit date | 2026-12-06 17:19:36 +0800 |
| search policy | `legacy` (default AEPO v3 loop; `--search-policy dispatch` did not exist yet) |
| online update | `--update-every 1` (the **treatment** arm) |
| machine | RTX 4090 24 GB, conda `base`, Python 3.14.4, torch 2.13.0+cu130 |
| model | `/home/kyle/models/Qwen3-4B-Instruct-2507` |
| start adapter | `huang_base_4444.pt`, lora=252, version `e12ff60a7536206050e5e441` |
| instance | `Huang2012Fig1Revised_4444`, H=96, 38 transitions, `--index-mode none` |
| seed | 1 |
| wall clock | 1700 s summed over rounds |

## Command

```bash
python -m rss --instance Huang2012Fig1Revised_4444 --index-mode none \
  --model "$RSS_MODEL" --init-ckpt "$RSS_ADAPTER" \
  --rounds 48 --slots 16 --seed 1 --update-every 1 \
  --sample-batch 4 --micro-batch 4 --checkpoint-every 8 --save-final-adapter \
  --anchor-mode both --edit-window 0 --replay tree --intention on \
  --compose-slots 0 --replay-slots 0 --seed-rules off --bootstrap-rules off \
  --bootstrap-pool 0 --prefix-rollouts 0 --replay-distill off \
  --own-fork-slots 2 --out runs/huang_own_fork_s1
```

## Result

- 48 rounds x 16 slots, **768 / 768 proposals executed exactly**, 47 / 48 update blocks.
- **23 records** (`fork_guided` 4, `fork_open` 3, `generate` 12, `guided` 3, `open` 1).
- Record path: 3803 -> ... -> 2467 (r19) -> 2446 (r36) -> 2441 (r47) -> **2435** (r48).
- Best whole plan written in one pass: 3299. Best anchored edit: **2435**.
- Offline observation (never read online): `observed_graph_best = 2236`, gap 199.

## Fork discovery

| arm | attempts | exact | novel unique | beats same-state history | beats incumbent | records |
|---|---:|---:|---:|---:|---:|---:|
| `fork_guided` | 47 | 47 | 33 | 2 | 6 | 4 |
| `fork_open` | 47 | 47 | 35 | 3 | 6 | 3 |

## Files

- `README.md` — exporter summary, `summary.json` — aggregates,
  `rounds.csv` — per-round table behind `live.png`,
  `report.md` — the run's own Chinese report,
  `record_config.json` — full config,
  `live.png` — figure at the last round,
  `terminal_reconstructed.txt` — per-round log **rebuilt from `rounds.jsonl`**.
- The raw stdout of this arm was **not** captured: it was launched through `| tail -25`.
  Everything in `terminal_reconstructed.txt` comes from committed rows (`round`), so it is
  reproducible but it is not the original console text.
- `record.sqlite.gz` — the complete 55 MB database, gzip level 9, **2,898,753 bytes**,
  sha256 `6285371909802b8b4e0c09a311b7bda9242c2d63d804093962dd1f7cf910e8a8`.
  Restore with `gunzip -c record.sqlite.gz > record.sqlite`; verified after compression
  (`integrity_check` ok, 48 rounds, 768 draws, 768 exactly executed, 23 records, final
  2435). The per-record source and `edit` rows are in this database.
- `final_adapter.pt` (64 MB) is not in git.
