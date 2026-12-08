# Provenance — `runs/table_rss/ChenFig5_33`

Table row (3,3) of `latex/content/main_table.tex`, run from scratch.

| | |
|---|---|
| commit | `9371f8d` (last commit before this export) |
| branch | `RSS-V2` |
| instance | `ChenFig5_33`, Sys1-Chen 21x14x10, lot size (3,3), H=36, 14 transitions |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive (`B0=None`) |
| seed | 1 |
| budget | 48 rounds x 16 slots = 768 proposals, `--update-every 1` |
| wall clock | 1424 s (~30 s per round) |
| checkpoints | none (`--checkpoint-every 0`), only `final_adapter.pt` (66,223,427 B) |

Exact command (from `runs/table_rss_logs/ChenFig5_33.log`):

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
python -u -m rss --search-policy evolve \
  --instance ChenFig5_33 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 0 --save-final-adapter \
  --out runs/table_rss/ChenFig5_33
```

## Result

- **59**, `offline_best` 59. Chain: 66 (r1) -> 65 (r7) -> 61 (r10) -> **59** (r17),
  then 31 rounds without a record. 33 update blocks, 40 positive-advantage samples.
- 274 / 768 proposals (35.7 %) feasible and exactly replayed; 494 deadlocked.
- **Worse than the published table entry (RSS 52).** Against the other columns this run
  still beats LPT 87, PPO 58 is *not* beaten (PPO 58 < 59), MCTS 53 and Opt 51 are
  clearly better. So on (3,3) the from-scratch 48-round run is last among the learned
  and search columns, and the 52 in the table does not come from this configuration.

## Files

- `README.md`, `summary.json`, `rounds.csv`, `report.md`, `record_config.json`,
  `live.png`, `terminal.log`, `record.sqlite.gz`
  (3.80 MB, sha256 `9fe3613d5eaea0b69dc102b121ac2035f61d38fd3cdb3d8e46b62db4befaca65`;
  verified: `pragma integrity_check` ok, 48 rounds, 768 draws, 768 `proposal_decision`,
  768 `system_outcome`, 4 records, final 59).
- `final_adapter.pt` stays on the server.
