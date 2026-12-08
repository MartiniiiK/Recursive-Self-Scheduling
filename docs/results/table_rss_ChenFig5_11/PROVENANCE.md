# Provenance — `runs/table_rss/ChenFig5_11`

Table row (1,1) of `latex/content/main_table.tex`, run from scratch.

| | |
|---|---|
| commit | `9371f8d` (last commit before this export) |
| branch | `RSS-V2` |
| instance | `ChenFig5_11`, Sys1-Chen 21x14x10, lot size (1,1), H=12, 14 transitions |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive (`bootstrap.json` = `B0=None`) |
| seed | 1 |
| budget | 48 rounds x 16 slots = 768 proposals, `--update-every 1` |
| wall clock | 1977 s (~41 s per round) |
| checkpoints | none (`--checkpoint-every 0`), only `final_adapter.pt` (66,223,427 B) |

Exact command (from `runs/table_rss_logs/ChenFig5_11.log`):

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
python -u -m rss --search-policy evolve \
  --instance ChenFig5_11 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 0 --save-final-adapter \
  --out runs/table_rss/ChenFig5_11
```

## Result

- **21** (round 5), `offline_best` 21. Chain: 22 (r1) -> **21** (r5), then 43 rounds
  without a record. 46 update blocks, 7 positive-advantage samples in total.
- 704 / 768 proposals (91.7 %) terminated in a valid schedule and all 704 were replayed
  exactly; 64 proposals deadlocked.
- Matches the table's optimum for this row (Opt 21, LRPT 21, MCTS 21, PPO 21,
  DQN 21). The run therefore reproduces the published RSS entry of 21 on the smallest
  instance, where the base model already writes valid schedules.

## Files

- `README.md` (exporter summary), `summary.json`, `rounds.csv`, `report.md`,
  `record_config.json`, `live.png`, `terminal.log`, `record.sqlite.gz`
  (3.33 MB, sha256 `c2514e5f4c5254c650381a60fc89796bb37955ed1435c66c48f7e27885fb5a62`;
  verified: `pragma integrity_check` ok, 48 rounds, 768 draws, 768 `proposal_decision`,
  768 `system_outcome`, 2 records, final 21).
- `final_adapter.pt` stays on the server.
