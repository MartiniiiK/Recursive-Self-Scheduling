# Provenance — `runs/table_rss/ChenFig5_22`

Table row (2,2) of `latex/content/main_table.tex`, run from scratch.

| | |
|---|---|
| commit | `9371f8d` (last commit before this export) |
| branch | `RSS-V2` |
| instance | `ChenFig5_22`, Sys1-Chen 21x14x10, lot size (2,2), H=24, 14 transitions |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive (`B0=None`) |
| seed | 1 |
| budget | 48 rounds x 16 slots = 768 proposals, `--update-every 1` |
| wall clock | 1326 s (~28 s per round) |
| checkpoints | none (`--checkpoint-every 0`), only `final_adapter.pt` (66,223,427 B) |

Exact command (from `runs/table_rss_logs/ChenFig5_22.log`):

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
python -u -m rss --search-policy evolve \
  --instance ChenFig5_22 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 0 --save-final-adapter \
  --out runs/table_rss/ChenFig5_22
```

## Result

- **35**, `offline_best` 35. Both records land in round 1: 46 -> **35**, then 47 rounds
  without a record. 36 update blocks, 30 positive-advantage samples.
- Only 201 / 768 proposals (26.2 %) were feasible; 567 deadlocked. This is the first
  instance where the 4B base model stops being a reliable schedule writer, yet the
  round-1 sample happens to hit the optimum.
- Matches Opt 35 and beats every dispatching rule except that FIFO/SPT/SRPT/LRPT all
  deadlock here; LPT 64, MCTS 41, PPO 37, DQN 38.

## Files

- `README.md`, `summary.json`, `rounds.csv`, `report.md`, `record_config.json`,
  `live.png`, `terminal.log`, `record.sqlite.gz`
  (3.25 MB, sha256 `7e6e07b6ec3be228761d80d4be0ecee9611a00b22e2a0236dac31191f2012b11`;
  verified: `pragma integrity_check` ok, 48 rounds, 768 draws, 768 `proposal_decision`,
  768 `system_outcome`, 2 records, final 35).
- `final_adapter.pt` stays on the server.
