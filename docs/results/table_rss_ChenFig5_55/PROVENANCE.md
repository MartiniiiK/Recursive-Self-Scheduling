# Provenance — `runs/table_rss/ChenFig5_55`

Table row (5,5) of `latex/content/main_table.tex`, run from scratch.

| | |
|---|---|
| commit | `9371f8d` (last commit before this export) |
| branch | `RSS-V2` |
| instance | `ChenFig5_55`, Sys1-Chen 21x14x10, lot size (5,5), H=60, 14 transitions |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive (`B0=None`) |
| seed | 1 |
| budget | 48 rounds x 16 slots = 768 proposals, `--update-every 1` |
| wall clock | 1025 s (~21 s per round) |
| checkpoints | none (`--checkpoint-every 0`), only `final_adapter.pt` (66,223,427 B) |

Exact command (from `runs/table_rss_logs/ChenFig5_55.log`):

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
python -u -m rss --search-policy evolve \
  --instance ChenFig5_55 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 0 --save-final-adapter \
  --out runs/table_rss/ChenFig5_55
```

## Result

- **112**, `offline_best` 112. Chain: 114 (r11) -> **112** (r42). Only **4** update
  blocks, 2 positive-advantage samples in 768 proposals.
- **Only 9 / 768 proposals (1.2 %) produced a valid schedule; 759 deadlocked** — the
  worst feasibility rate of the five runs.
- **Worse than the published table entry (RSS 87)** and essentially level with the
  dispatching-rule baseline PPO 113; MCTS 85, DQN 109 and Opt 83 are all better. It does
  beat LPT 133.

## Why it degrades

Same mechanism as (4,4): at H=60 the base model almost never emits a resource-feasible
order. Because RSS only learns from positive-advantage samples, 1.2 % feasibility leaves
almost nothing to learn from. The run log shows rounds with 0/16 completed proposals and
`本轮最低 NA` repeatedly (e.g. round 47), and the two records it does find come from
single lucky draws (r11, r42), not from an improving policy.

## Files

- `README.md`, `summary.json`, `rounds.csv`, `report.md`, `record_config.json`,
  `live.png`, `terminal.log`, `record.sqlite.gz`
  (2.42 MB, sha256 `7d1942501b01c949e0c3949a065071aabb0bc90dda857d16197ae22959cee1b1`;
  verified: `pragma integrity_check` ok, 48 rounds, 768 draws, 768 `proposal_decision`,
  768 `system_outcome`, 2 records, final 112).
- `final_adapter.pt` stays on the server.
