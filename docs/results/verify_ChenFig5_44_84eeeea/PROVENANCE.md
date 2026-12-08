# Provenance — `runs/verify/ChenFig5_44_84eeeea`

The current RSS code ([`84eeeea`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/84eeeea),
*Let the scheduling agent choose replay cases, comparisons and starting states*) applied to
`ChenFig5_44` — Sys1-Chen 21x14x10, lot size (4,4), H=48, 14 transitions. This is the row
that the from-scratch `9371f8d` configuration handled worst (104, with only 10 of 768
proposals feasible), so it is the sharpest test of the archive work.

| | |
|---|---|
| commit | `84eeeea` (`Let the scheduling agent choose replay cases, comparisons and starting states`) |
| branch | `RSS-V2` |
| instance | `ChenFig5_44`, H=48, 14 transitions |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive (`B0=None`) |
| seed | 1 |
| budget | 48 rounds x 16 slots = 768 proposals, `--update-every 1` |
| wall clock | 1795 s (~37 s per round) |
| checkpoints | none (`--checkpoint-every 0`) and **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/run_44_84eeeea.sh`, log in `terminal.log`):

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
python -u -m rss --search-policy evolve \
  --instance ChenFig5_44 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 0 \
  --out runs/verify/ChenFig5_44_84eeeea
```

## Result

- **81**, `offline_best` 77, gap 4.
  Chain: 92 (r1) -> 89 (r9) -> 87 (r10) -> 82 (r22) -> **81** (r22), then 26 rounds
  without a record.
- **367 / 768 proposals feasible and exactly replayed (47.8 %)**, 401 deadlocks,
  42 accepted update blocks.
- 277 self-produced replays of which 53 produced a different and exactly completed
  branch; decision credit on 165 proposals / 1,983 transitions.

### Against the same instance on the previous code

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

Against the published table row (4,4) — Opt 67, MCTS 69, RSS 70, PPO 81, DQN 82,
LRPT 110 — this run at **81** ties PPO, beats DQN by 1 and beats LRPT by 29, while
remaining 11 above the table's own RSS entry of 70 and 14 above Opt.

The 1.3 % feasibility rate is what killed the old run: with almost no feasible sample the
policy accepted 2 updates in 48 rounds and the search collapsed. At 47.8 % the same budget
yields 42 updates, the record moves five times, and feasibility climbs steadily across the
thirds of the run instead of stalling.

## The agent's own choices, from the ledger

| | |
|---|---:|
| draws starting from the initial marking | 214 |
| draws using an agent-selected case | **554** |
| menu entries seen | 4,540 |
| cases read | 1,088 |
| draws with an explicit contrast string | 426 |
| menu prompts that do not resolve to a stored prompt | **0** |
| labels outside the menu | **0** |
| agent-selected draws starting from a case they read | **554 / 554** |
| of those, read two cases and started from one of them | 534 |

Rounds 1-3 are entirely root sampling (feasible: 1, 1, 0); from round 8 the agent begins
reading its own traces and feasibility rises to 2, then 6 of 16. On this longer instance
the archive work matters more than on (3,3), because a 48-firing schedule offers far more
decision points to resume from.

`baseline` is the predicted finish from the state the draw actually entered, not the
recorded makespan of the parent or of the evidence case, so a slow chosen case never
enters the reward.

## Audits

`tools/check_failure_ledger.py` on the final database:

```
{'fresh_deadlocks': 190, 'replay_deadlocks': 211, 'negative': 237, 'positive': 114}
```

190 + 211 = 401 matches the 401 deadlocks in `draw`, with the same per-step re-stepping
against `net.enabled`/`net.delta` and credit-resolution assertions as the earlier runs.

## Files

- `README.md` (exporter summary), `summary.json`, `rounds.csv`, `report.md`,
  `record_config.json`, `live.png`, `terminal.log`, `record.sqlite.gz`
  (5,897,574 B, sha256
  `dca65fb8f49e0e9074af2471767da2619374828db91a36a80d9c937c56e8039d`;
  verified after gunzip: `pragma integrity_check` ok, 48 rounds, 768 draws, 367 exact,
  768 `proposal_decision`, 768 `system_outcome`, 9,678 `system_free_choice`,
  843 `system_retained_interval`, 278 `system_replay_loss`,
  12,874 `system_feas_visit`, 375 `system_feas_pair`, 5 records, final 81).
- No model file is kept: `weight_files=0`, `--save-final-adapter` was not passed.
