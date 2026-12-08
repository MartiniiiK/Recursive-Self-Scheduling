# Provenance — `runs/verify/ChenFig5_33_bc8869a`

Verification run for [`bc8869a`](https://github.com/MartiniiiK/Recursive-Self-Scheduling/commit/bc8869aaac371d5eda786ab54f0dfc38bef193f3)
(*Learn from executed completion contrasts and constrain Qwen policy proposals*),
on the same instance, seed and budget as the exported table run
[`table_rss_ChenFig5_33`](../table_rss_ChenFig5_33/PROVENANCE.md), so the two are
directly comparable.

| | |
|---|---|
| commit | `bc8869a` (`Learn from executed completion contrasts and constrain Qwen policy proposals`) |
| branch | `RSS-V2` |
| instance | `ChenFig5_33`, Sys1-Chen 21x14x10, lot size (3,3), H=36, 14 transitions |
| search policy | `evolve`, `--index-mode none` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive (`B0=None`) |
| seed | 1 |
| budget | 48 rounds x 16 slots = 768 proposals, `--update-every 1` |
| wall clock | 1968 s (~41 s per round) |
| checkpoints | none (`--checkpoint-every 0`) and **no adapter written** (`weight_files=0`) |

Exact command (`/tmp/verify_bc8869a.sh`, log in `terminal.log`):

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
python -u -m rss --search-policy evolve \
  --instance ChenFig5_33 --index-mode none \
  --model "$RSS_MODEL" --rounds 48 --slots 16 --seed 1 \
  --update-every 1 --sample-batch 4 --micro-batch 4 \
  --checkpoint-every 0 \
  --out runs/verify/ChenFig5_33_bc8869a
```

## Result

- 48 rounds x 16 slots, **405 / 768 proposals feasible and exactly replayed**, 363
  deadlocks, 46 accepted update blocks.
- **59** (round 33), chain 66 (r1) -> 60 (r4) -> **59** (r33), then 15 rounds without a
  record.
- `offline_best = 54`, measured after the run on the graph of already observed action
  edges. It is reported only; it is never read online and does not participate in
  stopping. It is 5 shorter than the committed record.
- `system_feas_visit` 14,868 rows (11,462 completed / 3,406 not), `system_feas_pair` 363
  rows (one per deadlock), 52 same-state comparisons, 186 self-produced timed-state
  replays of which **95 produced a different and exactly completed branch**, 24 retained
  openings covering 24 distinct resource occupancy orders.

### Against the same run without the change (`9371f8d`)

Same instance, seed 1, 48 rounds x 16 slots, base model, empty archive, no adapter:

| | `9371f8d` | `bc8869a` (this run) | change |
|---|---:|---:|---|
| committed best | 59 | 59 | tie |
| offline observed-graph best | 59 | **54** | **-5** |
| feasible proposals | 274 / 768 (35.7 %) | **405 / 768 (52.7 %)** | **+131** |
| deadlocks | 494 | 363 | -131 |
| accepted updates | 33 | **46** | +13 |
| feasible in rounds 1-16 / 17-32 / 33-48 (of 256) | 49 / 98 / 127 | **57 / 160 / 188** | +8 / +62 / +61 |
| round 48 | 7 / 16 feasible, best 65 | 8 / 16 feasible, best 63 | +1 |
| same-state comparisons | 42 | 52 | +10 |
| replays yielding a different exact branch | 66 / 180 | **95 / 186** | +29 |
| record chain | 66 (r1) -> 65 (r7) -> 61 (r10) -> 59 (r17) | 66 (r1) -> 60 (r4) -> 59 (r33) | earlier |

The change does what it was meant to do: the middle and late rounds stop deadlocking so
often (+131 feasible proposals, -131 deadlocks), the update loop no longer starves (33 ->
46 updates in 48 rounds), and the archive holds better material (offline ceiling 59 ->
54). What it did **not** do is publish that material: the best committed makespan is
still 59, which ties the previous code, beats DQN (59) only on ties and remains behind
PPO (58), MCTS (53), Opt (51) and the table's RSS entry of 52. The 54 exists only in the
offline observed graph, which the run explicitly excludes from its own deliverables.

## Audits

`tools/check_qwen_policy_menu.py` (CPU, on the earlier `table_rss_ChenFig5_33` ledger):
8 evidence cards, all resolved `supported`, none degraded to `PASS`, and the assertions
tying `chosen_rule` to `menu[idx]` held; the shuffled choice indices landed at 2/5, 4/9,
5/13 etc., so abstention is not pinned to the first slot.

`tools/check_failure_ledger.py` on this run's final database:

```
{'fresh_deadlocks': 232, 'replay_deadlocks': 131, 'negative': 187, 'positive': 235}
```

232 + 131 = 363 matches the 363 deadlocks in `draw`. For every one of them the check
verified that each recorded `failed_steps` entry carries the marking and clock that
preceded it, that `legal` equals `net.enabled(m)` and the chosen action is in it, that
stepping the net reproduces `failure_end`, that the end state enables no transition and
is not the goal, that `actual == prefix + failed_steps`, that segment durations sum to
the executed length minus the prefix, and that the failing segment equals
`sampled[:executed_stop]`. On the credit side, all 235 positive and 187 negative entries
resolve to a `system_feas_visit` row with `rr <=` the accepting round, `action !=
alternate`, and `completed == (weight > 0)`.

## Files

- `README.md` (exporter summary), `summary.json`, `rounds.csv`, `report.md`,
  `record_config.json`, `live.png`, `terminal.log`, `record.sqlite.gz`
  (5,368,168 B, sha256
  `acb57471a945e54bb52ece37d56e75475b7f53275e601497413263727d06ee81`;
  verified after gunzip: `pragma integrity_check` ok, 48 rounds, 768 draws, 405 exact,
  768 `proposal_decision`, 768 `system_outcome`, 14,868 `system_feas_visit`,
  363 `system_feas_pair`, 3 records, final 59).
- No model file is kept: this run was started without `--save-final-adapter` and it
  reports `weight_files=0`.
