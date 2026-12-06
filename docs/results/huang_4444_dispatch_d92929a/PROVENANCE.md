# Provenance — `runs/huang_dispatch_s1`

| | |
|---|---|
| commit | `d92929ab6d386ab5f72bf38e6ed522b64e18b8ac` |
| subject | `Learn dispatch strategies from RSS rollouts` |
| branch | `RSS-V2` |
| commit date | 2026-12-06 19:16:48 +0800 |
| search policy | `dispatch` (`--search-policy dispatch`) |
| machine | RTX 4090 24 GB, conda `base`, Python 3.14.4, torch 2.13.0+cu130 |
| model | `/home/kyle/models/Qwen3-4B-Instruct-2507` |
| start adapter | `huang_base_4444.pt`, lora=252, version `e12ff60a7536206050e5e441` |
| instance | `Huang2012Fig1Revised_4444`, H=96, 38 transitions, `--index-mode none` |
| seed | 1 |
| wall clock | 1418 s (1372 s summed over rounds) |

## Command

```bash
export RSS_PN_ROOT=/home/kyle/PN_SPIRAL_ext/PN_SPIRAL
export RSS_MODEL=/home/kyle/models/Qwen3-4B-Instruct-2507
export RSS_ADAPTER=/home/kyle/RSS/runs/huang_sft/huang_base_4444.pt

python -m rss --search-policy dispatch \
  --instance Huang2012Fig1Revised_4444 --index-mode none \
  --model "$RSS_MODEL" --init-ckpt "$RSS_ADAPTER" \
  --rounds 48 --slots 16 --seed 1 --update-every 1 \
  --sample-batch 4 --micro-batch 4 --checkpoint-every 8 \
  --save-final-adapter --out runs/huang_dispatch_s1
```

## Result

- 48 rounds x 16 slots, **768 / 768 proposals executed exactly**, 48 / 48 update blocks.
- **26 records**, 24 of them `source = dispatch`, 2 from whole-plan generation.
- Record path: 3803 -> 3623 -> 3456 -> 3326 -> ... -> 2616 (r24) -> 2512 (r39) -> **2512**.
- Best whole plan written in one pass: 3551. Best anchored/dispatch edit: **2512**.
- `offline_best = 2512`: the offline observation channel adds nothing beyond the
  committed record in this run.

## Dispatch experience (this is what the commit added)

| table | rows | meaning |
|---|---:|---|
| `dispatch_state` | 14,684 | resource-contention states visited (`remaining` x `draw_id`) |
| `dispatch_action` | 4,517 | legal choice at each state, with counts |
| `dispatch_strategy` | 1,529 | per (pattern, state) wins / losses / failures / relative gain |
| `dispatch_outcome` | 564 | one row per targeted proposal: `exact`, `reference_J`, `J`, `local_gain`, `global_gain`, `context_json` |
| `dispatch_parent` | 12 | retained rollouts with their action and cut sequences |

- 564 / 564 targeted proposals replayed exactly; **92** have `local_gain > 0`, **38** have
  `global_gain > 0`, over **237** distinct contention states and **8** distinct patterns.
- Every dispatch record carries its own `dispatch_outcome` row, so a record can be traced
  to the resource decision that produced it. Example (round 39, 2581 -> 2512):
  `draw r39-dispatch-13`, `global_gain = 69`.

## Tracing one record end to end (r39: 2581 -> 2512)

```bash
gunzip -c record.sqlite.gz > /tmp/dispatch.sqlite
sqlite3 -header /tmp/dispatch.sqlite "
  select seq, round_id, draw_id, prev_record, old_J, new_J, replay_ok, source
    from record where draw_id='r39-dispatch-13';"
```

| step | table | what it says |
|---|---|---|
| record | `record` | `seq 26`, `prev_record = r37-dispatch-6`, `2581 -> 2512`, `replay_ok = 1`, `evidence_id = ev039`, and the full 98-entry `actions_json` of the committed order |
| decision | `dispatch_outcome` | `state_key 1a1053ed…`, `action 36`, `reference_J 2581`, `J 2512`, `local_gain 69`, `global_gain 69`, `exact 1` |
| context | `dispatch_outcome.context_json` | `cut 89`, `arrival 2326`, `lower_bound 2495`, `historical_action 36`, `support 1864`, and the prompt the model saw: `prompt_sha e8957729…`, `label 362`, `logq -0.0065`, menu size 2 |
| experience shown to the model | `context_json.card` | "Shares resource p37 with T18 … In 284 other timed state(s) with this resource pattern: 84 shorter, 480 slower … Shorter observed completion: r33-dispatch-11 (304 saved)" |
| experience statistics | `dispatch_strategy` | that `(pattern, state)` had `n=3, wins=1, losses=1`; the pattern over the whole run `n=2416, wins=111, losses=611` |
| retained rollout | `dispatch_parent` | one row for `r39-dispatch-13` with its `actions_json` / `cuts_json` |

`prev_record` chains the records into one lineage (r39 -> r37 -> r36 -> r24 -> r22 …), and
`draw.plan_json` holds the actual firing order of any proposal, so both the parent trace and
the produced trace can be replayed independently.

## Files

- `README.md` — exporter summary, `summary.json` — aggregates,
  `rounds.csv` — per-round table behind `live.png`,
  `report.md` — the run's own Chinese report,
  `record_config.json` — full config (`search_policy: dispatch`),
  `live.png` — figure at the last round, `terminal.log` — complete stdout (18 KB).
- `record.sqlite.gz` — the complete 60 MB database, gzip level 9, **5,306,562 bytes**,
  sha256 `b4133565a5f7280fff3f2b38705dc440ac0739a9c06e1c4a122e332c154e6b37`.
  Restore with `gunzip -c record.sqlite.gz > record.sqlite`. After compression the archive
  was gunzipped again and verified: `pragma integrity_check` = ok, 17 tables, 48 rounds,
  768 draws, 768 exactly executed, 26 records, final 2512.
- `final_adapter.pt` (64 MB) is not in git; it stays in `runs/huang_dispatch_s1/`.

Verify against the database:

```bash
sqlite3 runs/huang_dispatch_s1/record.sqlite \
  "select round_id, state_key, action, pattern, reference_J, J, global_gain
     from dispatch_outcome where global_gain > 0 order by global_gain desc limit 10;"
```
