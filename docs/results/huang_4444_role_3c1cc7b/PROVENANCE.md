# Provenance — `runs/huang4444_role_s1`

| | |
|---|---|
| commit | `3c1cc7b` (`Learn role-conditioned dispatch policies from measured timed-state rejoins`) |
| branch | `RSS-V2` |
| search policy | `evolve` + role-conditioned dispatch from measured rejoin pairs |
| online update | `--update-every 1` |
| start | base Qwen3-4B-Instruct-2507, fresh zero-initialised LoRA, empty experience archive |
| instance | `Huang2012Fig1Revised_4444`, H=96, 38 transitions, `--index-mode none` |
| seed | 1 |
| wall clock | 7047 s (48 rounds, ~147 s per round) |
| launcher | `python -m rss --search-policy evolve ... --checkpoint-every 0 --out runs/huang4444_role_s1` (chained after the 1111 run; no checkpoints written) |

## Result

- 48 rounds x 16 slots, **768 / 768 proposals executed exactly**, 48 / 48 update blocks.
- **15 records, all `source = system`.** Path: 2798 -> 2558 (r1) -> 2475 (r2) ->
  2357 -> 2317 (r4) -> 2192 (r8) -> 2118 -> 2012 (r11) -> 1793 (r18) -> **1735 (r19)**,
  then 29 rounds without a record.
- `offline_best = 1728` (7 shorter than the committed record, never read online).
- Best retained opening 1735, worst 2329.

**Huang 4444 across versions (same seed, same budget):**

| commit | what it adds | final |
|---|---|---:|
| `ab4545f` (online) | own-fork discovery | 2435 |
| `d92929a` | dispatch policy | 2512 |
| **`43484c9`** | state-segment evolution, first `evolve` | **1627** |
| `4e0ce3b` | same-state branch replay | 1726 |
| `edf1830` | decision waves | 1745 |
| `b3383d9` | failure revisits | 1695 |
| `3c1cc7b` | role-conditioned dispatch (this run) | 1735 |

So the commit that improved Huang 1111 to 351 does **not** reproduce that gain on 4444:
1735 is 108 worse than the best RSS result on this instance (1627) and far from the PPO
reference (1093-1120, see `baselines_ppo_dqn.md`). The run is also slower per round than
the earlier evolve versions (147 s vs 88-95 s), because each round now measures the
coordination pairs.

## The rejoin machinery on this instance

| table | rows |
|---|---:|
| `system_coordination` | **8,864** |
| `system_coordination_junction` | **164** |
| same-state evidence comparisons | 66 (all won) |
| proposals with local decision credit | 67 of 768 |
| proposals from the initial marking | 434 of 768 |
| max reused prefix | 100 firings of ~110 |
| replay group-rounds with distinct branches | 167 / 167 |

Fewer junctions than on 1111 (164 vs 435) for the same number of proposals: on the longer
schedule two independently sampled traces meet at a shared timed state less often, so the
role conditions have much less to work with. That is the most likely reason the same
mechanism transfers worse here.

## Files

- `README.md` (exporter summary), `summary.json`, `rounds.csv`, `report.md`,
  `record_config.json`, `live.png`, `terminal.log`, `record.sqlite.gz`
  (26,454,191 B, sha256 `932558cec051bf02f70f27d624964a583692af5d8614bb8e083c01b6a31820dd`;
  verified: 26 tables, 48 rounds, 768/768 exact, 15 records, 8,864 coordination pairs,
  164 junctions, final 1735).
- `final_adapter.pt` stays on the server (no checkpoints were written: `--checkpoint-every 0`).
