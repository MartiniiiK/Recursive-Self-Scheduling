# Huang 4444 / evolve with failure revisits (b3383d9)

- rounds: **48**, gradient steps: **48**
- incumbent path: 1695, 1890, 1979, 2061, 2102, 2228, 2371, 2582
- positive-advantage samples: 71 total, median 1.5 per round
- whole-plan: {'n': 0, 'best': None, 'median': None}
- anchored edits: {'n': 0, 'best': None, 'beats_parent': 0}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}
- system channel: 768 proposals, best 1695.0, 392 from the initial marking, max reused prefix 96 firings
- opening archive: 24 retained, best 1695.0, worst 2501.0
- resource opening families: 24; 188/188 replay groups completed multiple distinct branches; 94 proposals received local decision credit in accepted updates
- evidence: 1425 comparisons, 604 won, 770 lost
- record cuts (firings kept before the rewritten action): [(3190.0, 0), (3104.0, 0), (2881.0, 0), (2862.0, 0), (2745.0, 0), (2582.0, 0), (2519.0, 0), (2371.0, 0), (2228.0, 9), (2119.0, 96), (2102.0, 96), (2061.0, 12), (2049.0, 0), (1979.0, 16), (1890.0, 61), (1781.0, 62), (1695.0, 62)]

Records:
- round 1: None -> 3190.0 (system)
- round 1: 3190.0 -> 3104.0 (system)
- round 1: 3104.0 -> 2881.0 (system)
- round 1: 2881.0 -> 2862.0 (system)
- round 1: 2862.0 -> 2745.0 (system)
- round 1: 2745.0 -> 2582.0 (system)
- round 2: 2582.0 -> 2519.0 (system)
- round 2: 2519.0 -> 2371.0 (system)
- round 3: 2371.0 -> 2228.0 (system)
- round 4: 2228.0 -> 2119.0 (system)
- round 4: 2119.0 -> 2102.0 (system)
- round 15: 2102.0 -> 2061.0 (system)
- round 17: 2061.0 -> 2049.0 (system)
- round 17: 2049.0 -> 1979.0 (system)
- round 18: 1979.0 -> 1890.0 (system)
- round 28: 1890.0 -> 1781.0 (system)
- round 28: 1781.0 -> 1695.0 (system)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.

## Replay and credit audit

These are executions of `b3383d9` on Huang4444, with fresh LoRA weights.
Grouping `draw` by `anchor_json.system.replay_kind` gives the following counts.
The comparison for a continuation is the selected historical completion adjusted
to the proposal's arrival clock (`parent_j`).

| Origin | Exact proposals | Beat selected reference | Record entries, including first completion |
| --- | ---: | ---: | ---: |
| Initial state | 392 | — | 9 |
| Early contention | 188 | 12 | 0 |
| Revisit after a win | 46 | 10 | 3 |
| Failure revisit | 46 | 1 | 0 |
| Compare prefix arrival and remaining time | 94 | 47 | 5 |
| Other archive | 2 | 1 | 0 |

At round 28 both record draws inherited 62 firings from `r27-system-14`.
They arrived at clock 967. The shortest prior continuation at that timed state
took 757 (`r12-system-12`), giving a pre-generation reference of 1724.

| Draw | Sampled branch | Remaining time | Global record gain | Gain against selected reference |
| --- | --- | ---: | ---: | ---: |
| r28-system-14 | T34 T32 T35 T24 | 814 | 1890 − 1781 = 109 | −57 |
| r28-system-15 | T32 T34 T35 T36 | 728 | 1781 − 1695 = 86 | +29 |

The round's `update_json.decision_credit` assigns negative local credit to four
tokens of the first draw and positive local credit to three tokens of the second.
The completion gap covers the entire suffix. The sibling comparison alone cannot
attribute all 86 units to the order of T32 and T34.

In rounds 29–48, 160 fresh draws realized 119 opening families and reached 1970
at best. Of 160 replay draws, 30 beat their selected reference. In rounds 46–48
eight draws had references already below 1695 (1675 or 1682), yet the best of
those eight finished at 1821. This isolates a missed opportunity at continuation
generation even after replay selected a competitive fast prefix and suffix.

The old failure-triggered refresh appears on 607 of 6432 segments across 330
draws (13 also had a resource release). All 768 draws still completed exactly.
Round timing assigns 3466 s to generation and 4552 s to updates. These timings
establish where time went; they do not measure the speedup of removing a refresh.

Running the `1299a9f` `ContinuationFailures` migration on a temporary copy of the
database finds local loss evidence for three of the 304 failed continuations, at
two distinct timed states. The losses were 6, 6 and 51 units in draws
`r14-system-14`, `r15-system-14` and `r43-system-13`. The last draw inherited
42 firings and the measured slower order started at firing 98. The other 301
rows still supply whole-attempt comparisons. These counts apply the new evidence
test to old witnesses; the run supplies no GPU measurement of the new policy.
