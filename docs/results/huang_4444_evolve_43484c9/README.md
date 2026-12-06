# Huang 4444 / search-policy evolve (43484c9)

- rounds: **48**, gradient steps: **48**
- incumbent path: 1627, 1739, 1892, 2034, 2327, 2340, 2430, 2543, 2621, 2678, 2984
- positive-advantage samples: 85 total, median 2.0 per round
- whole-plan: {'n': 0, 'best': None, 'median': None}
- anchored edits: {'n': 0, 'best': None, 'beats_parent': 0}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}
- system channel: 768 proposals, best 1627.0, 392 from the initial marking, max reused prefix 50 firings
- opening archive: 24 retained, best 1627.0, worst 2528.0
- evidence: 2808 comparisons, 990 won, 1742 lost
- record cuts (firings kept before the rewritten action): [(3291.0, 0), (3005.0, 0), (2984.0, 0), (2859.0, 0), (2678.0, 3), (2621.0, 3), (2587.0, 24), (2543.0, 3), (2430.0, 3), (2403.0, 0), (2340.0, 49), (2327.0, 4), (2034.0, 4), (1892.0, 4), (1739.0, 4), (1627.0, 16)]

Records:
- round 1: None -> 3291.0 (system)
- round 1: 3291.0 -> 3005.0 (system)
- round 1: 3005.0 -> 2984.0 (system)
- round 3: 2984.0 -> 2859.0 (system)
- round 3: 2859.0 -> 2678.0 (system)
- round 4: 2678.0 -> 2621.0 (system)
- round 6: 2621.0 -> 2587.0 (system)
- round 6: 2587.0 -> 2543.0 (system)
- round 7: 2543.0 -> 2430.0 (system)
- round 11: 2430.0 -> 2403.0 (system)
- round 11: 2403.0 -> 2340.0 (system)
- round 13: 2340.0 -> 2327.0 (system)
- round 14: 2327.0 -> 2034.0 (system)
- round 19: 2034.0 -> 1892.0 (system)
- round 22: 1892.0 -> 1739.0 (system)
- round 26: 1739.0 -> 1627.0 (system)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
