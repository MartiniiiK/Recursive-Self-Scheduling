# Huang 1111 / plan experience from self-generated traces (a959781, features 3a28b2a + 08a0537)

- rounds: **48**, gradient steps: **48**
- incumbent path: 411, 425, 437, 439, 448, 471, 498, 504, 517
- positive-advantage samples: 58 total, median 1.0 per round
- whole-plan: {'n': 0, 'best': None, 'median': None}
- anchored edits: {'n': 0, 'best': None, 'beats_parent': 0}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}
- system channel: 768 proposals, best 411.0, 418 from the initial marking, max reused prefix 20 firings
- opening archive: 24 retained, best 411.0, worst 595.0
- resource opening families: 24; 175/175 replay groups completed multiple distinct branches; 71 proposals received local decision credit in accepted updates
- evidence: 2218 comparisons, 778 won, 1317 lost
- record cuts (firings kept before the rewritten action): [(669.0, 0), (621.0, 0), (517.0, 0), (504.0, 17), (502.0, 0), (498.0, 16), (471.0, 8), (448.0, 8), (439.0, 0), (437.0, 20), (425.0, 14), (411.0, 17)]

Records:
- round 1: None -> 669.0 (system)
- round 1: 669.0 -> 621.0 (system)
- round 1: 621.0 -> 517.0 (system)
- round 4: 517.0 -> 504.0 (system)
- round 5: 504.0 -> 502.0 (system)
- round 5: 502.0 -> 498.0 (system)
- round 6: 498.0 -> 471.0 (system)
- round 9: 471.0 -> 448.0 (system)
- round 12: 448.0 -> 439.0 (system)
- round 13: 439.0 -> 437.0 (system)
- round 15: 437.0 -> 425.0 (system)
- round 17: 425.0 -> 411.0 (system)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
