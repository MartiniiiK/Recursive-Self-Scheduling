# Huang 1111 / evolve, 48 rounds (06d8dad)

- rounds: **48**, gradient steps: **48**
- incumbent path: 371, 398, 407, 418, 425, 437, 443, 494, 517
- positive-advantage samples: 44 total, median 1.0 per round
- whole-plan: {'n': 0, 'best': None, 'median': None}
- anchored edits: {'n': 0, 'best': None, 'beats_parent': 0}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}
- system channel: 768 proposals, best 371.0, 406 from the initial marking, max reused prefix 22 firings
- opening archive: 24 retained, best 371.0, worst 607.0
- resource opening families: 24; 181/181 replay groups completed multiple distinct branches; 55 proposals received local decision credit in accepted updates
- evidence: 2131 comparisons, 773 won, 1254 lost
- record cuts (firings kept before the rewritten action): [(669.0, 0), (621.0, 0), (517.0, 0), (494.0, 0), (443.0, 17), (437.0, 0), (425.0, 22), (418.0, 0), (407.0, 8), (398.0, 21), (371.0, 12)]

Records:
- round 1: None -> 669.0 (system)
- round 1: 669.0 -> 621.0 (system)
- round 1: 621.0 -> 517.0 (system)
- round 3: 517.0 -> 494.0 (system)
- round 5: 494.0 -> 443.0 (system)
- round 9: 443.0 -> 437.0 (system)
- round 11: 437.0 -> 425.0 (system)
- round 15: 425.0 -> 418.0 (system)
- round 24: 418.0 -> 407.0 (system)
- round 30: 407.0 -> 398.0 (system)
- round 31: 398.0 -> 371.0 (system)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
