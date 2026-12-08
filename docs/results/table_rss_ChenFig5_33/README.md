# RSS on ChenFig5_33 (table row, run from an empty library)

- rounds: **48**, gradient steps: **33**
- incumbent path: 59, 61, 65, 66
- positive-advantage samples: 40 total, median 1.0 per round
- whole-plan: {'n': 0, 'best': None, 'median': None}
- anchored edits: {'n': 0, 'best': None, 'beats_parent': 0}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}
- system channel: 274 proposals, best 59.0, 94 from the initial marking, max reused prefix 30 firings
- opening archive: 24 retained, best 59.0, worst 90.0
- resource opening families: 16; 66/180 replay groups completed multiple distinct branches; 34 proposals received local decision credit in accepted updates
- evidence: 42 comparisons, 42 won, 0 lost
- record cuts (firings kept before the rewritten action): [(66.0, 0), (65.0, 30), (61.0, 27), (59.0, 28)]

Records:
- round 1: None -> 66.0 (system)
- round 7: 66.0 -> 65.0 (system)
- round 10: 65.0 -> 61.0 (system)
- round 17: 61.0 -> 59.0 (system)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
