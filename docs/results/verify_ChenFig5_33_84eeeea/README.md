# RSS on ChenFig5_33 (84eeeea): the agent chooses replay cases and start states

- rounds: **48**, gradient steps: **43**
- incumbent path: 58, 65, 66, 72
- positive-advantage samples: 30 total, median 0.0 per round
- whole-plan: {'n': 0, 'best': None, 'median': None}
- anchored edits: {'n': 0, 'best': None, 'beats_parent': 0}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}
- system channel: 408 proposals, best 58.0, 80 from the initial marking, max reused prefix 34 firings
- opening archive: 24 retained, best 58.0, worst 99.0
- resource opening families: 20; 55/265 replay groups completed multiple distinct branches; 226 proposals received local decision credit in accepted updates
- evidence: 32 comparisons, 32 won, 0 lost
- record cuts (firings kept before the rewritten action): [(72.0, 0), (66.0, 0), (65.0, 30), (58.0, 17)]

Records:
- round 3: None -> 72.0 (system)
- round 8: 72.0 -> 66.0 (system)
- round 11: 66.0 -> 65.0 (system)
- round 13: 65.0 -> 58.0 (system)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
