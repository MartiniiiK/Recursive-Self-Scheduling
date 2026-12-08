# RSS on ChenFig5_33 (cdeb393): anchored fresh credit and localized replay regressions

- rounds: **48**, gradient steps: **47**
- incumbent path: 60, 61, 65, 66
- positive-advantage samples: 44 total, median 1.0 per round
- whole-plan: {'n': 0, 'best': None, 'median': None}
- anchored edits: {'n': 0, 'best': None, 'beats_parent': 0}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}
- system channel: 534 proposals, best 60.0, 267 from the initial marking, max reused prefix 31 firings
- opening archive: 24 retained, best 60.0, worst 99.0
- resource opening families: 24; 114/185 replay groups completed multiple distinct branches; 195 proposals received local decision credit in accepted updates
- evidence: 58 comparisons, 58 won, 0 lost
- record cuts (firings kept before the rewritten action): [(66.0, 0), (65.0, 31), (62.0, 31), (61.0, 31), (60.0, 18)]

Records:
- round 1: None -> 66.0 (system)
- round 10: 66.0 -> 65.0 (system)
- round 11: 65.0 -> 62.0 (system)
- round 11: 62.0 -> 61.0 (system)
- round 31: 61.0 -> 60.0 (system)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
