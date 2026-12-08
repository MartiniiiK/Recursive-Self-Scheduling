# Huang 4444 / role-conditioned dispatch (3c1cc7b)

- rounds: **48**, gradient steps: **48**
- incumbent path: 1735, 1793, 2002, 2118, 2186, 2192, 2317, 2475, 2558
- positive-advantage samples: 60 total, median 1.0 per round
- whole-plan: {'n': 0, 'best': None, 'median': None}
- anchored edits: {'n': 0, 'best': None, 'beats_parent': 0}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}
- system channel: 768 proposals, best 1735.0, 434 from the initial marking, max reused prefix 100 firings
- opening archive: 24 retained, best 1735.0, worst 2329.0
- resource opening families: 24; 167/167 replay groups completed multiple distinct branches; 67 proposals received local decision credit in accepted updates
- evidence: 66 comparisons, 66 won, 0 lost
- record cuts (firings kept before the rewritten action): [(2798.0, 0), (2706.0, 0), (2670.0, 0), (2558.0, 0), (2475.0, 0), (2357.0, 0), (2317.0, 6), (2315.0, 5), (2192.0, 5), (2186.0, 100), (2118.0, 47), (2012.0, 82), (2002.0, 82), (1793.0, 58), (1735.0, 96)]

Records:
- round 1: None -> 2798.0 (system)
- round 1: 2798.0 -> 2706.0 (system)
- round 1: 2706.0 -> 2670.0 (system)
- round 1: 2670.0 -> 2558.0 (system)
- round 2: 2558.0 -> 2475.0 (system)
- round 4: 2475.0 -> 2357.0 (system)
- round 4: 2357.0 -> 2317.0 (system)
- round 8: 2317.0 -> 2315.0 (system)
- round 8: 2315.0 -> 2192.0 (system)
- round 9: 2192.0 -> 2186.0 (system)
- round 10: 2186.0 -> 2118.0 (system)
- round 11: 2118.0 -> 2012.0 (system)
- round 11: 2012.0 -> 2002.0 (system)
- round 18: 2002.0 -> 1793.0 (system)
- round 19: 1793.0 -> 1735.0 (system)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
