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
