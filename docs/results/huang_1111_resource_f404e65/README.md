# Huang 1111 / verified resource advice + splice replay (f404e65)

- rounds: **48**, gradient steps: **48**
- incumbent path: 412, 419, 438, 469, 480, 482, 495
- positive-advantage samples: 38 total, median 0.0 per round
- whole-plan: {'n': 0, 'best': None, 'median': None}
- anchored edits: {'n': 0, 'best': None, 'beats_parent': 0}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}
- system channel: 768 proposals, best 412.0, 412 from the initial marking, max reused prefix 22 firings
- opening archive: 24 retained, best 412.0, worst 610.0
- resource opening families: 24; 178/178 replay groups completed multiple distinct branches; 47 proposals received local decision credit in accepted updates
- evidence: 2116 comparisons, 836 won, 1099 lost
- record cuts (firings kept before the rewritten action): [(675.0, 0), (636.0, 0), (598.0, 0), (495.0, 0), (482.0, 0), (480.0, 8), (469.0, 8), (438.0, 6), (419.0, 19), (412.0, 17)]

Records:
- round 1: None -> 675.0 (system)
- round 1: 675.0 -> 636.0 (system)
- round 1: 636.0 -> 598.0 (system)
- round 1: 598.0 -> 495.0 (system)
- round 5: 495.0 -> 482.0 (system)
- round 8: 482.0 -> 480.0 (system)
- round 9: 480.0 -> 469.0 (system)
- round 12: 469.0 -> 438.0 (system)
- round 15: 438.0 -> 419.0 (system)
- round 22: 419.0 -> 412.0 (system)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
