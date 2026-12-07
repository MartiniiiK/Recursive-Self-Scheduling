# Huang 1111 / role-conditioned dispatch (3c1cc7b)

- rounds: **48**, gradient steps: **47**
- incumbent path: 351, 406, 412, 426, 432, 434, 442, 449, 475
- positive-advantage samples: 52 total, median 1.0 per round
- whole-plan: {'n': 0, 'best': None, 'median': None}
- anchored edits: {'n': 0, 'best': None, 'beats_parent': 0}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}
- system channel: 768 proposals, best 351.0, 418 from the initial marking, max reused prefix 22 firings
- opening archive: 24 retained, best 351.0, worst 559.0
- resource opening families: 24; 175/175 replay groups completed multiple distinct branches; 64 proposals received local decision credit in accepted updates
- evidence: 55 comparisons, 55 won, 0 lost
- record cuts (firings kept before the rewritten action): [(675.0, 0), (636.0, 0), (511.0, 0), (475.0, 0), (449.0, 22), (442.0, 5), (434.0, 5), (432.0, 21), (426.0, 0), (412.0, 8), (406.0, 8), (351.0, 2)]

Records:
- round 1: None -> 675.0 (system)
- round 1: 675.0 -> 636.0 (system)
- round 1: 636.0 -> 511.0 (system)
- round 1: 511.0 -> 475.0 (system)
- round 8: 475.0 -> 449.0 (system)
- round 9: 449.0 -> 442.0 (system)
- round 13: 442.0 -> 434.0 (system)
- round 15: 434.0 -> 432.0 (system)
- round 16: 432.0 -> 426.0 (system)
- round 26: 426.0 -> 412.0 (system)
- round 29: 412.0 -> 406.0 (system)
- round 38: 406.0 -> 351.0 (system)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
