# Huang 4444 / evolve with decision waves (edf1830)

- rounds: **48**, gradient steps: **48**
- incumbent path: 1745, 1801, 1847, 1903, 1974, 2031, 2184, 2207, 2310, 2351, 2442, 2652
- positive-advantage samples: 54 total, median 1.0 per round
- whole-plan: {'n': 0, 'best': None, 'median': None}
- anchored edits: {'n': 0, 'best': None, 'beats_parent': 0}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}
- system channel: 768 proposals, best 1745.0, 392 from the initial marking, max reused prefix 47 firings
- opening archive: 24 retained, best 1745.0, worst 2177.0
- resource opening families: 24; 188/188 replay groups completed multiple distinct branches; 82 proposals received local decision credit in accepted updates
- evidence: 1326 comparisons, 605 won, 655 lost
- record cuts (firings kept before the rewritten action): [(3132.0, 0), (2765.0, 0), (2714.0, 0), (2692.0, 0), (2652.0, 0), (2442.0, 0), (2432.0, 0), (2351.0, 24), (2310.0, 2), (2207.0, 24), (2184.0, 6), (2181.0, 0), (2031.0, 8), (1974.0, 24), (1903.0, 12), (1847.0, 24), (1801.0, 13), (1745.0, 13)]

Records:
- round 1: None -> 3132.0 (system)
- round 1: 3132.0 -> 2765.0 (system)
- round 1: 2765.0 -> 2714.0 (system)
- round 1: 2714.0 -> 2692.0 (system)
- round 1: 2692.0 -> 2652.0 (system)
- round 2: 2652.0 -> 2442.0 (system)
- round 4: 2442.0 -> 2432.0 (system)
- round 4: 2432.0 -> 2351.0 (system)
- round 5: 2351.0 -> 2310.0 (system)
- round 6: 2310.0 -> 2207.0 (system)
- round 8: 2207.0 -> 2184.0 (system)
- round 9: 2184.0 -> 2181.0 (system)
- round 9: 2181.0 -> 2031.0 (system)
- round 12: 2031.0 -> 1974.0 (system)
- round 14: 1974.0 -> 1903.0 (system)
- round 15: 1903.0 -> 1847.0 (system)
- round 18: 1847.0 -> 1801.0 (system)
- round 20: 1801.0 -> 1745.0 (system)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
