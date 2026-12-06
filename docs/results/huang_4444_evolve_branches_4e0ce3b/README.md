# Huang 4444 / evolve with same-state branch replay (4e0ce3b)

- rounds: **48**, gradient steps: **48**
- incumbent path: 1726, 1804, 1806, 1819, 1932, 1980, 2060, 2095, 2196, 2249, 2423, 2443, 2539, 2626, 2632, 2895
- positive-advantage samples: 64 total, median 1.0 per round
- whole-plan: {'n': 0, 'best': None, 'median': None}
- anchored edits: {'n': 0, 'best': None, 'beats_parent': 0}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}
- system channel: 768 proposals, best 1726.0, 392 from the initial marking, max reused prefix 51 firings
- opening archive: 24 retained, best 1726.0, worst 2443.0
- resource opening families: 24; 141/141 replay groups completed multiple distinct branches; 116 proposals received local decision credit in accepted updates
- evidence: 1567 comparisons, 711 won, 805 lost
- record cuts (firings kept before the rewritten action): [(3295.0, 0), (3059.0, 0), (2895.0, 0), (2632.0, 16), (2626.0, 20), (2539.0, 0), (2443.0, 24), (2423.0, 16), (2249.0, 20), (2196.0, 43), (2160.0, 47), (2095.0, 14), (2060.0, 18), (1980.0, 15), (1932.0, 25), (1819.0, 0), (1806.0, 0), (1804.0, 27), (1726.0, 32)]

Records:
- round 1: None -> 3295.0 (system)
- round 1: 3295.0 -> 3059.0 (system)
- round 1: 3059.0 -> 2895.0 (system)
- round 2: 2895.0 -> 2632.0 (system)
- round 3: 2632.0 -> 2626.0 (system)
- round 6: 2626.0 -> 2539.0 (system)
- round 7: 2539.0 -> 2443.0 (system)
- round 11: 2443.0 -> 2423.0 (system)
- round 12: 2423.0 -> 2249.0 (system)
- round 13: 2249.0 -> 2196.0 (system)
- round 21: 2196.0 -> 2160.0 (system)
- round 21: 2160.0 -> 2095.0 (system)
- round 25: 2095.0 -> 2060.0 (system)
- round 28: 2060.0 -> 1980.0 (system)
- round 29: 1980.0 -> 1932.0 (system)
- round 30: 1932.0 -> 1819.0 (system)
- round 33: 1819.0 -> 1806.0 (system)
- round 36: 1806.0 -> 1804.0 (system)
- round 44: 1804.0 -> 1726.0 (system)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
