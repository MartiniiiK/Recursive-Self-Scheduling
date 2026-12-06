# Huang 4444 / own-fork, update-every 0 (ab4545f)

- rounds: **48**, gradient steps: **0**
- incumbent path: 2725, 2804, 2825, 2871, 2896, 3138, 3148, 3298, 3354, 3460, 3614, 3803
- positive-advantage samples: 0 total, median 0.0 per round
- whole-plan: {'n': 204, 'best': 3618.0, 'median': 3882.0}
- anchored edits: {'n': 564, 'best': 2725.0, 'beats_parent': 75}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}

Records:
- round 1: None -> 3872.0 (generate)
- round 1: 3872.0 -> 3803.0 (generate)
- round 2: 3803.0 -> 3787.0 (guided)
- round 2: 3787.0 -> 3749.0 (open)
- round 2: 3749.0 -> 3709.0 (generate)
- round 2: 3709.0 -> 3614.0 (fork_guided)
- round 3: 3614.0 -> 3460.0 (generate)
- round 4: 3460.0 -> 3354.0 (open)
- round 7: 3354.0 -> 3298.0 (generate)
- round 8: 3298.0 -> 3292.0 (generate)
- round 8: 3292.0 -> 3148.0 (fork_open)
- round 10: 3148.0 -> 3146.0 (generate)
- round 10: 3146.0 -> 3138.0 (fork_open)
- round 11: 3138.0 -> 2896.0 (fork_guided)
- round 24: 2896.0 -> 2871.0 (generate)
- round 29: 2871.0 -> 2825.0 (fork_open)
- round 31: 2825.0 -> 2804.0 (generate)
- round 45: 2804.0 -> 2725.0 (generate)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
