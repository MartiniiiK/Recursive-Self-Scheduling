# Huang 4444 / own-fork, update-every 1 (ab4545f)

- rounds: **48**, gradient steps: **47**
- incumbent path: 2435, 2441, 2446, 2467, 2605, 2806, 2831, 2939, 2964, 3123, 3222, 3237, 3423, 3594, 3803
- positive-advantage samples: 81 total, median 1.0 per round
- whole-plan: {'n': 204, 'best': 3299.0, 'median': 3803.0}
- anchored edits: {'n': 564, 'best': 2435.0, 'beats_parent': 81}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}

Records:
- round 1: None -> 3872.0 (generate)
- round 1: 3872.0 -> 3803.0 (generate)
- round 2: 3803.0 -> 3749.0 (open)
- round 2: 3749.0 -> 3737.0 (generate)
- round 2: 3737.0 -> 3725.0 (generate)
- round 2: 3725.0 -> 3594.0 (generate)
- round 3: 3594.0 -> 3423.0 (generate)
- round 5: 3423.0 -> 3237.0 (guided)
- round 6: 3237.0 -> 3222.0 (generate)
- round 7: 3222.0 -> 3123.0 (generate)
- round 8: 3123.0 -> 2970.0 (fork_guided)
- round 8: 2970.0 -> 2964.0 (fork_open)
- round 11: 2964.0 -> 2939.0 (fork_guided)
- round 12: 2939.0 -> 2857.0 (guided)
- round 12: 2857.0 -> 2831.0 (fork_guided)
- round 15: 2831.0 -> 2806.0 (generate)
- round 16: 2806.0 -> 2786.0 (generate)
- round 16: 2786.0 -> 2698.0 (fork_guided)
- round 16: 2698.0 -> 2605.0 (fork_open)
- round 19: 2605.0 -> 2467.0 (guided)
- round 36: 2467.0 -> 2446.0 (generate)
- round 47: 2446.0 -> 2441.0 (fork_open)
- round 48: 2441.0 -> 2435.0 (generate)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
