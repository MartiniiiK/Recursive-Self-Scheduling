# Huang 4444 / search-policy dispatch (d92929a)

- rounds: **48**, gradient steps: **48**
- incumbent path: 2512, 2581, 2610, 2616, 2715, 2738, 2741, 2761, 2787, 2813, 2868, 2873, 3007, 3036, 3119, 3184, 3254, 3326, 3456, 3623, 3803
- positive-advantage samples: 92 total, median 1.0 per round
- whole-plan: {'n': 204, 'best': 3551.0, 'median': 3803.0}
- anchored edits: {'n': 564, 'best': 2512.0, 'beats_parent': 92}
- recombination: {'n': 0, 'best': None, 'beats_sources': 0}

Records:
- round 1: None -> 3872.0 (generate)
- round 1: 3872.0 -> 3803.0 (generate)
- round 2: 3803.0 -> 3623.0 (dispatch)
- round 3: 3623.0 -> 3619.0 (dispatch)
- round 3: 3619.0 -> 3456.0 (dispatch)
- round 4: 3456.0 -> 3413.0 (dispatch)
- round 4: 3413.0 -> 3326.0 (dispatch)
- round 7: 3326.0 -> 3269.0 (dispatch)
- round 7: 3269.0 -> 3254.0 (dispatch)
- round 8: 3254.0 -> 3184.0 (dispatch)
- round 9: 3184.0 -> 3119.0 (dispatch)
- round 10: 3119.0 -> 3041.0 (dispatch)
- round 10: 3041.0 -> 3036.0 (dispatch)
- round 11: 3036.0 -> 3007.0 (dispatch)
- round 13: 3007.0 -> 2873.0 (dispatch)
- round 14: 2873.0 -> 2868.0 (dispatch)
- round 15: 2868.0 -> 2813.0 (dispatch)
- round 16: 2813.0 -> 2787.0 (dispatch)
- round 19: 2787.0 -> 2761.0 (dispatch)
- round 20: 2761.0 -> 2741.0 (dispatch)
- round 21: 2741.0 -> 2738.0 (dispatch)
- round 22: 2738.0 -> 2715.0 (dispatch)
- round 24: 2715.0 -> 2616.0 (dispatch)
- round 36: 2616.0 -> 2610.0 (dispatch)
- round 37: 2610.0 -> 2581.0 (dispatch)
- round 39: 2581.0 -> 2512.0 (dispatch)

`rounds.csv` is the per-round table; `report.md` is the run's own report; `live.png` is the figure as it stood at the last round.
