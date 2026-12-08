"""Causal training and evaluation references derived from verified fresh draws."""
from bisect import insort
from itertools import groupby
from statistics import median


def _threshold(batch, history, round_bests):
    if not batch:
        return None
    insort(round_bests, min(batch))
    for cost in batch:
        insort(history, cost)
    if len(round_bests) < 2:
        return None
    # Empirical lower quartile, attainable in at least two distinct rounds.
    return max(history[(len(history) - 1) // 4], round_bests[1])


def fresh_references(con, before):
    rows = con.execute(
        """select round_id, J, json_extract(anchor_json,'$.system.portfolio')
        from draw where round_id>0 and round_id<? and lane='system'
        and training_protocol='system_tokens' and rss_proposed=1 and exact=1 and replay_ok=1
        and terminal='completed' and J is not null and moved=0 and inserted=0 and plan_json=actual_json
        and json_extract(anchor_json,'$.system.root')=1 order by round_id,slot""", (before,))
    costs, round_bests = [], []
    open_costs, open_bests = [], []
    training = evaluation = calibrated = None
    for rr, group in groupby(rows, key=lambda row: row[0]):
        batch = list(group)
        threshold = _threshold([cost for _, cost, _ in batch], costs, round_bests)
        if threshold is not None:
            training = threshold if training is None else min(training, threshold)
        if evaluation is None:
            evaluation = _threshold([cost for _, cost, mode in batch if mode == "open"],
                                    open_costs, open_bests)
            if evaluation is not None:
                calibrated = rr
    return dict(training=training, evaluation=evaluation, calibrated_through=calibrated)


def open_quality(rows, references):
    costs = [r["J"] for r in rows if r.get("exact") and r.get("replay_ok")
             and r.get("rss_proposed") and r.get("J") is not None]
    n = len(rows)
    threshold = references["evaluation"]
    hits = None if threshold is None else sum(j <= threshold for j in costs)
    return dict(**references, proposals=n, completed=len(costs), hits=hits,
                completion_rate=len(costs)/n if n else None,
                hit_rate=hits/n if n and hits is not None else None,
                median=median(costs) if costs else None)
