"""The evolve monitor follows committed online rounds, including empty rounds.

The legacy dashboard retains its original diagnostics:

1. is the incumbent actually moving, and where did it move?
2. which channel produces the good candidates?
3. did the update have a positive advantage to learn from this round?
4. is the whole-plan sampler improving at all?
5. where do the recombinations cut, and is the archive still diverse?
6. are the slots that were allocated actually producing proposals?

Writing is atomic (temp file + ``os.replace``) so a viewer can poll the path while the
run is writing it.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

FAMILY = {
    "anchor_suffix": "edit",
    "plan_tokens": "plan",
    "segment_choices": "recombine",
    "recombine_random": "recombine(rand)",
    "segment_refs": "compose",
    "reuse_refs": "replay",
    "prefix_rollout": "CPU prefix rollout",
}
COLOR = {"edit": "#1f77b4", "plan": "#9467bd", "recombine": "#2ca02c",
         "recombine(rand)": "#8c564b", "compose": "#ff7f0e", "replay": "#7f7f7f",
         "CPU prefix rollout": "#008580"}


# ----------------------------------------------------------------------- data
def _progress(store) -> dict:
    """Round zero is a starting record. Only verified online draws enter the points."""
    db = store.con
    rows = list(db.execute("""
        with online as (
            select round_id, case when terminal='completed' and exact=1 and replay_ok=1
                and rss_proposed=1 then J end as cost
            from draw where lane='system' and round_id>0
        )
        select r.round_id, r.incumbent_before, r.incumbent_after,
               count(d.round_id), count(d.cost), min(d.cost)
        from round r left join online d on d.round_id=r.round_id
        where r.round_id>0 group by r.round_id order by r.round_id
    """))
    initial = rows[0][1] if rows else db.execute(
        "select min(J) from draw where round_id=0 and replay_ok=1 and exact=1"
    ).fetchone()[0]
    series = [dict(round=r, proposals=n, completed=c, round_best=best, incumbent=after)
              for r, _, after, n, c, best in rows]
    last = rows[-1][0] if rows else 0
    return dict(rounds=[row[0] for row in rows], B0=initial, series=series,
                record=[(r, j) for r, j in db.execute(
                    "select round_id, new_J from record where round_id between 1 and ? "
                    "order by seq", (last,))])


def _rows(store, sql: str, args: tuple = ()) -> list:
    try:
        return list(store.con.execute(sql, args))
    except Exception:                                        # noqa: BLE001
        return []


def collect(store, *, evolve: Optional[bool] = None) -> dict:
    """Everything the figure needs, read from committed rows only."""
    if evolve is None:  # Standalone tools/live_plot.py has no runner.
        evolve = bool(_rows(store, "select 1 from draw where lane='system' "
                                   "or training_protocol='self_distillation' limit 1"))
    if evolve:
        return _progress(store)
    rounds = _rows(store, "select round_id, incumbent_before, incumbent_after, "
                          "metrics_json, update_json from round order by round_id")
    draws = _rows(store, "select round_id, lane, training_protocol, J, parent_j, exact "
                         "from draw where J is not null order by round_id, slot")
    records = _rows(store, "select round_id, new_J from record order by seq")
    cuts = _rows(store, "select round_id, position from draw where lane='recombine' "
                        "and position is not null")
    div = _rows(store, "select round_id, count(distinct actual_json) from draw "
                       "where J is not null group by round_id order by round_id")
    out = {"rounds": [], "incumbent": [], "record": [], "draws": draws,
           "cuts": cuts, "diversity": {int(r): int(n) for r, n in div},
           "best": {}, "positive": {}, "plan": {}, "slots": {}}

    for row in rounds:
        r, before, after, metrics, update = (int(row[0]), row[1], row[2],
                                             json.loads(row[3] or "{}"),
                                             json.loads(row[4] or "{}"))
        out["rounds"].append(r)
        out["incumbent"].append(after)
        out["slots"][r] = {"allocated": {"edit": int(metrics.get("anchor") or 0),
                                         "plan": max(0, int(metrics.get("n_generate") or 0)
                                                     - int(metrics.get("anchor") or 0)),
                                         "recombine": int(metrics.get("n_recombine") or 0),
                                         "compose": int(metrics.get("n_compose") or 0),
                                         "replay": int(metrics.get("n_reuse") or 0)},
                           "updated": bool(update.get("updated")),
                           "reason": update.get("reason") or "",
                           "positives": int(update.get("positives") or 0)}
    for rr, new_J in records:
        out["record"].append((int(rr), float(new_J)))

    for r, lane, proto, J, par, exact in draws:
        r = int(r)
        fam = FAMILY.get(str(proto or ""), FAMILY.get(str(lane or ""), "other"))
        d = out["best"].setdefault(r, {})
        d[fam] = min(d.get(fam, float("inf")), float(J))
        if par is not None and exact:
            pos = out["positive"].setdefault(r, {})
            pos[fam] = pos.get(fam, 0) + (1 if float(J) < float(par) - 1e-9 else 0)
        if fam == "plan":
            p = out["plan"].setdefault(r, [])
            p.append(float(J))
    return out


# --------------------------------------------------------------------- figure
def _panel(fig, idx, title: str):
    from matplotlib.ticker import MaxNLocator

    ax = fig.add_subplot(3, 2, idx)
    ax.set_title(title, fontsize=9, loc="left")
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return ax


@contextmanager
def _atomic_file(path):
    """Each writer gets its own temporary file, even with a concurrent watcher."""
    tmp = NamedTemporaryFile(dir=Path(path).parent, delete=False)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _fmt(value):
    return "n/a" if value is None else f"{value:g}"


def _draw_progress(data, path, net_name):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    series, initial = data["series"], data["B0"]
    latest = series[-1] if series else dict(round=0, incumbent=initial, round_best=None)
    r = latest["round"]
    total = data.get("total_rounds")
    label = f"{r}/{total}" if total else str(r)
    stats = (f"Start  {_fmt(initial)}      Round best  {_fmt(latest['round_best'])}"
             f"      Best so far  {_fmt(latest['incumbent'])}")
    if series:
        stats += f"      Completed  {latest['completed']}/{latest['proposals']}"
    fig = Figure(figsize=(9.6, 4.6), dpi=130)
    fig.text(.09, .91, f"{net_name or 'RSS'}    |    Round {label}",
             size=15, weight="bold", color="#18334c")
    fig.text(.09, .845, stats, size=11, color="#18334c")
    ax = fig.add_axes([.09, .21, .88, .58])
    xs = data["rounds"]
    ax.plot(xs, [s["round_best"] for s in series], "o", color="#176cb1", ms=5,
            label="Round best", zorder=3)
    ax.step([0] + xs, [initial] + [s["incumbent"] for s in series], where="post",
            lw=2, color="#cf382e", label="Best so far")
    if initial is not None:
        ax.plot(0, initial, "D", color="#cf382e", ms=5, label="Start")
    empty = [s["round"] for s in series if not s["completed"]]
    if empty:
        ax.plot(empty, [.025] * len(empty), "x", transform=ax.get_xaxis_transform(),
                color="#596470", ms=5, label="No completion")
    ax.set_xlim(-.35, max(1, r) + .35)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=12, integer=True))
    if latest["incumbent"] is None:
        ax.set_yticks([])
        ax.text(.5, .5, "Awaiting a verified schedule", ha="center", transform=ax.transAxes)
    else:
        ax.margins(y=.12)
    ax.set_xlabel("Round")
    ax.set_ylabel("Makespan")
    ax.grid(alpha=.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=9)
    with _atomic_file(path) as tmp:
        fig.savefig(tmp, format="png")
    return path


def render(data: dict, path: str, *, net_name: str = "", refs: Optional[dict] = None,
           state: Optional[dict] = None) -> str:
    import matplotlib
    matplotlib.use("Agg")
    if "series" in data:
        return _draw_progress(data, path, net_name)
    import matplotlib.pyplot as plt

    refs = refs or {}
    rounds = data["rounds"]
    last = max(rounds, default=0)

    fig = plt.figure(figsize=(13.0, 11.0), dpi=130)
    fig.suptitle(f"{net_name}: self-evolution round {last}"
                 + (f" | {state}" if state else ""), fontsize=11)

    # 1 --- incumbent
    ax = _panel(fig, 1, "1. incumbent makespan (step) vs records")
    ax.step(rounds, [x if x is not None else float("nan") for x in data["incumbent"]],
            where="post", color="#d62728", linewidth=1.6, label="incumbent")
    if data["record"]:
        ax.scatter([r for r, _ in data["record"]], [j for _, j in data["record"]],
                   s=26, zorder=5, color="#d62728", label="new record")
        for r, j in data["record"]:
            ax.annotate(f"{j:g}", (r, j), textcoords="offset points", xytext=(4, 6),
                        fontsize=7)
    for name, value in refs.items():
        ax.axhline(value, linestyle=":", linewidth=0.9, color="#555555")
        ax.annotate(f"{name} {value:g}", xy=(0.99, value),
                    xycoords=("axes fraction", "data"), ha="right", va="bottom",
                    fontsize=6, color="#555555")
    ax.set_yscale("log")
    ax.set_xlabel("round", fontsize=8)
    ax.legend(fontsize=7, loc="upper right")

    # 2 --- per-channel best
    ax = _panel(fig, 2, "2. best proposal per round, by channel")
    fams = ("edit", "plan", "recombine", "compose", "replay", "CPU prefix rollout")
    for fam in fams:
        xs = [r for r in data["rounds"] if fam in data["best"].get(r, {})]
        ys = [data["best"][r][fam] for r in xs]
        if xs:
            ax.plot(xs, ys, marker=".", markersize=3, linewidth=1.0,
                    color=COLOR.get(fam), label=fam)
    for name, value in refs.items():
        ax.axhline(value, linestyle=":", linewidth=0.8, color="#555555")
    ax.set_yscale("log")
    ax.set_xlabel("round", fontsize=8)
    ax.legend(fontsize=6, ncol=3)

    # 3 --- positive-advantage samples
    ax = _panel(fig, 3, "3. samples that beat their parent (stacked) / did the update run")
    bottoms = [0] * len(data["rounds"])
    for fam in fams:
        ys = [data["positive"].get(r, {}).get(fam, 0) for r in data["rounds"]]
        if any(ys):
            ax.bar(data["rounds"], ys, bottom=bottoms, width=0.8,
                   color=COLOR.get(fam), label=fam)
            bottoms = [a + b for a, b in zip(bottoms, ys)]
    upd = [r for r in data["rounds"] if data["slots"].get(r, {}).get("updated")]
    if upd:
        ax.scatter(upd, [max(bottoms) * 1.02 + 0.3] * len(upd), marker="v", s=22,
                   color="#111111", label="one gradient step")
    ax.axhline(8, linestyle="--", linewidth=0.9, color="#d62728")
    ax.annotate("acceptance: >= 8", xy=(0.99, 8), xycoords=("axes fraction", "data"),
                ha="right", va="bottom", fontsize=6, color="#d62728")
    ax.set_xlabel("round", fontsize=8)
    ax.legend(fontsize=6)

    # 4 --- whole-plan quality
    ax = _panel(fig, 4, "4. whole-plan sampler: best and median per round")
    xs = [r for r in data["rounds"] if data["plan"].get(r)]
    best = [min(data["plan"][r]) for r in xs]
    med = [sorted(data["plan"][r])[len(data["plan"][r]) // 2] for r in xs]
    if xs:
        ax.plot(xs, best, marker=".", markersize=3, color="#9467bd", label="best")
        ax.plot(xs, med, marker=".", markersize=3, color="#c5b0d5", label="median")
    ax.axhline(2000, linestyle="--", linewidth=0.9, color="#d62728")
    ax.annotate("acceptance: median < 2000", xy=(0.99, 2000),
                xycoords=("axes fraction", "data"), ha="right", va="bottom",
                fontsize=6, color="#d62728")
    ax.set_yscale("log")
    ax.set_xlabel("round", fontsize=8)
    ax.legend(fontsize=7)

    # 5 --- recombination cut depth + diversity
    ax = _panel(fig, 5, "5. recombination cut depth (hist.) and archive diversity")
    if data["cuts"]:
        ax.hist([int(p) for _, p in data["cuts"]], bins=24, color="#2ca02c", alpha=0.75,
                label="cut step")
    ax.set_xlabel("cut step", fontsize=8)
    ax2 = ax.twinx()
    xs = sorted(data["diversity"])
    ax2.plot(xs, [data["diversity"][r] for r in xs], color="#444444", linewidth=1.0,
             label="distinct orders / round")
    ax2.tick_params(labelsize=7)
    ax2.set_ylabel("distinct orders", fontsize=7)
    ax.legend(fontsize=7, loc="upper left")

    # 6 --- allocated vs produced
    ax = _panel(fig, 6, "6. slots allocated (bar) vs proposals produced (dot)")
    width = 0.27
    for k, fam in enumerate(("edit", "recombine", "plan")):
        xs = data["rounds"]
        alloc = [data["slots"].get(r, {}).get("allocated", {}).get(fam, 0) for r in xs]
        if not any(alloc):
            continue
        ax.bar([r + (k - 1) * width for r in xs], alloc, width=0.25,
               color=COLOR.get(fam), alpha=0.55, label=f"{fam} allocated")
        prod = [sum(1 for rr, _l, proto, *_ in data["draws"]
                    if int(rr) == r and FAMILY.get(str(proto or ""), "") == fam)
                for r in xs]
        ax.scatter([r + (k - 1) * width for r in xs], prod, s=8,
                   color=COLOR.get(fam))
    ax.set_xlabel("round", fontsize=8)
    ax.legend(fontsize=6)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    try:
        with _atomic_file(path) as tmp:
            fig.savefig(tmp, format="png")
    finally:
        plt.close(fig)
    return path


_PAGE = b"""<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RSS live makespan</title>
<img id="plot" alt="RSS live makespan" style="display:block;width:min(100%,1248px);margin:auto"
     src="live.png">
<script>setInterval(() => {
  document.getElementById("plot").src = "live.png?t=" + Date.now();
}, 5000);</script>"""


def write_live(runner, *, name: str = "live.png") -> str:
    """Publish the image before advancing the JSON round counter."""
    out = Path(runner.cfg.out_dir)
    path = str(out / name)
    evolve = getattr(runner.cfg, "search_policy", "") == "evolve"
    data = collect(runner.store, evolve=evolve)
    incumbent = runner.ledger.best_J
    snapshot = dict(rounds=data["rounds"][-1] if data["rounds"] else 0,
                    rss_best=runner.ledger.rss_best_J, incumbent=incumbent,
                    records=data["record"])
    if evolve:
        data["total_rounds"] = runner.cfg.rounds
        snapshot.update(B0=data["B0"], total_rounds=runner.cfg.rounds, series=data["series"],
                        round_best=data["series"][-1]["round_best"] if data["series"] else None)
    render(data, path, net_name=getattr(runner.net, "name", ""),
           state="" if incumbent is None else f"RSS incumbent {incumbent:g}")
    if name == "live.png" and not (out / "live.html").exists():
        with _atomic_file(out / "live.html") as tmp:
            tmp.write(_PAGE)
    with _atomic_file(out / "live.json") as tmp:
        tmp.write(json.dumps(snapshot, allow_nan=False).encode("utf-8"))
    return path


def refresh_live(runner, r: int) -> None:
    """A plotting error must be visible without interrupting the optimizer."""
    try:
        path = write_live(runner)
        print(f"[plot] {path} (r{r}, best={_fmt(runner.ledger.best_J)})", flush=True)
    except Exception as exc:
        print(f"[plot] failed at r{r}: {exc!r}", flush=True)
