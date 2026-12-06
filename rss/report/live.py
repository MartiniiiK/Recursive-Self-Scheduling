"""Live run figure: rewritten after every round, never only at the end.

The point is to watch the *mechanism* while it runs, not to look at a pretty picture
afterwards.  Each panel answers one question the last 48-round post-mortem had to be
answered with SQL:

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
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

#: Reference makespans this project compares against.  Drawn as thin lines so the
#: distance to "better than DQN" is visible at every round, not only in the final table.
REFERENCE = {"LPT": 1325.0, "DQN": 1195.0, "lower bound": 692.0}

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
def _rows(store, sql: str, args: tuple = ()) -> list:
    try:
        return list(store.con.execute(sql, args))
    except Exception:                                        # noqa: BLE001
        return []


def collect(store) -> dict:
    """Everything the figure needs, read from committed rows only."""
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
    ax = fig.add_subplot(3, 2, idx)
    ax.set_title(title, fontsize=9, loc="left")
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return ax


def render(data: dict, path: str, *, net_name: str = "", refs: Optional[dict] = None,
           state: Optional[dict] = None) -> str:
    refs = dict(REFERENCE if refs is None else refs)
    rounds = data["rounds"] or [0]
    last = max(rounds)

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
    tmp = f"{path}.tmp"
    fig.savefig(tmp, format="png")
    plt.close(fig)
    os.replace(tmp, path)
    return path


def write_live(runner, *, name: str = "live.png") -> str:
    """Rewrite the run's live figure from its own committed rows.  Never raises."""
    try:
        out = str(getattr(runner.cfg, "out_dir", "."))
        path = os.path.join(out, name)
        data = collect(runner.store)
        best = runner.ledger.rss_best_J
        incumbent = runner.ledger.best_J
        state = "" if incumbent is None else f"RSS incumbent {float(incumbent):g}"
        render(data, path, net_name=getattr(runner.net, "name", ""),
               state=state)
        with open(os.path.join(out, "live.json"), "w") as f:
            json.dump({"rounds": data["rounds"][-1] if data["rounds"] else 0,
                       "rss_best": best,
                       "incumbent": incumbent,
                       "records": data["record"]}, f, default=str)
        return path
    except Exception:                                        # noqa: BLE001
        return ""
