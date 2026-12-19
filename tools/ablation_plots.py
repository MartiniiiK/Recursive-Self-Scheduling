"""Read the audited CSVs. Use common scales across arms on each instance."""
from collections import defaultdict
import csv
from pathlib import Path

from rss.evolve.ablations import ARMS

NAMES = dict(rss="RSS", no_sd="w/o Self-Distillation", no_replay="w/o Experience Replay",
             no_online="w/o Online Learning", trajectory="w/o Turn-wise Advantage", grpo="w/ GRPO")


def plot_runs(out):
    out = Path(out)
    groups = defaultdict(lambda: defaultdict(list))
    samples = defaultdict(list)
    for prefix in ("round", "proposal"):
        with (out / f"{prefix}_statistics.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pair, arm = (row["instance"], row["seed"]), row["arm"]
                if prefix == "round":
                    groups[pair][arm].append(row)
                elif row["J"]:
                    samples[pair, arm].append((int(row["round"]), float(row["J"])))
    dest = out / "figures"
    dest.mkdir(exist_ok=True)
    for pair, rows in groups.items():
        name, seed = pair
        if Path(name).name != name or not str(seed).isdigit():
            raise ValueError("invalid figure output name")
        _plot(name, seed, rows, {a: samples[pair, a] for a in rows}, dest/f"{name}_s{seed}")


def _plot(name, seed, rows, samples, path):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    arms = [a for a in ARMS if a in rows]
    n = len(rows[arms[0]])
    height = 1.55*len(arms) + 1.9
    fig = Figure(figsize=(14.0, height), facecolor="white")
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(len(arms), 3, width_ratios=[3.5, 5.4, 2.8], wspace=.19, hspace=.21,
                            left=.17, right=.98, top=1-1.08/height, bottom=.76/height)
    fig.text(.02, 1-.28/height, f"{name}    /    Seed {seed}", weight="bold", fontsize=15, color="#162f44")
    bounds = [float(x[key]) for run in rows.values() for x in run
              for key in ("B0", "incumbent") if x[key]]
    costs = [j for batch in samples.values() for _, j in batch] or [0]
    lo, hi = min(costs)-.5, max(costs)+.5
    bins = np.linspace(lo, hi, min(36, max(1, int(hi-lo))) + 1)
    xbins = np.arange(n+1)+.5
    heat = {a: np.histogram2d([r for r, _ in samples[a]], [j for _, j in samples[a]],
                              bins=(xbins, bins))[0].T for a in arms}
    vmax = max(1, max(h.max() for h in heat.values()))
    spans = list(range(0, n, 16))
    colors = ("#188775", "#e6a44b", "#b8c4d1", "#b54954")
    for i, arm in enumerate(arms):
        run = rows[arm]
        step, dist, bars = [fig.add_subplot(grid[i, j]) for j in range(3)]
        for ax in (step, dist, bars):
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#ccd4dd")
            ax.tick_params(labelsize=8, length=2, color="#a5b0c0", labelbottom=i == len(arms)-1)
            ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        if not i:
            for ax, title in zip((step, dist, bars), ("Delivered makespan", "Completed proposals",
                                                      "Outcomes by stage")):
                ax.set_title(title, loc="left", weight="bold", fontsize=11, color="#162f44", pad=9)
        label = NAMES[arm].replace("Experience Replay", "Experience\nReplay").replace("Turn-wise ", "Turn-wise\n")
        step.text(.012, step.get_position().y0+step.get_position().height/2, label,
                  transform=fig.transFigure, va="center", fontsize=10, weight="bold" if arm=="rss" else "normal")
        values = [float(v) if v else np.nan for v in [run[0]["B0"]]+[r["incumbent"] for r in run]]
        step.step(range(n+1), values, where="post", color="#344968", lw=1.6)
        for k, r in enumerate(run, 1):
            if r["improved"] == "True":
                fresh = r["best_source"] == "fresh"
                step.scatter(k, values[k], s=27, marker="o" if fresh else "D", zorder=3,
                             color="#188775" if fresh else "#7953ae", edgecolor="white", linewidth=.4)
        step.set_xlim(-.5, n+.6)
        if bounds:
            pad = max(.8, .09*(max(bounds)-min(bounds)))
            step.set_ylim(min(bounds)-pad, max(bounds)+pad)
        step.grid(axis="y", color="#e3e8ee", lw=.6)
        im = dist.pcolormesh(xbins, bins, heat[arm], cmap="Blues", vmin=0, vmax=vmax)
        dist.plot(range(1, n+1), [float(r["median"]) if r["median"] else np.nan for r in run],
                  lw=.9, ms=1.8, marker=".", color="#ad442a")
        ticks = [1]+list(range(16, n+1, 16)) if n >= 16 else list(range(1, n+1))
        step.set_xticks([0]+ticks[1:])
        dist.set_xticks(ticks)
        for j, first in enumerate(spans):
            batch = run[first:first+16]
            comp, dead, other, fault, total = [sum(int(s[k]) for s in batch) for k in
                                                ("completed","deadlocks","incomplete","technical_errors","proposals")]
            base = 0
            for v, color in zip((comp, dead, other-fault, fault), colors):
                bars.bar(j, v/total, width=.8, bottom=base, color=color)
                base += v/total
        bars.set_xticks(range(len(spans)), [f"{r+1}–{min(n,r+16)}" for r in spans])
        bars.set_ylim(0, 1)
        bars.set_yticks([0,.5,1], ["0%", "50%", "100%"])
    for ax in (step, dist, bars):
        ax.set_xlabel("Round", fontsize=9)
    fig.legend([Line2D([], [], color=c, ls=ls, marker=m) for c,ls,m in
                (("#188775","", "o"), ("#7953ae","", "D"), ("#ad442a","-", ""))]
               + [Patch(color=c) for c in colors],
               ["Fresh record","Replay record","Median","Completed","Deadlock","Other incomplete","Technical fault"],
               loc="upper right", bbox_to_anchor=(.987, 1-.37/height), frameon=False, ncol=7, fontsize=8)
    bar = fig.colorbar(im, cax=fig.add_axes([.025, 1-.64/height, .105, .075/height]),
                       orientation="horizontal", ticks=[0, vmax])
    bar.ax.tick_params(labelsize=7, length=2)
    bar.outline.set_visible(False)
    fig.text(.14, 1-.64/height, "proposals per bin", fontsize=8)
    fig.savefig(path.with_suffix(".png"), dpi=160)
    fig.savefig(path.with_suffix(".pdf"))
    fig.clear()
