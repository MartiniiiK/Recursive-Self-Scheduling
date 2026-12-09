"""Plot trailing-window production throughput from actual completed-job events."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


STYLES = {
    "rss": ("RSS", "#004D90", "o"), "rss-pilot": ("RSS pilot", "#004D90", "o"),
    "fifo": ("FIFO", "#777777", "x"), "spt": ("SPT", "#D55E00", "s"),
    "lpt": ("LPT", "#8656A1", "D"), "dan": ("DAN", "#449DCA", "^"),
    "iddqn": ("IDDQN", "#CC79A7", "v"), "ppo-oc": ("PPO-OC", "#009E73", "P"),
    "hmpsac": ("HMPSAC", "#D89100", "h"), "race": ("RACE-Sched", "#324768", "<"),
}


def rolling(times, end, window):
    times = np.sort(np.asarray(times, dtype=float))
    # Exact change points for (t-W, t], including simultaneous completions.
    x = np.unique(np.r_[0., times, times + window, end])
    x = x[x <= end]
    counts = np.searchsorted(times, x, side="right") - np.searchsorted(times, x-window, side="right")
    return x, counts / window


def first_dip(x, y, event, left, right):
    """Compare post-event throughput with its left limit at the event."""
    reference = y[np.searchsorted(x, event, side="left") - 1]
    changes = np.unique(np.r_[event, x[(x >= event) & (x <= right)]])
    rates = y[np.searchsorted(x, changes, side="right") - 1]
    below = np.flatnonzero(rates < reference)
    drop = recovery = None
    if reference == 0:
        status = "Zero pre-event rate"
    elif not len(below):
        status = "At or above reference"
    else:
        drop = changes[below[0]]
        returned = changes[(changes > drop) & (rates >= reference)]
        recovery = returned[0] if len(returned) else None
        status = (f"{drop:g}–{recovery:g}  ({recovery-drop:g} units)"
                  if recovery is not None else f"Below from {drop:g}")
    return dict(reference=reference, drop=drop, recovery=recovery,
                duration=None if recovery is None else recovery-drop,
                view_start=left, observed_until=right, status=status)


def draw(runs, window, out, full, interval=5):
    event = runs[0]["event"]["time"]
    end = max(r["last_time"] for r in runs)
    left = 0 if full else max(0, event-window)
    right = end if full else min(end, event+3*window)
    fig, ax = plt.subplots(figsize=(6.4, 3.15), layout="constrained")
    summaries = []
    curves = []
    # Evaluate on one common grid, including short dips that a coarse grid can miss.
    samples = [left, right, event, *np.arange(left, right, interval)]
    for run in sorted(runs, key=lambda r: list(STYLES).index(r["method"])):
        times = [job["time"] for job in run["completions"]]
        observed = min(right, run["last_time"])
        x, y = rolling(times, run["last_time"], window)
        info = first_dip(x, y, event, left, observed)
        summaries.append(dict(method=run["method"], event=event, window=window, **info))
        curves.append((run["method"], observed, x, y))
        samples.extend(t for t in (info["drop"], info["recovery"], observed) if t is not None)

    grid = np.unique(samples)
    methods = {r["method"] for r in runs}
    highlight = "rss" if "rss" in methods else "rss-pilot"
    emphasis = dict(lw=2.45, ms=4.2, markeredgecolor="white", markeredgewidth=.7, zorder=5)
    secondary = dict(lw=.95, ms=2.8, markerfacecolor="white", markeredgewidth=.65,
                     alpha=.76, zorder=2)
    for method, observed, x, y in curves:
        name, color, marker = STYLES[method]
        t = grid[grid <= observed]
        rates = y[np.searchsorted(x, t, side="right")-1]
        ax.plot(t, rates, color=color, marker=marker, label=name,
                **(emphasis if method == highlight else secondary))
    ax.axvline(event, color="#242424", ls="--", lw=1.15,
               label=rf"$T_{{\rm event}}={event:g}$", zorder=1.8)
    ax.set(xlim=(left,right), xlabel="Simulation time", ylabel="Rolling throughput")
    ax.margins(y=.08)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(color="#D2D4D6", linestyle="--", linewidth=.5)
    ax.set_axisbelow(True)
    legend = ax.legend(loc="lower center", bbox_to_anchor=(.5,1.01), ncol=min(5,len(curves)+1),
              frameon=False, fontsize=8, columnspacing=1.25, handlelength=1.7,
              handletextpad=.45, borderaxespad=.25)
    for label in legend.get_texts():
        if label.get_text() == STYLES[highlight][0]:
            label.set(fontweight="bold", color=STYLES[highlight][1])
    for ext in ("pdf","png","svg"):
        fig.savefig(out/f"rolling_throughput.{ext}",dpi=240)
    plt.close(fig)
    with (out/"recovery.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", nargs="+", type=Path, help="throughput.json files")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--out", type=Path, default=Path("throughput-figure"))
    p.add_argument("--full", action="store_true", help="Show the full production timeline")
    p.add_argument("--interval", type=int, default=5, help="Spacing of the common display grid")
    args = p.parse_args()
    if min(args.window, args.interval) < 1:
        p.error("Window and sampling interval must be positive")
    runs = [json.loads(f.read_text(encoding="utf-8")) for f in args.records]
    if len({(r["protocol"],r["copies"],r["seed"],r["event"]["time"]) for r in runs}) != 1:
        p.error("Use a common protocol, batch size, seed and event time")
    if any(r["protocol"] != "fixture-throughput-v1" for r in runs):
        p.error("Unsupported protocol")
    methods = [r["method"] for r in runs]
    if len(set(methods)) != len(methods):
        p.error("Supply one trace per method")
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype":42, "svg.fonttype":"none", "font.size":8})
    draw(runs, args.window, args.out, args.full, args.interval)


if __name__ == "__main__":
    main()
