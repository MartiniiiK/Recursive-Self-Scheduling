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
    "rss": ("RSS", "#183F58"), "rss-pilot": ("RSS pilot", "#59636C"),
    "fifo": ("FIFO", "#72926A"), "spt": ("SPT", "#A76522"), "lpt": ("LPT", "#8477A6"),
    "dan": ("DAN", "#4D94B4"), "iddqn": ("IDDQN", "#C46C85"), "ppo-oc": ("PPO-OC", "#797137"),
    "hmpsac": ("HMPSAC", "#258979"), "race": ("RACE-Sched", "#C34737"),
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


def draw(runs, window, out, full):
    event = runs[0]["event"]["time"]
    end = max(r["last_time"] for r in runs)
    left = 0 if full else max(0, event-window)
    right = end if full else min(end, event+3*window)
    columns = min(2, len(runs))
    rows = (len(runs)+columns-1)//columns
    fig, axes = plt.subplots(rows, columns, squeeze=False, sharex=True, sharey=True,
                             figsize=(3.6*columns, .83*rows+.42), layout="constrained")
    summaries = []
    ymax = 0.
    for ax, run in zip(axes.flat, sorted(runs, key=lambda r:list(STYLES).index(r["method"]))):
        name, color = STYLES[run["method"]]
        times = [job["time"] for job in run["completions"]]
        observed = min(right, run["last_time"])
        x, y = rolling(times, run["last_time"], window)
        info = first_dip(x, y, event, left, observed)
        summaries.append(dict(method=run["method"], event=event, window=window, **info))

        ticks = np.unique(np.r_[left, x[(x >= left) & (x <= observed)], observed])
        rates = y[np.searchsorted(x, ticks, side="right")-1]
        ymax = max(ymax, rates.max())
        ax.hlines(info["reference"], left, observed, color="#A2ACB3", lw=.8, ls=(0,(2,2)))
        ax.axvline(event, color="#454D55", ls=(0,(4,3)), lw=.85)
        ax.step(ticks, rates, where="post", color=color, lw=1.2)
        drop, recovery = info["drop"], info["recovery"]
        if drop is not None:
            ax.axvspan(drop, observed if recovery is None else recovery,
                       facecolor="#F8DDCB", linewidth=0, zorder=0)
            for moment, symbol in [(drop,"v"),(recovery,"^")]:
                if moment is not None:
                    value = y[np.searchsorted(x, moment, side="right")-1]
                    ax.plot(moment, value, marker=symbol, color="#934626", ms=3.8)
        ax.set_title(name, loc="left", fontsize=8, fontweight="bold", color=color, pad=3)
        ax.set_title(info["status"], loc="right", fontsize=7, color="#5B5754", pad=3)
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set(color="#B8BEC2", linewidth=.55)
        ax.tick_params(length=2, width=.55, labelsize=6.5, pad=2)
    for ax in list(axes.flat)[len(runs):]:
        ax.set_visible(False)
    for i, ax in enumerate(list(axes.flat)[:len(runs)]):
        if i+columns >= len(runs):
            ax.tick_params(labelbottom=True)
    axes[0,0].set(xlim=(left,right), ylim=(-.07*max(ymax,1/window),1.10*max(ymax,1/window)))
    axes[0,0].yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
    axes[0,0].xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    # Always print the event time on the shared simulation-time axis.
    xticks = axes[0,0].get_xticks()
    xticks = xticks[(xticks>=left) & (xticks<=right) & (abs(xticks-event)>(right-left)*.055)]
    axes[0,0].set_xticks(sorted([*xticks,event]))
    fig.supxlabel("Simulation time", fontsize=8)
    fig.supylabel("Rolling throughput (jobs / time unit)", fontsize=8)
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
    args = p.parse_args()
    if args.window < 1:
        p.error("Window must be positive")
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
    draw(runs, args.window, args.out, args.full)


if __name__ == "__main__":
    main()
