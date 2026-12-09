"""Plot trailing-window production throughput from actual completed-job events."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", nargs="+", type=Path, help="throughput.json files")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--out", type=Path, default=Path("throughput-figure"))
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
    fig, ax = plt.subplots(figsize=(7.2,2.05), layout="constrained")
    labels = []
    ends = []
    for run in runs:
        method = run["method"]
        name, color = STYLES[method]
        times = [j["time"] for j in run["completions"]]
        end = run["last_time"]
        x, y = rolling(times, end, args.window)
        ax.step(x, y, where="post", lw=1.7 if method=="rss" else 1,
                color=color, alpha=.92, zorder=4 if method=="rss" else 2)
        ax.plot(x[-1], y[-1], ".", color=color, ms=3)
        ends.append((end,y[-1]))
        labels.append(ax.annotate(name, (end,y[-1]), xytext=(3,3), textcoords="offset points",
                                  color=color, fontsize=7, annotation_clip=False,
                                  bbox=dict(facecolor="white", edgecolor="none", alpha=.88, pad=.4)))
    event = runs[0]["event"]["time"]
    ax.axvline(event, color="#353535", ls=(0,(3,3)), lw=1)
    ax.set(xlabel="Simulation time", ylabel="Rolling throughput\n(jobs / time unit)", xlim=(0,max(x for x,_ in ends)*1.16))
    ax.set_ylim(bottom=-.003)
    ax.margins(y=.16)
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(length=2.5)
    # Separate endpoint labels in display coordinates without jittering the data.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    occupied = []
    for label in sorted(labels, key=lambda item:item.xy[1]):
        for dy in [3,-9,12,-18,21,-27,30,-36,39]:
            label.set_position((3,dy))
            box = label.get_window_extent(renderer).expanded(1.04,1.05)
            if ax.bbox.contains(box.x0,box.y0) and ax.bbox.contains(box.x1,box.y1) and not any(box.overlaps(b) for b in occupied):
                break
        occupied.append(box)
    for ext in ("pdf","png","svg"):
        fig.savefig(args.out/f"rolling_throughput.{ext}",dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
