"""Watch one run: keep the makespan chart fresh and shout if the log shows a crash.

    python tools/watch_run.py runs/anchor_4444

Every ``--every`` seconds it re-reads the run's SQLite store (read-only, so it never
touches the training process), rewrites ``makespan_by_round.png`` with two lines and
the LPT / lower-bound references, and prints one status line.  If the log ends in a
traceback or the process disappears while rounds are still missing, it says so once
and keeps watching so a restart can be compared against it.
"""
import argparse, sqlite3, subprocess, time
from pathlib import Path


def render(out: Path) -> tuple[int, float | None]:
    db = out / "record.sqlite"
    if not db.exists():
        return 0, None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return 0, None
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        rows = con.execute("select round_id, min(J) from draw where J is not null "
                           "group by round_id order by round_id").fetchall()
        con.close()
    except sqlite3.Error:
        return 0, None
    if not rows:
        return 0, None
    xs = [int(r[0]) for r in rows]
    ys = [float(r[1]) for r in rows]
    best, curve = None, []
    for y in ys:
        best = y if best is None else min(best, y)
        curve.append(best)
    fig, ax = plt.subplots(figsize=(7, 3), dpi=120)
    ax.plot(xs, ys, "o-", ms=3, lw=1, label="round best")
    ax.plot(xs, curve, lw=1.8, label="protected best")
    ax.axhline(1325, ls="--", lw=1, label="LPT 1325")
    ax.axhline(692, ls=":", lw=1, label="lower bound 692")
    ax.set_xlabel("round"); ax.set_ylabel("makespan")
    ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "makespan_by_round.png"); plt.close(fig)
    return len(rows), best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--log", default="")
    ap.add_argument("--every", type=float, default=15.0)
    ap.add_argument("--total", type=int, default=48)
    a = ap.parse_args()
    out = Path(a.out)
    log = Path(a.log) if a.log else out.parent / f"{out.name}.log"
    warned = False
    while True:
        n, best = render(out)
        tail = ""
        crashed = False
        if log.exists():
            text = log.read_text(errors="ignore")
            crashed = "Traceback (most recent call last)" in text.split("Traceback")[-1][:0] or text.rstrip().endswith("Error")
            live = subprocess.run(["pgrep", "-f", out.name], capture_output=True).returncode == 0
            if n >= a.total:
                print(f"[watch] done {n}/{a.total} best={best}", flush=True)
                return 0
            if not live and n < a.total:
                tail = " PROCESS GONE"
                crashed = True
        stamp = time.strftime("%H:%M:%S")
        print(f"[watch] {stamp} rounds={n}/{a.total} best={best}{tail}", flush=True)
        if crashed and not warned:
            print(f"[watch] !! the run looks dead; last log lines:\n" + "\n".join(
                (log.read_text(errors='ignore').rstrip().splitlines()[-12:]
                 if log.exists() else [])), flush=True)
            warned = True
        time.sleep(max(2.0, float(a.every)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
