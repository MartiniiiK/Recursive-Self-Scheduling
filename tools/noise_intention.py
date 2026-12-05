"""Phase 0 for the I2E mechanism: how large is one round's contrast under the null?

A round compares the best of ``K`` guided proposals with the best of ``K`` open proposals,
``m`` times, and averages.  Nothing about that comparison is free: even with two identical
channels the two maxima differ, and if that difference is large relative to any real effect
then the posterior would be fed noise.  This script measures it on the makespans the project
already has, without training anything and without a language model.

The quantity is the paper's own: ``U_i = 1 + W_I / (W_I + C_max)`` with ``W_I = Σ op_time``,
so ``U`` is dimensionless and comparable across instances.  The null is "the two channels are
the same distribution": take the same instance's real ``U`` values, permute, split, compute
``Δ = mean_j (max guided_j - max open_j)``, and repeat many times.  The standard deviation of
that ``Δ`` is the noise floor a single round is measured against.

    python tools/noise_intention.py --reps 20000
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab  # noqa: E402  (must precede torch: it loads the conda libstdc++ globally)
import numpy as np  # noqa: E402

from lab.full_schedule import Net  # noqa: E402
from lab.spec import list_instances  # noqa: E402

#: ``(proposals per channel, subgroup size)``.  The runner's sixteen slots are split between
#: GENERATE and COMPOSE by the model, and the generate slots are then split by lane, so the
#: realistic number of proposals per channel is well below sixteen.  The grid covers it.
GRID = ((4, 2), (4, 4), (6, 2), (6, 3), (8, 2), (8, 4), (12, 4), (16, 4))


def load_u(pool: str, sigma: float) -> np.ndarray:
    """Valid ``U`` values for one instance, from the 512 draws already on disk."""
    out = []
    with open(pool) as f:
        for line in f:
            d = json.loads(line)
            J = d.get("J")
            if J is None or d.get("outcome") != "completed":
                continue
            out.append(1.0 + float(sigma) / (float(sigma) + float(J)))
    return np.asarray(out, dtype=np.float64)


def null_delta(u: np.ndarray, n: int, K: int, reps: int, rng) -> dict:
    """Distribution of ``Δ`` when the two channels are drawn from the same pool."""
    m = max(1, (2 * n) // (2 * K))
    take = 2 * m * K
    if len(u) < take:
        return {}
    # exact sampling without replacement, vectorised: a random key per draw, then a sort
    order = np.argsort(rng.random((reps, len(u))), axis=1)[:, :take]
    samp = u[order].reshape(reps, 2, m, K)
    best = samp.max(axis=3)                      # (reps, 2, m)
    delta = (best[:, 0, :] - best[:, 1, :]).mean(axis=1)
    return {"n": int(n), "K": int(K), "m": int(m),
            "sd": float(delta.std(ddof=1)),
            "q05": float(np.quantile(delta, 0.05)),
            "q95": float(np.quantile(delta, 0.95)),
            "abs_q95": float(np.quantile(np.abs(delta), 0.95)),
            "mean": float(delta.mean())}


def rounds_for(sd: float, effect: float) -> float:
    """Rounds needed for 80% power at a per-round effect, two-sided at 5%."""
    if effect <= 0:
        return float("inf")
    return (1.96 + 0.8416) ** 2 * sd ** 2 / effect ** 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="distill/d001_topk/pools")
    ap.add_argument("--out", default="runs/intention")
    ap.add_argument("--reps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(int(args.seed))
    names = [n for n in list_instances()]
    report = {"instances": {}, "grid": [], "reps": int(args.reps), "seed": int(args.seed)}
    by_cell: dict = {}

    for name in names:
        pool = os.path.join(args.pools, f"{name}.jsonl")
        if not os.path.exists(pool):
            continue
        try:
            net = Net.read(name)
        except Exception as exc:                      # a missing net is not a result
            print(f"[skip] {name}: {exc}")
            continue
        sigma = float(sum(float(x) for x in np.asarray(net.op_time).ravel()))
        u = load_u(pool, sigma)
        if len(u) < 8:
            print(f"[skip] {name}: only {len(u)} valid draws")
            continue
        iqr = float(np.subtract(*np.quantile(u, [0.75, 0.25])))
        rows = {}
        for n, K in GRID:
            got = null_delta(u, n, K, int(args.reps), rng)
            if not got:
                continue
            rows[f"n{n}_K{K}"] = got
            by_cell.setdefault((n, K), []).append(got)
        report["instances"][name] = {
            "sigma": sigma, "n_valid": int(len(u)),
            "u_iqr": iqr, "u_range": float(u.max() - u.min()),
            "u_mean": float(u.mean()), "rows": rows}
        print(f"[{name}] valid={len(u)} U∈[{u.min():.3f},{u.max():.3f}] "
              f"IQR={iqr:.4f} " + " ".join(
                  f"n{n}K{K}:sd={rows[f'n{n}_K{K}']['sd']:.3f}"
                  for n, K in GRID if f"n{n}_K{K}" in rows), flush=True)

    # One number per grid cell, across instances: the median standard deviation.  A round
    # runs on one instance, so the per-instance values are kept above and the median is only
    # used to pick a default.
    for (n, K), items in sorted(by_cell.items()):
        sds = np.array([x["sd"] for x in items])
        cell = {"n": n, "K": K,
                "m": int(np.median([x["m"] for x in items])),
                "sd_median": float(np.median(sds)),
                "sd_p90": float(np.quantile(sds, 0.9)),
                "sd_max": float(sds.max()),
                "abs_q95_median": float(np.median([x["abs_q95"] for x in items]))}
        cell["rounds_for_effect_0.02"] = rounds_for(cell["sd_median"], 0.02)
        cell["rounds_for_effect_0.05"] = rounds_for(cell["sd_median"], 0.05)
        cell["rounds_for_effect_0.10"] = rounds_for(cell["sd_median"], 0.10)
        report["grid"].append(cell)
        print(f"[grid] n={n} K={K} m={cell['m']} sd={cell['sd_median']:.4f} "
              f"(p90 {cell['sd_p90']:.4f}) |Δ|95={cell['abs_q95_median']:.4f} "
              f"rounds@0.05={cell['rounds_for_effect_0.05']:.0f}", flush=True)

    # Decision rule, written down before the numbers were seen: the contrast is measured in
    # ``U`` units, and ``U = 1 + W/(W+J)`` is already bounded in [1, 2], so ``Δ`` lies in
    # [-1, 1] without any rescaling.  The draft proposed normalising by the interquartile
    # range of ``U``; on these pools that range is about 0.01, so the normalised contrast
    # would sit around ±1.6 and clip on nearly every round, which the draft itself lists as
    # the symptom of a scale that is too small.  The scale is therefore fixed at 1.0 and the
    # thresholds below are read in ``U`` units.
    cell8 = next((c for c in report["grid"] if c["n"] == 8 and c["K"] == 4), None)
    best = min(report["grid"], key=lambda c: c["sd_median"]) if report["grid"] else None
    if cell8 is not None:
        sd = cell8["sd_median"]
        report["verdict"] = ("too noisy: grow K or the channel width" if sd > 0.15 else
                            "fine resolution: shorten H_fb" if sd < 0.03 else
                            "usable as configured")
        report["chosen"] = {
            "delta_scale": 1.0,
            "subgroup_size": int(best["K"]) if best else 4,
            "subgroups": int(best["m"]) if best else 2,
            "fb_window": 4 if sd < 0.03 else 8,
            "fb_prior": 1.0 if sd < 0.03 else 2.0,
            "guided_slots": 8,
            "reason": (f"sd(n=8,K=4) = {sd:.4f} in U units; smallest measured noise is "
                       f"K={best['K']} (sd {best['sd_median']:.4f}); "
                       f"verdict {report['verdict']}")}
        print(f"\nverdict at n=8, K=4: sd = {sd:.4f} -> {report['verdict']}")
        print(f"chosen: {json.dumps(report['chosen'], ensure_ascii=False)}")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "noise.json"), "w") as f:
        json.dump(report, f, indent=1)

    lines = ["# I2E 单轮对照的噪声底（Phase 0）", "",
             f"真实池：`{args.pools}`；每格 {args.reps} 次置换；种子 {args.seed}。", "",
             "| 每通道提案数 n | 子组大小 K | 子组数 m | sd(Δ) 中位数 | p90 | "
             "\\|Δ\\| 95% 分位 | 80% 功效所需轮数（δ=0.05） |",
             "|---|---|---|---|---|---|---|"]
    for c in report["grid"]:
        lines.append(f"| {c['n']} | {c['K']} | {c['m']} | {c['sd_median']:.4f} | "
                     f"{c['sd_p90']:.4f} | {c['abs_q95_median']:.4f} | "
                     f"{c['rounds_for_effect_0.05']:.0f} |")
    if "verdict" in report:
        lines += ["", f"判据：n=8、K=4 下 sd = {cell8['sd_median']:.4f}，"
                      f"结论 **{report['verdict']}**。"]
    with open(os.path.join(args.out, "noise.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {args.out}/noise.json and noise.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
