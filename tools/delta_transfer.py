"""Is the map "net structure -> delta" learnable at all?

For every instance we search a small budget of (anchor, delta) pairs and keep the best.
Then we ask whether that best delta transfers: apply the delta found on the most
structurally similar *other* instance and see whether it beats both the untouched anchor and
a random delta.

Three outcomes are distinguish able and they lead to different architectures:
  neighbour >> random      the map is learnable, so a model can learn it
  neighbour ~= random      the best delta is instance-specific noise, so "output 12 real
                           numbers" is the wrong action space
  neighbour <  anchor      perturbations hurt on unseen instances, so the safe action is
                           "keep the anchor and change nothing"
"""
import sys, glob, os, re, json, random, argparse
import numpy as np

sys.path.insert(0, "/home/kyle/RSS")
from rsi.rollout import Roller, FAIL_PENALTY
from rsi.prompt_rule import anchor_weights, FEATURE_NAMES
from rsi.program import DispatchProgram
from rsi.agent import execute
from tools.train_grpo import feasible_anchors

ROOT = "/home/kyle/PN_SPIRAL_ext/PN_SPIRAL/PNfiles"
PERT = [f for f in FEATURE_NAMES if f != "b_nn"]


def instance_names():
    return sorted({os.path.basename(f)[: -len("_init.txt")]
                   for f in glob.glob(os.path.join(ROOT, "*_init.txt"))
                   if not re.search(r"[^\x00-\x7F]", os.path.basename(f))})


def struct_vec(r):
    """Structural signature: net size, routing, workload shape, and the static features."""
    pf = r.pf
    pn = pf.pn
    job = np.asarray(pf.job_work, dtype=float)
    ops = np.asarray(pf.ops_after, dtype=float)
    return np.array([
        float(pf.n_p), float(pf.n_t), float(pf.n_jobs),
        float(job.sum()), float(pf.op_times.max()), float(pf.op_times.mean()),
        float(ops.mean()), float(ops.std()), float(pf.cp_max),
        float(job.max()), float(job.mean()), float(job.std()),
    ], dtype=float)


def sim(r, anchor, delta):
    w = anchor_weights(anchor, delta)
    ms = execute(r, [], [], DispatchProgram(weights=w, name="s").project())[0]
    return ms


def search(r, anchors, budget, rng):
    best = (np.inf, None, {})
    for _ in range(budget):
        a = rng.choice(anchors)
        k = rng.choice([1, 1, 2, 2, 3, 3, 4])
        d = {f: round(rng.uniform(-1.6, 1.6), 1) for f in rng.sample(PERT, k)}
        ms = sim(r, a, d)
        if ms is not None and ms < best[0]:
            best = (ms, a, d)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/grpo/delta_transfer.json")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    names = instance_names()
    data = {}
    for n in names:
        r = Roller(n)
        fa, fs = feasible_anchors(r)
        if not fa:
            continue
        base = min(fs.values())
        ms, a, d = search(r, fa, args.budget, rng)
        data[n] = {"anchor": base, "best": ms if ms < np.inf else None,
                   "best_anchor": a, "delta": d, "vec": struct_vec(r).tolist(),
                   "work": float(r.pf.job_work.sum())}
        print(f"{n:24s} anchor={base:7.0f}  searched={data[n]['best'] or float('nan'):7.0f} "
              f" gain={(base - (data[n]['best'] or base)) / base * 100:+6.1f}%", flush=True)

    names = list(data)
    X = np.array([data[n]["vec"] for n in names])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd

    res = {"neighbour": [], "random": [], "anchor": [], "own": []}
    for i, n in enumerate(names):
        r = Roller(n)
        fa, fs = feasible_anchors(r)
        base = min(fs.values())
        dist = np.abs(Z - Z[i]).sum(1)
        dist[i] = np.inf
        j = int(np.argmin(dist))
        nb = data[names[j]]
        ms_nb = sim(r, nb["best_anchor"], nb["delta"])
        rands = []
        for _ in range(20):
            k = rng.choice([1, 2, 3])
            d = {f: round(rng.uniform(-1.6, 1.6), 1) for f in rng.sample(PERT, k)}
            m = sim(r, rng.choice(fa), d)
            rands.append(m if m is not None else base)
        res["neighbour"].append(ms_nb if ms_nb is not None else float(r.pf.job_work.sum()))
        res["random"].append(float(np.median(rands)))
        res["anchor"].append(base)
        res["own"].append(data[n]["best"] or base)
        print(f"{n:24s} own={res['own'][-1]:7.0f} neighbour({names[j][:14]:14s})="
              f"{res['neighbour'][-1]:7.0f} random={res['random'][-1]:7.0f} "
              f"anchor={base:7.0f}", flush=True)

    a = np.array(res["anchor"])
    print("\nmean improvement over the untouched anchor:")
    for k in ("own", "neighbour", "random"):
        v = (a - np.array(res[k])) / a * 100
        print(f"  {k:10s} {v.mean():+6.2f}%   (median {np.median(v):+6.2f}%)")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"data": data, "transfer": res}, fh, indent=2)


if __name__ == "__main__":
    main()
