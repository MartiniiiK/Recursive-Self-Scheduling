"""Bound the best makespan reachable inside the anchor+delta rule family.

The question this settles: is the family of a single linear dispatch rule too narrow, or was
the earlier 300-sample random search simply under-budgeted?

The family is a weight vector over twelve decision-time features, fixed for the whole
episode.  On the three instances whose exact optimum is known by exhaustive search the
family already reaches that optimum, so the family is not trivially deficient; the open
question is the two large instances where step-level editing was 25 to 33 percent better
than a 300-sample search.

Objective: makespan when the rule finishes, otherwise a penalty that decreases with the
fraction of work completed, so the optimiser is pushed back into the feasible region instead
of being rewarded for dying late.
"""
import sys, json, argparse
import numpy as np

sys.path.insert(0, "/home/kyle/RSS")
from rsi.rollout import Roller
from rsi.features import FEATURE_NAMES
from rsi.program import DispatchProgram
from rsi.agent import execute
from tools.train_grpo import feasible_anchors

FREE = [f for f in FEATURE_NAMES if f != "b_nn"]
BOUND = 3.0


class Evaluator:
    def __init__(self, roller):
        self.r = roller
        self.W = float(roller.pf.job_work.sum())
        self.n = 0

    def __call__(self, x):
        w = {f: float(v) for f, v in zip(FREE, x) if abs(v) > 1e-9}
        self.n += 1
        if not w:
            return 2.5 * self.W
        ms, acts, _ = execute(self.r, [], [], DispatchProgram(weights=w, name="o").project())
        if ms is not None:
            return float(ms)
        done = 0.0
        for t in acts:
            pl = self.r.pf.op_place_of[t] if t < self.r.pf.n_t else -1
            if pl >= 0:
                done += float(self.r.pf.op_times[pl])
        prog = min(1.0, done / max(self.W, 1e-9))
        # always strictly above any feasible makespan (which is at most W)
        return 1.5 * self.W + self.W * (1.0 - prog)


def coord_descent(f, x0, rng, passes=4):
    x = np.array(x0, dtype=float)
    best = f(x)
    grid = np.array([-3.0, -2.0, -1.5, -1.0, -0.6, -0.3, -0.1,
                     0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0])
    for _ in range(passes):
        improved = False
        for j in rng.permutation(len(x)):
            for v in grid:
                if abs(v - x[j]) < 1e-9:
                    continue
                y = x.copy()
                y[j] = v
                s = f(y)
                if s < best - 1e-9:
                    best, x, improved = s, y, True
        if not improved:
            break
    return best, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--random", type=int, default=1000)
    ap.add_argument("--de", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--table", default="runs/grpo/delta_transfer.json")
    ap.add_argument("--stepedit", default="")
    ap.add_argument("--out", default="runs/grpo/delta_optimum.json")
    args = ap.parse_args()

    try:
        tab = json.load(open(args.table))["data"]
    except Exception:
        tab = {}
    stepedit = {}
    if args.stepedit:
        for part in args.stepedit.split(","):
            k, v = part.split("=")
            stepedit[k] = float(v)

    rng = np.random.default_rng(args.seed)
    rows = []
    print(f"{'instance':22s}{'anchor':>8s}{'rnd@N':>8s}{'DE+CD':>8s}{'stepedit':>10s}")
    for name in [x for x in args.instances.split(",") if x]:
        r = Roller(name)
        fa, fs = feasible_anchors(r)
        anchor = min(fs.values())
        f = Evaluator(r)

        # stage 1: random sampling, same scale as the earlier survey
        best_rand, x_rand = np.inf, np.zeros(len(FREE))
        for _ in range(args.random):
            x = rng.normal(0, 1.0, len(FREE)).clip(-BOUND, BOUND)
            s = f(x)
            if s < best_rand:
                best_rand, x_rand = s, x

        # stage 2: differential evolution from that point
        from scipy.optimize import differential_evolution
        # popsize * dim * (maxiter+1) evaluations; pick the iteration count that respects
        # the requested budget
        popsize = 12
        maxiter = max(1, args.de // (popsize * len(FREE)) - 1)
        res = differential_evolution(
            f, [(-BOUND, BOUND)] * len(FREE), maxiter=maxiter, popsize=popsize,
            tol=0.0, seed=args.seed, polish=False, init="sobol",
            updating="deferred")
        x_de = res.x
        # stage 3: coordinate-descent polish from both starts
        b1, x1 = coord_descent(f, x_rand, rng)
        b2, x2 = coord_descent(f, x_de, rng)
        best = min(b1, b2, res.fun)
        x_best = x1 if b1 <= b2 else x2

        w = {f_: float(v) for f_, v in zip(FREE, x_best) if abs(v) > 1e-9}
        ms_final = execute(r, [], [], DispatchProgram(weights=w, name="f").project())[0]
        se = stepedit.get(name)
        rows.append({"instance": name, "anchor": anchor, "random": float(best_rand),
                     "opt": float(ms_final) if ms_final else None,
                     "stepedit": se, "weights": w, "evals": f.n})
        print(f"{name:22s}{anchor:8.0f}{best_rand:8.0f}"
              f"{(f'{ms_final:.0f}' if ms_final else '-'):>8s}"
              f"{(f'{se:.0f}' if se else '-'):>10s}   ({f.n} evals)", flush=True)

    json.dump(rows, open(args.out, "w"), indent=2)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
