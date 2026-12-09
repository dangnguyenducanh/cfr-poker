"""M2-M4: exploitability vs iterations for one game, several variants, one engine.

Usage: python scripts/convergence.py --game leduc --iters 1000 --variants cfr cfr_plus ...
       python scripts/convergence.py --game kuhn --engine fast --iters 100000
       python scripts/convergence.py --game leduc --engine fast --iters 1000000 --variants es_mccfr --seeds 0 1 2 3 4
Engines: `reference` (readable recursion, exploitability by the numpy best response) and `fast` (numba on the
flat tree, exploitability by the numba best response). `es_mccfr` is external-sampling MCCFR; it is random,
so it runs once per seed. The full-tree variants are deterministic (seed column 0).
Writes results/convergence_<game>.csv (one row per checkpoint) and results/slopes_<game>.json
(least-squares slope of log10(exploitability) on log10(iteration) over the last two decades; keys are
"<variant>" for the reference engine and "<engine>/<variant>" otherwise).
Rows of the variants run now replace the old rows of the same (game, variant, engine); all other rows
are kept, so variants can be run as separate (parallel) processes with different --iters.
"""
import argparse
import csv
import fcntl
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cfr import best_response, fast  # noqa: E402
from cfr.best_response import policy_to_array, profile_value  # noqa: E402
from cfr.games import Kuhn, Leduc  # noqa: E402
from cfr.mccfr import ESMCCFR  # noqa: E402
from cfr.reference import CFR, VARIANTS  # noqa: E402
from cfr.tree import build_tree  # noqa: E402

GAMES = {"kuhn": Kuhn, "leduc": Leduc}
ALGORITHMS = VARIANTS + ("es_mccfr",)
ENGINES = ("reference", "fast")


class Reference:
    """Adapter giving a reference-engine solver (iterate / average_strategy on dicts) the same two methods
    as the fast ones: run(n) and average_sigma()."""

    def __init__(self, solver, tree):
        self.solver, self.tree = solver, tree

    def run(self, n):
        for _ in range(n):
            self.solver.iterate()

    def average_sigma(self):
        return policy_to_array(self.tree, self.solver.average_strategy())


def make_solver(engine, variant, game, tree, seed):
    if engine == "fast":
        return fast.FastES(tree, seed) if variant == "es_mccfr" else fast.FastCFR(tree, variant)
    return Reference(ESMCCFR(game, seed) if variant == "es_mccfr" else CFR(game, variant), tree)


HEADER = ["game", "variant", "engine", "seed", "iteration",
          "exploitability_chips", "exploitability_mbb", "value_p0"]


def checkpoints(total):
    """About 20 points per decade: round(10^(k/20)), plus the last iteration."""
    pts = {round(10 ** (k / 20)) for k in range(0, int(20 * np.log10(total)) + 2)}
    return sorted(t for t in pts if t <= total) + ([] if total in pts else [total])


def last_two_decades_slope(its, es, last):
    """Slope over t in [last/100, last]."""
    its, es = np.array(its, float), np.array(es, float)
    keep = (its >= last / 100) & (its <= last)
    return float(np.polyfit(np.log10(its[keep]), np.log10(es[keep]), 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="kuhn", choices=GAMES)
    ap.add_argument("--iters", type=int, default=10_000)
    ap.add_argument("--slope-to", type=int, help="end of the slope window (default: --iters); lets a longer run share a window")
    ap.add_argument("--engine", default="reference", choices=ENGINES)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=ALGORITHMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="seeds for es_mccfr (full-tree variants ignore it)")
    args = ap.parse_args()

    game = GAMES[args.game]()
    tree = build_tree(game)
    grid = checkpoints(args.iters)
    # The fast engine is also scored with the fast best response; the two best responses are tested equal.
    expl = fast.exploitability if args.engine == "fast" else best_response.exploitability
    rows, slopes = [], {}
    for variant in args.variants:
        for seed in (args.seeds if variant == "es_mccfr" else [0]):
            solver = make_solver(args.engine, variant, game, tree, seed)
            its, es, done = [], [], 0
            for t in grid:
                solver.run(t - done)
                done = t
                sigma = solver.average_sigma()
                e = expl(tree, sigma)
                its.append(t); es.append(e)
                rows.append([args.game, variant, args.engine, seed, t, e, 1000 * e, profile_value(tree, sigma)])
            if variant != "es_mccfr":
                key = variant if args.engine == "reference" else f"{args.engine}/{variant}"
                slopes[key] = last_two_decades_slope(its, es, args.slope_to or args.iters)
            print(f"{args.game} {args.engine} {variant} seed {seed}: e({args.iters}) = {1000 * es[-1]:.6g} mbb"
                  + (f", last-two-decades slope {slopes[key]:.3f}" if variant != "es_mccfr" else ""), flush=True)

    merge(ROOT / "results", args, rows, slopes)


def merge(out, args, rows, slopes):
    """Replace this run's (game, variant, engine) rows in the shared CSV and slope file, under a lock."""
    csv_path, slope_path = out / f"convergence_{args.game}.csv", out / f"slopes_{args.game}.json"
    with open(out / ".convergence.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = []
        if csv_path.exists():
            with open(csv_path) as f:
                next(f)
                old = [r for r in csv.reader(f) if not (r[1] in args.variants and r[2] == args.engine)]
        order = {v: i for i, v in enumerate(ALGORITHMS)}
        merged = sorted(old + [[str(x) for x in r] for r in rows],
                        key=lambda r: (r[2], order[r[1]], int(r[3]), int(r[4])))
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            w.writerows(merged)
        all_slopes = json.loads(slope_path.read_text()) if slope_path.exists() else {}
        all_slopes.update(slopes)
        slope_path.write_text(json.dumps(all_slopes, indent=2) + "\n")


if __name__ == "__main__":
    main()
