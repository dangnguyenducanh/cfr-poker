"""M2-M4: exploitability vs iterations for one game, several variants, one engine.

Usage: python scripts/convergence.py --game leduc --iters 1000 --variants cfr cfr_plus ...
Writes results/convergence_<game>.csv (one row per checkpoint) and results/slopes_<game>.json
(least-squares slope of log10(exploitability) on log10(iteration) over the last two decades).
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
from cfr.best_response import exploitability, policy_to_array, profile_value  # noqa: E402
from cfr.games import Kuhn, Leduc  # noqa: E402
from cfr.reference import CFR, VARIANTS  # noqa: E402
from cfr.tree import build_tree  # noqa: E402

GAMES = {"kuhn": Kuhn, "leduc": Leduc}
SOLVERS = {"reference": {v: (lambda game, v=v: CFR(game, v)) for v in VARIANTS}}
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
    ap.add_argument("--engine", default="reference", choices=SOLVERS)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    args = ap.parse_args()

    game = GAMES[args.game]()
    tree = build_tree(game)
    grid = set(checkpoints(args.iters))
    rows, slopes = [], {}
    for variant in args.variants:
        solver = SOLVERS[args.engine][variant](game)
        its, es = [], []
        for t in range(1, args.iters + 1):
            solver.iterate()
            if t in grid:
                sigma = policy_to_array(tree, solver.average_strategy())
                e = exploitability(tree, sigma)
                its.append(t); es.append(e)
                rows.append([args.game, variant, args.engine, 0, t, e, 1000 * e, profile_value(tree, sigma)])
        slopes[variant] = last_two_decades_slope(its, es, args.slope_to or args.iters)
        print(f"{args.game} {variant}: e({args.iters}) = {1000 * es[-1]:.6g} mbb, last-two-decades slope {slopes[variant]:.3f}")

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
        order = {v: i for i, v in enumerate(VARIANTS)}
        merged = sorted(old + [[str(x) for x in r] for r in rows],
                        key=lambda r: (r[2], order[r[1]], int(r[4])))
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            w.writerows(merged)
        all_slopes = json.loads(slope_path.read_text()) if slope_path.exists() else {}
        all_slopes.update(slopes)
        slope_path.write_text(json.dumps(all_slopes, indent=2) + "\n")


if __name__ == "__main__":
    main()
