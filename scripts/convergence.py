"""M2-M4: exploitability vs iterations for one game, several variants, one engine.

Usage: python scripts/convergence.py --game kuhn --iters 10000 [--variants cfr]
Writes results/convergence_<game>.csv (one row per checkpoint) and results/slopes_<game>.json
(least-squares slope of log10(exploitability) on log10(iteration) over the last two decades).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cfr.best_response import exploitability, policy_to_array, profile_value  # noqa: E402
from cfr.games import Kuhn  # noqa: E402
from cfr.reference import CFR  # noqa: E402
from cfr.tree import build_tree  # noqa: E402

GAMES = {"kuhn": Kuhn}
SOLVERS = {"reference": {"cfr": CFR}}


def checkpoints(total):
    """About 20 points per decade: round(10^(k/20)), plus the last iteration."""
    pts = {round(10 ** (k / 20)) for k in range(0, int(20 * np.log10(total)) + 2)}
    return sorted(t for t in pts if t <= total) + ([] if total in pts else [total])


def last_two_decades_slope(its, es):
    its, es = np.array(its, float), np.array(es, float)
    keep = its >= its.max() / 100
    return float(np.polyfit(np.log10(its[keep]), np.log10(es[keep]), 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="kuhn", choices=GAMES)
    ap.add_argument("--iters", type=int, default=10_000)
    ap.add_argument("--engine", default="reference", choices=SOLVERS)
    ap.add_argument("--variants", nargs="+", default=["cfr"])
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
        slopes[variant] = last_two_decades_slope(its, es)
        print(f"{args.game} {variant}: e({args.iters}) = {1000 * es[-1]:.6g} mbb, last-two-decades slope {slopes[variant]:.3f}")

    out = ROOT / "results"
    with open(out / f"convergence_{args.game}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game", "variant", "engine", "seed", "iteration",
                    "exploitability_chips", "exploitability_mbb", "value_p0"])
        w.writerows(rows)
    (out / f"slopes_{args.game}.json").write_text(json.dumps(slopes, indent=2) + "\n")


if __name__ == "__main__":
    main()
