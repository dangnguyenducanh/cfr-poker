"""Why late-iteration numbers need the same floating-point order as OpenSpiel's.

CFR is chaotic: when a regret is near zero its sign can flip because of a rounding difference of 1e-16,
regret matching then jumps from one action to another, and the gap grows. This script runs the same
algorithm on Leduc with three different rounding situations and compares each with OpenSpiel's exploitability:
  openspiel_order  our default code (sums added in OpenSpiel's order)
  reversed         the sum over actions added from the last action to the first
  merged_suits     288 infosets instead of 936: mathematically identical, different summation order
(A numpy dot product gives bit-identical numbers to openspiel_order for the 2-3 actions here, so it is not a case.)
Usage: python scripts/roundoff_check.py --variant cfr_plus      (writes results/roundoff_leduc_<variant>.csv)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cfr.reference as ref  # noqa: E402
from cfr.best_response import exploitability, policy_to_array  # noqa: E402
from cfr.games import Leduc  # noqa: E402
from cfr.tree import build_tree  # noqa: E402

ORDER = ref.expected_value
CASES = {
    "openspiel_order": (ORDER, False),
    "reversed": (lambda s, v: float(np.sum((s * v)[::-1])), False),
    "merged_suits": (ORDER, True),
}
CHECKPOINTS = (1, 10, 50, 100, 200, 500, 1000)


def openspiel_curve(variant, iters):
    import pyspiel
    from open_spiel.python.algorithms import cfr, discounted_cfr
    from open_spiel.python.algorithms import exploitability as os_expl
    game = pyspiel.load_game("leduc_poker")
    solver = {"cfr": pyspiel.CFRSolver, "cfr_plus": pyspiel.CFRPlusSolver,
              "lcfr": discounted_cfr.LCFRSolver, "dcfr": discounted_cfr.DCFRSolver,
              "cfr_linavg": lambda g: cfr._CFRSolver(g, regret_matching_plus=False, alternating_updates=True,
                                                     linear_averaging=True)}[variant](game)
    out = {}
    for t in range(1, iters + 1):
        solver.evaluate_and_update_policy()
        if t in CHECKPOINTS:
            out[t] = 1000 * os_expl.exploitability(game, solver.average_policy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["cfr", "cfr_linavg", "cfr_plus", "lcfr", "dcfr"])
    ap.add_argument("--iters", type=int, default=1000)
    args = ap.parse_args()
    theirs = openspiel_curve(args.variant, args.iters)
    print("openspiel done", flush=True)
    rows = []
    for case, (fn, merge) in CASES.items():
        ref.expected_value = fn  # _walk looks the name up at call time
        game = Leduc(merge_suits=merge)
        tree = build_tree(game)
        solver = ref.CFR(game, args.variant)
        for t in range(1, args.iters + 1):
            solver.iterate()
            if t in CHECKPOINTS:
                e = 1000 * exploitability(tree, policy_to_array(tree, solver.average_strategy()))
                rows.append([args.variant, case, t, e, theirs[t], abs(e - theirs[t]) / theirs[t]])
                print(*rows[-1], flush=True)
    with open(ROOT / "results" / f"roundoff_leduc_{args.variant}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "case", "iteration", "ours_mbb", "openspiel_mbb", "rel_diff"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
