"""M1: vanilla CFR on Kuhn poker. Prints the average strategy per infoset and checks it against
the known equilibrium family and the game value -1/18.

Usage: python scripts/kuhn.py [--iters 100000]
Writes results/kuhn_strategy.csv and results/kuhn.json.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cfr.best_response import exploitability, infoset_reach, policy_to_array, profile_value  # noqa: E402
from cfr.games import Kuhn, kuhn_equilibrium  # noqa: E402
from cfr.reference import CFR  # noqa: E402
from cfr.tree import build_tree  # noqa: E402

SKIP_BELOW = 1e-6  # infosets reached with less probability than this are not checked against the family


def family_check(tree, policy):
    """Fit alpha from P(bet | J, first move); return (alpha_hat, max deviation of the other 11 probabilities)."""
    sigma = policy_to_array(tree, policy)
    reach = infoset_reach(tree, sigma)
    alpha = policy["J:"][1]
    target = kuhn_equilibrium(alpha)
    dev = 0.0
    for i, key in enumerate(tree.infoset_keys):
        if key == "J:" or reach[i] < SKIP_BELOW:
            continue
        dev = max(dev, abs(policy[key][1] - target[key][1]))
    return alpha, dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100_000)
    args = ap.parse_args()

    game, tree = Kuhn(), None
    tree = build_tree(game)
    solver = CFR(game)
    t0 = time.time()
    for _ in range(args.iters):
        solver.iterate()
    secs = time.time() - t0

    policy = solver.average_strategy()
    sigma = policy_to_array(tree, policy)
    value = profile_value(tree, sigma)
    expl = exploitability(tree, sigma)
    alpha, dev = family_check(tree, policy)

    rows = [(k, *policy[k]) for k in sorted(policy, key=lambda k: (len(k), k))]
    print(f"{'infoset':8s} {'P(pass)':>9s} {'P(bet)':>9s}")
    for k, p0, p1 in rows:
        print(f"{k:8s} {p0:9.5f} {p1:9.5f}")
    print(f"\nafter {args.iters} iterations ({secs:.1f} s):")
    print(f"  player-0 value   {value:+.8f}   (exact -1/18 = {-1/18:+.8f}, error {abs(value + 1/18):.2e})")
    print(f"  exploitability   {1000 * expl:.6f} mbb/hand (1 bb := 1 ante chip)")
    print(f"  alpha_hat        {alpha:.5f}   (must lie in [0, 1/3])")
    print(f"  max deviation from the equilibrium family: {dev:.2e}")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "kuhn_strategy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["infoset", "p_pass", "p_bet"])
        w.writerows(rows)
    result = {
        "iterations": args.iters, "engine": "reference", "variant": "cfr",
        "value_p0": value, "value_error_vs_minus_1_18": abs(value + 1 / 18),
        "exploitability_chips": expl, "exploitability_mbb": 1000 * expl,
        "alpha_hat": alpha, "family_max_deviation": dev, "train_seconds": secs,
    }
    (out / "kuhn.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
