"""M6 (optional): solve the toy market-making game (cfr.games.MarketGame) with CFR+ and read off the spread.

  python scripts/market.py                                   spec game, lambda in {0, .25, .5, .75, 1} -> results/market.csv
  python scripts/market.py --reservations 1 2 --out market_elastic.csv     a more elastic noise trader
  (every run also updates results/market_summary.csv: mean spread and maker value per noise setting and lambda)

For each lambda (the probability that the counterparty is informed): CFR+ (fast engine) until exploitability is below
STOP_MBB (1 bb = 1 unit of V), at most MAX_ITERS iterations. Then, per maker card m, from the average strategies:
the maker's expected bid, ask, spread and mid and its quotes with probability above 1%, E[V | m] = m + (15 - m) / 4, the maker's expected P&L against each
type of counterparty, and the informed taker's trade rate. One row per (lambda, m). The maker's value is
averaged over m and checked against the tree value of the profile.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cfr import fast  # noqa: E402
from cfr.best_response import profile_value  # noqa: E402
from cfr.games import MarketGame  # noqa: E402
from cfr.tree import build_tree  # noqa: E402

LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)  # the spec asks for the first four; 1.0 (everyone informed) is an extra
STOP_MBB = 0.01  # the acceptance bar is 0.1 mbb; going lower makes the mixed quotes cleaner to read
SPEC_MBB = 0.1
MAX_ITERS = 100_000
CHUNK = 100


def solve(game):
    tree = build_tree(game)
    solver = fast.FastCFR(tree, "cfr_plus")
    t, n_spec = 0, None
    while t < MAX_ITERS:
        solver.run(CHUNK)
        t += CHUNK
        e = 1000 * fast.exploitability(tree, solver.average_sigma())
        if n_spec is None and e < SPEC_MBB:
            n_spec = t
        if e < STOP_MBB:
            break
    return tree, solver.average_sigma(), t, e, n_spec


def per_card(game, tree, sigma):
    """Rows of statistics for each maker card m, computed by enumerating the game with the solved strategies."""
    row_of = {k: i for i, k in enumerate(tree.infoset_keys)}
    out = []
    for m in game.CARDS:
        others = [k for k in game.CARDS if k != m]  # the taker's card, uniform over the other four
        maker_row = sigma[row_of[f"m{m}"]] if f"m{m}" in row_of else None
        e_bid = e_ask = pnl_noise = pnl_inf = inf_trade = 0.0
        for q, (bid, ask) in enumerate(game.QUOTES):
            pq = maker_row[q]
            if pq == 0:
                continue
            e_bid += pq * bid
            e_ask += pq * ask
            for k in others:
                s = ((m, k), q, None, None)
                if game.lam < 1:  # noise trader: average over (side, r), each equally likely
                    for who in range(1, len(game.noise) + 1):
                        pnl_noise += pq / len(others) / len(game.noise) * game.utility(((m, k), q, who, None))
                if game.lam > 0:  # informed taker plays its average strategy
                    sig = sigma[row_of[f"k{k}:{bid}/{ask}"]]
                    for a, pa in zip(game.legal_actions(((m, k), q, 0, None)), sig):
                        pnl_inf += pq / len(others) * pa * game.utility(((m, k), q, 0, a))
                        inf_trade += pq / len(others) * pa * (a != game.PASS)
        out.append({"maker_card": m, "e_bid": e_bid, "e_ask": e_ask, "spread": e_ask - e_bid,
                    "e_mid": (e_ask + e_bid) / 2, "e_v_given_m": m + (15 - m) / 4,
                    "pnl_vs_noise": pnl_noise, "pnl_vs_informed": pnl_inf, "informed_trade_prob": inf_trade,
                    "maker_pnl": (1 - game.lam) * pnl_noise + game.lam * pnl_inf,
                    # the maker's mixed strategy: every quote played with probability above 1%
                    "quotes": ";".join(f"{b}/{a}:{maker_row[q]:.3f}" for q, (b, a) in enumerate(game.QUOTES)
                                       if maker_row[q] > 0.01)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reservations", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", default="market.csv")
    args = ap.parse_args()
    cols = None
    rows = []
    for lam in LAMBDAS:
        game = MarketGame(lam, tuple(args.reservations))
        t0 = time.time()
        tree, sigma, iters, e_mbb, n_spec = solve(game)
        value = float(profile_value(tree, sigma))
        stats = per_card(game, tree, sigma)
        mean_pnl = sum(r["maker_pnl"] for r in stats) / len(stats)  # m is uniform on the 5 cards
        assert abs(mean_pnl - value) < 1e-9, (lam, mean_pnl, value)  # the enumeration agrees with the tree value
        mean_spread = sum(r["spread"] for r in stats) / len(stats)
        print(f"lambda={lam}: {iters} iterations ({time.time() - t0:.1f} s), exploitability {e_mbb:.4f} mbb "
              f"(below {SPEC_MBB} after {n_spec}), maker value {value:.6f}, mean spread {mean_spread:.4f}", flush=True)
        for r in stats:
            rows.append({"lambda": lam, "reservations": "/".join(map(str, args.reservations)),
                         "iterations": iters, "exploitability_mbb": e_mbb, "iterations_below_0.1_mbb": n_spec,
                         "maker_value": value, "mean_spread": mean_spread, **r})
            cols = list(rows[-1])
    with open(ROOT / "results" / args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    update_summary(rows)


def update_summary(rows):
    """results/market_summary.csv: one line per (noise reservations, lambda), shared by every run of this script
    (a run replaces the lines of its own reservation set), so the README can compare noise-trader settings."""
    path = ROOT / "results" / "market_summary.csv"
    head = ["reservations", "lambda", "iterations", "exploitability_mbb", "maker_value", "mean_spread"]
    new = {(r["reservations"], str(r["lambda"])): [r[h] for h in head] for r in rows}
    old = []
    if path.exists():
        with open(path) as f:
            next(f)
            old = [r for r in csv.reader(f) if r[0] not in {k[0] for k in new}]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(old + list(new.values()))


if __name__ == "__main__":
    main()
