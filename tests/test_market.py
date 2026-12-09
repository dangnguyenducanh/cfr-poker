"""The toy market-making game (M6): rules by hand, the lambda = 0 case against brute force, engines agree."""
import csv
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from cfr import best_response, fast
from cfr.games import MarketGame
from cfr.reference import CFR
from cfr.tree import build_tree

RESULTS = Path(__file__).resolve().parent.parent / "results"
BUY, SELL = MarketGame.BUY, MarketGame.SELL


def test_tree_shape_of_the_spec_game():
    t = build_tree(MarketGame(0.5))
    # 5 maker infosets (own card) with 21 quotes, 5 x 21 = 105 informed-taker infosets (own card, quote) with 3 actions
    assert (t.n_infosets, t.max_actions, len(MarketGame.QUOTES)) == (110, 21, 21)
    assert sorted(set(t.infoset_n_actions.tolist())) == [3, 21]
    assert sum(1 for k in t.infoset_keys if k.startswith("m")) == 5
    # lambda = 0 has no informed taker at all, lambda = 1 no noise trader
    assert build_tree(MarketGame(0.0)).n_infosets == 5
    assert build_tree(MarketGame(1.0)).n_infosets == 110


def terminal(g, m, k, quote, who, act=None):
    return g.utility(((m, k), g.QUOTES.index(quote), who, act))


def test_payoffs_by_hand():
    """Maker holds 2, taker 5, so V = 7. Quote bid 4 / ask 8."""
    g = MarketGame(0.5)
    q = (4, 8)
    assert terminal(g, 2, 5, q, 0, g.BUY) == 8 - 7   # informed buys at 8: maker sold at 8, V = 7 -> +1
    assert terminal(g, 2, 5, q, 0, g.SELL) == 7 - 4  # informed sells at 4: maker bought at 4 -> +3
    assert terminal(g, 2, 5, q, 0, g.PASS) == 0
    who = lambda side, r: 1 + g.noise.index((side, r))  # noqa: E731
    assert terminal(g, 2, 5, q, who(BUY, 2)) == 1   # ask 8 <= 6 + 2: noise buys
    assert terminal(g, 2, 5, q, who(BUY, 1)) == 0   # ask 8 > 6 + 1: noise stays out
    assert terminal(g, 2, 5, q, who(SELL, 2)) == 3  # bid 4 >= 6 - 2: noise sells
    assert terminal(g, 2, 5, q, who(SELL, 1)) == 0  # bid 4 < 6 - 1: noise stays out
    # a loss for the maker: sold at 3 + 1 = ... quote (3, 4), V = 9 (cards 4 and 5), informed buys: 4 - 9
    assert terminal(g, 4, 5, (3, 4), 0, g.BUY) == 4 - 9


def test_players_know_only_what_they_should():
    g = MarketGame(0.5)
    # the maker's key does not depend on the taker's card, the taker's key not on the maker's card
    assert g.infoset_key(((2, 3), None, None, None)) == g.infoset_key(((2, 5), None, None, None))
    assert g.infoset_key(((2, 3), 7, 0, None)) == g.infoset_key(((4, 3), 7, 0, None))
    assert g.infoset_key(((2, 3), 7, 0, None)) != g.infoset_key(((2, 4), 7, 0, None))
    assert g.infoset_key(((2, 3), 7, 0, None)) != g.infoset_key(((2, 3), 8, 0, None))


def brute_force_best_quotes(m, reservations):
    """Quotes maximising the maker's expected P&L against noise traders only (lambda = 0), from the rules written
    down again here with exact fractions (no use of MarketGame)."""
    ev = m + Fraction(15 - m, 4)  # E[V | m]: the other card is uniform on the 4 remaining cards, mean (15 - m) / 4
    best, argmax = None, []
    for bid in range(3, 10):
        for ask in range(bid + 1, 10):
            pnl = Fraction(1, 2) * sum(Fraction(1, len(reservations)) * (ask - ev) for r in reservations if ask <= 6 + r) \
                + Fraction(1, 2) * sum(Fraction(1, len(reservations)) * (ev - bid) for r in reservations if bid >= 6 - r)
            if best is None or pnl > best:
                best, argmax = pnl, [(bid, ask)]
            elif pnl == best:
                argmax.append((bid, ask))
    return best, argmax


@pytest.mark.parametrize("reservations", [(1, 2, 3), (1, 2)])
def test_lambda_zero_equilibrium_is_the_brute_force_best_quote(reservations):
    g = MarketGame(0.0, reservations)
    tree = build_tree(g)
    solver = fast.FastCFR(tree, "cfr_plus")
    solver.run(3000)
    sigma = solver.average_sigma()
    assert 1000 * fast.exploitability(tree, sigma) < 0.1  # the M6 bar, mbb with 1 bb = 1 unit of V
    values = []
    for m in g.CARDS:
        best, argmax = brute_force_best_quotes(m, reservations)
        values.append(best)
        row = sigma[tree.infoset_keys.index(f"m{m}")]
        mass = sum(row[g.QUOTES.index(q)] for q in argmax)
        assert mass > 0.999, (m, argmax, mass)  # all (but a sliver of) the probability sits on the best quote(s)
    assert best_response.profile_value(tree, sigma) == pytest.approx(float(sum(values) / 5), abs=2e-4)


def test_fast_engine_equals_reference_engine_on_the_market_game():
    g = MarketGame(0.5)
    tree = build_tree(g)
    ref, fst = CFR(g, "cfr_plus"), fast.FastCFR(tree, "cfr_plus")
    for _ in range(5):
        ref.iterate()
    fst.run(5)
    for I, key in enumerate(tree.infoset_keys):
        n = tree.infoset_n_actions[I]
        np.testing.assert_allclose(fst.strategy_sum[I, :n], ref.strategy_sum[key], rtol=1e-10, atol=1e-12)
    sigma = fst.average_sigma()
    assert fast.exploitability(tree, sigma) == pytest.approx(best_response.exploitability(tree, sigma), abs=1e-12)


def test_committed_market_results_meet_the_bar_and_report_the_spread():
    for name in ("market.csv", "market_elastic.csv"):
        with open(RESULTS / name) as f:
            rows = list(csv.DictReader(f))
        assert {float(r["lambda"]) for r in rows} == {0.0, 0.25, 0.5, 0.75, 1.0}
        assert all(float(r["exploitability_mbb"]) < 0.1 for r in rows)  # SPEC M6: below 0.1 mbb for every lambda
        assert len(rows) == 25
        # the per-card enumeration is the same quantity as the tree value: mean of maker_pnl over cards = maker_value
        for lam in {r["lambda"] for r in rows}:
            these = [r for r in rows if r["lambda"] == lam]
            assert np.mean([float(r["maker_pnl"]) for r in these]) == pytest.approx(float(these[0]["maker_value"]), abs=1e-9)
