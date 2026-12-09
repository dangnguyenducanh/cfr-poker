"""The numba engine against the readable engine, and the Monte Carlo solvers against exact CFR."""
import numpy as np
import pytest

from cfr import best_response, fast
from cfr.games import Kuhn, Leduc
from cfr.mccfr import ESMCCFR
from cfr.reference import CFR, VARIANTS, regret_matching
from cfr.tree import build_tree

GAMES = {"kuhn": Kuhn(), "leduc": Leduc()}
TREES = {k: build_tree(g) for k, g in GAMES.items()}


def ref_table(tree, tables):
    """dict infoset key -> array  ->  array [n_infosets, max_actions]."""
    out = np.zeros((tree.n_infosets, tree.max_actions))
    for I, key in enumerate(tree.infoset_keys):
        if key in tables:
            out[I, :len(tables[key])] = tables[key]
    return out


# ---- full-tree CFR: fast == reference ---------------------------------------------------------------------

@pytest.mark.parametrize("game,T", [("kuhn", 200), ("leduc", 20)])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fast_cfr_equals_reference(game, T, variant):
    tree = TREES[game]
    ref, fst = CFR(GAMES[game], variant), fast.FastCFR(tree, variant)
    for _ in range(T):
        ref.iterate()
    fst.run(T)
    want_sum, want_regret = ref_table(tree, ref.strategy_sum), ref_table(tree, ref.regret)
    np.testing.assert_allclose(fst.strategy_sum, want_sum, rtol=1e-10, atol=0)
    # regret entries can be exactly 0 on one side and 1e-17 on the other: absolute tolerance for them
    np.testing.assert_allclose(fst.regret, want_regret, rtol=1e-10, atol=1e-12)


def test_fast_run_in_pieces_equals_one_run():
    """run(a) then run(b) = run(a + b): the iteration counter t (which sets the discount) carries over."""
    tree = TREES["kuhn"]
    one, two = fast.FastCFR(tree, "dcfr"), fast.FastCFR(tree, "dcfr")
    one.run(300)
    two.run(120)
    two.run(180)
    np.testing.assert_array_equal(one.strategy_sum, two.strategy_sum)


# ---- best response: fast == reference ---------------------------------------------------------------------

@pytest.mark.parametrize("game", ["kuhn", "leduc"])
def test_fast_best_response_equals_reference_on_random_policies(game):
    tree, rng = TREES[game], np.random.default_rng(7)
    for _ in range(5):
        sigma = np.zeros((tree.n_infosets, tree.max_actions))
        for I in range(tree.n_infosets):
            m = tree.infoset_n_actions[I]
            sigma[I, :m] = rng.dirichlet(np.ones(m))
        assert fast.exploitability(tree, sigma) == pytest.approx(best_response.exploitability(tree, sigma), abs=1e-12)


@pytest.mark.parametrize("game,nashconv", [("kuhn", 11 / 12), ("leduc", 4.747222222222222)])
def test_fast_best_response_reference_values(game, nashconv):
    """Uniform play: NashConv = 2 * exploitability, published values (OpenSpiel exploitability_test.py).
    Uniform play has many exact ties in the best response, so this also covers the tie rule."""
    tree = TREES[game]
    sigma = np.zeros((tree.n_infosets, tree.max_actions))
    for I in range(tree.n_infosets):
        sigma[I, :tree.infoset_n_actions[I]] = 1.0 / tree.infoset_n_actions[I]
    assert 2 * fast.exploitability(tree, sigma) == pytest.approx(nashconv, abs=1e-12)


# ---- external-sampling MCCFR ------------------------------------------------------------------------------

def start_regrets(tree):
    """A fixed cumulative-regret table with mixed signs: regret matching on it gives a lopsided strategy with some
    actions at probability 0, so a wrong sampling distribution or a wrong regret matching would show."""
    rng = np.random.default_rng(11)
    table = np.zeros((tree.n_infosets, tree.max_actions))
    for I in range(tree.n_infosets):
        m = tree.infoset_n_actions[I]
        table[I, :m] = rng.uniform(-0.3, 1.0, m)
    return table


def exact_first_pass_regret(game, tree, table, player):
    """Regret that one exact CFR pass of `player` adds to the strategy regret_matching(table)."""
    cfr, after = CFR(game, "cfr"), {}
    cfr.weight = 1.0  # averaging weight, set by iterate() normally
    for I, key in enumerate(tree.infoset_keys):
        m = tree.infoset_n_actions[I]
        cfr.regret[key], cfr.strategy_sum[key] = table[I, :m].copy(), np.zeros(m)
        cfr.strategy[key] = regret_matching(table[I, :m])
    cfr._walk(game.initial_state(), player, 1.0, 1.0, 1.0, after)
    return ref_table(tree, after) - table


def assert_unbiased(draw, game_name, table, player, n):
    """Mean of `n` sampled regrets (draw() = the regret one traversal adds) equals the exact CFR regret within
    7 standard errors (Lanctot et al. 2009, Lemma 1). Standard error from 20 batch means. A wrong chance or
    opponent sampling distribution, a missing sample or a sign error moves the mean by many standard errors."""
    game, tree = GAMES[game_name], TREES[game_name]
    exact = exact_first_pass_regret(game, tree, table, player)
    batches = np.zeros((20, tree.n_infosets, tree.max_actions))
    for k in range(n):
        batches[k * 20 // n] += draw()
    batches /= n // 20
    mean, se = batches.mean(axis=0), batches.std(axis=0, ddof=1) / np.sqrt(20)
    mine = (tree.infoset_player == player)[:, None]
    bad = (np.abs(mean - exact) > 7 * se + 1e-9) & mine
    assert not bad.any(), (game_name, player, np.argwhere(bad)[:3])
    assert np.abs(exact[mine[:, 0]]).max() > 0.01  # the comparison is not between two zero tables


@pytest.mark.parametrize("player", [0, 1])
def test_reference_es_mccfr_regret_is_unbiased(player):
    game, tree = GAMES["kuhn"], TREES["kuhn"]
    table, solver = start_regrets(tree), ESMCCFR(game, seed=1)
    for I, key in enumerate(tree.infoset_keys):
        solver.regret[key], solver.strategy_sum[key] = np.zeros(tree.infoset_n_actions[I]), np.zeros(tree.infoset_n_actions[I])

    def draw():
        for I, key in enumerate(tree.infoset_keys):
            solver.regret[key] = table[I, :tree.infoset_n_actions[I]].copy()
        solver._traverse(game.initial_state(), player)
        return ref_table(tree, solver.regret) - table

    assert_unbiased(draw, "kuhn", table, player, 20000)


@pytest.mark.parametrize("game_name,n", [("kuhn", 20000), ("leduc", 200000)])
@pytest.mark.parametrize("player", [0, 1])
def test_fast_es_mccfr_regret_is_unbiased(game_name, n, player):
    tree = TREES[game_name]
    table, solver = start_regrets(tree), fast.FastES(tree, seed=2)

    def draw():
        solver.regret[:] = table
        fast._es_traverse(0, 0, player, tree.kind, tree.player, tree.infoset, tree.child_start, tree.n_children,
                          tree.child_prob, tree.utility, solver.regret, solver.strategy_sum, solver.pol, solver.cv)
        return solver.regret - table

    assert_unbiased(draw, game_name, table, player, n)


def mbb(game_name, sigma):
    return 1000 * fast.exploitability(TREES[game_name], sigma)


def test_reference_es_mccfr_kuhn_seed0_below_15_mbb_at_1e5():
    """SPEC acceptance (OpenSpiel's C++ solver gets 2.4-3.2 mbb here)."""
    solver = ESMCCFR(GAMES["kuhn"], seed=0)
    for _ in range(100_000):
        solver.iterate()
    e = mbb("kuhn", best_response.policy_to_array(TREES["kuhn"], solver.average_strategy()))
    assert e < 15, e


def test_fast_es_mccfr_improves_and_same_seed_repeats():
    tree = TREES["leduc"]
    a, b = fast.FastES(tree, seed=3), None
    a.run(20000)
    first = a.strategy_sum.copy()
    b = fast.FastES(tree, seed=3)
    b.run(20000)
    np.testing.assert_array_equal(first, b.strategy_sum)  # seeded: the same run twice gives the same numbers
    assert mbb("leduc", a.average_sigma()) < 0.3 * 2373.611  # uniform play is 2373.6 mbb


def test_fast_es_mccfr_approaches_kuhn_equilibrium():
    tree = TREES["kuhn"]
    solver = fast.FastES(tree, seed=0)
    solver.run(300_000)
    assert mbb("kuhn", solver.average_sigma()) < 5


@pytest.mark.parametrize("variant", VARIANTS)
def test_vectorised_schedule_equals_scalar_schedule(variant):
    got = fast.schedules(variant, 7, 50)
    want = np.array([fast.schedule(variant, t) for t in range(7, 57)])
    np.testing.assert_array_equal(got, want)  # exactly equal, not just close: chaos amplifies a last-bit gap
