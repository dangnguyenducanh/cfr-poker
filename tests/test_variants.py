"""The five CFR variants against OpenSpiel: the published table and live, iteration by iteration."""
import pytest

from cfr.best_response import exploitability, policy_to_array
from cfr.games import Kuhn, Leduc
from cfr.reference import CFR, VARIANTS, averaging_weight, update_regret
from cfr.tree import build_tree
from openspiel_table import TABLE
import numpy as np

GAMES = {"kuhn": Kuhn(), "leduc": Leduc()}  # Leduc with suits: same infosets as OpenSpiel
TREES = {k: build_tree(g) for k, g in GAMES.items()}


def mbb(game, solver):
    tree = TREES[game]
    return 1000 * exploitability(tree, policy_to_array(tree, solver.average_strategy()))


def run(game, variant, checkpoints):
    s, out = CFR(GAMES[game], variant), {}
    for t in range(1, max(checkpoints) + 1):
        s.iterate()
        if t in checkpoints:
            out[t] = mbb(game, s)
    return out


@pytest.mark.parametrize("variant", ["cfr", "cfr_plus", "lcfr", "dcfr"])
def test_kuhn_matches_openspiel_table(variant):
    ref = TABLE[("kuhn", variant)]
    got = run("kuhn", variant, set(ref))
    for t, v in ref.items():
        assert got[t] == pytest.approx(v, rel=1e-5), (variant, t)


@pytest.mark.parametrize("variant", ["cfr", "cfr_plus", "lcfr", "dcfr"])
def test_leduc_matches_openspiel_table_early(variant):
    # t = 1 and 10 only here (fast); t = 100 and 1000 are checked on the committed results in test_results.py.
    got = run("leduc", variant, {1, 10})
    for t in (1, 10):
        assert got[t] == pytest.approx(TABLE[("leduc", variant)][t], rel=1e-5), (variant, t)


def openspiel_solver(variant, game):
    from open_spiel.python.algorithms import cfr, discounted_cfr
    return {
        "cfr": lambda: cfr.CFRSolver(game),
        "cfr_linavg": lambda: cfr._CFRSolver(game, regret_matching_plus=False, alternating_updates=True,
                                             linear_averaging=True),
        "cfr_plus": lambda: cfr.CFRPlusSolver(game),
        "lcfr": lambda: discounted_cfr.LCFRSolver(game),
        "dcfr": lambda: discounted_cfr.DCFRSolver(game),
    }[variant]()


@pytest.mark.parametrize("game,iters", [("kuhn", 30), ("leduc", 8)])
@pytest.mark.parametrize("variant", VARIANTS)
def test_live_openspiel_every_iteration(game, iters, variant):
    """Same exploitability at every one of the first iterations, for every variant (incl. cfr_linavg,
    which has no table entry). Catches a wrong discount, a wrong clip (per history instead of per infoset)
    and a wrong averaging weight. Late iterations are chaotic for lcfr/dcfr, see test_results.py."""
    pyspiel = pytest.importorskip("pyspiel")
    from open_spiel.python.algorithms import exploitability as os_expl
    g = pyspiel.load_game("kuhn_poker" if game == "kuhn" else "leduc_poker")
    theirs, ours = openspiel_solver(variant, g), CFR(GAMES[game], variant)
    for t in range(1, iters + 1):
        theirs.evaluate_and_update_policy(); ours.iterate()
        expected = 1000 * os_expl.exploitability(g, theirs.average_policy())
        assert mbb(game, ours) == pytest.approx(expected, rel=1e-6), (variant, t)


def test_regret_updates_on_a_hand_example():
    new, t = np.array([-3.0, -2.0]), 3  # `new` = old regret + this pass's regret, summed over the infoset
    assert update_regret("cfr", new, t) == pytest.approx([-3, -2])
    assert update_regret("cfr_linavg", new, t) == pytest.approx([-3, -2])
    assert update_regret("cfr_plus", new, t) == pytest.approx([0, 0])  # clipped at zero
    assert update_regret("lcfr", new, t) == pytest.approx([-3 * 3 / 4, -2 * 3 / 4])  # times t/(t+1)
    assert update_regret("dcfr", new, t) == pytest.approx([-1.5, -1.0])  # beta = 0: factor t^0/(t^0+1) = 1/2
    mixed = np.array([-1.0, 2.0])  # negative halved, positive times t^1.5/(t^1.5+1)
    f = 3 ** 1.5 / (3 ** 1.5 + 1)
    assert update_regret("dcfr", mixed, t) == pytest.approx([-0.5, 2 * f])
    assert update_regret("dcfr", np.array([0.0]), t) == pytest.approx([0.0])  # zero counts as positive, stays zero


def test_averaging_weights():
    assert [averaging_weight(v, 4) for v in VARIANTS] == [1.0, 4.0, 4.0, 4.0, 16.0]
