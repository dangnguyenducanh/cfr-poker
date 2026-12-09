import numpy as np
import pytest

from cfr.best_response import exploitability, policy_to_array
from cfr.games import Kuhn, kuhn_equilibrium
from cfr.reference import CFR, regret_matching
from cfr.tree import build_tree
from kuhn import family_check

TREE = build_tree(Kuhn())


def test_regret_matching():
    assert regret_matching(np.array([3.0, 1.0])) == pytest.approx([0.75, 0.25])
    assert regret_matching(np.array([-2.0, 1.0])) == pytest.approx([0.0, 1.0])  # negative regret is ignored
    assert regret_matching(np.array([-1.0, -2.0])) == pytest.approx([0.5, 0.5])  # nothing positive: uniform


def test_first_iteration_matches_openspiel_table():
    s = CFR(Kuhn()); s.iterate()
    # SPEC 5.0 (measured with OpenSpiel): Kuhn CFR t=1 -> 458.333 mbb (= the uniform policy's exploitability)
    e = 1000 * exploitability(TREE, policy_to_array(TREE, s.average_strategy()))
    assert e == pytest.approx(458.333, rel=1e-5)


def test_t1000_matches_openspiel_value():
    s = CFR(Kuhn())
    for _ in range(1000):
        s.iterate()
    e = 1000 * exploitability(TREE, policy_to_array(TREE, s.average_strategy()))
    assert e == pytest.approx(0.937617, rel=1e-5)


def test_against_live_openspiel_at_t10():
    pyspiel = pytest.importorskip("pyspiel")
    from open_spiel.python.algorithms import exploitability as os_expl
    from open_spiel.python.algorithms import cfr as os_cfr
    os_solver = os_cfr.CFRSolver(pyspiel.load_game("kuhn_poker"))  # Python solver: alternating updates by default
    ours = CFR(Kuhn())
    for t in range(1, 11):
        os_solver.evaluate_and_update_policy(); ours.iterate()
        os_e = os_expl.exploitability(pyspiel.load_game("kuhn_poker"), os_solver.average_policy())
        my_e = exploitability(TREE, policy_to_array(TREE, ours.average_strategy()))
        assert my_e == pytest.approx(os_e, rel=1e-6, abs=1e-12), t


def test_family_check_accepts_analytic_equilibrium_and_rejects_a_wrong_one():
    alpha, dev = family_check(TREE, kuhn_equilibrium(0.25))
    assert alpha == 0.25 and dev < 1e-12
    bad = kuhn_equilibrium(0.25)
    bad["K:p"] = [0.5, 0.5]
    assert family_check(TREE, bad)[1] == pytest.approx(0.5)


def test_cfr_average_strategy_approaches_equilibrium():
    s = CFR(Kuhn())
    for _ in range(3000):
        s.iterate()
    alpha, dev = family_check(TREE, s.average_strategy())
    assert 0 <= alpha <= 1 / 3 and dev < 0.02
