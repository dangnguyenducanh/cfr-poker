import itertools

import numpy as np
import pytest

from cfr.best_response import best_response, exploitability, policy_to_array, profile_value
from cfr.games import Kuhn, kuhn_equilibrium
from cfr.tree import build_tree

TREE = build_tree(Kuhn())
GAME = Kuhn()


def recursive_value(sigma_dict, s=None):
    """Independent check: u_0 by plain recursion over game states (no flat tree involved)."""
    s = GAME.initial_state() if s is None else s
    if GAME.is_terminal(s):
        return GAME.utility(s)
    if GAME.is_chance(s):
        return sum(p * recursive_value(sigma_dict, GAME.next_state(s, o)) for o, p in GAME.chance_outcomes(s))
    probs = sigma_dict[GAME.infoset_key(s)]
    return sum(probs[k] * recursive_value(sigma_dict, GAME.next_state(s, a))
               for k, a in enumerate(GAME.legal_actions(s)))


def random_policy(rng):
    return {k: rng.dirichlet(np.ones(2)) for k in TREE.infoset_keys}


def test_profile_value_matches_recursion():
    rng = np.random.default_rng(0)
    for _ in range(5):
        pol = random_policy(rng)
        assert profile_value(TREE, policy_to_array(TREE, pol)) == pytest.approx(recursive_value(pol), abs=1e-12)


def test_best_response_equals_brute_force_over_pure_strategies():
    """Player b has 6 infosets x 2 actions = 64 pure strategies; the best response must equal the best of them."""
    rng = np.random.default_rng(1)
    for _ in range(4):
        pol = random_policy(rng)
        for b in (0, 1):
            mine = [k for i, k in enumerate(TREE.infoset_keys) if TREE.infoset_player[i] == b]
            best = -np.inf
            for choice in itertools.product([0, 1], repeat=len(mine)):
                trial = dict(pol)
                for k, c in zip(mine, choice):
                    trial[k] = np.eye(2)[c]
                u0 = recursive_value(trial)
                best = max(best, u0 if b == 0 else -u0)
            assert best_response(TREE, policy_to_array(TREE, pol), b)[0] == pytest.approx(best, abs=1e-12)


def test_uniform_policy_nashconv_is_11_over_12():
    sigma = policy_to_array(TREE, {})
    assert 2 * exploitability(TREE, sigma) == pytest.approx(11 / 12, abs=1e-12)


def test_always_first_action_nashconv_is_2():
    sigma = np.zeros((TREE.n_infosets, TREE.max_actions))
    sigma[:, 0] = 1.0  # always pass / check-fold
    assert 2 * exploitability(TREE, sigma) == pytest.approx(2.0, abs=1e-12)


def test_uniform_best_response_actions():
    """OpenSpiel's exploitability_test: BR against uniform, ties to the lowest action (K as player 0 passes)."""
    sigma = policy_to_array(TREE, {})
    expected = {
        0: {"J:": 1, "Q:": 1, "K:": 0, "J:pb": 0, "Q:pb": 1, "K:pb": 1},
        1: {"J:p": 1, "Q:p": 1, "K:p": 1, "J:b": 0, "Q:b": 1, "K:b": 1},
    }
    for b in (0, 1):
        _, cols = best_response(TREE, sigma, b)
        got = {k: TREE.infoset_actions[i][cols[i]] for i, k in enumerate(TREE.infoset_keys) if TREE.infoset_player[i] == b}
        assert got == expected[b]


@pytest.mark.parametrize("alpha", [0.0, 0.2, 1 / 3])
def test_analytic_equilibrium_has_zero_exploitability_and_value_minus_1_18(alpha):
    sigma = policy_to_array(TREE, kuhn_equilibrium(alpha))
    assert exploitability(TREE, sigma) == pytest.approx(0.0, abs=1e-12)
    assert profile_value(TREE, sigma) == pytest.approx(-1 / 18, abs=1e-12)


def test_perturbed_equilibrium_is_exploitable():
    pol = kuhn_equilibrium(0.2)
    pol["Q:b"] = [0.5, 0.5]  # call with Q more often than the equilibrium 1/3
    assert exploitability(TREE, policy_to_array(TREE, pol)) > 1e-3
