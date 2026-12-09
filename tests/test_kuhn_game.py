import itertools

import numpy as np

from cfr.games import Kuhn
from cfr.tree import CHANCE, DECISION, TERMINAL, build_tree

J, Q, K = 0, 1, 2


def test_tree_counts():
    t = build_tree(Kuhn())
    assert t.n_nodes == 58
    assert (t.kind == TERMINAL).sum() == 30
    assert (t.kind == DECISION).sum() == 24
    assert (t.kind == CHANCE).sum() == 4
    assert t.n_infosets == 12
    assert set(t.infoset_n_actions) == {2}


def test_tree_is_breadth_first():
    t = build_tree(Kuhn())
    assert (t.parent[1:] < np.arange(1, t.n_nodes)).all()
    for n in np.nonzero(t.n_children)[0]:
        kids = np.arange(t.child_start[n], t.child_start[n] + t.n_children[n])
        assert (t.parent[kids] == n).all() and list(t.child_pos[kids]) == list(range(t.n_children[n]))
    # level d is exactly the nodes at depth d
    depth = np.zeros(t.n_nodes, int)
    for n in range(1, t.n_nodes):
        depth[n] = depth[t.parent[n]] + 1
    for d in range(t.n_levels):
        assert (depth[t.level_start[d]:t.level_start[d + 1]] == d).all()


def test_payoffs_all_sequences_and_deals():
    """Neller & Lanctot 2013 section 3.1 payoff table, written out by hand (player 0's payoff)."""
    g = Kuhn()
    for c0, c1 in itertools.permutations([J, Q, K], 2):
        higher = 1 if c0 > c1 else -1  # +1 when player 0 holds the higher card
        expected = {
            "pp": higher * 1,    # both check: showdown for the antes
            "pbp": -1,           # p0 checks, p1 bets, p0 folds: p1 wins p0's ante
            "pbb": higher * 2,   # p0 checks, p1 bets, p0 calls: showdown for 2
            "bp": +1,            # p0 bets, p1 folds: p0 wins p1's ante
            "bb": higher * 2,    # bet and call: showdown for 2
        }
        for hist, u in expected.items():
            s = ((c0, c1), hist)
            assert g.is_terminal(s)
            assert g.utility(s) == u, (c0, c1, hist)


def test_non_terminal_histories_and_infoset_keys():
    g = Kuhn()
    for hist in ["", "p", "b", "pb"]:
        assert not g.is_terminal(((J, Q), hist))
    assert g.infoset_key(((Q, K), "")) == "Q:"
    assert g.infoset_key(((Q, K), "p")) == "K:p"     # player 1 sees its own card only
    assert g.infoset_key(((Q, K), "pb")) == "Q:pb"   # player 0 again
    assert g.player(((Q, K), "pb")) == 0 and g.player(((Q, K), "b")) == 1
