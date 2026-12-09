import re

import numpy as np
import pytest

from cfr.best_response import exploitability, policy_to_array, profile_value
from cfr.games import Leduc
from cfr.tree import CHANCE, DECISION, TERMINAL, build_tree

FOLD, CALL, RAISE = 0, 1, 2
G = Leduc()
TREE = build_tree(G)
MERGED = build_tree(Leduc(merge_suits=True))


def play(*moves):
    """Apply moves from the root: card ids at chance states, action ids elsewhere."""
    s = G.initial_state()
    for m in moves:
        s = G.next_state(s, m)
    return s


def test_tree_counts_match_openspiel():
    assert TREE.n_nodes == 9457
    assert (TREE.kind == TERMINAL).sum() == 5520
    assert (TREE.kind == DECISION).sum() == 3780
    assert (TREE.kind == CHANCE).sum() == 157
    assert TREE.n_infosets == 936  # OpenSpiel's count, suits kept apart (the default)
    assert MERGED.n_infosets == 288  # suit-mirror infosets share one table (SPEC 3.2)
    assert MERGED.n_nodes == TREE.n_nodes


def test_raise_sizes_two_then_four():
    s = play(0, 2, RAISE)  # round 1, player 0 raises: calls the 1 ante, adds 2
    assert (s[3], s[4]) == (3, 1)
    s = play(0, 2, CALL, CALL, 4, CALL, RAISE)  # round 1 checked through; in round 2 player 0 checks, then player 1 raises 4
    assert (s[3], s[4]) == (1, 1 + 4)  # player 1 raised in round 2: ante 1 + raise 4


def test_at_most_two_raises_per_round():
    s = play(0, 2, RAISE, RAISE)
    assert G.legal_actions(s) == [FOLD, CALL]  # third raise not allowed
    s = play(0, 2, CALL, CALL, 4, RAISE, RAISE)  # round 2 as well
    assert G.legal_actions(s) == [FOLD, CALL]
    assert G.legal_actions(play(0, 2, RAISE)) == [FOLD, CALL, RAISE]  # one raise so far: re-raise is fine


def test_fold_only_when_facing_a_raise():
    assert G.legal_actions(play(0, 2)) == [CALL, RAISE]  # opening: no fold
    assert G.legal_actions(play(0, 2, CALL)) == [CALL, RAISE]  # after a check: no fold
    assert G.legal_actions(play(0, 2, CALL, CALL, 4)) == [CALL, RAISE]  # round 2 opening


def test_pot_after_raise_raise_call_is_ten():
    s = play(0, 2, RAISE, RAISE, CALL)
    assert s[3] + s[4] == 10  # OpenSpiel prints "Pot: 10" for this sequence
    assert G.is_chance(s)  # round 1 over: the public card is dealt next


def test_round_two_player_zero_opens_again():
    s = play(0, 2, CALL, CALL, 4)
    assert G.player(s) == 0 and not G.is_chance(s)


def test_showdown_pair_beats_higher_card_and_equal_ranks_split():
    # player 0 holds J (id 0), player 1 holds K (id 4); public J (id 1): player 0 pairs and wins the 1-chip ante
    assert G.utility(play(0, 4, CALL, CALL, 1, CALL, CALL)) == 1.0
    # same hands, public Q (id 2): nobody pairs, K beats J, player 0 loses 1
    assert G.utility(play(0, 4, CALL, CALL, 2, CALL, CALL)) == -1.0
    # both hold a J (ids 0, 1), public K: equal ranks split
    assert G.utility(play(0, 1, CALL, CALL, 4, CALL, CALL)) == 0.0
    # pair of the public rank beats a higher private card even after raises (pot 10 + 4 + 4)
    assert G.utility(play(1, 4, RAISE, CALL, 0, RAISE, CALL)) == 1 + 2 + 4  # p0 pairs: wins the 7 chips p1 put in


def test_fold_payoffs():
    assert G.utility(play(0, 2, RAISE, FOLD)) == 1.0  # player 1 folds the ante
    assert G.utility(play(0, 2, CALL, RAISE, FOLD)) == -1.0  # player 0 folds the ante
    assert G.utility(play(0, 2, CALL, CALL, 4, RAISE, FOLD)) == 1.0


def test_infoset_keys_hide_the_opponent_card_and_optionally_the_suit():
    # player 1 holds Q (id 2 or 3); which J player 0 holds (id 0 or 1) is hidden from them either way
    assert G.infoset_key(play(0, 2, CALL)) == "Q0|:c" == G.infoset_key(play(1, 2, CALL))
    assert G.infoset_key(play(0, 3, CALL)) == "Q1|:c"  # suited keys: the two Qs are different infosets
    m = Leduc(merge_suits=True)
    assert m.infoset_key(play(0, 2, CALL)) == "Q|:c" == m.infoset_key(play(0, 3, CALL))
    assert G.infoset_key(play(4, 2, CALL, CALL, 0)) == "K0|J0:cc/"  # player 0, round 2, nothing played yet


def test_merged_suits_play_the_same_game():
    # same tree, same payoffs; only the grouping of nodes into infosets differs
    for a in ("kind", "n_children", "utility", "child_prob"):
        assert (getattr(TREE, a) == getattr(MERGED, a)).all()


@pytest.mark.parametrize("tree", [TREE, MERGED], ids=["suited", "merged"])
def test_uniform_and_first_action_nashconv(tree):
    sigma = policy_to_array(tree, {})  # all infosets uniform
    assert 2 * exploitability(tree, sigma) == pytest.approx(4.747222222222222, abs=1e-12)  # OpenSpiel test value
    first = np.zeros((tree.n_infosets, tree.max_actions)); first[:, 0] = 1  # always the first legal action
    assert 2 * exploitability(tree, first) == pytest.approx(2.0, abs=1e-12)


def test_lockstep_walk_against_openspiel():
    pyspiel = pytest.importorskip("pyspiel")
    game = pyspiel.load_game("leduc_poker")
    n_seen = 0

    def walk(mine, theirs):
        nonlocal n_seen
        n_seen += 1
        assert G.is_terminal(mine) == theirs.is_terminal()
        assert G.is_chance(mine) == theirs.is_chance_node()
        if not theirs.is_terminal():  # OpenSpiel pays the pot out at the end, so it shows 0 there
            assert mine[3] + mine[4] == int(re.search(r"Pot: (\d+)", str(theirs)).group(1))
        if G.is_terminal(mine):
            assert G.utility(mine) == theirs.returns()[0]
            return
        if G.is_chance(mine):
            assert G.chance_outcomes(mine) == theirs.chance_outcomes()
            moves = [o for o, _ in G.chance_outcomes(mine)]
        else:
            assert G.player(mine) == theirs.current_player()
            assert G.legal_actions(mine) == theirs.legal_actions()
            moves = G.legal_actions(mine)
        for a in moves:
            walk(G.next_state(mine, a), theirs.child(a))

    walk(G.initial_state(), game.new_initial_state())
    assert n_seen == 9457
