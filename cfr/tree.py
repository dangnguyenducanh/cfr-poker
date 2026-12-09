"""Walk a game once and store it as flat numpy arrays (breadth-first order).

Why flat arrays: best response, expected value and (later) the numba solvers become
loops over contiguous index ranges instead of recursion over Python objects.
Breadth-first order gives two properties the code relies on:
  * a parent always has a smaller index than its children, and a node's children are contiguous;
  * every depth is one contiguous index range [level_start[d], level_start[d+1]).
"""
from dataclasses import dataclass

import numpy as np

TERMINAL, CHANCE, DECISION = 0, 1, 2


@dataclass
class Tree:
    kind: np.ndarray            # int8: TERMINAL / CHANCE / DECISION
    player: np.ndarray          # int8: acting player at decision nodes, -1 otherwise
    infoset: np.ndarray         # int32: infoset id at decision nodes, -1 otherwise
    child_start: np.ndarray     # int32: index of the first child (-1 for terminals)
    n_children: np.ndarray      # int32
    child_prob: np.ndarray      # float64: chance probability of this node given its parent (1.0 otherwise)
    utility: np.ndarray         # float64: player 0's payoff at terminals, 0 elsewhere
    parent: np.ndarray          # int32: parent index (-1 for the root)
    child_pos: np.ndarray       # int32: position among the parent's children (= column in strategy arrays)
    edge_action: np.ndarray     # int32: action id (or chance outcome) on the edge from the parent
    level_start: np.ndarray     # int32: depth d occupies [level_start[d], level_start[d+1])
    infoset_player: np.ndarray  # int32
    infoset_n_actions: np.ndarray  # int32
    infoset_keys: list          # list[str], Python side only
    infoset_actions: list       # list[list[int]]: action id of each column, per infoset

    @property
    def n_nodes(self):
        return len(self.kind)

    @property
    def n_infosets(self):
        return len(self.infoset_keys)

    @property
    def max_actions(self):
        return int(self.infoset_n_actions.max())

    @property
    def n_levels(self):
        return len(self.level_start) - 1


def build_tree(game):
    states = [game.initial_state()]
    depth = [0]
    parent, child_pos, edge_action, child_prob = [-1], [-1], [-1], [1.0]
    kind, player, infoset, child_start, n_children, utility = [], [], [], [], [], []
    keys, key_id, key_info = [], {}, []  # infoset bookkeeping; key_info = (player, depth, actions)

    i = 0
    while i < len(states):  # the list grows while we scan it: this is the breadth-first queue
        s = states[i]
        if game.is_terminal(s):
            kind.append(TERMINAL); player.append(-1); infoset.append(-1)
            child_start.append(-1); n_children.append(0); utility.append(game.utility(s))
            i += 1
            continue
        if game.is_chance(s):
            moves = game.chance_outcomes(s)
            kind.append(CHANCE); player.append(-1); infoset.append(-1)
        else:
            moves = [(a, 1.0) for a in game.legal_actions(s)]
            p = game.player(s)
            key = game.infoset_key(s)
            actions = [a for a, _ in moves]
            if key not in key_id:
                key_id[key] = len(keys)
                keys.append(key)
                key_info.append((p, depth[i], actions))
            else:
                # The solvers add up values over an infoset one depth level at a time,
                # so all nodes of an infoset must sit at the same depth with the same actions.
                assert key_info[key_id[key]] == (p, depth[i], actions), key
            kind.append(DECISION); player.append(p); infoset.append(key_id[key])
        utility.append(0.0)
        child_start.append(len(states)); n_children.append(len(moves))
        for pos, (a, prob) in enumerate(moves):
            states.append(game.next_state(s, a))
            depth.append(depth[i] + 1)
            parent.append(i); child_pos.append(pos); edge_action.append(a); child_prob.append(prob)
        i += 1

    depth = np.array(depth)
    n_levels = depth.max() + 1
    assert (np.diff(depth) >= 0).all()  # breadth-first => depth never decreases
    level_start = np.searchsorted(depth, np.arange(n_levels + 1)).astype(np.int32)
    return Tree(
        kind=np.array(kind, np.int8), player=np.array(player, np.int8),
        infoset=np.array(infoset, np.int32), child_start=np.array(child_start, np.int32),
        n_children=np.array(n_children, np.int32), child_prob=np.array(child_prob),
        utility=np.array(utility), parent=np.array(parent, np.int32),
        child_pos=np.array(child_pos, np.int32), edge_action=np.array(edge_action, np.int32),
        level_start=level_start,
        infoset_player=np.array([k[0] for k in key_info], np.int32),
        infoset_n_actions=np.array([len(k[2]) for k in key_info], np.int32),
        infoset_keys=keys, infoset_actions=[k[2] for k in key_info],
    )
