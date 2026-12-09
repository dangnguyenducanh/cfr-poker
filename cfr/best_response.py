"""Exact best response, expected value and exploitability on the flat tree (Section 3.7).

A strategy profile is one float64 array sigma[n_infosets, max_actions]; row I holds the
probabilities of the actions of infoset I (column = position in tree.infoset_actions[I]),
unused columns are zero. Each infoset belongs to one player, so one array covers both.
"""
import numpy as np

from .tree import CHANCE, DECISION, TERMINAL


def edge_probs(tree, sigma):
    """p[n] = probability of the edge parent -> n under chance and sigma (root: 1)."""
    p = np.ones(tree.n_nodes)
    par = tree.parent[1:]
    nodes = np.arange(1, tree.n_nodes)
    from_chance = tree.kind[par] == CHANCE
    p[nodes[from_chance]] = tree.child_prob[nodes[from_chance]]
    from_dec = tree.kind[par] == DECISION
    p[nodes[from_dec]] = sigma[tree.infoset[par[from_dec]], tree.child_pos[nodes[from_dec]]]
    return p


def reach_excluding(tree, p, b):
    """pi_{-b}(h): probability of reaching each node counting chance and the opponent of b only."""
    # b's own edges count as 1; chance edges (parent player -1) and the opponent's edges count as p.
    f = np.where(tree.player[tree.parent[1:]] == b, 1.0, p[1:])
    reach = np.ones(tree.n_nodes)
    for d in range(1, tree.n_levels):  # parents sit in an earlier level, so level order is enough
        a, z = tree.level_start[d], tree.level_start[d + 1]
        reach[a:z] = reach[tree.parent[a:z]] * f[a - 1:z - 1]
    return reach


def reach_full(tree, p):
    """pi(h): probability of reaching each node under chance and both players."""
    reach = np.ones(tree.n_nodes)
    for d in range(1, tree.n_levels):
        a, z = tree.level_start[d], tree.level_start[d + 1]
        reach[a:z] = reach[tree.parent[a:z]] * p[a:z]
    return reach


def infoset_reach(tree, sigma):
    """Probability that play reaches each infoset (sum over its histories, chance included)."""
    reach = reach_full(tree, edge_probs(tree, sigma))
    out = np.zeros(tree.n_infosets)
    dec = tree.kind == DECISION
    np.add.at(out, tree.infoset[dec], reach[dec])
    return out


def profile_value(tree, sigma):
    """u_0(sigma): player 0's expected payoff when both follow sigma."""
    p = edge_probs(tree, sigma)
    v = tree.utility.copy()
    for d in range(tree.n_levels - 1, 0, -1):  # children are folded into parents, deepest level first
        a, z = tree.level_start[d], tree.level_start[d + 1]
        np.add.at(v, tree.parent[a:z], p[a:z] * v[a:z])
    return v[0]


def best_response(tree, sigma, b, tol=1e-12):
    """Best response of player b against sigma's strategy for the other player.

    Returns (value, best_col): value = u_b(BR, sigma_{-b}) in b's own payoff, best_col[I] = column
    of the chosen action at each infoset of b (0 where unused). Ties go to the lowest column,
    where 'tie' means within tol (OpenSpiel breaks exact ties the same way).
    """
    p = edge_probs(tree, sigma)
    reach = reach_excluding(tree, p, b)
    sign = 1.0 if b == 0 else -1.0
    v = sign * tree.utility  # terminals: b's payoff; other nodes get filled below
    best_col = np.zeros(tree.n_infosets, dtype=np.int64)
    cols = np.arange(tree.max_actions)
    for d in range(tree.n_levels - 2, -1, -1):  # deepest decision level first
        a, z = tree.level_start[d], tree.level_start[d + 1]
        ca, cz = tree.level_start[d + 1], tree.level_start[d + 2]
        kids = np.arange(ca, cz)
        par = tree.parent[ca:cz]
        mine = (tree.kind[par] == DECISION) & (tree.player[par] == b)
        # Chance and opponent nodes: value = sum of probability * child value.
        np.add.at(v, par[~mine], p[kids[~mine]] * v[kids[~mine]])
        if not mine.any():
            continue
        # b's nodes: add up reach_{-b}(h) * v(child) over every history h of the infoset (whole level),
        # pick the best action per infoset, then each node takes the value of that action's child.
        q = np.zeros((tree.n_infosets, tree.max_actions))
        np.add.at(q, (tree.infoset[par[mine]], tree.child_pos[kids[mine]]), reach[par[mine]] * v[kids[mine]])
        ids = np.unique(tree.infoset[par[mine]])
        valid = cols[None, :] < tree.infoset_n_actions[ids][:, None]
        qi = np.where(valid, q[ids], -np.inf)
        best_col[ids] = np.argmax(qi >= qi.max(axis=1, keepdims=True) - tol, axis=1)  # first near-max column
        nodes = np.arange(a, z)
        own = nodes[(tree.kind[a:z] == DECISION) & (tree.player[a:z] == b)]
        v[own] = v[tree.child_start[own] + best_col[tree.infoset[own]]]
    return v[0], best_col


def exploitability(tree, sigma):
    """(u_0(BR(sigma_1), sigma_1) + u_1(sigma_0, BR(sigma_0))) / 2, in chips. Zero at a Nash equilibrium."""
    return (best_response(tree, sigma, 0)[0] + best_response(tree, sigma, 1)[0]) / 2


def policy_to_array(tree, policy):
    """{infoset_key: probabilities} -> sigma array. Missing infosets become uniform."""
    sigma = np.zeros((tree.n_infosets, tree.max_actions))
    for i, key in enumerate(tree.infoset_keys):
        n = tree.infoset_n_actions[i]
        sigma[i, :n] = policy[key] if key in policy else 1.0 / n
    return sigma
