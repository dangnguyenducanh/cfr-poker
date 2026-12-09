"""Readable CFR and four variants: plain recursion over game states (the code to explain in an interview).

Follows Neller & Lanctot 2013 (Algorithm 1) with OpenSpiel's alternating update schedule
(SPEC Section 3.5). Chance is enumerated, never sampled.

The variants differ in only two places (SPEC Section 3.4): how the regret table is updated after a
player's pass (`update_regret`) and the weight w_t put on iteration t in the average strategy
(`averaging_weight`).

Tables are dicts: infoset key -> numpy array with one entry per legal action.
"""
import numpy as np


def regret_matching(regret):
    """Play actions in proportion to their positive regret; uniform if no regret is positive."""
    positive = np.maximum(regret, 0.0)
    total = positive.sum()
    if total > 0:
        return positive / total
    return np.full(len(regret), 1.0 / len(regret))


def expected_value(sigma, values):
    """v(h) = sum_a sigma(a) v(h.a), added up one action at a time from the left.

    Why a loop and not `sigma @ values`: floating-point sums depend on their order, and CFR is chaotic
    (a regret near zero changes sign, regret matching then jumps). Adding in OpenSpiel's order makes our
    numbers equal OpenSpiel's to ~1e-13 for 1000 iterations; any other order drifts away after ~100
    (scripts/roundoff_check.py shows this). A named function so that script can swap the order.
    """
    total = 0.0
    for p, v in zip(sigma, values):
        total += p * v
    return total


VARIANTS = ("cfr", "cfr_linavg", "cfr_plus", "lcfr", "dcfr")
ALPHA, BETA, GAMMA = 1.5, 0.0, 2.0  # DCFR parameters recommended by Brown & Sandholm 2019


def averaging_weight(variant, t):
    """w_t: how much iteration t counts in the average strategy."""
    if variant == "cfr":
        return 1.0  # every iteration counts the same
    if variant == "dcfr":
        return t ** GAMMA  # later iterations count more, and faster than linearly
    return float(t)  # linear averaging: iteration t counts t times


def update_regret(variant, new, t):
    """Cumulative regret after iteration t's pass for one infoset. `new` = old regret + this pass's regret,
    already summed over all histories of the infoset.

    That whole sum must exist before clipping or discounting: clipping each history's regret separately
    would give a different (wrong) algorithm.
    """
    if variant == "cfr_plus":
        return np.maximum(new, 0.0)  # regret-matching+: forget negative regret at once
    if variant == "lcfr":
        return new * (t / (t + 1.0))  # discount the whole past a little, so recent regret weighs more
    if variant == "dcfr":
        # positive regret discounted mildly (alpha), negative regret halved every time (beta = 0)
        return np.where(new >= 0, new * (t ** ALPHA / (t ** ALPHA + 1.0)), new * (t ** BETA / (t ** BETA + 1.0)))
    return new  # cfr and cfr_linavg: plain sum


class CFR:
    def __init__(self, game, variant="cfr"):
        assert variant in VARIANTS, variant
        self.game = game
        self.variant = variant
        self.t = 0
        self.regret = {}        # cumulative counterfactual regret R^T(I, a)
        self.strategy_sum = {}  # sum_t w_t * pi_i(I) * sigma^t(I, a); its normalisation is the average strategy
        self.strategy = {}      # current strategy sigma^t(I, .), from regret matching

    def _tables(self, key, n):
        if key not in self.regret:
            self.regret[key] = np.zeros(n)
            self.strategy_sum[key] = np.zeros(n)
            self.strategy[key] = np.full(n, 1.0 / n)  # sigma^1 is uniform
        return self.strategy[key]

    def iterate(self):
        """One CFR iteration = a pass for player 0, update, then a pass for player 1, update."""
        self.t += 1
        self.weight = averaging_weight(self.variant, self.t)  # w_t, the same for every node of this iteration
        for player in (0, 1):
            # Regret after this pass: starts as a copy of the old regret and every history of an infoset adds
            # its counterfactual regret to it. The strategy used inside the pass stays the old one
            # (self.strategy changes only below), as the algorithm requires.
            after = {}
            self._walk(self.game.initial_state(), player, 1.0, 1.0, 1.0, after)
            # Applied only after the whole pass: the sum over h in I must be complete first.
            for key, new in after.items():
                self.regret[key] = update_regret(self.variant, new, self.t)
                self.strategy[key] = regret_matching(self.regret[key])

    def _walk(self, s, i, reach_i, reach_opp, reach_chance, after):
        """Expected payoff for player i from state s under the current strategies (not reach-weighted).

        reach_i      = probability that player i's own actions lead to s,
        reach_opp    = the same for the opponent,
        reach_chance = the same for chance. pi_{-i} = reach_opp * reach_chance (kept as two numbers so
        the products are formed in the same order as OpenSpiel's, see expected_value).
        """
        g = self.game
        if g.is_terminal(s):
            u = g.utility(s)
            return u if i == 0 else -u
        if g.is_chance(s):
            value = 0.0
            for o, p in g.chance_outcomes(s):
                value += p * self._walk(g.next_state(s, o), i, reach_i, reach_opp, reach_chance * p, after)
            return value
        actions = g.legal_actions(s)
        key = g.infoset_key(s)
        sigma = self._tables(key, len(actions))
        if g.player(s) != i:  # opponent node: average over its strategy, its probability goes into reach_opp
            value = 0.0
            for k, a in enumerate(actions):
                value += sigma[k] * self._walk(g.next_state(s, a), i, reach_i, reach_opp * sigma[k], reach_chance, after)
            return value
        values = np.array([self._walk(g.next_state(s, a), i, reach_i * sigma[k], reach_opp, reach_chance, after)
                           for k, a in enumerate(actions)])
        node_value = expected_value(sigma, values)
        # r(I, a) = pi_{-i}(h) * (v(h.a) - v(h)): how much better action a would have been than the mix.
        if key not in after:
            after[key] = self.regret[key].copy()
        after[key] += (reach_opp * reach_chance) * (values - node_value)
        # Own reach weights the average strategy so that rarely reached infosets count less.
        self.strategy_sum[key] += (self.weight * reach_i) * sigma
        return node_value

    def average_strategy(self):
        """sigma_bar(I, a) = strategy_sum / its total; uniform when the infoset was never reached."""
        out = {}
        for key, s in self.strategy_sum.items():
            total = s.sum()
            out[key] = s / total if total > 0 else np.full(len(s), 1.0 / len(s))
        return out
