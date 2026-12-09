"""Readable vanilla CFR: plain recursion over game states (the code to explain in an interview).

Follows Neller & Lanctot 2013 (Algorithm 1) with OpenSpiel's alternating update schedule
(SPEC Section 3.5). Chance is enumerated, never sampled.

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


class CFR:
    def __init__(self, game):
        self.game = game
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
        for player in (0, 1):
            new_regret = {}  # regrets of this pass, summed over all histories of each infoset
            self._walk(self.game.initial_state(), player, 1.0, 1.0, new_regret)
            # Applied only after the whole pass: the sum over h in I must be complete first.
            for key, r in new_regret.items():
                self.regret[key] += r
                self.strategy[key] = regret_matching(self.regret[key])

    def _walk(self, s, i, reach_i, reach_opp, new_regret):
        """Expected payoff for player i from state s under the current strategies (not reach-weighted).

        reach_i   = probability that player i's own actions lead to s,
        reach_opp = probability that chance and the opponent lead to s (pi_{-i}).
        """
        g = self.game
        if g.is_terminal(s):
            u = g.utility(s)
            return u if i == 0 else -u
        if g.is_chance(s):
            return sum(p * self._walk(g.next_state(s, o), i, reach_i, reach_opp * p, new_regret)
                       for o, p in g.chance_outcomes(s))
        actions = g.legal_actions(s)
        key = g.infoset_key(s)
        sigma = self._tables(key, len(actions))
        if g.player(s) != i:  # opponent node: average over its strategy, its probability goes into reach_opp
            return sum(sigma[k] * self._walk(g.next_state(s, a), i, reach_i, reach_opp * sigma[k], new_regret)
                       for k, a in enumerate(actions))
        values = np.array([self._walk(g.next_state(s, a), i, reach_i * sigma[k], reach_opp, new_regret)
                           for k, a in enumerate(actions)])
        node_value = sigma @ values
        # r(I, a) = pi_{-i}(h) * (v(h.a) - v(h)): how much better action a would have been than the mix.
        new_regret.setdefault(key, np.zeros(len(actions)))
        new_regret[key] += reach_opp * (values - node_value)
        # Own reach weights the average strategy so that rarely reached infosets count less.
        self.strategy_sum[key] += reach_i * sigma
        return node_value

    def average_strategy(self):
        """sigma_bar(I, a) = strategy_sum / its total; uniform when the infoset was never reached."""
        out = {}
        for key, s in self.strategy_sum.items():
            total = s.sum()
            out[key] = s / total if total > 0 else np.full(len(s), 1.0 / len(s))
        return out
