"""Readable external-sampling Monte Carlo CFR (Lanctot et al. 2009), plain recursion over game states.

One iteration = one traversal for player 0 and one for player 1 (SPEC Section 3.6, same as OpenSpiel's
`ExternalSamplingSolver`). In the traversal for player i:
  * chance nodes: sample one outcome (independently at every chance node);
  * opponent nodes: sample one action from the opponent's current strategy;
  * i's own nodes: walk every action, and add (value of action - value of node) to the regret.
Sampling the opponent and chance makes the probability of a sampled path equal to pi_{-i}(z), so the
1/q(z) of the importance weight cancels pi_{-i} and the regret needs no reach probabilities at all.

Plain regret matching (no RM+), averaging weight 1. Averaging is "simple": the strategy sum of a player is
increased by sigma(I, .) whenever that player is the *opponent* in the other player's traversal. Opponent
nodes are met with probability proportional to the opponent's own reach, which is the weight CFR uses.
"""
import numpy as np

from .reference import regret_matching


class ESMCCFR:
    def __init__(self, game, seed=0):
        self.game = game
        self.rng = np.random.default_rng(seed)
        self.regret = {}        # infoset key -> cumulative sampled regret
        self.strategy_sum = {}  # infoset key -> sum of the strategy at sampled opponent visits

    def iterate(self):
        for player in (0, 1):
            self._traverse(self.game.initial_state(), player)

    def _sample(self, probs):
        """Index drawn with the given probabilities: walk the cumulative sum until it passes a uniform draw."""
        r = self.rng.random()
        total = 0.0
        for k, p in enumerate(probs):
            total += p
            if r < total:
                return k
        return len(probs) - 1  # rounding: the probabilities add up to slightly less than 1

    def _traverse(self, s, i):
        """Sampled value of state s for player i."""
        g = self.game
        if g.is_terminal(s):
            u = g.utility(s)
            return u if i == 0 else -u
        if g.is_chance(s):
            outcomes = g.chance_outcomes(s)
            k = self._sample([p for _, p in outcomes])
            return self._traverse(g.next_state(s, outcomes[k][0]), i)
        actions = g.legal_actions(s)
        key = g.infoset_key(s)
        if key not in self.regret:
            self.regret[key] = np.zeros(len(actions))
            self.strategy_sum[key] = np.zeros(len(actions))
        sigma = regret_matching(self.regret[key])
        if g.player(s) != i:
            self.strategy_sum[key] += sigma  # simple averaging, on the opponent's node
            return self._traverse(g.next_state(s, actions[self._sample(sigma)]), i)
        values = np.array([self._traverse(g.next_state(s, a), i) for a in actions])
        value = float(sigma @ values)
        self.regret[key] += values - value  # r(I, a) = v(h.a) - v(h), no reach factor (see the module docstring)
        return value

    def average_strategy(self):
        out = {}
        for key, s in self.strategy_sum.items():
            total = s.sum()
            out[key] = s / total if total > 0 else np.full(len(s), 1.0 / len(s))
        return out
