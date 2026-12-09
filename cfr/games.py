"""Game definitions, written from the published rules (no dataset, no OpenSpiel code).

Every game class has the same small interface so the solvers never care which game they run:
    initial_state()          -> state
    is_terminal(s), is_chance(s)
    chance_outcomes(s)       -> [(outcome, prob), ...]
    player(s)                -> 0 or 1 (only for decision states)
    legal_actions(s)         -> sorted list of action ids
    next_state(s, a)         -> new state (a is a chance outcome at chance states)
    utility(s)               -> player 0's payoff in chips (zero-sum: player 1 gets the negative)
    infoset_key(s)           -> string describing what the acting player knows
States are immutable tuples, so they can be shared freely.
"""

CARDS = "JQK"
PASS, BET = 0, 1  # Kuhn actions: pass = check/fold, bet = bet/call (same ids as OpenSpiel)


class Kuhn:
    """Kuhn poker (Kuhn 1950; rules as in Neller & Lanctot 2013 section 3.1).

    Three cards J < Q < K, each player antes 1 and gets one card, player 0 acts first,
    bet size 1. State = (cards dealt so far, betting history as a string of 'p' and 'b').
    """

    name = "kuhn"
    # History -> player 0's payoff multiplier, for the five possible endings.
    # "pass-pass": showdown for the ante; "bet-pass": the bettor wins the ante;
    # "bet-bet": showdown for ante + bet (2 chips each).
    _SHOWDOWN = {"pp": 1, "bb": 2, "pbb": 2}
    _FOLD = {"bp": 1, "pbp": -1}  # player 0's payoff when someone folds

    def initial_state(self):
        return ((), "")

    def is_chance(self, s):
        return len(s[0]) < 2

    def is_terminal(self, s):
        return s[1] in self._SHOWDOWN or s[1] in self._FOLD

    def chance_outcomes(self, s):
        # Deal without replacement: first card uniform over 3, second uniform over the other 2.
        left = [c for c in range(3) if c not in s[0]]
        return [(c, 1.0 / len(left)) for c in left]

    def player(self, s):
        return len(s[1]) % 2  # players alternate: p0, p1, p0

    def legal_actions(self, s):
        return [PASS, BET]

    def next_state(self, s, a):
        cards, hist = s
        if len(cards) < 2:  # chance: `a` is the card dealt
            return (cards + (a,), hist)
        return (cards, hist + "pb"[a])

    def utility(self, s):
        cards, hist = s
        if hist in self._FOLD:
            return float(self._FOLD[hist])
        sign = 1 if cards[0] > cards[1] else -1  # higher card wins the showdown
        return float(sign * self._SHOWDOWN[hist])

    def infoset_key(self, s):
        cards, hist = s
        return f"{CARDS[cards[self.player(s)]]}:{hist}"


def kuhn_equilibrium(alpha):
    """The one-parameter family of Kuhn equilibria for alpha in [0, 1/3] (Kuhn 1950).

    Returns {infoset_key: [P(pass), P(bet)]}. Keys match Kuhn.infoset_key.
    """
    p_bet = {
        "J:": alpha, "Q:": 0.0, "K:": 3 * alpha,  # player 0, first decision
        "J:pb": 0.0, "Q:pb": alpha + 1 / 3, "K:pb": 1.0,  # player 0 facing a bet after passing
        "J:p": 1 / 3, "Q:p": 0.0, "K:p": 1.0,  # player 1 after a pass
        "J:b": 0.0, "Q:b": 1 / 3, "K:b": 1.0,  # player 1 facing a bet
    }
    return {k: [1.0 - v, v] for k, v in p_bet.items()}
