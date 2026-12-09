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


class Leduc:
    """Leduc hold'em (Southey et al. 2005 section 2; same rules and action ids as OpenSpiel's leduc_poker).

    Six cards: two suits of J, Q, K (ids 0..5, rank = id // 2). Both players ante 1 and get one private
    card. Round 1: player 0 acts first, a raise adds 2. A public card is dealt. Round 2: player 0 acts
    first, a raise adds 4. At most 2 raises per round. Fold is legal only when facing a raise.
    Showdown: pairing the public card beats everything, otherwise the higher rank wins, equal ranks split.

    State = (cards dealt so far, round-1 history, round-2 history, player 0's chips in, player 1's chips in).
    Histories are strings of 'f' (fold), 'c' (check or call), 'r' (raise). Actions: 0 fold, 1 call, 2 raise.
    """

    name = "leduc"
    FOLD, CALL, RAISE = 0, 1, 2
    RAISE_SIZE = (2, 4)  # by round
    MAX_RAISES = 2

    def __init__(self, merge_suits=False):
        # Suits never matter, so the two suit-mirror infosets of a rank could share one strategy table:
        # 288 infosets instead of OpenSpiel's 936. Mathematically the same algorithm, but the floating-point
        # sums are formed in a different order, and CFR amplifies that (SPEC decision 19, roundoff_check.py).
        # Default = suited, so our numbers equal OpenSpiel's; merge_suits=True is the compact version.
        self.merge_suits = merge_suits

    def initial_state(self):
        return ((), "", "", 1, 1)

    @staticmethod
    def _round_over(h):
        # A round ends on a fold, or on a call/check that answers something: check-check or raise-call.
        # (A lone first check does not end it: the other player still has to act.)
        return h.endswith("f") or (len(h) >= 2 and h.endswith("c"))

    def is_terminal(self, s):
        cards, h1, h2, _, _ = s
        return h1.endswith("f") or h2.endswith("f") or (len(cards) == 3 and self._round_over(h2))

    def is_chance(self, s):
        cards, h1, _, _, _ = s
        if self.is_terminal(s):
            return False
        return len(cards) < 2 or (len(cards) == 2 and self._round_over(h1))

    def chance_outcomes(self, s):
        left = [c for c in range(6) if c not in s[0]]  # cards come from one deck, without replacement
        return [(c, 1.0 / len(left)) for c in left]

    def _history(self, s):
        return s[1] if len(s[0]) < 3 else s[2]  # the round in progress

    def player(self, s):
        return len(self._history(s)) % 2  # player 0 opens each round, then they alternate

    def legal_actions(self, s):
        h = self._history(s)
        acts = [self.FOLD] if h.endswith("r") else []  # folding is only an option when facing a raise
        acts.append(self.CALL)
        if h.count("r") < self.MAX_RAISES:
            acts.append(self.RAISE)
        return acts

    def next_state(self, s, a):
        cards, h1, h2, c0, c1 = s
        if self.is_chance(s):  # `a` is the card dealt
            return (cards + (a,), h1, h2, c0, c1)
        rnd = 0 if len(cards) < 3 else 1
        h = self._history(s)
        p = len(h) % 2
        chips = [c0, c1]
        if a == self.CALL:
            chips[p] = chips[1 - p]  # match the opponent (equal already after a check)
        elif a == self.RAISE:
            chips[p] = chips[1 - p] + self.RAISE_SIZE[rnd]  # call first, then add the raise
        h = h + "fcr"[a]
        return (cards, h, h2, *chips) if rnd == 0 else (cards, h1, h, *chips)

    def utility(self, s):
        cards, h1, h2, c0, c1 = s
        for h in (h1, h2):
            if h.endswith("f"):  # the player who acted last folded and loses what they put in
                return float(-c0 if (len(h) - 1) % 2 == 0 else c1)
        pub = cards[2] // 2
        strength = [(cards[p] // 2 == pub, cards[p] // 2) for p in (0, 1)]  # (pairs the board, rank)
        if strength[0] == strength[1]:
            return 0.0
        return float(c1 if strength[0] > strength[1] else -c0)  # c0 == c1 after a call

    def infoset_key(self, s):
        cards, h1, h2, _, _ = s
        def name(c):  # "Q" when suits are merged, "Q1" (rank letter + suit) otherwise
            return CARDS[c // 2] + ("" if self.merge_suits else str(c % 2))

        pub = name(cards[2]) if len(cards) == 3 else ""
        rounds = h1 if len(cards) < 3 else h1 + "/" + h2
        return f"{name(cards[self.player(s)])}|{pub}:{rounds}"
