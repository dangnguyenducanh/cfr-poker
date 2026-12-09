"""numba versions of the solvers on the flat breadth-first tree (the "after" of the speed-up, SPEC Section 4).

Same math as reference.py / mccfr.py / best_response.py, written independently: loops over index ranges of
numpy arrays instead of recursion over Python tuples and dicts. Nothing here is a new idea; it removes
interpreter overhead (see results/profile_reference.txt for where the reference engine spends its time).

Data layout: regret, strategy_sum and sigma are float64 arrays [n_infosets, max_actions], column = position
of the action in the infoset (tree.infoset_actions), unused columns stay 0.

The full-tree solver copies the reference engine's floating-point operation order (sums from the left,
reach kept as three numbers, regrets of one infoset added in the order of its nodes). Reason: CFR is chaotic
(PROGRESS.md, step 2 roundoff finding), so any other order drifts away from the reference and from OpenSpiel
after a few hundred iterations. Within a depth level the node order of the flat tree is the order a
depth-first walk meets the nodes, so adding up per level reproduces the reference sums bit for bit.
"""
import numpy as np
from numba import njit

from .tree import CHANCE, DECISION, TERMINAL  # noqa: F401  (kind codes 0, 1, 2 are used as literals below)

VARIANTS = ("cfr", "cfr_linavg", "cfr_plus", "lcfr", "dcfr")
# regret update mode after a player's pass: 0 = plain sum, 1 = clip at 0 (RM+), 2 = discount (LCFR, DCFR)
MODE = {"cfr": 0, "cfr_linavg": 0, "cfr_plus": 1, "lcfr": 2, "dcfr": 2}
ALPHA, BETA, GAMMA = 1.5, 0.0, 2.0  # DCFR parameters of Brown & Sandholm 2019


def schedule(variant, t):
    """(w_t, discount for regret >= 0, discount for regret < 0) of iteration t, as plain Python floats.

    Computed here and not inside numba so the powers are the very numbers reference.py uses.
    """
    if variant == "cfr":
        w = 1.0
    elif variant == "dcfr":
        w = t ** GAMMA
    else:
        w = float(t)
    if variant == "lcfr":
        pos = neg = t / (t + 1.0)
    elif variant == "dcfr":
        pos = t ** ALPHA / (t ** ALPHA + 1.0)
        neg = t ** BETA / (t ** BETA + 1.0)
    else:
        pos = neg = 1.0
    return w, pos, neg


def schedules(variant, first_t, n):
    """schedule() for t = first_t .. first_t + n - 1 as an array [n, 3]. Only +, / and float() are vectorised
    (IEEE operations, so identical to the scalar Python ones); DCFR's powers go through schedule() itself."""
    if variant == "dcfr":
        return np.array([schedule(variant, first_t + k) for k in range(n)]).reshape(n, 3)
    t = np.arange(first_t, first_t + n, dtype=np.float64)
    out = np.ones((n, 3))
    if variant != "cfr":
        out[:, 0] = t
    if variant == "lcfr":
        out[:, 1] = out[:, 2] = t / (t + 1.0)
    return out


# ----------------------------------------------------------------------------------------------------------
# Full-tree CFR
# ----------------------------------------------------------------------------------------------------------

@njit(cache=True)
def _cfr_pass(i, kind, player, infoset, child_start, n_children, child_prob, utility, level_start,
              sigma, regret, strategy_sum, after, w, ri, ro, rc, v):
    """One pass for player i: expected values bottom-up, regrets and strategy sums added into `after` and
    `strategy_sum`. `sigma` is not changed here (the strategy stays the old one during the pass)."""
    # Forward: reach probabilities. ri = i's own actions, ro = opponent's, rc = chance (pi_{-i} = ro * rc).
    ri[0] = 1.0
    ro[0] = 1.0
    rc[0] = 1.0
    for n in range(kind.shape[0]):
        k = kind[n]
        if k == 0:
            continue
        cs = child_start[n]
        for c in range(n_children[n]):
            ch = cs + c
            ri[ch] = ri[n]
            ro[ch] = ro[n]
            rc[ch] = rc[n]
            if k == 1:
                rc[ch] = rc[n] * child_prob[ch]
            elif player[n] == i:
                ri[ch] = ri[n] * sigma[infoset[n], c]
            else:
                ro[ch] = ro[n] * sigma[infoset[n], c]
    after[:, :] = regret  # regret after the pass starts as the old regret and every history adds to it
    # Backward, deepest level first; inside a level in node order (= the order of a depth-first walk).
    for d in range(level_start.shape[0] - 2, -1, -1):
        for n in range(level_start[d], level_start[d + 1]):
            k = kind[n]
            if k == 0:
                v[n] = utility[n] if i == 0 else -utility[n]
                continue
            cs = child_start[n]
            val = 0.0
            if k == 1:
                for c in range(n_children[n]):
                    val += child_prob[cs + c] * v[cs + c]
            else:
                I = infoset[n]
                for c in range(n_children[n]):
                    val += sigma[I, c] * v[cs + c]
                if player[n] == i:
                    f = ro[n] * rc[n]
                    g = w * ri[n]
                    for c in range(n_children[n]):
                        after[I, c] += f * (v[cs + c] - val)  # r(I, a) = pi_{-i}(h) * (v(h.a) - v(h))
                        strategy_sum[I, c] += g * sigma[I, c]
            v[n] = val


@njit(cache=True)
def _update(i, infoset_player, n_actions, sigma, regret, after, mode, pos, neg):
    """After the pass: variant's regret update, then regret matching, for every infoset of player i."""
    for I in range(infoset_player.shape[0]):
        if infoset_player[I] != i:
            continue
        m = n_actions[I]
        total = 0.0
        for c in range(m):
            x = after[I, c]
            if mode == 1:
                x = max(x, 0.0)
            elif mode == 2:
                x = x * pos if x >= 0 else x * neg
            regret[I, c] = x
            total += max(x, 0.0)
        for c in range(m):
            sigma[I, c] = max(regret[I, c], 0.0) / total if total > 0 else 1.0 / m


@njit(cache=True)
def _run_cfr(n_iter, mode, kind, player, infoset, child_start, n_children, child_prob, utility,
             level_start, infoset_player, n_actions, sigma, regret, strategy_sum, after, ri, ro, rc, v,
             weights, poss, negs):
    for it in range(n_iter):
        for i in range(2):
            _cfr_pass(i, kind, player, infoset, child_start, n_children, child_prob, utility, level_start,
                      sigma, regret, strategy_sum, after, weights[it], ri, ro, rc, v)
            _update(i, infoset_player, n_actions, sigma, regret, after, mode, poss[it], negs[it])


class FastCFR:
    """Full-tree CFR variants on a flat tree. `run(n)` adds n iterations (alternating updates, SPEC 3.5)."""

    def __init__(self, tree, variant="cfr"):
        assert variant in VARIANTS, variant
        self.tree, self.variant, self.t = tree, variant, 0
        shape = (tree.n_infosets, tree.max_actions)
        self.sigma = np.zeros(shape)
        for I in range(tree.n_infosets):
            self.sigma[I, :tree.infoset_n_actions[I]] = 1.0 / tree.infoset_n_actions[I]  # sigma^1 uniform
        self.regret, self.strategy_sum, self.after = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        n = tree.n_nodes
        self.ri, self.ro, self.rc, self.v = np.empty(n), np.empty(n), np.empty(n), np.empty(n)

    def run(self, n_iter):
        tr = self.tree
        sched = schedules(self.variant, self.t + 1, n_iter)
        _run_cfr(n_iter, MODE[self.variant], tr.kind, tr.player, tr.infoset, tr.child_start,
                 tr.n_children, tr.child_prob, tr.utility, tr.level_start, tr.infoset_player,
                 tr.infoset_n_actions, self.sigma, self.regret, self.strategy_sum, self.after,
                 self.ri, self.ro, self.rc, self.v,
                 np.ascontiguousarray(sched[:, 0]), np.ascontiguousarray(sched[:, 1]),
                 np.ascontiguousarray(sched[:, 2]))
        self.t += n_iter

    def average_sigma(self):
        return average_sigma(self.tree, self.strategy_sum)


def average_sigma(tree, strategy_sum):
    """Normalise each row of the strategy sum; uniform where the row is all zero (never reached)."""
    out = np.zeros_like(strategy_sum)
    for I in range(tree.n_infosets):
        m = tree.infoset_n_actions[I]
        total = strategy_sum[I, :m].sum()
        out[I, :m] = strategy_sum[I, :m] / total if total > 0 else 1.0 / m
    return out


# ----------------------------------------------------------------------------------------------------------
# External-sampling MCCFR
# ----------------------------------------------------------------------------------------------------------

@njit(cache=True)
def _seed(s):
    np.random.seed(s)  # numba keeps its own generator; this seeds that one


# No cache=True on the recursive function or its caller: numba's on-disk cache of self-recursive functions
# crashed (segmentation fault) when the function was also called from Python.
@njit
def _es_traverse(n, depth, i, kind, player, infoset, child_start, n_children, child_prob, utility,
                 regret, strategy_sum, pol, cv):
    """Sampled value of node n for player i. pol[depth], cv[depth] are scratch rows for this node (the
    recursion only uses deeper rows, so they are not overwritten while this node still needs them)."""
    k = kind[n]
    if k == 0:
        return utility[n] if i == 0 else -utility[n]
    cs = child_start[n]
    m = n_children[n]
    if k == 1:  # chance: draw one child with its probability
        r = np.random.random()
        acc = 0.0
        pick = m - 1
        for c in range(m):
            acc += child_prob[cs + c]
            if r < acc:
                pick = c
                break
        return _es_traverse(cs + pick, depth + 1, i, kind, player, infoset, child_start, n_children,
                            child_prob, utility, regret, strategy_sum, pol, cv)
    I = infoset[n]
    total = 0.0
    for c in range(m):
        x = max(regret[I, c], 0.0)
        pol[depth, c] = x
        total += x
    for c in range(m):
        pol[depth, c] = pol[depth, c] / total if total > 0 else 1.0 / m
    if player[n] != i:  # opponent: sample one action, count its strategy in the average
        for c in range(m):
            strategy_sum[I, c] += pol[depth, c]
        r = np.random.random()
        acc = 0.0
        pick = m - 1
        for c in range(m):
            acc += pol[depth, c]
            if r < acc:
                pick = c
                break
        return _es_traverse(cs + pick, depth + 1, i, kind, player, infoset, child_start, n_children,
                            child_prob, utility, regret, strategy_sum, pol, cv)
    val = 0.0
    for c in range(m):
        cv[depth, c] = _es_traverse(cs + c, depth + 1, i, kind, player, infoset, child_start, n_children,
                                    child_prob, utility, regret, strategy_sum, pol, cv)
        val += pol[depth, c] * cv[depth, c]
    for c in range(m):
        regret[I, c] += cv[depth, c] - val
    return val


@njit
def _run_es(n_iter, kind, player, infoset, child_start, n_children, child_prob, utility, regret,
            strategy_sum, pol, cv):
    for _ in range(n_iter):
        for i in range(2):
            _es_traverse(0, 0, i, kind, player, infoset, child_start, n_children, child_prob, utility,
                         regret, strategy_sum, pol, cv)


class FastES:
    """External-sampling MCCFR on a flat tree. numba's random generator is process-global: seeding here
    resets it, so do not interleave two FastES objects (run one to the end, then the next)."""

    def __init__(self, tree, seed=0):
        self.tree, self.t = tree, 0
        shape = (tree.n_infosets, tree.max_actions)
        self.regret, self.strategy_sum = np.zeros(shape), np.zeros(shape)
        depth = tree.n_levels + 1
        self.pol, self.cv = np.zeros((depth, tree.max_actions)), np.zeros((depth, tree.max_actions))
        _seed(seed)

    def run(self, n_iter):
        tr = self.tree
        _run_es(n_iter, tr.kind, tr.player, tr.infoset, tr.child_start, tr.n_children, tr.child_prob,
                tr.utility, self.regret, self.strategy_sum, self.pol, self.cv)
        self.t += n_iter

    def average_sigma(self):
        return average_sigma(self.tree, self.strategy_sum)


# ----------------------------------------------------------------------------------------------------------
# Best response
# ----------------------------------------------------------------------------------------------------------

@njit(cache=True)
def _best_response(b, kind, player, infoset, child_start, n_children, child_prob, utility, level_start,
                   n_actions, sigma, tol, reach, v, q):
    """u_b(BR, sigma_{-b}), same algorithm as best_response.best_response: forward pass for pi_{-b}, then
    values level by level from the deepest; at b's nodes q(I, a) adds pi_{-b}(h) v(h.a) over the whole level."""
    sign = 1.0 if b == 0 else -1.0
    reach[0] = 1.0
    for n in range(kind.shape[0]):
        k = kind[n]
        if k == 0:
            continue
        cs = child_start[n]
        for c in range(n_children[n]):
            if k == 1:
                f = child_prob[cs + c]
            elif player[n] == b:
                f = 1.0
            else:
                f = sigma[infoset[n], c]
            reach[cs + c] = reach[n] * f
    q[:, :] = 0.0  # every infoset sits in one level, so one clearing is enough
    for d in range(level_start.shape[0] - 2, -1, -1):
        a, z = level_start[d], level_start[d + 1]
        for n in range(a, z):  # first sweep: chance and opponent values, and q at b's nodes
            k = kind[n]
            if k == 0:
                v[n] = sign * utility[n]
                continue
            cs = child_start[n]
            if k == 2 and player[n] == b:
                for c in range(n_children[n]):
                    q[infoset[n], c] += reach[n] * v[cs + c]
            else:
                val = 0.0
                for c in range(n_children[n]):
                    p = child_prob[cs + c] if k == 1 else sigma[infoset[n], c]
                    val += p * v[cs + c]
                v[n] = val
        for n in range(a, z):  # second sweep: b's nodes take the value of the best action of their infoset
            if kind[n] == 2 and player[n] == b:
                I = infoset[n]
                m = n_actions[I]
                top = q[I, 0]
                for c in range(1, m):
                    top = max(top, q[I, c])
                best = 0
                for c in range(m):
                    if q[I, c] >= top - tol:  # first column within tol of the maximum
                        best = c
                        break
                v[n] = v[child_start[n] + best]
    return v[0]


def exploitability(tree, sigma, tol=1e-12):
    """(u_0(BR(sigma_1), sigma_1) + u_1(sigma_0, BR(sigma_0))) / 2 in chips (SPEC 3.7)."""
    n = tree.n_nodes
    reach, v, q = np.empty(n), np.empty(n), np.zeros((tree.n_infosets, tree.max_actions))
    total = 0.0
    for b in (0, 1):
        total += _best_response(b, tree.kind, tree.player, tree.infoset, tree.child_start, tree.n_children,
                                tree.child_prob, tree.utility, tree.level_start, tree.infoset_n_actions,
                                sigma, tol, reach, v, q)
    return total / 2
