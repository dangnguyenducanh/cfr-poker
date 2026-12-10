# cfr-poker

Counterfactual regret minimization from scratch for Kuhn poker and Leduc hold'em, checked against OpenSpiel.

## 1. Project Introduction

I built counterfactual regret minimization (CFR) from scratch for Kuhn poker and Leduc hold'em: vanilla CFR, CFR+,
linear averaging, Linear CFR, Discounted CFR and external-sampling Monte Carlo CFR. An exact best response
measures how exploitable each strategy is, and everything is checked against DeepMind's OpenSpiel.

The problem is how to find an unexploitable strategy in a game with hidden information, and how to show that you
found it. Exploitability is a worst-case number: the amount a perfect opponent who knows your strategy wins per
hand. I wanted a small, fully checkable setting where that number can be computed exactly, so I wrote two
engines, one to read and one that is fast, and compared both with an independent implementation.

Headline result: on Leduc hold'em, CFR+ brings exploitability below 1 mbb/hand after 494 iterations. On Kuhn
poker, vanilla CFR matches the equilibrium value -1/18 with error 8.0e-7, and all five deterministic variants
match OpenSpiel's exploitability to a relative difference of 4e-13 or better up to 1000 iterations.

## 2. Project Overview, Features and Results

### Features

- Five deterministic CFR variants (`cfr`, `cfr_linavg`, `cfr_plus`, `lcfr`, `dcfr`) and external-sampling MCCFR,
  on Kuhn poker and Leduc hold'em.
- Exact best response and exploitability for any policy (`cfr/best_response.py`).
- Two engines, written separately. `cfr/reference.py` is plain recursion over game states: the code to read.
  `cfr/fast.py` is the same maths on flat numpy arrays with numba: the code that is fast. They give
  identical numbers (difference 0.0), and both match OpenSpiel.
- A cross-check against OpenSpiel's solvers and evaluator, and a toy market-making game solved with the same code.

### Architecture

```mermaid
flowchart LR
    G["cfr/games.py<br/>Kuhn, Leduc, market game"] --> T["cfr/tree.py<br/>flat game tree"]
    G --> R["cfr/reference.py<br/>readable engine"]
    T --> F["cfr/fast.py<br/>numba engine"]
    G --> M["cfr/mccfr.py<br/>external-sampling MCCFR"]
    R --> B["cfr/best_response.py<br/>exploitability"]
    F --> B
    M --> B
    B --> S["scripts/*.py"]
    S --> O["results/<br/>CSV, JSON, PNG"]
    S -. "checked against" .-> OS["OpenSpiel"]
```

### Units

Both games use antes, not blinds. 1 big blind (bb) is defined as 1 ante chip, so
**mbb/hand = 1000 x chips**. Exploitability is the average of the two best-response values (OpenSpiel's
definition, NashConv / 2): the amount a perfect opponent who knows your strategy wins per hand. Because the
bb here is an ante, these mbb numbers are not comparable with mbb numbers from Texas hold'em papers.

### Results

All rows are the average strategy. Full-tree methods: Kuhn after 100,000 iterations, Leduc after 10,000
(deterministic, one run). External-sampling MCCFR: 1,000,000 iterations, median of 5 seeds (OpenSpiel
column: median of its own 5 seeds). Wall-clock is the iterations only, from a fresh solver, numba compile
excluded, one pinned core (core 20 of an Intel Core Ultra 9 285K), median of 5 interleaved repetitions.
Host load average during these timings was 11-13 on 24 cores. Table written by `python scripts/table.py`
(timings by `taskset -c 20 python scripts/table.py --time`); file `results/results_table.md`.

| Game | Algorithm | Iterations | Wall-clock s (median of 5) | Exploitability (mbb/hand) | Player-0 value (chips) | OpenSpiel exploitability, same iterations (mbb/hand) | Rel. diff |
|---|---|---:|---:|---:|---:|---:|---:|
| Kuhn | CFR | 100,000 | 0.0999346 | 0.0173105 | -0.055556 | 0.0173105 | 0.0e+00 |
| Kuhn | CFR, linear averaging | 100,000 | 0.0996039 | 0.0052295 | -0.055556 | 0.0052295 | 0.0e+00 |
| Kuhn | CFR+ | 100,000 | 0.0994125 | 0.00214206 | -0.055556 | 0.00214206 | 0.0e+00 |
| Kuhn | Linear CFR | 100,000 | 0.0996244 | 0.000836351 | -0.055556 | 0.000836351 | 0.0e+00 |
| Kuhn | Discounted CFR | 100,000 | 0.138718 | 0.000705266 | -0.055556 | 0.000705266 | 0.0e+00 |
| Kuhn | External-sampling MCCFR (median of 5 seeds) | 1,000,000 | 1.64434 | 0.625025 | -0.055554 | 0.691065 | 9.6e-02 |
| Leduc | CFR | 10,000 | 1.02045 | 2.04236 | -0.085807 | 2.04236 | 2.4e-14 |
| Leduc | CFR, linear averaging | 10,000 | 1.02047 | 14.6491 | -0.085686 | 14.6491 | 0.0e+00 |
| Leduc | CFR+ | 10,000 | 1.022 | 0.00645648 | -0.085606 | 0.00645648 | 8.6e-12 |
| Leduc | Linear CFR | 10,000 | 1.02834 | 1.11217 | -0.085622 | 1.11217 | 1.0e-13 |
| Leduc | Discounted CFR | 10,000 | 1.03192 | 0.00570382 | -0.085606 | 0.00570382 | 2.4e-12 |
| Leduc | External-sampling MCCFR (median of 5 seeds) | 1,000,000 | 5.12082 | 23.2244 | -0.088122 | 20.6542 | 1.2e-01 |

The full-tree rows equal OpenSpiel to 2.4e-12 or better (most to 0). The two Monte Carlo rows differ by
10% and 12% because each side is a median over five random seeds; the ratio of medians is checked below.

**Checks against known values** (command, file):

| Check | Result | Command, file |
|---|---|---|
| Kuhn value for player 0 after 100,000 vanilla CFR iterations vs the exact -1/18 | error 8.0e-7 | `python scripts/kuhn.py`, `results/kuhn.json` |
| Kuhn strategy against the equilibrium family (alpha in [0, 1/3]) | alpha_hat = 0.2028, largest deviation of the other 11 probabilities 9.4e-5 | same |
| Leduc value for player 0, CFR+ after 10,000 iterations, vs the published -0.085606424078 | error 8.2e-8 | `python scripts/headline.py`, `results/headline.json` |
| OpenSpiel solvers vs ours, 5 variants x 2 games x checkpoints 1, 2, 5, ..., 1000 | largest relative difference 3.8e-13 (bar set in the spec: 1e-6) | `python scripts/crosscheck.py det ...`, `results/crosscheck.csv`, `results/crosscheck_summary.json` |
| OpenSpiel's `exploitability()` run on 16 of our policies (uniform, random, CFR, CFR+, ES-MCCFR, Kuhn analytic; Kuhn, Leduc, Leduc with merged suits) | largest absolute difference 2.8e-17 (bar: 1e-9) | `python scripts/crosscheck.py br`, `results/crosscheck_br.csv` |
| ES-MCCFR vs OpenSpiel C++, ratio of 5-seed medians (bar: 0.67 to 1.5) | Kuhn 0.70 / 1.03 / 0.90 at 1e4 / 1e5 / 1e6 iterations; Leduc 1.06 / 1.03 / 1.12 | `python scripts/crosscheck.py es`, `results/crosscheck_es.csv`, `results/crosscheck_summary.json` |

**Headline numbers** (Leduc, CFR+, exploitability evaluated at every iteration 1 to 10,000;
`python scripts/headline.py`, `results/headline.json`, `results/headline_every_iteration.csv`):

| Threshold X | N = first iteration after which exploitability stays below X up to 10,000 | Seconds to N, median of 5 (core 20) |
|---|---|---|
| 1 mbb/hand | 494 | 0.0558 (load average 46) |
| 0.1 mbb/hand | 1946 | 0.211 (load average 46) |

Exploitability at 1000 iterations is 0.257152 mbb/hand and at 10,000 iterations 0.00645648 mbb/hand. The
curve is not monotone (its lowest point, 0.00587, is at iteration 9936), so N is the last time the curve
crosses X, not the first. OpenSpiel's CFR+ gives the same numbers at iterations 493 and 494 to 2.8e-14.
One iteration costs about 0.1 ms (10,000 iterations: 1.08 s in that run).

### Convergence

![Exploitability against iterations, five variants, Kuhn and Leduc](results/convergence.png)

Log-log plot, fast engine (it reproduces the reference engine exactly on every shared checkpoint), made by
`python scripts/plots.py` from `results/convergence_kuhn.csv` and `results/convergence_leduc.csv`. The dotted
line is a 1/sqrt(T) guide, the dashed line is 1 mbb/hand. Kuhn runs to 100,000 iterations, Leduc to 10,000.

What the plot shows:
- All methods fall at least as fast as the 1/sqrt(T) guide, except linear averaging on top of plain regret
  matching on Leduc (see "What didn't work").
- CFR+ and the discounted variants are much faster than vanilla CFR. On Leduc at 1000 iterations CFR+ is
  46x lower than CFR (0.257 mbb vs 11.8 mbb, `results/convergence_leduc.csv`).
- Log-log slope of exploitability (least-squares over the last two decades of the run, `results/slopes_*.json`):

| | CFR | CFR+ | Burch 2017, CFR / CFR+ |
|---|---|---|---|
| Kuhn, reference engine, T from 100 to 10,000 | -0.90 | -0.96 | -0.80 / -0.84 |
| Leduc, reference engine, T from 10 to 1000 | -0.94 | -1.65 | -0.72 / -1.33 |
| Leduc, fast engine, T from 100 to 10,000 | -0.85 | -1.71 | |

Slopes depend on the window and on the sawtooth of the curves, so the comparison with Burch's thesis (his own
implementation, his own range) is loose. Only the ordering is meaningful: CFR+ is much steeper than CFR on Leduc.

#### Wall-clock time on Leduc

![Exploitability against wall-clock time on Leduc](results/wallclock_leduc.png)

Fast engine, one pinned core, 60 s per run, 5 interleaved repetitions, evaluation time excluded
(`python scripts/wallclock.py`, `results/wallclock_leduc.csv`; load average 29-56, so only the ratios mean
something). Seconds until the first checkpoint below each threshold (median of 5, min-max in
`results/wallclock_leduc_table.csv`):

| Algorithm | below 100 mbb | below 10 mbb | below 1 mbb |
|---|---|---|---|
| CFR | 0.0119 | 0.163 | 3.34 |
| CFR+ | 0.00379 | 0.0170 | 0.0519 |
| External-sampling MCCFR | 0.290 | 24.5 | not reached in 60 s (0 of 5 runs) |

#### Speed of the engines

`python scripts/profile_speed.py --speed`, `results/speed.csv`: iterations per second, median of 5 interleaved
repetitions of at least 5 s, one pinned core, load average 22-41. OpenSpiel's C++ solvers are listed as a yardstick.

| Game | Algorithm | Reference engine | Fast engine | OpenSpiel C++ | Fast / reference |
|---|---|---:|---:|---:|---:|
| Leduc | CFR | 17.1 | 9,588 | 176.8 | 560x |
| Leduc | ES-MCCFR | 4,996 | 202,040 | 49,645 | 40x |
| Kuhn | CFR | 4,822 | 981,091 | 59,928 | 203x |
| Kuhn | ES-MCCFR | 28,615 | 612,796 | 413,653 | 21x |

`results/profile_reference.txt` (cProfile of the reference engine, `python scripts/profile_speed.py --profile`)
shows why: in 3.63 s for 20 Leduc CFR iterations under the profiler, the game-state methods take the time
(cumulative: `next_state` 0.99 s, `is_terminal` 0.88 s, `is_chance` 0.82 s, which overlap, plus `infoset_key` 0.29 s and
`utility` 0.22 s), and the arithmetic of `expected_value` takes 0.09 s. The fast engine never builds a state or a string. I did not profile OpenSpiel; the
reason it is slower than the fast engine is a guess (it is a general framework, ours is specialised).

### The games

**Kuhn poker** (Kuhn 1950). Three cards: J < Q < K. Each player antes 1 chip and gets one card. Player 0 acts
first: pass or bet 1. After a pass, player 1 may pass (showdown for 1 chip) or bet 1; after a bet, player 1 may
fold (player 0 wins 1) or call (showdown for 2). After pass-bet player 0 may fold (player 1 wins 1) or call
(showdown for 2). 12 information sets, 58 tree nodes. The value of the game for player 0 is exactly -1/18
chips per hand, and the equilibria form a one-parameter family: with alpha in [0, 1/3], player 0 bets J with
probability alpha, K with probability 3 alpha, and calls with Q after pass-bet with probability alpha + 1/3;
player 1 bets J after a pass with probability 1/3, calls with Q with probability 1/3, and always bets K.

**Leduc hold'em** (Southey et al. 2005). Six cards: two suits of J, Q, K. Each player antes 1 and gets one private
card. Round 1: player 0 acts first, a raise adds 2 chips. Then one public card is dealt. Round 2: player 0 acts
first, a raise adds 4 chips. At most 2 raises per round; folding is allowed only when facing a raise. A pair
with the public card wins, otherwise the higher card, and equal cards split. 936 information sets (288 if the two
suits of a card are merged), 9457 tree nodes. Action ids and card ids equal OpenSpiel's, so the two trees can be
walked in lockstep (tested, and used to hand our policies to OpenSpiel).

### Method: CFR as a short tutorial

Notation. A history h is the sequence of moves so far (chance included). An information set I is the set of
histories that one player cannot tell apart (same private card, same public moves). A strategy sigma gives a
probability to each action at each information set. pi(h) is the probability of reaching h; pi_i(h) is
player i's own share of it, pi_{-i}(h) is the share of the opponent and chance. u_i(z) is player i's payoff at a
terminal history z.

**Counterfactual value.** What player i expects from being at h, if i had tried to get there (so i's own
probability of reaching h is set to 1):

    v_i(sigma, h) = sum over terminal z below h of  pi_{-i}(h) * pi(h, z) * u_i(z)

**Instantaneous regret.** At infoset I, how much better action a would have done than the current mix:

    r^t(I, a) = sum over h in I of pi_{-i}^t(h) * ( v_i(sigma^t with a forced at I, h) - v_i(sigma^t, h) )

Cumulative regret R^T(I, a) is the sum of r^t over t = 1..T.

**Regret matching.** Play each action in proportion to its positive cumulative regret; play uniformly if no
regret is positive:

    sigma^{T+1}(I, a) = max(R^T(I, a), 0) / sum over b of max(R^T(I, b), 0)

Tiny example: two actions, sigma = (0.5, 0.5), action values v(a0) = +1 and v(a1) = -1. The node value is 0, the
regrets are (+1, -1), so the next strategy is (1, 0): the action that did better is played more. In the code
this is `regret_matching` in `cfr/reference.py`.

**The average strategy is the answer.** The strategy sigma^T of the last iteration can keep moving around the
equilibrium; the average strategy

    sigma_bar^T(I, a) = sum_t w_t pi_i^{sigma^t}(I) sigma^t(I, a) / sum_t w_t pi_i^{sigma^t}(I)

is what converges (w_t = 1 for CFR). Each term is weighted by player i's own probability of reaching I, so
that rarely reached information sets count less. If the average regret of both players is below epsilon, the
average strategy is a 2 epsilon-Nash equilibrium (Zinkevich et al. 2007, Theorem 2), and the regret grows like
sqrt(T), so exploitability falls like 1/sqrt(T) (Theorem 4).

**One iteration** (as in `CFR.iterate`, the update order of OpenSpiel and of Tammelin 2014): walk the whole tree
for player 0 with the current strategies; for every node of player 0, add pi_{-0}(h) * (v(h.a) - v(h)) to the
regret of (I, a) and w_t * pi_0(h) * sigma(I, a) to the strategy sum; after the walk, update player 0's regrets
(the variant's rule below) and recompute player 0's strategy by regret matching; then do the same for player 1,
using player 0's new strategy. Chance is enumerated, not sampled.

**Variants.** They differ in two places only: the regret update after a player's pass and the weight w_t.

| Name | Regret update after the pass | Weight w_t | Source |
|---|---|---|---|
| `cfr` | R = R + r | 1 | Zinkevich 2007 |
| `cfr_linavg` | R = R + r | t | plain regret matching, linear averaging |
| `cfr_plus` | R = max(R + r, 0) (regret matching+) | t | Tammelin 2014 |
| `lcfr` | R = (R + r) * t/(t+1) | t | Brown and Sandholm 2019 (Linear CFR) |
| `dcfr` | R = R + r, then positive entries times t^1.5/(t^1.5+1), negative entries times 1/2 | t^2 | Brown and Sandholm 2019 (alpha = 1.5, beta = 0, gamma = 2) |

The clipping or discount is applied to the regret of the whole information set after summing over all its
histories. Clipping each history separately is a different, wrong algorithm.

**External-sampling Monte Carlo CFR** (Lanctot et al. 2009, `cfr/mccfr.py`). Instead of walking the whole tree,
sample chance outcomes and the opponent's actions from the current strategy, and try every action of the
player being updated. The sampled counterfactual value is unbiased (Lemma 1 of the paper), and because the
sampling probability equals the opponent-and-chance reach, no reach probabilities appear in the regret:
`regret[I, a] += v(h.a) - v(h)`. The average strategy is the sum of sigma over sampled opponent visits.
Each iteration is far cheaper than a full walk, but needs many more iterations.

**Exploitability by best response** (`cfr/best_response.py`). For the player b being tested, the opponent's
strategy is fixed, so b faces a one-player decision problem. At each of b's information sets pick the action
with the largest sum over h in I of pi_{-b}(h) * v(h.a). One forward pass gives every pi_{-b}, one backward pass
by tree level gives the values. Then e(sigma) = (u_0(BR(sigma_1), sigma_1) + u_1(sigma_0, BR(sigma_0))) / 2.
Tests: the best response equals the best of all 64 pure strategies on random opponents; uniform play has
NashConv 11/12 in Kuhn and 4.747222222222222 in Leduc (OpenSpiel's published numbers); the analytic Kuhn
equilibria have exploitability below 1e-12.

**The Kuhn answer.** Average strategy after 100,000 vanilla CFR iterations (`python scripts/kuhn.py`,
`results/kuhn_strategy.csv`), P(bet). `J:` means card J and no moves yet; `J:pb` means card J after pass then bet.
The family column is the formula of the equilibrium family at alpha_hat = 0.2028.

| Player | Infoset | CFR | Family at alpha_hat |
|---|---|---:|---:|
| 0 | J: | 0.2028 | alpha = 0.2028 |
| 0 | Q: | 0.0001 | 0 |
| 0 | K: | 0.6085 | 3 alpha = 0.6084 |
| 0 | J:pb | 0.0000 | 0 |
| 0 | Q:pb | 0.5362 | alpha + 1/3 = 0.5361 |
| 0 | K:pb | 1.0000 | 1 |
| 1 | J:p | 0.3334 | 1/3 |
| 1 | Q:p | 0.0000 | 0 |
| 1 | K:p | 1.0000 | 1 |
| 1 | J:b | 0.0000 | 0 |
| 1 | Q:b | 0.3334 | 1/3 |
| 1 | K:b | 1.0000 | 1 |

### Extension: a toy market-making game

A two-player zero-sum game in the same code (`MarketGame` in `cfr/games.py`, solved by `python scripts/market.py`)
to see the link between hidden information and a bid-ask spread. It is a toy; nothing in it is calibrated to a market.

Rules. Deck {1, 2, 3, 4, 5}. The maker (player 0) gets card m, the taker (player 1) gets card k, no replacement. The
settlement value is V = m + k, so E[V | m] = m + (15 - m)/4. The maker sees only m and posts integer quotes
3 <= bid < ask <= 9 (21 quotes). Then chance picks the counterparty: with probability lambda an *informed* taker
who sees k and the quote and may buy at the ask, sell at the bid, or pass; otherwise a *noise* trader who buys or
sells with probability 1/2 each, with a reservation r drawn uniformly from a set, who buys only if ask <= 6 + r and
sells only if bid >= 6 - r (6 = mean of V). Maker profit: ask - V if it sold, V - bid if it bought. The noise
trader is "elastic": it walks away from wide quotes, so quoting as wide as possible does not win. 1 unit of V = 1 bb.
The informed trader is a real player (CFR+ solves for both sides); the spec game uses r in {1, 2, 3}.

Solved with CFR+ on the same fast engine for lambda in {0, 0.25, 0.5, 0.75} (and 1.0 as an extra), 900 to 4200
iterations each, under a second per solve, to exploitability below 0.01 mbb (the bar was 0.1 mbb; all runs below it
after 300 to 900 iterations). Files: `results/market.csv` (spec game, one row per lambda and maker card),
`results/market_elastic.csv` (r in {1, 2}), `results/market_summary.csv` (all noise settings tried).

**Spec game, r in {1, 2, 3}: the spread does not widen.** Mean spread (ask - bid) is 4.000, 4.000, 4.000, 4.001 for
lambda = 0, 0.25, 0.5, 0.75. The maker plays one pure quote per card, (3, 7), (4, 8), (4, 8), (4, 8), (5, 9) for
m = 1..5, at every lambda up to 0.75, and its value falls linearly, 1.400, 1.050, 0.700, 0.350, as the noise
share 1 - lambda falls (value = 1.4 (1 - lambda), because the informed trader never makes money). Why: the informed
trader knows k, and the maker's quote tells it m (each quote is used for fixed cards). It buys at the ask only if
E[m | quote] + k exceeds the ask, and sells only if it is below the bid. These noise-optimal quotes sit exactly where
the best informed trader's expected profit is 0 (for the quote (4, 8), used with m = 2, 3, 4: E[m] = 3, so k = 5
gives 8 = ask and k = 1 gives 4 = bid), so an informed trader gains nothing and the noise-optimal quote is
already safe. At lambda = 0 the maker's quote equals the brute-force best quote against noise (tested with exact
fractions). At lambda = 1 there is no noise, the value is 0, and the equilibrium is not unique (the quotes are
spread over many options), so the spread of 4.34 there means nothing.

**More elastic noise trader, r in {1, 2}: the spread widens, a little.** The noise-optimal quotes are then narrower
(spread 3.0) and informed traders can profit from them, so adverse selection costs the maker something. At
lambda = 0.5 and 0.75 the maker mixes: for m = 2, 3, 4 it plays (4, 7), (4, 8) and (5, 8) with about 1/3 each
(`quotes` column of `results/market_elastic.csv`): my reading is that randomising stops an informed trader from reading m off the
quote and trading against the narrow one. Mean spread: 3.000, 3.000, 3.200, 3.200 for lambda = 0, 0.25,
0.5, 0.75; cards 1 and 5 keep spread 3.0, cards 2 to 4 go to 3.33. Maker value: 1.225, 0.881, 0.575, 0.287.
The direction is the one Glosten and Milgrom (1985) predict, more informed flow, wider spread, but the effect
here is one step on an integer quote grid, not a smooth curve.

**Mid-price versus fair value.** The mid-price is not E[V | m]. With the spec game the mid is 5.0, 6.0, 6.0, 6.0,
7.0 for m = 1..5 while E[V | m] is 4.5, 5.25, 6.0, 6.75, 7.5: the maker shades its quotes toward 6, the centre of the
noise traders' reservations, because that is where the noise trades. In this toy, where the noise trader's demand is
centred decides the quotes more than the maker's own estimate of V does. I did not try to remove this.

Four other noise settings (`results/market_summary.csv`, mean spread at lambda = 0, 0.25, 0.5, 0.75): r in {2}: 4.0
at all four; r in {1, 2, 3, 4}: 5.00, 5.01, 5.02, 5.02; r in {1}: 2.60, 3.60, 3.51, 3.54 (a jump of 1.0 between
lambda = 0 and 0.25, then flat, not monotone). I chose {1, 2} for the second table because it shows the effect with a clean
mixed equilibrium; it was picked after looking at these runs, and the spec game's flat result is reported above as it came out.

### What didn't work

1. **My first variants did not match OpenSpiel, and the cause was rounding, not a formula.** CFR and CFR+
   matched OpenSpiel's published numbers up to 100 iterations, then drifted: Leduc CFR+ at 1000 iterations gave
   0.2450 mbb instead of 0.2572 (4.7% off) and Leduc DCFR at 100 iterations gave 7.7542 instead of 7.7533. CFR is
   chaotic: a regret near zero flips sign because of a 1e-16 difference, regret matching then jumps, and the gap grows.
   `scripts/roundoff_check.py` (`results/roundoff_leduc_*.csv`) shows it: the same algorithm with the sum over
   actions in reverse order, or with merged suits (288 infosets), starts equal and at 1000 iterations is off by
   6.3e-2 and 2.5e-2 (CFR+), 2.6e-1 and 8.6e-2 (LCFR), 3.0e-1 and 4.9e-2 (DCFR) relative to OpenSpiel. Copying
   OpenSpiel's order of floating-point operations brings the difference to 4e-13 or less. The cost: a few lines of
   `reference.py` read less naturally, and each has a comment. The other orders are the same algorithm; only
   matching OpenSpiel digit for digit needs the same order. (The numbers of the first version are from my step 2
   notes in `PROGRESS.md`; its outputs were not kept as files.)
2. **Linear averaging on top of plain regret matching is worse than no averaging on Leduc.** `cfr_linavg` gives
   80.4 mbb at 1000 iterations against 11.8 for plain CFR (`results/convergence_leduc.csv`), and 14.6 against 2.04 at
   10,000; its curve is jagged and its log-log slope (-0.48 to -0.55) is the shallowest of all variants. It is not a
   bug: OpenSpiel's `_CFRSolver(linear_averaging=True)` agrees with it at every checkpoint (relative difference 0.0).
   Plain regret matching has a jumpy current strategy, and weighting late iterations heavily lets that noise through.
   Combined with regret clipping or discounting (CFR+, LCFR, DCFR) the same weight gives the fastest curves, so
   my guess is that the clipping or discount is what tames the noise; I did not run that as a separate experiment.
3. **Sampling does not pay on Leduc.** External-sampling MCCFR needs 24.5 s to get below 10 mbb on one core and does
   not reach 1 mbb in 60 s (final values 6.1 to 6.7 mbb after 1.1e7 to 1.3e7 iterations), while full-tree CFR+ gets
   below 10 mbb in 0.017 s: about 1400 times faster. A full walk of Leduc costs 0.1 ms with the fast engine, so there is
   nothing to save; sampling is meant for trees too big to walk. I report the comparison as measured, not the result I
   expected from the paper.
4. **ES-MCCFR on Kuhn at 1e4 iterations is too noisy to compare tightly.** The ratio of 5-seed medians to OpenSpiel
   is 0.70, close to the lower end of the range I set in advance (0.67 to 1.5). OpenSpiel's own five seeds range from
   7.5 to 17.3 mbb at that horizon and mine from 5.3 to 11.4 (`results/crosscheck_es.csv`). Five seeds is too few to say
   more than "same order of magnitude"; the larger horizons are tighter (0.90 to 1.03 on Kuhn).
5. **I could not reproduce Burch's CFR+ slope on Leduc.** He reports -1.33; I measure -1.65 (reference engine) and
   -1.71 (fast engine) over different windows. His implementation and range differ, so I treat only the ordering as
   evidence. On Kuhn my fast-engine CFR+ slope over 1,000 to 100,000 iterations is -0.75 (`results/slopes_kuhn.json`,
   key `fast/cfr_plus`), shallower than the -0.96 over 100 to 10,000, because the curve is a noisy sawtooth.
6. **Timing on a shared machine.** The first timing run of the results table (`results/table_timing_first_run_busy_host.csv`,
   load average 39-55) gave Leduc CFR+ 1.85 s for 10,000 iterations and Leduc CFR 1.42 s, against 1.02 s for both in
   the rerun at load average 11-13 that the table uses. Same code, same core. In the speed run, the first two repetitions
   ran at half speed because another job was on the same core; all engines slowed together, so ratios hold, and the
   medians come from the clean repetitions (rows are kept as measured in `results/speed.csv`). Treat absolute seconds as
   a rough guide; iteration counts are exact.
7. **The market game as specified shows no adverse selection.** With the spec's noise trader (r in {1, 2, 3}) the
   mean spread is flat at 4.00 for lambda up to 0.75 (see the extension section), so I changed the noise trader's
   elasticity to get a widening spread. That is a design change made after seeing the result, and the README says so
   there. Two of the five settings I tried (r in {1} and r in {1, 2}) widen the spread; the other three are flat.
8. **Smaller dead ends.** numba's on-disk cache of the self-recursive ES-MCCFR function caused a segmentation
   fault when it was also called from Python, so that function is not cached (the other kernels are). A published
   Leduc NashConv for vanilla CFR in the PSRO paper could not be matched by either of OpenSpiel's update schedules, so I
   use the published game value (-0.085606424078) as the Leduc reference instead.

## 3. Tech Stack, APIs, and Other Resources

- **Languages and libraries.** Python 3.11, numpy 2.4.6, numba 0.68.1, matplotlib 3.11.2, pytest 9.2.0
  (pinned in `requirements.txt`). Tested against OpenSpiel 2.0.2 (`open_spiel`); no other versions were tried.
- **Tools.** `taskset` to pin timing runs to one core, `OMP_NUM_THREADS=1`.
- **External APIs.** None. OpenSpiel is used as a local library, as the reference to compare against.
- **Datasets.** There is no dataset. Both games are defined in code from their published rules; every number
  comes from running the code. Nothing is downloaded or redistributed.
- **Papers and prior work.**

- H. W. Kuhn (1950). A simplified two-person poker. Contributions to the Theory of Games 1.
- M. Zinkevich, M. Johanson, M. Bowling, C. Piccione (2007). Regret Minimization in Games with Incomplete Information. NeurIPS.
- T. W. Neller, M. Lanctot (2013). An Introduction to Counterfactual Regret Minimization. http://modelai.gettysburg.edu/2013/cfr/cfr.pdf
- M. Lanctot, K. Waugh, M. Zinkevich, M. Bowling (2009). Monte Carlo Sampling for Regret Minimization in Extensive Games. NeurIPS.
- O. Tammelin (2014). Solving Large Imperfect Information Games Using CFR+. arXiv:1407.5042.
- N. Brown, T. Sandholm (2019). Solving Imperfect-Information Games via Discounted Regret Minimization. AAAI. arXiv:1809.04040.
- F. Southey et al. (2005). Bayes' Bluff: Opponent Modelling in Poker. UAI. arXiv:1207.1411.
- M. Johanson, K. Waugh, M. Bowling, M. Zinkevich (2011). Accelerating Best Response Calculation in Large Extensive Games. IJCAI.
- M. Lanctot et al. (2017). A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning. NeurIPS. arXiv:1711.00832. (Leduc value -0.085606424078)
- M. Lanctot et al. (2019). OpenSpiel: A Framework for Reinforcement Learning in Games. arXiv:1908.09453.
- N. Burch (2017). Time and Space: Why Imperfect Information Games are Hard. PhD thesis, University of Alberta.
- Code read for reference: google-deepmind/open_spiel, int8/counterfactual-regret-minimization, lifrordi/DeepStack-Leduc.

## 4. Getting Started: Setup and Running Instructions

Prerequisites: Python 3.11 and the packages in `requirements.txt`. The pinned versions are the ones I tested.

```
pip install -r requirements.txt            # numpy, numba, matplotlib, pytest, open_spiel
python -m pytest -q                         # 123 tests, about 30 s
```

Reproduce each result (the commands write the files named in section 2 under `results/`):

```
python scripts/kuhn.py --iters 100000                                   # Kuhn strategy, value, family check
python scripts/convergence.py --game kuhn  --engine fast --iters 100000
python scripts/convergence.py --game leduc --engine fast --iters 10000
python scripts/convergence.py --game kuhn  --engine fast --iters 1000000 --variants es_mccfr --seeds 0 1 2 3 4
python scripts/convergence.py --game leduc --engine fast --iters 1000000 --variants es_mccfr --seeds 0 1 2 3 4
python scripts/plots.py                                                 # results/convergence.png, wallclock_leduc.png
python scripts/profile_speed.py --profile
python scripts/profile_speed.py --speed                                 # pin to one core for timing
python scripts/wallclock.py                                             # about 16 minutes
python scripts/headline.py                                              # headline numbers, about 1 minute
python scripts/crosscheck.py det --game leduc --variant cfr_plus --long # repeat per game and variant
python scripts/crosscheck.py br
python scripts/crosscheck.py es
python scripts/crosscheck.py summary
python scripts/table.py --time && python scripts/table.py               # results table
python scripts/market.py                                                # toy market game, results/market.csv
python scripts/market.py --reservations 1 2 --out market_elastic.csv    # and the more elastic variant
```

For timing, pin to one core (`taskset -c N ...`), set `OMP_NUM_THREADS=1`, and expect numbers to move with
the load of the machine. The reference engine and the Python OpenSpiel solvers are slow on Leduc (the
cross-check of linear averaging, LCFR and DCFR takes about 30 minutes each). The reference-engine
rows in `results/convergence_*.csv` come from `python scripts/convergence.py --game kuhn --iters 10000`,
`--game leduc --iters 1000 --variants cfr cfr_linavg lcfr dcfr`, `--game leduc --iters 3000 --slope-to 1000 --variants cfr_plus`,
and `--game kuhn --engine reference --iters 100000 --variants es_mccfr --seeds 0 1 2 3 4`.

## 5. How to Contribute and Report Issues

Open issues and pull requests at https://github.com/dangnguyenducanh/cfr-poker.

Before a pull request, run the test suite from the repository root and make sure it passes:

```
python -m pytest -q
```

If you change anything that moves a number, rerun the script that writes it (section 4) so the files under
`results/` and the tables in this README stay in step.

## 6. Conclusion and License

The project shows that CFR+ and its discounted variants solve Leduc hold'em to well under 1 mbb/hand in a few
hundred to a few thousand iterations, that a readable engine and a fast one give identical numbers, and that both
agree with OpenSpiel to rounding error (the failed first attempt in "What didn't work" explains why matching it
digit for digit needed its order of floating-point operations).

Limits and caveats:

- Tested against OpenSpiel 2.0.2, Python 3.11, numpy 2.4.6, numba 0.68.1. No other versions were tried.
- The deterministic cross-check demands agreement from iteration 1 to 1000 (the required checkpoints), and agrees to 4e-13.
  Beyond 1000 iterations agreement is reported but not required: still 8.6e-12 or better at 10,000 on Leduc and exactly 0 on Kuhn to 100,000.
- Exploitability is that of the average strategy only, not of the last iterate.
- Monte Carlo results use 5 seeds per setting; medians are shown, not confidence intervals.
- Leduc uses 936 information sets (suited) by default so that the numbers equal OpenSpiel's. `Leduc(merge_suits=True)`
  gives the 288-set version: same algorithm, different floating-point sums (item 1 of "What didn't work"). Its exploitability of our policies is
  checked against OpenSpiel's evaluator too (`results/crosscheck_br.csv`).
- Wall-clock numbers were measured on a shared 24-core host (load average 11-56 during the runs), pinned to one core.
  The CPU is an Intel Core Ultra 9 285K (no AVX-512; the numba code is plain loops, no hand-written SIMD).
- The market game is a toy with 25 maker-card and lambda rows per setting; its exploitability bar (< 0.1 mbb, 1 bb = 1 unit of V)
  is met for all of them, but there is no outside reference to check it against. It is tested against a brute-force
  best quote at lambda = 0 and against the reference engine.
- Not done: outcome-sampling or public-chance-sampling MCCFR, CFR+ with t^2 averaging, Texas hold'em or any abstraction,
  neural methods, a C++ port, multithreading. The numba engine was enough for the speed-up asked for.

Licence: MIT, see `LICENSE`. OpenSpiel and the other libraries and papers listed in section 3 keep their own licences and copyrights.
