# SPEC: cfr-poker

The contract for building this repo. Every later step follows it. Where the owner's prompt and this spec differ, this spec wins and the reason is in PROGRESS.md under "Decisions".

Research and checks for this spec were done on 2026-12-09 on the shared host (load average 50-82 on 24 cores). All reference numbers below marked "measured" were produced on that date with `open_spiel==2.0.2` from the `quant` env, pinned to cores 20-21.

---

## 1. Goal and interview story

**Question this answers.** How do you find an unexploitable strategy in a game with hidden information, and how do you prove you found it?

**What gets built.** Counterfactual regret minimization (CFR) and its variants (CFR+, linear averaging, Linear CFR, Discounted CFR, external-sampling Monte Carlo CFR) from scratch for Kuhn poker and Leduc hold'em. An exact best-response computation measures exploitability. Results are checked three ways: against Kuhn's closed-form equilibrium family, against the published Leduc game value, and against DeepMind's OpenSpiel.

**Why a quant firm cares.** Trading is a repeated game with hidden information: the other side knows something you don't, and you price that in. CFR is self-play driven by expected-value regret. Exploitability is a worst-case P&L number: how much a perfect adversary who knows your strategy wins per hand. The optional market-making game (M6) makes the link concrete: the equilibrium bid-ask spread widens when more of the order flow is informed (adverse selection).

**Target CV bullet** (from the brief, placeholders filled only from README numbers):
> Implemented CFR, CFR+ and Monte Carlo CFR for Kuhn and Leduc poker; drove exploitability below [X] milli-big-blinds per hand in [N] iterations, matched Kuhn's known equilibrium value of −1/18, and cross-checked against DeepMind's OpenSpiel.

---

## 2. Data

**There is no dataset.** Both games are defined in code from their published rules, and every number comes from running the code. The `data/` folder is not used (it stays gitignored per TEAM_RULES).

External inputs and their status (checked 2026-12-09):

| Input | Where | Used for | Status | Licence / redistribution |
|---|---|---|---|---|
| OpenSpiel 2.0.2 (`pyspiel`) | pip wheel, already in `quant` env | M5 cross-check, reference numbers | `import pyspiel` works; `kuhn_poker`, `leduc_poker`, `CFRSolver`, `CFRPlusSolver`, `ExternalSamplingMCCFRSolver`, `exploitability`, `nash_conv` all present; Python `discounted_cfr.LCFRSolver/DCFRSolver` present | Apache-2.0. Used as a dependency only; no OpenSpiel code is copied into the repo. |
| github.com/google-deepmind/open_spiel | web | reading | HTTP 200 | Apache-2.0 |
| github.com/int8/counterfactual-regret-minimization | web | reading (Kuhn walkthrough) | HTTP 200 | not vendored |
| github.com/lifrordi/DeepStack-Leduc | web | reading after M4 works | HTTP 200 | not vendored |
| Papers (Section 3 list) | arXiv / NeurIPS / Gettysburg | formulas, reference values | all HTTP 200, PDFs read | cited, never redistributed |

**Caching layout.** None needed. Nothing is downloaded at run time. Results (CSV/JSON/PNG, all < 1 MB) go to `results/` and are committed. Logs go to `logs/` (gitignored).

**Fallback if OpenSpiel breaks** (import error or API change): use the measured reference table in Section 5.0 and the published values (Kuhn −1/18; Leduc −0.085606424078; uniform-policy NashConv 11/12 and 4.747222222222222). State in the README that the live cross-check was not run and why.

**Known biases in the measurements** (not in data, since there is none):
- Exploitability depends on conventions: alternating vs simultaneous updates and the averaging weights change the curve by constant factors. Measured: OpenSpiel vanilla CFR on Leduc at 500 iterations has NashConv 0.0430 with alternating updates and 0.1117 with simultaneous updates; the PSRO paper (Lanctot et al. 2017, App. E.2) reports 0.063591 with an unstated implementation. So that published 0.063591 is **not** used as an acceptance check. We fix OpenSpiel's conventions (Section 3.5) so our numbers are comparable to one reference.
- Units: Kuhn and Leduc have antes, not blinds. We define 1 big blind := 1 chip (the ante), so mbb/hand = 1000 × exploitability in chips. The README states this next to every mbb number.
- Wall-clock on a host with load ~50-80 is noisy (Section 8 protocol).
- MCCFR is random: results are medians over 5 seeds with min/max.

---

## 3. Method

### 3.1 Notation
History h, terminal histories Z, information set (infoset) I, actions A(I), acting player P(h). σ is a strategy profile. π^σ(h) is the probability of reaching h; π_i^σ(h) is player i's own contribution; π_{−i}^σ(h) is the contribution of the opponent **and chance**. u_i(z) is player i's payoff in chips. Both games are two-player zero-sum, so u_1 = −u_0. Player 0 = "P1" in the papers (acts first).

### 3.2 Games

**Kuhn poker** (Kuhn 1950; rules as in Neller & Lanctot 2013 §3.1). Cards J < Q < K. Each player antes 1 and gets one card. Player 0 acts first. Actions: 0 = pass (check/fold), 1 = bet (bet/call), bet size 1. Sequences: pp → showdown ±1; pbp → player 1 wins 1; pbb → showdown ±2; bp → player 0 wins 1; bb → showdown ±2. 12 infosets; OpenSpiel's tree has 58 nodes (30 terminal, 24 decision, 4 chance).

**Leduc hold'em** (Southey et al. 2005 §2; OpenSpiel `leduc_poker`). Six cards: two suits of J, Q, K (card ids 0..5, rank = id // 2, as in OpenSpiel, verified). Each player antes 1 and gets one private card. Round 1: player 0 acts first; fixed raise size 2. A public card is then dealt. Round 2: player 0 acts first; raise size 4. At most 2 raises per round (bet + raise). Fold is legal only when facing a bet. A round ends when a bet is called or both check. Showdown: a private card that pairs the public card wins; otherwise the higher rank wins; equal ranks split (net 0). Actions: 0 = fold, 1 = call/check, 2 = raise (OpenSpiel's encoding). Chance: player 0's card (6 outcomes), player 1's card (5), public card (4), all uniform.
- Infoset keys use **ranks only** (private rank, public rank, betting history), giving 288 infosets instead of the 936 suited ones (Burch 2017 PhD thesis §4.3: "936 information sets, or 288 … using poker-specific knowledge"). Reason: suits never matter, and because regret matching, RM+ and the discounts are all scale-invariant, merging the two suit-mirror infosets gives the identical strategy at every iteration (their regrets are equal by symmetry, the merged regret is twice that). The tree itself still deals the 6 suited cards so it matches OpenSpiel node for node: 9457 nodes (5520 terminal, 3780 decision, 157 chance), measured.

### 3.3 CFR (vanilla)

| Quantity | Formula | Source |
|---|---|---|
| Counterfactual value of history h | v_i(σ, h) = Σ_{z ⊒ h} π_{−i}^σ(h) π^σ(h, z) u_i(z) | Neller & Lanctot 2013 Eq. (1); Zinkevich et al. 2007 Eq. (5) (normalized form) |
| Instantaneous regret | r^t(I, a) = Σ_{h∈I} [v_i(σ^t_{I→a}, h) − v_i(σ^t, h)] | Neller & Lanctot Eqs. (2)-(3); Brown & Sandholm 2019 §Background |
| Cumulative regret | R^T(I, a) = Σ_{t=1}^T r^t(I, a) | Neller & Lanctot Eq. (4); Zinkevich Eq. (7) (×T) |
| Regret matching | σ^{T+1}(I, a) = R^{T,+}(I,a) / Σ_b R^{T,+}(I,b) if the sum > 0, else 1/\|A(I)\|; R^+ = max(R, 0) | Zinkevich Eq. (8); Neller & Lanctot Eq. (5); Brown & Sandholm Eq. (3) |
| Average strategy (this is what converges, not σ^T) | σ̄^T(I, a) = Σ_t w_t π_i^{σ^t}(I) σ^t(I, a) / Σ_t w_t π_i^{σ^t}(I); w_t = 1 for CFR; uniform if the denominator is 0 | Zinkevich Eq. (4); Brown & Sandholm Eq. (5) and §"Weighted Averaging Schemes"; OpenSpiel `cfr.py` |
| Convergence | avg regret < ε for both players ⇒ σ̄ is a 2ε-Nash equilibrium (Thm 2); R_i^T ≤ Σ_I R_imm^{T,+}(I) (Thm 3); R_i^T ≤ Δ_{u,i} \|I_i\| √\|A_i\| / √T (Thm 4), i.e. O(1/√T) | Zinkevich Theorems 2-4 |

Implementation form (what the code computes): in a pass for player i, each node returns v(h) = expected utility below h under σ (not reach-weighted). At a node h ∈ I of player i: regret[I, a] += π_{−i}(h) · (v(h·a) − v(h)); strategy_sum[I, a] += w_t · π_i(h) · σ^t(I, a). This is Neller & Lanctot Algorithm 1 lines 21-26 and OpenSpiel `_compute_counterfactual_regret_for_player`, with chance enumerated (not sampled).

### 3.4 Variants (M3)

All variants change only (a) how cumulative regrets are updated after a player's pass and (b) the averaging weight w_t.

| Name in code | Regret update after player i's pass (applied to i's infosets, after summing over all h ∈ I) | w_t | Source |
|---|---|---|---|
| `cfr` | R ← R + r | 1 | Zinkevich 2007 |
| `cfr_linavg` | R ← R + r | t | "linear averaging" of Tammelin 2014 / Brown & Sandholm 2019, applied to plain RM; OpenSpiel `_CFRSolver(linear_averaging=True)` |
| `cfr_plus` | Q ← max(Q + r, 0) (regret-matching+) | t (Tammelin's w_T = max(T − d, 0) with delay d = 0) | Tammelin 2014 §2 (unnumbered equations, Algorithm 1 line 26); Brown & Sandholm §Background "CFR+"; OpenSpiel `CFRPlusSolver` |
| `lcfr` | R ← (R + r) · t/(t+1) | t | Brown & Sandholm 2019 §"Regret Discounting" (Linear CFR = DCFR_{1,1,1}); OpenSpiel `LCFRSolver` |
| `dcfr` | R ← R + r, then positive entries × t^α/(t^α+1), negative entries × t^β/(t^β+1); α = 3/2, β = 0, γ = 2 | t^γ = t² | Brown & Sandholm 2019 §"Regret Discounting", Theorem 2; OpenSpiel `DCFRSolver` (discount applied after the pass, `>= 0` counts as positive) |

Critical detail: RM+ clipping is applied to the **infoset sum** after the pass, never per history. Clipping per history is a known bug that changes the result; the M3 test against OpenSpiel at iterations 2-10 catches it.

Not used: Brown & Sandholm's t² averaging for CFR+ (they found it faster). We keep w_t = t to match Tammelin and OpenSpiel exactly; t² is listed as a possible extension.

### 3.5 Update schedule (fixed for every full-tree variant)

Alternating updates, as in OpenSpiel and Tammelin 2014 §2 ("CFR+ is a vector-form, alternatingly updating algorithm"); Brown & Sandholm 2019 note alternating updates are "far better" in practice. Iteration t:
1. Pass for player 0 using σ_0^t, σ_1^t: accumulate player 0's regrets and strategy sums (weight w_t).
2. Apply the variant's regret update to player 0's infosets; recompute σ_0^{t+1} by regret matching.
3. Pass for player 1 using σ_0^{t+1}, σ_1^t: accumulate player 1's regrets and strategy sums (weight w_t).
4. Apply the variant's update to player 1; recompute σ_1^{t+1}.
σ^1 is uniform. Reason: this is exactly OpenSpiel's `evaluate_and_update_policy`, so M5 can demand agreement to ~1e-9, not just "similar curves".

### 3.6 External-sampling MCCFR (M4)

| Quantity | Formula | Source |
|---|---|---|
| Sampled counterfactual value | ṽ_i(σ, I \| j) = Σ_{z ∈ Q_j ∩ Z_I} (1/q(z)) u_i(z) π_{−i}^σ(z[I]) π^σ(z[I], z) | Lanctot et al. 2009 Eq. (6) |
| Unbiased | E_j[ṽ_i(σ, I \| j)] = v_i(σ, I) | Lanctot 2009 Lemma 1, Eqs. (7)-(9) |
| External sampling | sample chance and opponent actions, enumerate own actions; q(z) = π_{−i}^σ(z), so the 1/q(z) cancels the opponent-and-chance reach | Lanctot 2009 §3 "External-Sampling MCCFR" |
| Sampled regret | r̃(I, a) = (1 − σ(a\|I)) Σ_{z ∈ Q ∩ Z_I} u_i(z) π_i^σ(z[I]a, z), computed as ṽ(h·a) − ṽ(h) at the one visited h ∈ I | Lanctot 2009 Eq. (11); OpenSpiel `external_sampling_mccfr.py` `_update_regrets` |
| Bound | regret O(1/√T) with high probability; per-iteration cost O(√\|H\|) vs O(\|H\|) for vanilla CFR in balanced games | Lanctot 2009 Theorem 4 and the text after it |

Implementation: one iteration = one traversal per player (player 0 then 1). At the traverser's nodes: compute σ by regret matching from current regrets, recurse into every action, regret[I, a] += ṽ(h·a) − ṽ(h). At opponent nodes: sample one action from σ, and add σ(I, ·) to that opponent's strategy sum ("simple" averaging, OpenSpiel `AverageType.SIMPLE`, the default of its C++ and Python solvers). At chance nodes: sample one outcome, independently at each chance node visited. Plain regret matching (not RM+) and w_t = 1, matching OpenSpiel.

### 3.7 Best response and exploitability (M2)

| Quantity | Formula | Source |
|---|---|---|
| Best-response action at infoset I of player b | a*(I) = argmax_a Σ_{h ∈ I} π_{−b}^σ(h) · v_b^{BR}(h·a); ties → lowest action index (OpenSpiel's convention) | standard; Johanson et al. 2011 (IJCAI) "Accelerating Best Response Calculation in Large Extensive Games"; OpenSpiel `best_response.py` |
| Exploitability | e(σ) = [u_0(BR(σ_1), σ_1) + u_1(σ_0, BR(σ_0))] / 2 | Lanctot et al. 2019 (OpenSpiel paper) §3.2.5; OpenSpiel `exploitability.py` |
| NashConv | NashConv(σ) = Σ_i [u_i(BR(σ_{−i}), σ_{−i}) − u_i(σ)] = 2e(σ) in a zero-sum game | Lanctot et al. 2017 (PSRO) §4.2; OpenSpiel paper §3.2.5 |
| Value bound used in tests | \|u_0(σ) − v*\| ≤ NashConv(σ) | follows from the two definitions |
| Units | mbb/hand = 1000 · e(σ) in chips, with 1 bb := 1 ante chip | convention stated in Section 2 |

Algorithm (on the flat tree, Section 4): nodes are stored breadth-first, so each depth level is a contiguous index range. (1) Forward pass: π_{−b}(h) for every node. (2) Backward pass level by level from the deepest: terminals give u_b; chance and opponent nodes give Σ p·v; for b's nodes first accumulate q(I, a) += π_{−b}(h) · v(h·a) over the whole level, then set v(h) = v(h·a*(I)). This works because every infoset's histories sit at the same depth in all three games; `tree.py` asserts it. v_b(root) = u_b(BR, σ_{−b}).

### 3.8 Kuhn equilibrium family (M1 check)

Kuhn 1950; stated in Wikipedia "Kuhn poker" §Optimal strategy and implemented in OpenSpiel `pyspiel.kuhn_poker.get_optimal_policy(alpha)`. For α ∈ [0, 1/3]:

| Player | Card | First decision: P(bet) | Facing a bet: P(call) |
|---|---|---|---|
| 0 | J | α | 0 (after pass-bet) |
| 0 | Q | 0 | α + 1/3 (after pass-bet) |
| 0 | K | 3α | 1 (after pass-bet) |
| 1 | J | 1/3 (after pass) | 0 |
| 1 | Q | 0 (after pass) | 1/3 |
| 1 | K | 1 (after pass) | 1 |

Game value for player 0: −1/18 ≈ −0.0555556 chips/hand. Check procedure: read α̂ = σ̄(J, bet); require α̂ ∈ [0, 1/3] and the max absolute deviation of all 11 other probabilities from the table (with α = α̂) below the tolerance. Infosets that the average strategy reaches with probability < 1e-6 are skipped (for example, K's pass-bet node when α̂ ≈ 1/3).

### 3.9 Baselines
- Uniform random policy (exploitability: Kuhn 458.333 mbb, Leduc 2373.611 mbb).
- OpenSpiel's own solvers on the same games (M5).
- Vanilla CFR as the baseline for CFR+/LCFR/DCFR; full-tree CFR+ as the baseline for ES-MCCFR in wall-clock.

---

## 4. Repo layout

The owner's prompt gives milestones, not a file tree. Flat layout, fewest files:

```
cfr-poker/
├── SPEC.md  PROGRESS.md  README.md  requirements.txt  .gitignore  LICENSE (MIT, added in step 4)
├── cfr/
│   ├── __init__.py
│   ├── games.py          # Kuhn, Leduc (and MarketGame in M6). Same small interface, plain classes.
│   ├── reference.py      # Readable recursive CFR over game states (Neller-style), all 5 full-tree variants.
│   │                     #   Regrets/strategy sums: dict infoset_key -> np.ndarray. The "before" in M4.
│   ├── mccfr.py          # Readable recursive external-sampling MCCFR over game states.
│   ├── tree.py           # Walk a game once -> flat breadth-first numpy arrays (contract below).
│   ├── best_response.py  # BR values, exploitability, expected value on the flat tree (numpy arrays in, numba-jitted in M4).
│   └── fast.py           # numba versions on the flat tree: full-tree CFR variants (forward/backward loops),
│                         #   ES-MCCFR (recursive njit). The "after" in M4.
├── scripts/
│   ├── kuhn.py           # M1: train, print average strategy per infoset, value, alpha-family check
│   ├── convergence.py    # M2-M4: exploitability vs iterations for game x variant x engine
│   ├── profile_speed.py  # M4: cProfile of reference engine + iterations/s table (reference, fast, OpenSpiel C++)
│   ├── wallclock.py      # M4: exploitability vs wall-clock, Leduc, CFR / CFR+ / ES-MCCFR, 5 interleaved reps
│   ├── crosscheck.py     # M5: OpenSpiel solvers vs ours, OpenSpiel BR on our policies, ES-MCCFR seeds
│   ├── headline.py       # bullet numbers [X], [N]
│   ├── market.py         # M6 (optional)
│   └── plots.py          # all figures from results/*.csv
├── tests/                # pytest; all pass before every commit
├── results/              # committed CSV/JSON/PNG/TXT, each < 1 MB
└── logs/                 # gitignored
```

**`games.py` interface** (each game class): `initial_state()`, `is_terminal(s)`, `is_chance(s)`, `chance_outcomes(s) -> [(outcome, prob)]`, `player(s) -> 0|1`, `legal_actions(s) -> sorted list[int]`, `next_state(s, a)`, `utility(s) -> float` (player 0's payoff in chips), `infoset_key(s) -> str` (acting player's view; Kuhn e.g. `"Q:pb"`, Leduc e.g. `"Q|K:rrc/cr"` = private|public:round1/round2). States are immutable tuples. Action ids equal OpenSpiel's for both poker games, so lockstep traversal maps trees one to one.

**`tree.py` contract** (`Tree` dataclass, all numpy, nodes breadth-first so parents precede children and each depth is contiguous):
`kind[n]` int8 (0 terminal, 1 chance, 2 decision) · `player[n]` int8 (−1 if not decision) · `infoset[n]` int32 (−1 if not decision) · `child_start[n]`, `n_children[n]` int32 (children contiguous) · `child_prob[n]` float64 (chance probability of reaching n from its parent, 1.0 otherwise) · `utility[n]` float64 (player 0, terminals) · `level_start[d]` int32 · `infoset_player[k]`, `infoset_n_actions[k]` · `infoset_keys` (list[str], Python side only). Regrets, strategies and strategy sums are float64 arrays `[n_infosets, max_actions]` with unused columns zero. Asserts: every infoset's nodes share one depth and one action count.

**Two engines, on purpose.** `reference.py` is the code to explain line by line in an interview; `fast.py` is the same math on flat arrays. They are written independently and must agree to 1e-10 (test), which also guards both.

---

## 5. Milestones and acceptance checks

### 5.0 Reference values to reproduce

Published:
| Value | Number | Source |
|---|---|---|
| Kuhn value for player 0 | −1/18 | Kuhn 1950; Wikipedia "Kuhn poker" |
| Leduc value for player 0 | −0.085606424078 | Lanctot et al. 2017 (PSRO) App. E.2, sequence-form LP |
| Kuhn uniform-policy NashConv | 11/12 (exploitability 0.458333 chips) | OpenSpiel `exploitability_test.py` (citing Springer 978-3-319-75931-9_5) |
| Leduc uniform-policy NashConv | 4.747222222222222 | OpenSpiel `exploitability_test.py` |
| Kuhn / Leduc "always first action" NashConv | 2 / 2 | OpenSpiel `exploitability_test.py` |
| Kuhn uniform BR actions | player 0: J bet, Q bet, K pass(tie→lowest), Jpb fold, Qpb call, Kpb call; player 1: bet after pass with all cards; facing bet: J fold, Q call, K call | OpenSpiel `exploitability_test.py` |
| Infoset counts | Kuhn 12; Leduc 936 suited / 288 by rank | Neller & Lanctot §3.2; Burch 2017 thesis §4.3 |
| Log-log slopes of exploitability (average strategy) | Kuhn CFR −0.80, CFR+ −0.84; Leduc CFR −0.72, CFR+ −1.33 | Burch 2017 thesis Table 4.1 (their implementation; loose comparison only) |

Measured with OpenSpiel 2.0.2 on 2026-12-09 (exploitability in **mbb/hand**; C++ `CFRSolver`/`CFRPlusSolver`, Python `LCFRSolver`/`DCFRSolver`):
| Game | Variant | t=1 | t=10 | t=100 | t=1000 |
|---|---|---|---|---|---|
| Kuhn | CFR | 458.333 | 68.6988 | 8.22598 | 0.937617 |
| Kuhn | CFR+ | 458.333 | 32.6871 | 1.19440 | 0.0873653 |
| Kuhn | LCFR | 458.333 | 21.2507 | 1.08903 | 0.0935299 |
| Kuhn | DCFR | 458.333 | 22.7788 | 1.66634 | 0.146500 |
| Leduc | CFR | 2373.61 | 888.579 | 95.7164 | 11.8178 |
| Leduc | CFR+ | 2373.61 | 610.439 | 13.4160 | 0.257152 |
| Leduc | LCFR | 2373.61 | 721.065 | 34.4895 | not run |
| Leduc | DCFR | 2373.61 | 778.802 | 7.75326 | not run |

Also measured: Kuhn CFR 1e4 → 0.113324, 1e5 → 0.0173105 mbb; Kuhn CFR+ 1e4 → 0.00963276, 1e5 → 0.00214206 mbb; Leduc CFR+ 3000 → 0.0370500 mbb with player-0 value −0.0856051. OpenSpiel C++ CFR at 1e5 iterations on Kuhn gives a max family deviation of 9e-5 (α̂ = 0.2028).
ES-MCCFR (C++ `ExternalSamplingMCCFRSolver`, seeds 0/1/2, mbb/hand): Kuhn 1e4: 8.94/13.83/7.52; 1e5: 3.24/2.61/2.35; 1e6: 0.869/0.531/0.691. Leduc 1e4: 298.0/270.3/281.2; 1e5: 76.0/65.1/59.2; 1e6: 26.7/19.2/20.1 (≈ 26 s per 1e6 iterations on a loaded core).
Speed yardsticks (core 20-21, load ~75): OpenSpiel C++ CFR on Leduc ≈ 9 ms/iteration; Python OpenSpiel CFR ≈ 0.16 s/iteration; C++ ES-MCCFR ≈ 26-37 µs/iteration; one `pyspiel.exploitability` call on Leduc ≈ 65 ms.

Checkpoint grid used everywhere unless stated: t ∈ {round(10^(k/20)) : k = 0, 1, …} ∪ {T}, deduplicated (about 20 points per decade).

### M1 — Kuhn: tree, infosets, vanilla CFR, average strategy
Build: `games.Kuhn`, `reference.py` (vanilla CFR, Section 3.3/3.5), `tree.py`, value of a profile, `scripts/kuhn.py`.
Acceptance:
- Kuhn has 12 infosets; tree has 58 nodes (30 terminal, 24 decision, 4 chance). Payoff test covers all 5 sequences × 6 deals against the Neller & Lanctot §3.1 table.
- `scripts/kuhn.py` prints the average strategy per infoset (12 rows: infoset, P(pass), P(bet)) and writes `results/kuhn_strategy.csv`, `results/kuhn.json`.
- After T = 100,000 vanilla CFR iterations: |u_0(σ̄) + 1/18| < 1e-4; α̂ ∈ [0, 1/3]; max family deviation < 1e-3 (OpenSpiel reaches 9e-5 here, so this has 10× slack).
- After T = 1,000: exploitability equals OpenSpiel's 0.937617 mbb within relative 1e-5 (needs M2's BR; checked at the end of step 1).

### M2 — Exploitability by best response; log-log plot
Build: `best_response.py` (Section 3.7), `scripts/convergence.py`, `scripts/plots.py`.
Acceptance:
- BR reference values: Kuhn uniform NashConv = 11/12 and Leduc uniform NashConv = 4.747222222222222 (Leduc needs step 2's game; test added then), first-action policy NashConv = 2, Kuhn uniform BR actions match the Section 5.0 table, all within 1e-12.
- The analytic Kuhn equilibria for α ∈ {0, 0.2, 1/3} have exploitability < 1e-12 and value −1/18 within 1e-12.
- `results/convergence_kuhn.csv` (columns: `game, variant, engine, seed, iteration, exploitability_chips, exploitability_mbb, value_p0`) and `results/convergence.png` (log-log, mbb/hand vs iterations).
- Fitted slope of log10(e) vs log10(t) over the last two decades for vanilla CFR on Kuhn ≤ −0.5 (at least the O(1/√T) rate); report it next to Burch's −0.80.

### M3 — CFR+ and linear-averaging variants, same plot
Build: variants `cfr_linavg`, `cfr_plus`, `lcfr`, `dcfr` in `reference.py` (Section 3.4).
Acceptance:
- Every Kuhn variant matches the Section 5.0 table at t = 1, 10, 100, 1000 within relative 1e-5 (table has 6 significant figures).
- Leduc (with step 2's game) CFR and CFR+ match the table at t = 1, 10, 100, 1000; LCFR and DCFR at t = 1, 10, 100; all within relative 1e-5.
- At t = 1000 on Leduc, CFR+ exploitability is at least 10× lower than vanilla CFR (OpenSpiel: 46×).
- `results/convergence.png` shows all 5 variants for both games (two panels: Kuhn, Leduc).

### M4 — Leduc; ES-MCCFR; exploitability vs wall-clock; profile and speed up
Build: `games.Leduc`, `mccfr.py`, `scripts/profile_speed.py`, `fast.py`, `scripts/wallclock.py`.
Acceptance:
- Leduc tree: 9457 nodes (5520 terminal, 3780 decision, 157 chance), 288 rank infosets. Rule tests: raise sizes 2 then 4; at most 2 raises per round; no fold when not facing a bet; pair beats high card; equal ranks split to 0; pot after raise-raise-call in round 1 = 10 (OpenSpiel state check).
- Leduc uniform NashConv = 4.747222222222222 (1e-12).
- Leduc CFR+ at t = 3000: |u_0(σ̄) − (−0.085606424078)| < 1e-3.
- ES-MCCFR (reference engine) on Kuhn, seed 0: exploitability < 15 mbb at 1e5 iterations (OpenSpiel seeds: 2.4-3.2).
- Profile: `results/profile_reference.txt` (cProfile top 15 by cumulative time, Leduc CFR, 20 iterations).
- Speed: `results/speed.csv` (`engine, algorithm, game, rep, iters_per_sec, load1`), 5 interleaved reps on core 20. Fast engine ≥ 20× the reference engine's iterations/s on Leduc for both full-tree CFR and ES-MCCFR. OpenSpiel C++ is listed as a yardstick, whatever the result.
- Fast engine equals the reference engine: all 5 full-tree variants, Kuhn T = 200 and Leduc T = 20, every strategy-sum entry within 1e-10 relative; fast BR equals reference BR (1e-12). ES-MCCFR fast vs reference is statistical (different RNG streams): Kuhn 5 seeds at 1e5 iterations, medians within a factor 2.
- Fast-engine curves regenerated to T = 1e5 (Kuhn) and 1e4 (Leduc) for the 5 variants; on shared checkpoints they equal the reference-engine curves (relative 1e-8).
- Wall-clock: `results/wallclock_leduc.csv` (`algorithm, rep, seed, seconds, iterations, exploitability_mbb, load1`) and `results/wallclock_leduc.png` (log-log, median line with min-max band) for CFR, CFR+, ES-MCCFR; table of median seconds to reach 100, 10 and 1 mbb ("not reached" allowed).

### M5 — Cross-check against OpenSpiel
Build: `scripts/crosscheck.py` → `results/crosscheck.csv` (`game, variant, iteration, ours_chips, openspiel_chips, abs_diff, rel_diff`), `results/crosscheck_br.csv`, `results/crosscheck_es.csv`.
Acceptance:
- Deterministic solvers: OpenSpiel C++ `CFRSolver`, `CFRPlusSolver`; Python `_CFRSolver(regret_matching_plus=False, alternating_updates=True, linear_averaging=True)` for `cfr_linavg`; Python `LCFRSolver`, `DCFRSolver`. Games: Kuhn (T = 1000) and Leduc (T = 1000). Checkpoints {1, 2, 5, 10, 20, 50, 100, 200, 500, 1000}. Pass: rel_diff ≤ 1e-6 at every checkpoint (OpenSpiel's exploitability of its policy vs ours of ours).
- BR check: OpenSpiel `exploitability()` evaluated on **our** policies (converted to `TabularPolicy` by a lockstep walk of both trees; each of OpenSpiel's 936 Leduc infosets maps to one of our 288) equals our exploitability within 1e-9 for: uniform, CFR@100, CFR+@1000, ES-MCCFR final policy, Kuhn analytic α = 0.2.
- ES-MCCFR: ours (fast) vs OpenSpiel C++, 5 seeds each, Leduc at 1e4, 1e5, 1e6 iterations: ratio of medians in [0.67, 1.5].
- Any failure is written up (README "What didn't work") with the numbers, not hidden.

### M6 — Optional: toy market-making game (only after M1-M5 and README are solid)
Game ("hidden-card quote game", two-player zero-sum): deck {1, 2, 3, 4, 5}; chance deals the maker (player 0) card m and the taker (player 1) card k without replacement (20 deals); settlement value V = m + k. Maker sees m and posts integer quotes 3 ≤ bid < ask ≤ 9 (21 quotes). Chance: with probability λ the counterparty is the informed taker, else a noise trader. Informed taker sees k and the quote: buy at ask, sell at bid, or pass. Noise trader: buys or sells with probability 1/2 each, with reservation r uniform on {1, 2, 3}; buys only if ask ≤ 6 + r, sells only if bid ≥ 6 − r (6 = prior mean of V). Maker P&L: ask − V if it sold, V − bid if it bought, 0 otherwise; taker utility = −maker P&L. (Noise P&L does not depend on the taker's strategy, so this zero-sum game is strategically the same as a taker maximizing its own trading profit.)
Acceptance: solved with CFR+ to exploitability < 0.1 mbb (1 bb := 1 unit of V) for λ ∈ {0, 0.25, 0.5, 0.75}; `results/market.csv` with maker value, E[ask − bid | m], E[mid | m] vs E[V | m] = m + (15 − m)/4; for λ = 0 the maker's policy matches a brute-force best quote per card (test). Explanation in README: spread(λ) − spread(0) is the adverse-selection premium (Glosten & Milgrom 1985). If the spread does not widen with λ, report that as found.

### M7 — README
Opens with the results table (Section 7), then the key plot, the rules of both games, CFR as a short tutorial with the regret-matching math (Section 3 formulas), convergence and wall-clock plots, "What didn't work" (with numbers), reproduce steps with generic commands, units and limits, references. Every number traceable to a `results/` file and the command that wrote it.

---

## 6. Measurement plan for the CV bullet

| Placeholder / claim | Metric | Script → file | Protocol |
|---|---|---|---|
| [X] mbb/hand | Exploitability threshold: **X = 1 mbb/hand** (Brown & Sandholm 2019 quote Bowling et al. 2015: 1 mbb/g is "essentially solved"). Also report X = 0.1. | `scripts/headline.py` → `results/headline.json` | Leduc hold'em, CFR+ average strategy, fast engine, exact BR (Section 3.7), 1 bb := 1 ante chip. |
| [N] iterations | Smallest t such that e(σ̄^{t'}) < X for every t' ∈ [t, 10,000] | same | Exploitability evaluated at **every** iteration t = 1..10,000 (no grid), so N is exact. Also record e at t = 1000 and t = 10,000, and wall-clock seconds to N (median of 5 reps, core 20, load recorded). If X is not reached by 10,000, N = "not reached" and the bullet uses the measured e(10,000) instead. |
| "matched Kuhn's −1/18" | \|u_0(σ̄) + 1/18\| after 100,000 vanilla CFR iterations, exact tree expectation | `scripts/kuhn.py` → `results/kuhn.json` | also α̂ and max family deviation |
| "cross-checked against OpenSpiel" | max rel_diff over all deterministic checkpoints; max BR abs diff; ES median ratio | `scripts/crosscheck.py` → `results/crosscheck*.csv` | Section M5 |

Expectation from OpenSpiel's CFR+ (100 → 13.4 mbb, 1000 → 0.257 mbb): N for X = 1 should land in the low hundreds. This is a guess for planning only; only the measured value goes in the README.

---

## 7. Experiments matrix, results table, key plot

| ID | Game | Algorithms | Engine | Length | Seeds/reps | Output |
|---|---|---|---|---|---|---|
| E1 | Kuhn | cfr, cfr_linavg, cfr_plus, lcfr, dcfr | reference (T = 1e4), fast (T = 1e5) | grid | 1 (deterministic) | convergence_kuhn.csv |
| E2 | Leduc | same 5 | reference (T = 1e3), fast (T = 1e4) | grid | 1 | convergence_leduc.csv |
| E3 | Kuhn, Leduc | ES-MCCFR | reference (Kuhn 1e5), fast (Kuhn 1e6, Leduc 1e6) | grid | seeds 0-4 | convergence_*.csv |
| E4 | Leduc | cfr, cfr_plus, ES-MCCFR | fast | 60 s budget each | 5 reps interleaved | wallclock_leduc.csv/png |
| E5 | Leduc | cfr, ES-MCCFR | reference, fast, OpenSpiel C++ | ≥ 5 s per measurement | 5 reps interleaved | speed.csv, profile_reference.txt |
| E6 | Kuhn, Leduc | all OpenSpiel equivalents | OpenSpiel vs fast | T = 1000; ES 1e6 | ES seeds 0-4 | crosscheck*.csv |
| E7 | Leduc | cfr_plus | fast | T = 1e4, every iteration | 1 run + 5 timing reps | headline.json |
| E8 (opt.) | Market game | cfr_plus | fast | until < 0.1 mbb | λ ∈ {0, .25, .5, .75} | market.csv |

**README results table** (one row per game × algorithm):
| Game | Algorithm | Iterations | Wall-clock s (median of 5) | Exploitability (mbb/hand) | Player-0 value (chips) | OpenSpiel exploitability, same iteration (mbb/hand) | Rel. diff |
Full-tree rows at T = 1e4 (Leduc) / 1e5 (Kuhn); ES-MCCFR rows at 1e6 iterations (median of 5 seeds, OpenSpiel column = median of its 5 seeds). Under the table: Kuhn α̂, family deviation, |value + 1/18|; Leduc |value + 0.085606424078|; the bullet numbers X, N.

**Key plot:** `results/convergence.png` — two panels (Kuhn, Leduc), log-log exploitability in mbb/hand vs iterations, 5 full-tree variants, with a dashed 1 mbb line and an O(1/√T) guide. Secondary: `results/wallclock_leduc.png`.

---

## 8. Resource plan

| Resource | Cap (TEAM_RULES) | Plan / expected |
|---|---|---|
| CPU | cores 20-21 | all jobs `taskset -c 20-21`; timing runs (E4, E5, E7 timing) on core 20 alone with nothing else of ours on it; cross-check jobs on core 21. `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=NUMBA_NUM_THREADS=1`. |
| GPU | none for this repo | `export CUDA_VISIBLE_DEVICES=""` in every command |
| RAM (peak RSS) | ≤ 3 GB | expected < 0.5 GB (Leduc tree 9457 nodes; OpenSpiel Python CFR is the largest); measure the largest job with `/usr/bin/time -v`, record in PROGRESS.md |
| Disk | ≤ 1 GB | expected < 20 MB (results + logs); no data downloads |
| Python | `PYTHONNOUSERSITE=1 ~/miniconda3/envs/quant/bin/python` (3.11) | numpy 2.4.6, numba 0.68.1, matplotlib 3.11.2, pytest 9.2.0, open_spiel 2.0.2 all installed and importable (checked); numba self-recursion and in-jit `np.random.seed` checked working |
| C++ | not used (Section 9) | — |

Timing protocol (TEAM_RULES): pin to core 20, warm up (numba compile excluded), ≥ 5 reps, interleave variants round-robin, report median and min-max, record `uptime` load next to each result, say so in the README. Exploitability evaluation time is excluded from wall-clock curves (stopwatch paused).

Expected runtimes (rough, from the yardsticks in 5.0 on a loaded host):
| Job | Estimate |
|---|---|
| Reference engine, Kuhn, 1e4 iters × 5 variants | ~1-3 min |
| Reference engine, Leduc, 1e3 iters × 5 variants | ~10-20 min (background, `setsid nohup`) |
| Fast engine, Leduc, 1e4 iters × 5 variants with grid evaluation | ~1-3 min |
| Headline E7 (1e4 iterations, BR every iteration) | ~1-2 min |
| Wall-clock E4: 3 × 5 × 60 s | ~16 min (background) |
| Cross-check E6 (OpenSpiel Python LCFR/DCFR/linavg on Leduc ~3 min each; ES 10 × ~30 s) | ~15 min (background) |
| pytest suite | < 2 min (slow cases use the fast engine) |

Long jobs (> 5 min): `setsid nohup <cmd> > logs/<name>.log 2>&1 &`, poll the log, never block a tool call > 10 min.

---

## 9. Risks and out of scope

| Risk | Mitigation |
|---|---|
| Subtle schedule mismatch with OpenSpiel (alternation order, RM+ clipping per history, when the averaging weight increments) | Section 3.5 pins the schedule; M3 compares at t = 1, 2, 5, 10 first, where bugs show before they average out |
| Floating-point drift makes the 1e-6 cross-check fail at large t | Compare only to t = 1000; if drift appears, report the max diff and the t where it starts |
| numba recursion or typing fails on ES-MCCFR | Fallback: explicit stack loop in numba; last resort: keep the flat-array version in pure Python and report the smaller speed-up |
| Fast engine < 20× reference | Report the real factor; profile again; do not cut corners in the reference to inflate the ratio |
| OpenSpiel import breaks mid-project | Section 5.0 measured table + published values (Section 2 fallback) |
| Noisy timing on a host at load 50-80 | pinning, interleaving, medians of 5, load recorded; iteration-count curves are the primary evidence, wall-clock secondary |
| MCCFR variance | 5 seeds, median + min-max; statistical tolerances only |
| "Too good" numbers (e.g. exploitability 0 too early) | treat as a bug signal: check the BR on a known bad policy (uniform) and the Kuhn family first |
| mbb unit confusion (ante vs blind) | convention stated once in Section 2 and next to every number in the README |
| M6 equilibrium degenerate (maker quotes so wide nobody trades) | the elastic noise trader is there to prevent it; if it still happens, report it as found |

**Out of scope** (with when to add): C++ port (the prompt marks it optional; add only if numba misses the 20× target and time remains); outcome-sampling and public-chance-sampling MCCFR; CFR+ with t² averaging; current-strategy convergence curves; Texas hold'em or any card/action abstraction; Deep CFR / neural methods; pruning; multithreading; GPU; web UI; sequence-form LP solver (the published LP value is used instead).

---

## 10. Build steps

Each step ends with all tests passing, PROGRESS.md updated (commands, numbers with load average, decisions, problems), and a Conventional Commit (no co-author trailer, no push).

### Step 1 — Kuhn end to end (M1, M2)
- **Milestones:** M1, M2.
- **Goal:** Kuhn game, flat tree, readable vanilla CFR with OpenSpiel's alternating schedule, exact best response and exploitability, average-strategy printout, first log-log convergence plot.
- **Acceptance:** Kuhn tree 58 nodes / 12 infosets and the payoff table test; BR reference values (Kuhn uniform NashConv 11/12, first-action NashConv 2, uniform BR actions, analytic α ∈ {0, 0.2, 1/3} exploitability < 1e-12 and value −1/18); `scripts/kuhn.py` prints 12 infosets and writes `results/kuhn.json` with |value + 1/18| < 1e-4, α̂ ∈ [0, 1/3], family deviation < 1e-3 after 1e5 iterations; CFR exploitability at t = 1000 = 0.937617 mbb (rel 1e-5); `results/convergence_kuhn.csv` + `results/convergence.png` (Kuhn panel); last-two-decade slope ≤ −0.5.

### Step 2 — Variants and Leduc on the reference engine (M3, Leduc part of M4)
- **Milestones:** M3, M4 (Leduc game and full-tree algorithms).
- **Goal:** add `cfr_linavg`, `cfr_plus`, `lcfr`, `dcfr`; implement Leduc; run all 5 variants on both games; two-panel convergence plot.
- **Acceptance:** Kuhn variants match the Section 5.0 table at t = 1, 10, 100, 1000 (rel 1e-5); Leduc tree 9457/5520/3780/157 nodes and 288 infosets; Leduc rule tests; Leduc uniform NashConv 4.747222222222222; Leduc CFR and CFR+ match the table at t ≤ 1000 and LCFR/DCFR at t ≤ 100 (rel 1e-5); CFR+ ≥ 10× better than CFR at t = 1000 on Leduc; Leduc CFR+ value within 1e-3 of −0.085606424078 at t = 3000 (may run in background); `results/convergence_leduc.csv` and the two-panel `results/convergence.png`.

### Step 3 — MCCFR, profiling and the fast engine (rest of M4)
- **Milestones:** M4 (ES-MCCFR, profile, speed-up, wall-clock).
- **Goal:** readable ES-MCCFR; cProfile the reference engine; numba fast engine on the flat tree (full-tree variants, ES-MCCFR, BR); equality tests; regenerate curves; exploitability vs wall-clock on Leduc.
- **Acceptance:** ES-MCCFR Kuhn seed 0 < 15 mbb at 1e5; `results/profile_reference.txt`; `results/speed.csv` with fast ≥ 20× reference on Leduc for CFR and ES-MCCFR (or the real factor reported with the reason); fast = reference within 1e-10 (5 variants, Kuhn T = 200, Leduc T = 20) and fast BR = reference BR within 1e-12; fast curves to 1e5 (Kuhn) and 1e4 (Leduc) equal reference curves on shared checkpoints (rel 1e-8); ES-MCCFR fast vs reference Kuhn medians within 2×; `results/wallclock_leduc.csv/png` with seconds-to-100/10/1 mbb table; peak RSS of the largest job recorded.

### Step 4 — Cross-check, headline numbers, README and polish (M5, M7, then optional M6)
- **Milestones:** M5, M7, M6 (optional, only after M5 and M7 pass).
- **Goal:** OpenSpiel cross-check, bullet measurements, the README tutorial with results table and plots, MIT LICENSE, final cleanup; then the market-making game if everything else is solid.
- **Acceptance:** `results/crosscheck.csv` rel_diff ≤ 1e-6 at every checkpoint for 5 variants × 2 games; OpenSpiel BR on our 5 policies within 1e-9; ES-MCCFR median ratio vs OpenSpiel in [0.67, 1.5] at 1e4/1e5/1e6; `results/headline.json` with X = 1 (and 0.1) mbb/hand, exact N, e(1000), e(10000), seconds (median of 5) and load; README per TEAM_RULES (results table first, key plot, regret-matching tutorial, "What didn't work" with numbers, generic reproduce commands, units note, references), every README number traceable to a `results/` file; all tests pass; no file > 5 MB, nothing under data/ or logs/ committed. M6 (if done): `results/market.csv` for 4 λ values with exploitability < 0.1 mbb, λ = 0 brute-force test, and a README section on the equilibrium spread.

---

## References
- H. W. Kuhn (1950). A simplified two-person poker. *Contributions to the Theory of Games* 1.
- M. Zinkevich, M. Johanson, M. Bowling, C. Piccione (2007). Regret Minimization in Games with Incomplete Information. NeurIPS. (Eqs. 4-8, Theorems 2-4)
- T. W. Neller, M. Lanctot (2013). An Introduction to Counterfactual Regret Minimization. (Eqs. 1-5, Algorithm 1, §3.1) http://modelai.gettysburg.edu/2013/cfr/cfr.pdf
- M. Lanctot, K. Waugh, M. Zinkevich, M. Bowling (2009). Monte Carlo Sampling for Regret Minimization in Extensive Games. NeurIPS. (Eqs. 6-11, Lemma 1, Theorem 4)
- O. Tammelin (2014). Solving Large Imperfect Information Games Using CFR+. arXiv:1407.5042. (§2, Algorithm 1)
- N. Brown, T. Sandholm (2019). Solving Imperfect-Information Games via Discounted Regret Minimization. AAAI. arXiv:1809.04040. (Eqs. 1-6, Theorems 1-2, LCFR, DCFR)
- F. Southey et al. (2005). Bayes' Bluff: Opponent Modelling in Poker. UAI. arXiv:1207.1411. (Leduc rules, §2)
- M. Johanson, K. Waugh, M. Bowling, M. Zinkevich (2011). Accelerating Best Response Calculation in Large Extensive Games. IJCAI.
- M. Lanctot et al. (2017). A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning. NeurIPS. arXiv:1711.00832. (NashConv; App. E.2 Leduc value −0.085606424078)
- M. Lanctot et al. (2019). OpenSpiel: A Framework for Reinforcement Learning in Games. arXiv:1908.09453. (§3.2.5 exploitability)
- N. Burch (2017). Time and Space: Why Imperfect Information Games are Hard. PhD thesis, University of Alberta. (§4.3, Table 4.1)
- L. Glosten, P. Milgrom (1985). Bid, ask and transaction prices in a specialist market with heterogeneously informed traders. *J. Financial Economics* 14(1). (M6 only)
- Code: google-deepmind/open_spiel; int8/counterfactual-regret-minimization; lifrordi/DeepStack-Leduc.
