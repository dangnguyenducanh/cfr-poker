# PROGRESS

Append-only log per milestone: what was built, exact commands, measured numbers (with load average), decisions, problems.

## Decisions

Made while writing SPEC.md (2026-12-09). The owner reviews these at the end.

1. **No dataset.** Kuhn and Leduc are built from their published rules; `data/` stays unused (gitignored).
2. **Units.** Both games use antes, not blinds, so 1 big blind := 1 chip (the ante); mbb/hand = 1000 × exploitability in chips. Exploitability = (sum of both best-response values) / 2, OpenSpiel's definition (NashConv / 2).
3. **Update schedule = OpenSpiel's.** Alternating updates (player 0 pass, update player 0's strategy, then player 1 pass), uniform start, CFR+ averaging weight t (Tammelin with delay 0), LCFR = DCFR(1,1,1), DCFR = (3/2, 0, 2) with discount after each pass. Reason: lets M5 demand ~1e-6 agreement with OpenSpiel instead of "similar curves". Brown & Sandholm's t² averaging for CFR+ is not used.
4. **Five full-tree variants:** cfr, cfr_linavg (plain regret matching + linear averaging), cfr_plus, lcfr, dcfr. DCFR added because it costs a few lines and OpenSpiel has a reference solver for it.
5. **Leduc infosets keyed by rank (288), tree deals suited cards (9457 nodes, same as OpenSpiel).** Suit-mirror infosets have equal regrets, and regret matching / RM+ / discounts are scale-invariant, so merging them gives the identical strategy; the tree still matches OpenSpiel node for node for the lockstep cross-check.
6. **Two engines.** `reference.py`/`mccfr.py`: readable recursion over game states with dict-of-numpy-array tables (the interview code and the "before"). `fast.py`: numba on a flat breadth-first tree (the "after"). Written independently; must agree to 1e-10.
7. **No C++ port.** The owner's prompt marks it optional; numba on flat arrays is the speed-up. Revisit only if the fast engine misses 20× over the reference.
8. **ES-MCCFR follows OpenSpiel:** one traversal per player per iteration, plain regret matching, "simple" averaging at opponent nodes, independent sampling at each chance node.
9. **Headline bullet numbers on Leduc with CFR+:** X fixed at 1 mbb/hand ("essentially solved", Bowling et al. 2015 via Brown & Sandholm 2019), N = first iteration after which exploitability stays below X up to 10,000, evaluated at every iteration. X = 0.1 also reported.
10. **Published PSRO vanilla-CFR NashConv (0.063591 at 500 iterations, Leduc) is not an acceptance check:** OpenSpiel gives 0.0430 (alternating) and 0.1117 (simultaneous), so its implementation differs from both. The published Leduc game value (−0.085606424078) is used instead.
11. **Market-making game (M6) defined with an elastic noise trader** (trades only within a reservation distance of the prior mean) so the maker cannot win by quoting infinitely wide. Built only after M1-M5 and the README are done.
12. **MIT LICENSE** added in the last step (public portfolio repo).
13. **Cores 20-21 only; timing on core 20 alone.** Thread env vars set to 1, `CUDA_VISIBLE_DEVICES=""`.

## Step 1: Kuhn end to end (M1, M2), 2026-12-09

Run state at start: only the SPEC commit existed, working tree clean, no background jobs for this repo. Started from scratch.

### M1: Kuhn game, flat tree, vanilla CFR, average strategy
Built: `cfr/games.py` (`Kuhn`, `kuhn_equilibrium(alpha)`), `cfr/tree.py` (flat breadth-first arrays; asserts every infoset has one depth and one action list), `cfr/reference.py` (`CFR`: recursive, dict infoset -> numpy array, OpenSpiel's alternating schedule, regret applied after each player's whole pass), `scripts/kuhn.py`.
Command (core 20, load average 49 at start):
`export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1; /usr/bin/time -v taskset -c 20 python scripts/kuhn.py --iters 100000`
Measured (1e5 vanilla CFR iterations, reference engine, 21.0 s, peak RSS 31 MB):
- tree: 58 nodes (30 terminal, 24 decision, 4 chance), 12 infosets.
- player-0 value -0.05555636, error vs -1/18 = 8.0e-7 (acceptance < 1e-4).
- alpha_hat = 0.20279 (in [0, 1/3]); max deviation from the equilibrium family 9.4e-5 (acceptance < 1e-3; OpenSpiel C++ gives alpha_hat 0.2028 and 9e-5, so they agree).
- exploitability 0.017311 mbb/hand (OpenSpiel 0.0173105).
- Files: `results/kuhn_strategy.csv` (12 rows), `results/kuhn.json`.

### M2: best response, exploitability, convergence plot
Built: `cfr/best_response.py` (vectorised by tree level: edge probabilities, pi_{-b} reach, value of a profile, exact best response with ties to the lowest action, exploitability), `scripts/convergence.py`, `scripts/plots.py`.
Command: `taskset -c 21 python scripts/convergence.py --game kuhn --iters 10000 --variants cfr` then `python scripts/plots.py`.
Measured (reference engine, mbb/hand, same column of SPEC 5.0 in brackets): t=1 458.333 (458.333), t=10 68.6988 (68.6988), t=100 8.22598 (8.22598), t=1000 0.937617 (0.937617), t=1e4 0.113324 (0.113324). Matches to the printed digits, so the schedule is the same as OpenSpiel's.
Last-two-decades slope (t in 100..1e4) = -0.903 (acceptance <= -0.5; Burch 2017 reports -0.80 for his implementation).
BR checks (tests): uniform NashConv = 11/12 and first-action NashConv = 2 to 1e-12; uniform BR actions equal the OpenSpiel table; analytic equilibria alpha in {0, 0.2, 1/3}: exploitability < 1e-12 and value -1/18 within 1e-12.
Files: `results/convergence_kuhn.csv` (70 checkpoints), `results/slopes_kuhn.json`, `results/convergence.png` (Kuhn panel; `plots.py` draws one panel per `convergence_<game>.csv` that exists, so Leduc appears automatically in step 2).

### Tests (`python -m pytest -q`, 19 pass in 1.2 s)
- `test_kuhn_game.py`: tree counts, breadth-first invariants, the 5 sequences x 6 deals payoff table written out by hand.
- `test_best_response.py`: tree value equals an independent state-recursion value; BR equals the best of all 64 pure strategies of the best-responding player (checked against random opponent policies, both players), so a wrong BR formula fails it; reference values above.
- `test_cfr.py`: regret matching, CFR t=1 and t=1000 match the OpenSpiel numbers (rel 1e-5), live OpenSpiel `CFRSolver` agrees at every iteration 1..10 (rel 1e-6), family check rejects a corrupted equilibrium, CFR approaches the family.

### Decisions (step 1)
14. `Tree` has three extra arrays beyond the SPEC contract: `parent`, `child_pos` (column of the edge in strategy arrays) and `edge_action` (action id, for the step-4 lockstep mapping to OpenSpiel), plus `infoset_actions`. Reason: they make the vectorised level loops one-liners.
15. A strategy profile is one array `sigma[n_infosets, max_actions]` for both players (each infoset has exactly one owner); columns are positions in `infoset_actions[I]`, not action ids (Leduc's no-fold infosets have 2 columns for actions 1, 2).
16. BR ties are "within 1e-12 of the maximum, lowest column", not exact equality, because sums of products like 1/6 are not exactly equal in floating point; it changes values by < 1e-12 at most.
17. `kuhn_equilibrium` and `family_check` (the alpha-family check) live in `cfr/games.py` and `scripts/kuhn.py`; the step-4 headline script can import them.
18. `scripts/convergence.py` supports only `--variants cfr` and the reference engine now; step 2 adds the other four variants, step 3 the fast engine.

### Problems
None. The skipped-infoset threshold (1e-6 reach) did not trigger at alpha_hat = 0.2028 (every infoset is reached).
