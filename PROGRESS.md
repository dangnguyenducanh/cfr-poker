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

## Step 2: five variants and Leduc on the reference engine (M3, Leduc part of M4), 2026-12-09

Run state at start: step 1 committed (66a76b6), clean tree, no background jobs. Host load average 30-75 during this step.

### What was built
- `cfr/games.py`: `Leduc` (rules of SPEC 3.2, OpenSpiel action ids and card ids). `Leduc(merge_suits=False)` default keeps the two suits apart (936 infosets, like OpenSpiel); `merge_suits=True` gives the 288 rank infosets.
- `cfr/reference.py`: `CFR(game, variant)` for `cfr, cfr_linavg, cfr_plus, lcfr, dcfr`. The variants differ only in `update_regret` and `averaging_weight` (about 25 lines). Floating-point order made to equal OpenSpiel's (decision 19).
- `scripts/convergence.py`: all games and variants; merges its rows into `results/convergence_<game>.csv` under a file lock, so variants can run as parallel processes with different `--iters`; `--slope-to` fixes the slope window.
- `scripts/roundoff_check.py`: Leduc, 3 rounding situations vs OpenSpiel, up to 1000 iterations, one CSV per variant.
- Tests: `test_leduc_game.py` (counts, rules, lockstep walk against OpenSpiel's tree), `test_variants.py` (table, live OpenSpiel every iteration, hand examples), `test_results.py` (committed results against the table). `python -m pytest -q`: 66 passed in 15 s (cores 20-21, peak RSS 97 MB).
- Mutation check by hand: changing the LCFR discount to t/(t+2), dropping the RM+ clip, or adding 1 to the linear weight each makes `test_variants.py` fail.

### Commands (core 20 or 21, thread env vars = 1, CUDA_VISIBLE_DEVICES="", load average 30-35 at launch)
```
python scripts/convergence.py --game kuhn  --iters 10000                        # 5 variants, 11 s
python scripts/convergence.py --game leduc --iters 1000 --variants cfr cfr_linavg lcfr dcfr   # 4 min 38 s wall, RSS 35 MB
python scripts/convergence.py --game leduc --iters 3000 --slope-to 1000 --variants cfr_plus   # 3 min 46 s wall, RSS 35 MB
python scripts/plots.py
python scripts/roundoff_check.py --variant {cfr,cfr_linavg,cfr_plus,lcfr,dcfr}  # cores 8-12 (free long-job cores), ~10 min each
```
Wall times include a best-response evaluation at each of ~60-100 checkpoints; they are not benchmark numbers (that is step 3).

### Measured (exploitability, mbb/hand, 1 bb = 1 ante; OpenSpiel table of SPEC 5.0 in brackets)
Kuhn, 5 variants, T = 1e4 (`results/convergence_kuhn.csv`): cfr 0.113324, cfr_linavg 0.0596519, cfr_plus 0.00963276 (SPEC 0.00963276), lcfr 0.0086115, dcfr 0.0238723. Every variant matches the table at t = 1, 10, 100, 1000 within 3.4e-6 (the table has 6 digits). cfr_linavg has no table entry.
Slopes over t in [100, 1e4] (Burch: CFR -0.80, CFR+ -0.84): cfr -0.903, cfr_linavg -0.977, cfr_plus -0.957, lcfr -1.080, dcfr -0.975.

Leduc, 936 infosets, T = 1000 (CFR+ to 3000) (`results/convergence_leduc.csv`):
| variant | t=1 | t=10 | t=100 | t=1000 | max rel diff vs table |
|---|---|---|---|---|---|
| cfr | 2373.61 | 888.579 (888.579) | 95.7164 (95.7164) | 11.8178 (11.8178) | 8.7e-7 |
| cfr_plus | 2373.61 | 610.439 (610.439) | 13.4160 (13.4160) | 0.257152 (0.257152) | 1.5e-6 |
| lcfr | 2373.61 | 721.065 (721.065) | 34.4895 (34.4895) | 4.82613 (no entry) | 9.8e-7 |
| dcfr | 2373.61 | 778.802 (778.802) | 7.75326 (7.75326) | 0.143468 (no entry) | 2.4e-7 |
| cfr_linavg | 2373.61 | 740.961 | 132.953 | 80.4296 | (no entry; equals OpenSpiel to 0 at t=1000, see below) |
- CFR+ at t = 3000: 0.0370500 mbb (OpenSpiel 0.0370500), player-0 value -0.0856051, |value + 0.085606424078| = 1.3e-6 (acceptance < 1e-3). At t = 1000 the value is -0.0855935.
- CFR+ is 45.97x better than CFR at t = 1000 (OpenSpiel 46x; acceptance >= 10x).
- Leduc slopes, window [10, 1000] (Burch: CFR -0.72, CFR+ -1.33): cfr -0.945, cfr_plus -1.651, cfr_linavg -0.552, lcfr -1.037, dcfr -1.804. CFR+ here is steeper than Burch's; his figure is for his own implementation and over a different range, so only the ordering (CFR+ much faster than CFR) is compared.
- Leduc uniform NashConv 4.747222222222222 and first-action NashConv 2, both to 1e-12 (suited and merged trees). Leduc tree 9457 nodes (5520/3780/157), lockstep walk equals OpenSpiel's tree at every node (legal actions, player, chance outcomes, pot, terminal payoff).
- `results/convergence.png`: two panels (Kuhn, Leduc), five variants each.

### Roundoff finding (this is the main surprise of the step)
My first version of the variants matched OpenSpiel's table at t <= 100 for CFR/CFR+ but missed at later checkpoints: Leduc CFR+ at t = 1000 gave 0.2450 instead of 0.2572 (4.7% off), LCFR at t = 100 gave 34.4898, DCFR at t = 100 gave 7.7542 instead of 7.7533. Cause, found by experiment and not a formula error: CFR is chaotic. A regret near zero changes sign because of a 1e-16 rounding difference, regret matching jumps, and the gap grows.
- Evidence 1: with only the order of the sum over actions changed, my own DCFR went from 7.7542 to 7.7563 at t = 100.
- Evidence 2 (`results/roundoff_leduc_<variant>.csv`, `tests/test_results.py`): copying OpenSpiel's order of floating-point operations (sums added from the left in `expected_value`; regret accumulated in place starting from the old regret; chance and opponent reach kept as two numbers and multiplied at the end; average weight as (w * reach) * sigma; discount factor formed before it multiplies the regret) gives relative differences to OpenSpiel of at most 5e-15 (cfr), 0 (cfr_linavg), 4e-13 (cfr_plus), 2e-14 (lcfr), 2e-13 (dcfr) at every checkpoint up to t = 1000.
- Evidence 3: adding the sum over actions in reverse order, or merging suit-mirror infosets (288 instead of 936), starts equal and departs later: at t = 1000 the relative difference is 5e-5 / 1e-4 (cfr), 6e-2 / 2e-2 (cfr_plus), 3e-1 / 9e-2 (lcfr), 3e-1 / 5e-2 (dcfr), 1e-5 / 1e-4 (cfr_linavg). CFR+, LCFR and DCFR are 1e-4 or more away by t = 200.
So the step-4 cross-check can demand 1e-9 agreement with OpenSpiel to t = 1000 only for this operation order and suited infosets. The fast engine of step 3 must either use the same order or the cross-check must report curves, not equality, for it (its equality to the reference is tested at T = 20 and 200, where rounding has not grown).

### Decisions (step 2)
19. **Leduc infosets are suited (936) by default; `merge_suits=True` gives the 288 of SPEC decision 5.** Reason: with 288 the sums are formed in a different order, and by the roundoff finding the curves then differ from OpenSpiel's by up to 6e-2 at t = 1000 (CFR+). Both are the same algorithm; the 288 version is tested (tree, NashConv) and available. The SPEC acceptance line "288 infosets" is met by `merge_suits=True`; the results files use the suited default so they match the table.
20. **Floating-point operation order of `reference.py` follows OpenSpiel** (list above). A few places read slightly less naturally than the textbook form (`reach_opp` and `reach_chance` kept apart, a loop in `expected_value`); each has a comment saying why. Without this the M3 table check (rel 1e-5 at t = 1000) cannot pass for CFR+.
21. **`update_regret(variant, new, t)` takes the regret already summed over histories** (old + this pass), because the code accumulates in place like OpenSpiel; the clip/discount is still applied once per infoset after the pass.
22. **Leduc CFR+ runs to 3000 iterations in the same file as the 1000-iteration runs of the others**, with `--slope-to 1000` so slopes share a window. Reason: the t = 3000 value check needs it.
23. **Leduc cfr_linavg is bad (80 mbb at 1000, worse than plain CFR's 11.8) and noisy.** Not a bug: OpenSpiel's `_CFRSolver(linear_averaging=True)` agrees with ours to 0 at every checkpoint. Plain regret matching has a jumpy current strategy, and weighting late iterations heavily lets that noise through. It goes into the README as a "what didn't work" item.
24. **Long jobs used cores 8-12 (free since jane-street was dropped) for the roundoff runs**, 20-21 for convergence runs. None of these are timing numbers.

### Problems
- The first implementation failed the SPEC table at late checkpoints (roundoff, above); fixed by decisions 19-20. Nothing is blocked.
- `tests/test_results.py` reads committed results, so it fails if the results files are deleted (intended).
