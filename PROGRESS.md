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

## Step 3: ES-MCCFR, profile, fast engine, speed, wall-clock (rest of M4), 2026-12-10

Run state at start: step 2 committed (03d0f27), clean tree, no background jobs of this repo. Host load average 24-52 during this step. Other teams' jobs (a backtest on cores 20-23, pytest runs) share cores 20-21; see "Problems".

### What was built
- `cfr/mccfr.py`: `ESMCCFR`, readable external-sampling MCCFR (one traversal per player per iteration, chance sampled at every chance node, opponent action sampled, own actions enumerated, plain regret matching, "simple" averaging on opponent nodes = OpenSpiel's schedule, SPEC 3.6).
- `cfr/fast.py` (numba, flat tree): `FastCFR` (5 variants, `run(n)`), `FastES` (recursive njit external sampling, scratch rows per depth), `exploitability` (numba best response). `average_sigma` normalises the strategy sums.
- `scripts/convergence.py`: now takes `--engine reference|fast` and `--variants ... es_mccfr --seeds ...`; fast engine is scored with the fast best response. Slope keys for the fast engine are `fast/<variant>`.
- `scripts/profile_speed.py` (`--profile`, `--speed`), `scripts/wallclock.py`, `scripts/plots.py` (key plot now from the fast rows, plus `wallclock_leduc.png`).
- Tests: `tests/test_fast.py` (29 tests), more checks in `tests/test_results.py`. `python -m pytest -q`: 111 passed in 35 s (core 21, peak RSS 239 MB).

### Fast engine = reference engine, bit for bit
`FastCFR` copies the reference engine's floating-point order (step-2 roundoff finding): reach as three numbers, sums from the left, the regrets of one infoset added in node order. Inside a depth level the flat tree lists nodes in depth-first order, so a level-by-level backward pass adds in the same order as the recursion. DCFR's powers (`t ** 1.5`) are computed with Python floats, not inside numba (`schedule`, `schedules`).
- Strategy sums and regrets after Kuhn T = 200 and Leduc T = 20, all 5 variants: max difference 0.0 (acceptance: relative 1e-10). Committed curves: `max |fast - reference| / reference = 0` on all 350 (Kuhn, to 1e4) and 259 (Leduc, to 1e3, CFR+ to 3e3) shared checkpoints (acceptance: relative 1e-8). So the fast engine also has the roundoff property that lets step 4 compare with OpenSpiel at 1e-6 up to t = 1000.
- Fast best response vs reference best response: abs diff < 1e-12 on 5 random policies per game; uniform play gives NashConv 11/12 (Kuhn) and 4.747222222222222 (Leduc) to 1e-12.
- Fast curves: Kuhn T = 1e5 and Leduc T = 1e4, 5 variants (`results/convergence_*.csv`, engine `fast`). Kuhn at 1e5 equals OpenSpiel's measured values: CFR 0.0173105 mbb and CFR+ 0.00214206 mbb (SPEC 5.0). Leduc CFR+ at 3000: 0.0370500 mbb, at 1e4: 0.00645648 mbb. Other 1e5 (Kuhn) / 1e4 (Leduc) values in mbb: Kuhn cfr_linavg 0.00523, lcfr 0.000836, dcfr 0.000705; Leduc cfr 2.04236, cfr_linavg 14.6491, lcfr 1.11217, dcfr 0.00570382. Runs: Kuhn 5 variants 1.2 s, Leduc 5 variants 6.5 s (core 21, RSS 165 MB).

### ES-MCCFR (exploitability in mbb/hand, 5 seeds, `results/convergence_*.csv`)
| game, engine | iterations | per seed 0..4 | median | OpenSpiel C++ seeds 0/1/2 (SPEC 5.0) |
|---|---|---|---|---|
| Kuhn, reference | 1e5 | 4.078, 1.986, 2.391, 3.375, 1.408 | 2.39 | 3.24/2.61/2.35 |
| Kuhn, fast | 1e5 | (min 2.08, max 4.86) | 2.70 | |
| Kuhn, fast | 1e6 | 0.429, 0.625, 1.110, 1.549, 0.454 | 0.625 | 0.869/0.531/0.691 |
| Leduc, fast | 1e6 | 24.58, 25.03, 22.21, 23.22, 19.18 | 23.22 | 26.7/19.2/20.1 |
Acceptance: reference Kuhn seed 0 at 1e5 = 4.078 mbb (< 15); fast/reference medians at 1e5 differ by a factor 1.13 (< 2). The step-4 cross-check (ratio of medians in [0.67, 1.5]) is not run yet: here 23.22 vs OpenSpiel's 20.1 is 1.15.
ES unbiasedness tests (`test_fast.py`): starting from a fixed lopsided strategy (regret matching on a random table, some actions at probability 0), the mean sampled regret of 20,000 (Kuhn, both engines) or 200,000 (Leduc, fast) traversals per player equals the exact CFR regret of one pass within 7 standard errors (Lanctot 2009 Lemma 1). Hand mutations that make these tests fail: opponent actions sampled uniformly, node value as plain mean, chance outcomes not sampled. Mutations of the fast full-tree code that make the equality tests fail: dropping the chance reach from the regret weight, LCFR discount t/(t+2).

### Profile (`results/profile_reference.txt`, Leduc CFR, 20 iterations after 1 warm-up, cProfile, core 21)
3.63 s for 20 iterations under the profiler (180 ms each; 58 ms each without it). `_walk` is called 378,280 times; the game-state methods dominate: `next_state` 0.99 s cumulative, `is_terminal` 0.88 s, `is_chance` 0.82 s (each node asks for terminal and chance twice), `infoset_key` 0.29 s, `utility` 0.22 s; the actual arithmetic (`expected_value`) is 0.09 s. That is why flat arrays help: the fast engine never builds states or strings.

### Speed (`results/speed.csv`, core 20, `taskset`, 5 interleaved reps of >= 5 s, warm-up excluded, iterations only, load1 22-41)
Medians (min-max), iterations per second:
| game | algorithm | reference | fast | OpenSpiel C++ | fast / reference |
|---|---|---|---|---|---|
| Leduc | CFR | 17.1 (8.6-17.4) | 9588 (4817-9648) | 176.8 (87.0-181.8) | 560x |
| Leduc | ES-MCCFR | 4996 (2505-5254) | 202,040 (99,991-202,491) | 49,645 (25,107-52,519) | 40.4x |
| Kuhn | CFR | 4822 | 981,091 | 59,928 | 203x |
| Kuhn | ES-MCCFR | 28,615 | 612,796 | 413,653 | 21.4x |
Acceptance (>= 20x on Leduc for CFR and ES-MCCFR): met, 560x and 40x. Fast CFR is ~54x faster than OpenSpiel's C++ `CFRSolver` per iteration on Leduc and fast ES-MCCFR ~4x faster than its C++ solver; I did not profile OpenSpiel, a likely reason is that it is a general framework (state objects, string infostate lookups) while ours is specialised flat arrays. Both reference ES-MCCFR and the fast one are plain regret-matching ES; the C++ yardstick is OpenSpiel's `ExternalSamplingMCCFRSolver`. Fast vs reference per-iteration cost: Leduc CFR 58 ms -> 0.104 ms; ES 200 us -> 4.9 us.
Timing caveat: in reps 0 and 1 every engine ran at about half speed (the min values above), because another team's job ran on core 20 at the same time (`ps` showed `run_backtest.py` on cores 20-23, and the three engines slowed together); reps 2-4 are clean. The medians come from the clean reps; the ratios are stable across all reps because the engines are interleaved. Rows are kept as measured, not dropped.

### Wall-clock, Leduc (`results/wallclock_leduc.csv`, `.png`, `wallclock_leduc_table.csv`; core 20, fast engine, 5 interleaved reps, 60 s budget, load1 32-51, evaluation time excluded)
Runs ended at 60.0-67.1 s (checkpoints are ~12% apart; budget overshoot is recorded in the `seconds` column; `cpu_seconds` is 56-65 s, so little co-running this time). Final points: CFR 5.0e5-5.6e5 iterations, 0.156 / 0.121 mbb (deterministic); CFR+ 5.0e5-5.6e5 iterations, 0.000105 / 0.0000994 mbb; ES-MCCFR 1.1e7-1.26e7 iterations, 6.10-6.66 mbb.
Seconds to the first checkpoint below the threshold (median over 5 reps, min-max):
| algorithm | < 100 mbb | < 10 mbb | < 1 mbb |
|---|---|---|---|
| CFR | 0.0119 (0.0116-0.0145) | 0.163 (0.158-0.232) | 3.34 (3.18-4.72) |
| CFR+ | 0.00379 (0.00366-0.00389) | 0.0170 (0.0164-0.0176) | 0.0519 (0.0512-0.0637) |
| ES-MCCFR | 0.290 (0.262-0.383) | 24.5 (23.4-29.6) | not reached in 60 s (0/5) |
Full-tree CFR+ beats ES-MCCFR by about 1400x in time to 10 mbb on Leduc; this is a small game where a full traversal costs 0.1 ms, so sampling saves nothing (it pays off when the tree is too large to traverse). Goes into the README as "what didn't work / limits".
Peak RSS of the largest jobs (`/usr/bin/time -v`): wallclock 183 MB, speed 201 MB, pytest 239 MB (cap 3 GB).

### Decisions (step 3)
25. **Reference ES-MCCFR draws with its own 6-line `_sample`** (cumulative sum against `rng.random()`) instead of `rng.choice(p=...)`: as readable, and not slowed by `choice`'s probability checks, so the speed ratio is not inflated by a slow reference.
26. **Fast CFR reproduces the reference operation order** (decision 20), so fast == reference exactly (difference 0.0), not just to 1e-10. The tolerance in tests stays at the SPEC's 1e-10 / 1e-8.
27. **No `cache=True` on the recursive ES function and its caller.** numba's on-disk cache of a self-recursive function crashed with a segmentation fault when the function was also called from Python (found by the unbiasedness test). The non-recursive kernels are cached.
28. **The numba best response lives in `fast.py`; the numpy one stays in `best_response.py`** as the independent reference (they are tested equal, decision 6).
29. **ES unbiasedness is tested statistically from a lopsided strategy**, not from uniform play: from uniform play a wrong opponent sampling distribution would not show.
30. **Fast engine uses the 936-infoset suited Leduc tree** (decision 19), so the step-4 lockstep map to OpenSpiel is one to one; SPEC 5.0's "936 map to 288" applies only to `merge_suits=True`.
31. **Wall-clock rows also store `cpu_seconds`** (process CPU time) next to wall-clock `seconds`, because other teams' jobs share cores 20-23 and can slow a wall-clock measurement; the README should say which one a number is.
32. **`speed.csv` and `wallclock_leduc.csv` keep every rep**, including the two slow reps of `speed.csv`; medians are reported.
33. **Kuhn ES-MCCFR fast/reference speed ratio is only 21x** (Python overhead per iteration is small for a 58-node tree); the SPEC's 20x requirement is for Leduc (40x).

### Problems
- Core 20 is not exclusive: another team's backtest was on it for the first ~2 reps of `speed.csv` (all engines halved together). Kept and explained, medians used. Nothing blocked.
- First numba ES attempt segfaulted with `cache=True` (decision 27).
- Reference-engine Leduc curves still stop at 1e3 (CFR+ 3e3) by design; fast curves cover 1e4. Not run: M5 cross-check, headline numbers, README (step 4).

## Step 4: cross-check, headline numbers, results table, README (M5, M7, then M6), 2026-12-10

Run state at start: step 3 committed (fde9b23). An earlier run of step 4 had been stopped after it had written `scripts/crosscheck.py`, `scripts/headline.py`, `scripts/table.py` and all their results files, but before committing or logging them. No background jobs of this repo were running (checked with `ps`). I read the scripts, checked the result files against their logs, re-ran the full test suite, and kept the work (nothing was re-run; every number below is in the committed files). Host load average 10-46 during the original runs.

### M5: cross-check against OpenSpiel 2.0.2 (`scripts/crosscheck.py`)
Commands (fast engine = "ours"; the fast engine equals the reference engine bit for bit, step 3):
```
python scripts/crosscheck.py det --game {kuhn,leduc} --variant {cfr,cfr_linavg,cfr_plus,lcfr,dcfr} --long   # 10 jobs
python scripts/crosscheck.py br
python scripts/crosscheck.py es
python scripts/crosscheck.py summary
```
The Leduc jobs for the Python OpenSpiel solvers (linavg, LCFR, DCFR) took about 29-31 min each in the background; CFR 2 min, CFR+ 2.5 min (all `--long`, to T = 1e4).
- **Deterministic solvers** (exploitability of the average policy, ours vs OpenSpiel, checkpoints 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000): max relative difference over all 100 required checkpoints is 3.8e-13 (SPEC asks 1e-6). Kuhn: exactly 0.0 for every variant, to T = 1e5. Leduc beyond 1000: still at most 8.6e-12 (CFR+) at T = 1e4. This is the payoff of the floating-point order found in step 2. File: `results/crosscheck.csv`, summary `results/crosscheck_summary.json`.
- **Best response**: OpenSpiel's `exploitability()` run on OUR policies, after converting them to its `TabularPolicy` through a lockstep walk of both trees (asserts player, legal actions and chance outcomes agree at every node, and that no OpenSpiel infoset maps to two of ours). 16 (game, policy) pairs: Kuhn and Leduc (936 infosets) and Leduc with merged suits (288 of ours, each used by 2-4 of OpenSpiel's 936), each with uniform, random (seed 0), CFR@100, CFR+@1000, ES-MCCFR@1e5, and for Kuhn the analytic alpha = 0.2 equilibrium. Max abs difference 2.8e-17 (SPEC asks 1e-9). The merged-suits case is the check that the 288-infoset claim of SPEC 3.2 is the same game. File: `results/crosscheck_br.csv`.
- **ES-MCCFR**, ours (fast) vs OpenSpiel C++, seeds 0-4 each, ratio of the 5-seed medians (SPEC asks [0.67, 1.5]):
| game | 1e4 | 1e5 | 1e6 |
|---|---|---|---|
| Kuhn | 0.703 | 1.034 | 0.904 |
| Leduc | 1.056 | 1.032 | 1.124 |
Kuhn at 1e4 (0.703) is close to the lower edge: Kuhn ES at 1e4 iterations is very noisy (OpenSpiel's own five seeds range 7.5 to 17.3 mbb, ours 5.3 to 11.4), so with 5 seeds the median ratio moves by tens of percent. It passes; the README says so. File: `results/crosscheck_es.csv`.

### Headline numbers (`scripts/headline.py`, Leduc, CFR+, fast engine, exploitability at every iteration 1..10000)
Command: `taskset -c 20 python scripts/headline.py` (36 s wall, peak RSS 201 MB; timing reps at load1 45.6-46.5).
- X = 1 mbb/hand: **N = 494** (e(493) = 1.0067, e(494) = 0.9995 mbb; the curve stays below 1 mbb for every t from 494 to 10000). X = 0.1: N = 1946.
- e(1000) = 0.257152 mbb (OpenSpiel table 0.257152), e(10000) = 0.00645648 mbb; minimum 0.00587 mbb at t = 9936 (the curve is not monotone, which is why N is defined as the last crossing).
- Player-0 value at 10000 = -0.0856063, |value + 0.085606424078| = 8.2e-8.
- Seconds to N = 494: median wall 0.0558 s (0.0514-0.0665), median CPU 0.0508 s; to 1946: 0.211 s; to 10000: 1.08 s. OpenSpiel's C++ CFR+ at t = 493 and 494 equals ours to 2.8e-14 relative.
- Files: `results/headline.json`, `results/headline_every_iteration.csv`.

### Results table (`scripts/table.py`)
Commands: `taskset -c 20 python scripts/table.py --time` (5 interleaved reps of all 12 rows, 79 s wall, RSS 205 MB, `results/table_timing.csv` with load1 per run), then `python scripts/table.py` -> `results/results_table.csv` and `.md`. Every column comes from committed files (convergence_*.csv, crosscheck*.csv, table_timing.csv). Full-tree rows equal OpenSpiel to 2.4e-12 or better; the ES-MCCFR rows differ 9.6% (Kuhn) and 12% (Leduc) because they are medians of 5 different random seeds each.

### Tests
`python -m pytest -q`: 116 pass (core 21). Five new tests in `tests/test_results.py` guard the committed M5 / headline / table files (not just their existence): `rel_diff < 1e-9` at every required checkpoint, OpenSpiel BR on our policies < 1e-9 with the 936-to-288 mapping, ES ratio in [0.67, 1.5] for both games and three horizons, N recomputed from the every-iteration CSV, table rows.

### Decisions (step 4)
34. **Kept the stopped run's M5/headline/table outputs** instead of re-running: scripts and results were complete and consistent with their logs, and the deterministic results do not depend on the host.
35. **ES-MCCFR cross-check uses 5 seeds per side at 3 horizons** and reports the ratio of medians exactly as SPEC M5; the Kuhn 1e4 ratio 0.703 is kept as measured.
36. **The results table puts Kuhn at 1e5 and Leduc at 1e4 iterations for full-tree rows** (SPEC 7) and shows the OpenSpiel value from `crosscheck.csv` (`--long` rows), so the "same iterations" column is a live comparison, not a copied number.

### Timing rerun and README (M7)
- The first run of `table.py --time` ran at load average 39-55 and gave Leduc CFR 1.42 s / CFR+ 1.85 s for 10,000 iterations, while `speed.csv` implies ~1.04 s and `headline.json` measured 1.08 s for the same code. Because the host was quieter at the end of this step (load 11-13), I re-ran `taskset -c 20 python scripts/table.py --time` (64 s wall, peak RSS 204 MB): Leduc 10,000 iterations now 1.02 s for every full-tree variant, cpu seconds equal to wall seconds, spread under 1%. The first run is kept as `results/table_timing_first_run_busy_host.csv`; the table uses the rerun. Same code both times, so the difference is host contention (another job's process was on core 20 at times).
- `README.md` written: results table first (copied from `results/results_table.md`, checked line by line against it), checks table, headline numbers, key plot, wall-clock and speed tables, game rules, CFR tutorial with the regret-matching maths and the Kuhn strategy table, "What didn't work" (7 items with numbers), reproduce commands, data notes and limits, references. Numbers in the README that are not in a `results/` file: the first-version CFR+ 0.2450 / DCFR 7.7542 mismatch (from the step 2 notes above, said so in the README) and nothing else.
- `LICENSE` (MIT) added.

### Decisions (step 4, continued)
37. **README resume line uses X = 1 mbb/hand and N = 494** (Leduc CFR+, exact), plus the Kuhn -1/18 error and the OpenSpiel agreement to 4e-13 up to 1000 iterations.
38. **Table timings use the quiet-host rerun**, first run kept as evidence (see above).
39. **PSRO's published Leduc NashConv for vanilla CFR is mentioned in the README without numbers**, because the numbers that showed the mismatch are not saved under `results/`.

### M6: toy market-making game (`cfr/games.py: MarketGame`, `scripts/market.py`, `tests/test_market.py`)
Built only after M5 and the README were committed. Game as in SPEC M6, plus a constructor argument `reservations` (spec: (1, 2, 3)). Chance outcomes with probability 0 are dropped (so lambda = 0 has no informed-taker infosets, lambda = 1 no noise outcomes). Tree: 4646 nodes, 110 infosets (5 maker infosets with 21 quotes, 105 taker infosets with 3 actions) at lambda = 0.5; the existing flat-tree and numba code ran on it unchanged (max_actions = 21).
Commands (core 20, load 17-26 at launch, ~1 s each, peak RSS 163 MB):
`python scripts/market.py` and `python scripts/market.py --reservations 1 2 --out market_elastic.csv` (plus `--reservations 1`, `2`, `1 2 3 4` for the summary file).
Results (CFR+, fast engine, stop at < 0.01 mbb, bar 0.1 mbb; every run is below the bar after 300-900 iterations; total 800-4200 iterations):
- Spec game: mean spread 4.000 / 4.000 / 4.000 / 4.001 for lambda = 0 / .25 / .5 / .75 (pure quotes (3,7), (4,8), (4,8), (4,8), (5,9) for m = 1..5), maker value 1.400 / 1.050 / 0.700 / 0.350 = 1.4 (1 - lambda); lambda = 1: value 0, quotes not unique. **The spread does not widen**, so per the spec this is reported as found. Reason (README): the noise-optimal quotes put the informed trader exactly at zero expected profit (E[m | quote] + k = ask or bid at the edge cards).
- Elastic noise (r in {1, 2}): mean spread 3.000 / 3.000 / 3.200 / 3.200; cards 2-4 mix (4,7), (4,8), (5,8) at about 1/3 each when lambda >= 0.5. Other settings: r = {2}: flat 4.0; r = {1,2,3,4}: 5.00-5.02; r = {1}: 2.60, 3.60, 3.51, 3.54.
- The mid-price is not E[V | m]: it is shaded toward 6 (spec game mids 5, 6, 6, 6, 7 vs E[V|m] 4.5, 5.25, 6, 6.75, 7.5), because the noise traders' reservations are centred on 6.
- Tests (7 new, 123 total pass in 30 s): tree shape, payoffs by hand (informed and noise, both sides, in and out of reservation), information (maker key independent of k, taker key independent of m), lambda = 0 equilibrium = brute-force best quote with exact fractions (both reservation sets; exploitability < 0.1 mbb and value within 2e-4), fast = reference engine on the market game, committed results below the bar. Mutation check: changing the prior mean 6 to 5 makes three of them fail.
- Files: `results/market.csv`, `results/market_elastic.csv`, `results/market_summary.csv`.

### Decisions (M6)
40. **Spec game kept as the main M6 result, and the flat spread is reported as found.** A second noise setting (r in {1, 2}) is shown as a variant, chosen after looking at five settings; the README says so. The extra lambda = 1.0 is added as a degenerate end point (value 0).
41. **`MarketGame` takes `reservations`** instead of a hard-coded set, so the variant needs no second class.
42. **Stop at 0.01 mbb, not 0.1**, because mixed quotes are easier to read at the lower value; the 0.1 mbb iteration count is stored in the CSV (`iterations_below_0.1_mbb`).
