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
