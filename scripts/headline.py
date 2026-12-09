"""The numbers of the CV bullet: Leduc hold'em, CFR+ average strategy, fast engine, exact best response.

  python scripts/headline.py        (about 2 minutes; pin it: taskset -c 20 ...)

For X in {1, 0.1} mbb/hand (1 bb = 1 ante chip):
  N(X) = the smallest t such that exploitability(t') < X for EVERY t' in [t, 10000].
Exploitability is evaluated at every iteration t = 1..10000, not on a grid, so N is exact, and "stays below" is
checked on all 10000 points. Seconds to N and to 10000: iterations only (no exploitability evaluation), from a
fresh solver, pinned core, median of 5 interleaved reps, with the load average recorded next to each timing.
OpenSpiel's C++ CFRPlusSolver is run to N(1) and its exploitability at N-1 and N is compared with ours.
Writes results/headline.json and results/headline_every_iteration.csv (t, exploitability in mbb, player-0 value).
"""
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cfr import fast  # noqa: E402
from cfr.best_response import profile_value  # noqa: E402
from cfr.games import Leduc  # noqa: E402
from cfr.tree import build_tree  # noqa: E402

T_MAX = 10_000
THRESHOLDS = (1.0, 0.1)
REPS = 5


def first_t_staying_below(e_mbb, x):
    """Smallest t (1-based) with e(t') < x for all t' >= t; None if e(T_MAX) >= x. e_mbb[k] is the value at t = k + 1."""
    above = np.nonzero(e_mbb >= x)[0]  # indices where the bound is violated
    if len(above) == 0:
        return 1
    last_bad = above[-1] + 1  # t of the last violation
    return None if last_bad >= len(e_mbb) else last_bad + 1


def curve(tree):
    solver = fast.FastCFR(tree, "cfr_plus")
    e, v = np.empty(T_MAX), np.empty(T_MAX)
    for k in range(T_MAX):
        solver.run(1)
        sigma = solver.average_sigma()
        e[k] = 1000 * fast.exploitability(tree, sigma)
        v[k] = profile_value(tree, sigma)
    return e, v


def time_to(tree, n):
    """(wall seconds, cpu seconds) of n CFR+ iterations from scratch."""
    solver = fast.FastCFR(tree, "cfr_plus")
    w0, c0 = time.perf_counter(), time.process_time()
    solver.run(n)
    return time.perf_counter() - w0, time.process_time() - c0


def openspiel_check(tree, n):
    """OpenSpiel's C++ CFR+ at t = n - 1 and n against our curve (chips)."""
    import pyspiel
    from open_spiel.python.algorithms import exploitability as os_expl
    game = pyspiel.load_game("leduc_poker")
    solver = pyspiel.CFRPlusSolver(game)
    out = {}
    for t in range(1, n + 1):
        solver.evaluate_and_update_policy()
        if t >= n - 1:
            out[t] = os_expl.exploitability(game, solver.average_policy())
    return out


def main():
    tree = build_tree(Leduc())
    fast.FastCFR(tree, "cfr_plus").run(3)  # numba compile outside everything
    t0 = time.time()
    e, v = curve(tree)
    print(f"curve of {T_MAX} iterations in {time.time() - t0:.1f} s", flush=True)
    with open(ROOT / "results" / "headline_every_iteration.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "exploitability_mbb", "value_p0"])
        w.writerows((k + 1, e[k], v[k]) for k in range(T_MAX))

    out = {"game": "leduc", "algorithm": "cfr_plus", "engine": "fast", "t_max": T_MAX,
           "unit": "mbb/hand, 1 bb = 1 ante chip",
           "e_at_1000_mbb": e[999], "e_at_10000_mbb": e[T_MAX - 1],
           "value_p0_at_10000": v[T_MAX - 1], "value_error_vs_published": abs(v[T_MAX - 1] + 0.085606424078),
           "min_e_mbb": float(e.min()), "argmin_t": int(e.argmin()) + 1}
    targets = {}
    for x in THRESHOLDS:
        n = first_t_staying_below(e, x)
        out[f"N_below_{x}_mbb"] = n if n is not None else "not reached"
        # Sanity: N-1 is above the bound (or N = 1) and everything from N on is below.
        if n is not None:
            assert (e[n - 1:] < x).all() and (n == 1 or e[n - 2] >= x)
            targets[f"N_below_{x}_mbb"] = n
        else:
            print(f"X = {x}: not reached by {T_MAX}", flush=True)
    targets["t_max"] = T_MAX

    # Timing, interleaved: rep 0 of every target, then rep 1, ... (SPEC Section 8).
    for n in targets.values():
        time_to(tree, n)  # warm caches
    walls, cpus, loads = {k: [] for k in targets}, {k: [] for k in targets}, {k: [] for k in targets}
    for rep in range(REPS):
        for name, n in targets.items():
            loads[name].append(float(open("/proc/loadavg").read().split()[0]))
            w, c = time_to(tree, n)
            walls[name].append(w); cpus[name].append(c)
    out["timing"] = {name: {"iterations": n, "wall_seconds": walls[name], "cpu_seconds": cpus[name],
                            "load1": loads[name], "median_wall_seconds": statistics.median(walls[name]),
                            "median_cpu_seconds": statistics.median(cpus[name])}
                     for name, n in targets.items()}

    n1 = targets.get("N_below_1.0_mbb")
    if n1:
        os_e = openspiel_check(tree, n1)
        out["openspiel_cfr_plus_at_N_1mbb"] = {
            str(t): {"openspiel_mbb": 1000 * os_e[t], "ours_mbb": e[t - 1],
                     "rel_diff": abs(1000 * os_e[t] - e[t - 1]) / (1000 * os_e[t])} for t in sorted(os_e) if t >= 1}
    (ROOT / "results" / "headline.json").write_text(json.dumps(out, indent=2, default=lambda o: o.item()) + "\n")
    print(json.dumps(out, indent=2, default=lambda o: o.item()))


if __name__ == "__main__":
    main()
