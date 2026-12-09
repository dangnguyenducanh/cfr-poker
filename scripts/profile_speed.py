"""M4: where the reference engine spends its time, and how many iterations per second each engine does.

  python scripts/profile_speed.py --profile      cProfile of the reference engine, Leduc CFR, 20 iterations
                                                 -> results/profile_reference.txt
  python scripts/profile_speed.py --speed        iterations per second -> results/speed.csv
                                                 (engines: reference, fast, OpenSpiel C++ as a yardstick;
                                                 algorithms: vanilla CFR and external-sampling MCCFR;
                                                 games: Leduc and Kuhn; 5 interleaved reps, >= 5 s each)
Run the speed part pinned to one core with nothing else of ours on it (timing protocol, SPEC Section 8).
Exploitability is never computed here: this is the cost of the iterations only.
"""
import argparse
import cProfile
import csv
import io
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cfr import fast  # noqa: E402
from cfr.games import Kuhn, Leduc  # noqa: E402
from cfr.mccfr import ESMCCFR  # noqa: E402
from cfr.reference import CFR  # noqa: E402
from cfr.tree import build_tree  # noqa: E402

GAMES = {"kuhn": Kuhn, "leduc": Leduc}
OPENSPIEL_NAME = {"kuhn": "kuhn_poker", "leduc": "leduc_poker"}


def profile():
    game = Leduc()
    solver = CFR(game, "cfr")
    solver.iterate()  # first iteration creates the tables; profile the steady state
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(20):
        solver.iterate()
    pr.disable()
    out = io.StringIO()
    out.write("cProfile of the reference engine: vanilla CFR on Leduc hold'em, 20 iterations after 1 warm-up.\n"
              "Command: python scripts/profile_speed.py --profile\n"
              "Top 15 by cumulative time (cProfile adds overhead to every function call, so the shares are\n"
              "indicative; tottime is the time inside the function itself, cumtime includes what it calls).\n\n")
    pstats.Stats(pr, stream=out).strip_dirs().sort_stats("cumulative").print_stats(15)
    (ROOT / "results" / "profile_reference.txt").write_text(out.getvalue())
    print(out.getvalue())


def make(engine, algorithm, game_name):
    """-> (callable running n iterations, chunk size). Chunks keep each timed call at roughly 5-50 ms."""
    game = GAMES[game_name]()
    if engine == "reference":
        solver = CFR(game, "cfr") if algorithm == "cfr" else ESMCCFR(game, seed=0)

        def run(n):
            for _ in range(n):
                solver.iterate()
        return run, {"cfr": 1 if game_name == "leduc" else 50, "es_mccfr": 100}[algorithm]
    if engine == "fast":
        tree = build_tree(game)
        solver = fast.FastCFR(tree, "cfr") if algorithm == "cfr" else fast.FastES(tree, seed=0)
        return solver.run, {"cfr": 100 if game_name == "leduc" else 5000, "es_mccfr": 20000}[algorithm]
    import pyspiel
    g = pyspiel.load_game(OPENSPIEL_NAME[game_name])
    if algorithm == "cfr":
        solver = pyspiel.CFRSolver(g)

        def run(n):
            for _ in range(n):
                solver.evaluate_and_update_policy()
        return run, 10 if game_name == "leduc" else 500
    solver = pyspiel.ExternalSamplingMCCFRSolver(g, 0)

    def run(n):
        for _ in range(n):
            solver.run_iteration()
    return run, 5000


def measure(engine, algorithm, game_name, seconds):
    run, chunk = make(engine, algorithm, game_name)
    run(chunk)  # warm up: numba compile, table creation, caches
    load1 = float(open("/proc/loadavg").read().split()[0])
    done, start = 0, time.perf_counter()
    while True:
        run(chunk)
        done += chunk
        elapsed = time.perf_counter() - start
        if elapsed >= seconds:
            return done / elapsed, load1


def speed(seconds, reps):
    combos = [(game, alg, eng) for game in GAMES for alg in ("cfr", "es_mccfr")
              for eng in ("reference", "fast", "openspiel_cpp")]
    rows = []
    for rep in range(reps):  # interleaved: every rep goes through all combinations before the next rep starts
        for game, alg, eng in combos:
            ips, load1 = measure(eng, alg, game, seconds)
            rows.append([eng, alg, game, rep, ips, load1])
            print(f"rep {rep} {game:5s} {alg:8s} {eng:13s} {ips:12.1f} it/s  load1 {load1:.1f}", flush=True)
    with open(ROOT / "results" / "speed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "algorithm", "game", "rep", "iters_per_sec", "load1"])
        w.writerows(rows)
    summary(rows)


def summary(rows):
    import statistics
    med = {}
    for eng, alg, game, _, ips, _ in rows:
        med.setdefault((game, alg, eng), []).append(ips)
    for (game, alg, eng), v in med.items():
        print(f"{game:5s} {alg:8s} {eng:13s} median {statistics.median(v):12.1f} it/s  (min {min(v):.1f}, max {max(v):.1f})")
    for game in GAMES:
        for alg in ("cfr", "es_mccfr"):
            r = statistics.median(med[(game, alg, "fast")]) / statistics.median(med[(game, alg, "reference")])
            print(f"{game} {alg}: fast / reference = {r:.1f}x")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    if a.profile:
        profile()
    if a.speed:
        speed(a.seconds, a.reps)
