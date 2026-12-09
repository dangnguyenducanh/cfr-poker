"""M4: exploitability vs wall-clock time on Leduc hold'em for CFR, CFR+ and external-sampling MCCFR (fast engine).

  python scripts/wallclock.py                       3 algorithms x 5 reps x 60 s budget (about 16 minutes)
  python scripts/wallclock.py --table-only          rebuild the table from an existing results/wallclock_leduc.csv

Protocol (SPEC Section 8): pinned to one core, nothing else of ours on it; numba compile excluded by a warm-up;
reps are interleaved (rep 0 of every algorithm, then rep 1, ...); the stopwatch runs only while iterations run,
so the time to evaluate exploitability is excluded; `load1` is the host's 1-minute load average when the point
was written. CFR and CFR+ are deterministic, so their reps differ only in time; MCCFR rep k uses seed k.
Checkpoints are at about 20 iteration counts per decade, so a run can end up to ~12% past the budget.

Writes results/wallclock_leduc.csv (algorithm, rep, seed, seconds, iterations, exploitability_mbb, load1, cpu_seconds;
`seconds` is wall-clock, `cpu_seconds` this process's CPU time, which differs from it when another job shares the core) and
results/wallclock_leduc_table.csv (seconds to first checkpoint below 100, 10 and 1 mbb, median over reps).
"""
import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cfr import fast  # noqa: E402
from cfr.games import Leduc  # noqa: E402
from cfr.tree import build_tree  # noqa: E402

ALGORITHMS = ("cfr", "cfr_plus", "es_mccfr")
THRESHOLDS = (100, 10, 1)


def make(alg, tree, seed):
    return fast.FastES(tree, seed) if alg == "es_mccfr" else fast.FastCFR(tree, alg)


def checkpoints():
    """Iteration counts round(10^(k/20)), k = 0, 1, 2, ... (about 20 per decade), without repeats."""
    last, k = 0, 0
    while True:
        t = round(10 ** (k / 20))
        if t > last:
            yield t
            last = t
        k += 1


def run_one(alg, rep, tree, budget):
    solver = make(alg, tree, rep)
    out, elapsed, cpu, done = [], 0.0, 0.0, 0
    for t in checkpoints():
        start, cpu_start = time.perf_counter(), time.process_time()
        solver.run(t - done)
        elapsed += time.perf_counter() - start  # stopwatch: iterations only
        cpu += time.process_time() - cpu_start  # CPU time of this process: unaffected by another job on the core
        done = t
        e = 1000 * fast.exploitability(tree, solver.average_sigma())  # not timed
        load1 = float(open("/proc/loadavg").read().split()[0])
        out.append([alg, rep, rep if alg == "es_mccfr" else 0, elapsed, t, e, load1, cpu])
        if elapsed >= budget:
            return out


def table(rows):
    """First checkpoint at which each run is below the threshold; seconds there, median over the reps that got there."""
    out = [["algorithm", "threshold_mbb", "reps_reached", "median_seconds", "min_seconds", "max_seconds"]]
    for alg in ALGORITHMS:
        reps = sorted({int(r["rep"]) for r in rows if r["algorithm"] == alg})
        for thr in THRESHOLDS:
            secs = []
            for rep in reps:
                hit = [float(r["seconds"]) for r in rows
                       if r["algorithm"] == alg and int(r["rep"]) == rep and float(r["exploitability_mbb"]) < thr]
                if hit:
                    secs.append(hit[0])
            if secs:
                out.append([alg, thr, f"{len(secs)}/{len(reps)}", statistics.median(secs), min(secs), max(secs)])
            else:
                out.append([alg, thr, f"0/{len(reps)}", "not reached", "", ""])
    with open(ROOT / "results" / "wallclock_leduc_table.csv", "w", newline="") as f:
        csv.writer(f).writerows(out)
    for r in out:
        print(*r, sep="\t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    path = ROOT / "results" / "wallclock_leduc.csv"
    if not a.table_only:
        tree = build_tree(Leduc())
        for alg in ALGORITHMS:  # numba compile and first-call costs, outside every timed run
            make(alg, tree, 0).run(2)
        rows = []
        for rep in range(a.reps):
            for alg in ALGORITHMS:
                got = run_one(alg, rep, tree, a.seconds)
                rows += got
                print(f"rep {rep} {alg:9s} {got[-1][4]:>9d} iterations in {got[-1][3]:6.1f} s, "
                      f"e = {got[-1][5]:.4g} mbb, load1 {got[-1][6]:.1f}", flush=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["algorithm", "rep", "seed", "seconds", "iterations", "exploitability_mbb", "load1", "cpu_seconds"])
            w.writerows(rows)
    with open(path) as f:
        table(list(csv.DictReader(f)))


if __name__ == "__main__":
    main()
