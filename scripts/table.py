"""The results table of the README (SPEC Section 7), built only from files under results/.

  python scripts/table.py --time     5 interleaved timing reps on the pinned core -> results/table_timing.csv
                                     (run as: taskset -c 20 python scripts/table.py --time)
  python scripts/table.py            results/results_table.csv and results/results_table.md

One row per game x algorithm. Full-tree variants: Kuhn at T = 1e5, Leduc at T = 1e4, fast engine, one run
(they are deterministic). ES-MCCFR: 1e6 iterations, median of 5 seeds. Wall-clock = the iterations only, from a
fresh solver, no exploitability evaluation. OpenSpiel column = its own solver at the same iteration count
(ES-MCCFR: median of its 5 seeds), from results/crosscheck.csv and results/crosscheck_es.csv.
"""
import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
VARIANTS = ("cfr", "cfr_linavg", "cfr_plus", "lcfr", "dcfr")
FULL_T = {"kuhn": 100_000, "leduc": 10_000}
ES_T = 1_000_000
REPS = 5
LABEL = {"cfr": "CFR", "cfr_linavg": "CFR, linear averaging", "cfr_plus": "CFR+", "lcfr": "Linear CFR",
         "dcfr": "Discounted CFR", "es_mccfr": "External-sampling MCCFR"}
GAME_LABEL = {"kuhn": "Kuhn", "leduc": "Leduc"}


def read_csv(name):
    with open(RES / name) as f:
        return list(csv.DictReader(f))


def timing():
    from cfr import fast
    from cfr.games import Kuhn, Leduc
    from cfr.tree import build_tree
    trees = {"kuhn": build_tree(Kuhn()), "leduc": build_tree(Leduc())}
    combos = [(g, a) for g in ("kuhn", "leduc") for a in VARIANTS + ("es_mccfr",)]

    def make(g, a, rep):
        return fast.FastES(trees[g], rep) if a == "es_mccfr" else fast.FastCFR(trees[g], a)

    for g, a in combos:  # numba compile and first calls, outside every timed run
        make(g, a, 0).run(5)
    rows = []
    for rep in range(REPS):  # interleaved: rep 0 of every combination, then rep 1, ...
        for g, a in combos:
            n = ES_T if a == "es_mccfr" else FULL_T[g]
            solver = make(g, a, rep)  # ES-MCCFR rep k uses seed k
            load1 = float(open("/proc/loadavg").read().split()[0])
            w0, c0 = time.perf_counter(), time.process_time()
            solver.run(n)
            rows.append([g, a, n, rep, time.perf_counter() - w0, time.process_time() - c0, load1])
            print(*rows[-1], flush=True)
    with open(RES / "table_timing.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game", "algorithm", "iterations", "rep", "wall_seconds", "cpu_seconds", "load1"])
        w.writerows(rows)


def fmt(x):
    return f"{x:.6g}"


def build():
    conv = {g: read_csv(f"convergence_{g}.csv") for g in FULL_T}
    det = read_csv("crosscheck.csv")
    es_os = read_csv("crosscheck_es.csv")
    tim = read_csv("table_timing.csv")
    out = [["game", "algorithm", "iterations", "wall_seconds_median", "cpu_seconds_median", "exploitability_mbb",
            "value_p0", "openspiel_mbb", "rel_diff"]]
    for g in ("kuhn", "leduc"):
        for a in VARIANTS + ("es_mccfr",):
            t = ES_T if a == "es_mccfr" else FULL_T[g]
            tt = [r for r in tim if r["game"] == g and r["algorithm"] == a]
            assert len(tt) == REPS and all(int(r["iterations"]) == t for r in tt), (g, a)
            wall = statistics.median(float(r["wall_seconds"]) for r in tt)
            cpu = statistics.median(float(r["cpu_seconds"]) for r in tt)
            rows = [r for r in conv[g] if r["variant"] == a and r["engine"] == "fast" and int(r["iteration"]) == t]
            assert len(rows) == (5 if a == "es_mccfr" else 1), (g, a, len(rows))
            e = statistics.median(float(r["exploitability_mbb"]) for r in rows)
            v = statistics.median(float(r["value_p0"]) for r in rows)
            if a == "es_mccfr":
                theirs = [float(r["exploitability_mbb"]) for r in es_os
                          if r["game"] == g and r["engine"] == "openspiel_cpp" and int(r["iteration"]) == t]
                assert len(theirs) == 5
                os_e = statistics.median(theirs)
            else:
                m = [r for r in det if r["game"] == g and r["variant"] == a and int(r["iteration"]) == t]
                assert len(m) == 1, (g, a, t)
                os_e = 1000 * float(m[0]["openspiel_chips"])
            out.append([g, a, t, wall, cpu, e, v, os_e, abs(e - os_e) / os_e])
    with open(RES / "results_table.csv", "w", newline="") as f:
        csv.writer(f).writerows(out)
    md = ["| Game | Algorithm | Iterations | Wall-clock s (median of 5) | Exploitability (mbb/hand) | Player-0 value (chips) "
          "| OpenSpiel exploitability, same iterations (mbb/hand) | Rel. diff |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for g, a, t, wall, cpu, e, v, os_e, rd in out[1:]:
        name = LABEL[a] + (" (median of 5 seeds)" if a == "es_mccfr" else "")
        md.append(f"| {GAME_LABEL[g]} | {name} | {int(t):,} | {fmt(wall)} | {fmt(e)} | {v:.6f} | {fmt(os_e)} | {rd:.1e} |")
    (RES / "results_table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true")
    a = ap.parse_args()
    timing() if a.time else build()
