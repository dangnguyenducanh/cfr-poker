"""All figures from results/*.csv:
  results/convergence.png     log-log exploitability vs iterations, one panel per game, the 5 full-tree variants
                              (fast-engine rows when present: they equal the reference rows and go further)
  results/wallclock_leduc.png exploitability vs wall-clock seconds on Leduc (from results/wallclock_leduc.csv)
Usage: python scripts/plots.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import csv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GAME_TITLES = {"kuhn": "Kuhn poker", "leduc": "Leduc hold'em"}


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def convergence():
    files = [(g, ROOT / "results" / f"convergence_{g}.csv") for g in GAME_TITLES]
    files = [(g, p) for g, p in files if p.exists()]
    fig, axes = plt.subplots(1, len(files), figsize=(5.5 * len(files), 4.2), squeeze=False)
    for ax, (game, path) in zip(axes[0], files):
        rows = [r for r in read(path) if r["variant"] != "es_mccfr"]
        engine = "fast" if any(r["engine"] == "fast" for r in rows) else "reference"
        rows = [r for r in rows if r["engine"] == engine]
        variants = list(dict.fromkeys(r["variant"] for r in rows))
        for v in variants:
            pts = [(int(r["iteration"]), float(r["exploitability_mbb"])) for r in rows if r["variant"] == v]
            ax.plot(*zip(*pts), label=v, lw=1.6)
        # Guide: O(1/sqrt(T)), the worst-case CFR rate, anchored at the first variant's value at t = 10.
        first = [(int(r["iteration"]), float(r["exploitability_mbb"])) for r in rows if r["variant"] == variants[0]]
        t0, e0 = min(first, key=lambda p: abs(p[0] - 10))
        ts = np.array([p[0] for p in first])
        ax.plot(ts, e0 * np.sqrt(t0 / ts), "k:", lw=1, label=r"$1/\sqrt{T}$ guide")
        ax.axhline(1.0, color="gray", ls="--", lw=1, label="1 mbb/hand")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("iterations T"); ax.set_ylabel("exploitability (mbb/hand, 1 bb = 1 ante)")
        ax.set_title(GAME_TITLES[game]); ax.grid(True, which="both", alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "convergence.png", dpi=130)


COLORS = {"cfr": "tab:blue", "cfr_plus": "tab:red", "es_mccfr": "tab:green"}


def wallclock():
    """Median over reps of the time at each checkpoint (x) against the median exploitability (y); the band is the
    min-max of the exploitability over reps. Stopwatch time only: best-response evaluations are not counted."""
    path = ROOT / "results" / "wallclock_leduc.csv"
    if not path.exists():
        return
    rows = read(path)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for alg in dict.fromkeys(r["algorithm"] for r in rows):
        pts = {}
        for r in rows:
            if r["algorithm"] == alg:
                pts.setdefault(int(r["iterations"]), []).append((float(r["seconds"]), float(r["exploitability_mbb"])))
        its = sorted(pts)
        t = [np.median([p[0] for p in pts[i]]) for i in its]
        e = [np.median([p[1] for p in pts[i]]) for i in its]
        lo = [min(p[1] for p in pts[i]) for i in its]
        hi = [max(p[1] for p in pts[i]) for i in its]
        ax.plot(t, e, label=alg.replace("_", " "), color=COLORS.get(alg), lw=1.6)
        ax.fill_between(t, lo, hi, color=COLORS.get(alg), alpha=0.2, lw=0)
    ax.axhline(1.0, color="gray", ls="--", lw=1, label="1 mbb/hand")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("wall-clock seconds (one core, fast engine)"); ax.set_ylabel("exploitability (mbb/hand, 1 bb = 1 ante)")
    ax.set_title("Leduc hold'em: exploitability vs time"); ax.grid(True, which="both", alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "wallclock_leduc.png", dpi=130)


if __name__ == "__main__":
    convergence()
    wallclock()
