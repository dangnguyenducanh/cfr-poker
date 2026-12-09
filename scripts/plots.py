"""All figures from results/*.csv. Currently: results/convergence.png (log-log exploitability vs iterations,
one panel per game that has a results/convergence_<game>.csv)."""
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
        rows = read(path)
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


if __name__ == "__main__":
    convergence()
