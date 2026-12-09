"""Checks on the committed results files (written by scripts/convergence.py and scripts/roundoff_check.py)."""
import csv
import json
from pathlib import Path

import pytest

from openspiel_table import TABLE

RESULTS = Path(__file__).resolve().parent.parent / "results"


def curve(game, variant):
    with open(RESULTS / f"convergence_{game}.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["variant"] == variant and r["engine"] == "reference"]
    return {int(r["iteration"]): r for r in rows}


@pytest.mark.parametrize("variant", ["cfr", "cfr_plus", "lcfr", "dcfr"])
def test_kuhn_curve_matches_openspiel_table(variant):
    c = curve("kuhn", variant)
    for t, v in TABLE[("kuhn", variant)].items():
        assert float(c[t]["exploitability_mbb"]) == pytest.approx(v, rel=1e-5), (variant, t)


@pytest.mark.parametrize("variant", ["cfr", "cfr_plus", "lcfr", "dcfr"])
def test_leduc_curve_matches_openspiel_table(variant):
    # CFR and CFR+ up to t = 1000, LCFR and DCFR up to t = 100 (the table has no later entries)
    c = curve("leduc", variant)
    for t, v in TABLE[("leduc", variant)].items():
        assert float(c[t]["exploitability_mbb"]) == pytest.approx(v, rel=1e-5), (variant, t)


def test_leduc_cfr_plus_is_at_least_10x_better_than_cfr_at_1000():
    assert float(curve("leduc", "cfr")[1000]["exploitability_mbb"]) > 10 * float(curve("leduc", "cfr_plus")[1000]["exploitability_mbb"])


def test_leduc_cfr_plus_value_at_3000_is_the_published_game_value():
    row = curve("leduc", "cfr_plus")[3000]
    assert abs(float(row["value_p0"]) - (-0.085606424078)) < 1e-3  # Lanctot et al. 2017, sequence-form LP value


def test_kuhn_cfr_slope_is_at_least_sqrt_rate():
    assert json.loads((RESULTS / "slopes_kuhn.json").read_text())["cfr"] <= -0.5


def test_every_variant_improves_on_uniform_play_in_both_games():
    for game in ("kuhn", "leduc"):
        for variant in ("cfr", "cfr_linavg", "cfr_plus", "lcfr", "dcfr"):
            c = curve(game, variant)
            assert float(c[max(c)]["exploitability_mbb"]) < 0.05 * float(c[1]["exploitability_mbb"]), (game, variant)


def roundoff_rows():
    rows = []
    for path in sorted(RESULTS.glob("roundoff_leduc_*.csv")):
        with open(path) as f:
            rows += list(csv.DictReader(f))
    return rows


def test_leduc_matches_openspiel_to_1e_9_for_1000_iterations_in_openspiel_order():
    rows = [r for r in roundoff_rows() if r["case"] == "openspiel_order"]
    assert {r["variant"] for r in rows} == {"cfr", "cfr_linavg", "cfr_plus", "lcfr", "dcfr"}
    assert max(int(r["iteration"]) for r in rows) == 1000
    assert max(float(r["rel_diff"]) for r in rows) < 1e-9


def test_other_rounding_orders_drift_away_from_openspiel():
    """The same algorithm with the sum over actions done in another order (or with suits merged) departs from
    OpenSpiel by more than 1e-4 for CFR+, LCFR and DCFR by t = 500: why the cross-check needs the same order."""
    rows = roundoff_rows()
    for variant in ("cfr_plus", "lcfr", "dcfr"):
        worst = max(float(r["rel_diff"]) for r in rows
                    if r["variant"] == variant and r["case"] != "openspiel_order" and int(r["iteration"]) >= 200)
        assert worst > 1e-4, variant
        early = max(float(r["rel_diff"]) for r in rows
                    if r["variant"] == variant and r["case"] != "openspiel_order" and int(r["iteration"]) <= 10)
        assert early < 1e-9, variant  # but identical at first: it is rounding, not a different algorithm
