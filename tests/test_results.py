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


# ---- step 3: fast engine and Monte Carlo results ----------------------------------------------------------

def rows_of(game, variant, engine):
    with open(RESULTS / f"convergence_{game}.csv") as f:
        return [r for r in csv.DictReader(f) if r["variant"] == variant and r["engine"] == engine]


@pytest.mark.parametrize("game,last", [("kuhn", 100_000), ("leduc", 10_000)])
@pytest.mark.parametrize("variant", ["cfr", "cfr_linavg", "cfr_plus", "lcfr", "dcfr"])
def test_fast_curve_equals_reference_curve_on_shared_checkpoints(game, last, variant):
    ref = {int(r["iteration"]): r for r in rows_of(game, variant, "reference")}
    fst = {int(r["iteration"]): r for r in rows_of(game, variant, "fast")}
    assert max(fst) == last
    shared = set(ref) & set(fst)
    assert len(shared) >= 50  # grid to 1000 has 50 distinct points
    for t in shared:
        for col in ("exploitability_mbb", "value_p0"):
            assert float(fst[t][col]) == pytest.approx(float(ref[t][col]), rel=1e-8, abs=1e-12), (variant, t, col)


def test_fast_kuhn_curves_reach_the_openspiel_values_at_1e5():
    """OpenSpiel (SPEC 5.0 'also measured'): Kuhn CFR 1e5 -> 0.0173105 mbb, CFR+ 1e5 -> 0.00214206 mbb."""
    got = {v: float(rows_of("kuhn", v, "fast")[-1]["exploitability_mbb"]) for v in ("cfr", "cfr_plus")}
    assert got["cfr"] == pytest.approx(0.0173105, rel=1e-5)
    assert got["cfr_plus"] == pytest.approx(0.00214206, rel=1e-5)


def es_at(game, engine, t):
    return [float(r["exploitability_mbb"]) for r in rows_of(game, "es_mccfr", engine) if int(r["iteration"]) == t]


def test_es_mccfr_kuhn_seed0_below_15_mbb_at_1e5_reference_engine():
    seed0 = [r for r in rows_of("kuhn", "es_mccfr", "reference") if r["seed"] == "0" and r["iteration"] == "100000"]
    assert float(seed0[0]["exploitability_mbb"]) < 15


def test_es_mccfr_fast_and_reference_medians_agree_within_2x_on_kuhn():
    import statistics
    ref, fst = es_at("kuhn", "reference", 100_000), es_at("kuhn", "fast", 100_000)
    assert len(ref) == len(fst) == 5
    ratio = statistics.median(fst) / statistics.median(ref)
    assert 0.5 <= ratio <= 2.0, ratio


def test_es_mccfr_leduc_at_1e6_is_in_the_range_of_openspiel_seeds():
    """OpenSpiel C++ seeds 0/1/2 at 1e6 (SPEC 5.0): 26.7, 19.2, 20.1 mbb. Loose here; the step-4 check is the
    ratio of medians over 5 seeds each."""
    import statistics
    v = es_at("leduc", "fast", 1_000_000)
    assert len(v) == 5
    assert 0.5 * 20.1 < statistics.median(v) < 2 * 20.1


def read_csv(name):
    with open(RESULTS / name) as f:
        return list(csv.DictReader(f))


def test_speed_csv_has_five_reps_for_every_engine_and_fast_is_at_least_20x_on_leduc():
    import statistics
    rows = read_csv("speed.csv")
    groups = {}
    for r in rows:
        groups.setdefault((r["game"], r["algorithm"], r["engine"]), []).append(float(r["iters_per_sec"]))
    assert {k[2] for k in groups} == {"reference", "fast", "openspiel_cpp"}  # OpenSpiel is listed whatever the result
    assert all(len(v) == 5 for v in groups.values())
    for alg in ("cfr", "es_mccfr"):
        ratio = statistics.median(groups[("leduc", alg, "fast")]) / statistics.median(groups[("leduc", alg, "reference")])
        assert ratio >= 20, (alg, ratio)


def test_wallclock_csv_five_reps_deterministic_cfr_and_cfr_plus_reaches_1_mbb():
    rows = read_csv("wallclock_leduc.csv")
    for alg in ("cfr", "cfr_plus", "es_mccfr"):
        assert {r["rep"] for r in rows if r["algorithm"] == alg} == {"0", "1", "2", "3", "4"}
        assert max(float(r["seconds"]) for r in rows if r["algorithm"] == alg) >= 60  # every run used its budget
    # CFR+ is deterministic: the same iteration count gives the same exploitability in every rep (only time differs)
    at = {}
    for r in rows:
        if r["algorithm"] == "cfr_plus":
            at.setdefault(int(r["iterations"]), set()).add(r["exploitability_mbb"])
    assert all(len(v) == 1 for v in at.values())
    assert min(float(r["exploitability_mbb"]) for r in rows if r["algorithm"] == "cfr_plus") < 1.0


# ---- step 4: OpenSpiel cross-check, headline numbers, results table ---------------------------------------

def test_crosscheck_deterministic_solvers_agree_with_openspiel_at_every_required_checkpoint():
    rows = read_csv("crosscheck.csv")
    for game in ("kuhn", "leduc"):
        for variant in ("cfr", "cfr_linavg", "cfr_plus", "lcfr", "dcfr"):
            mine = [r for r in rows if r["game"] == game and r["variant"] == variant]
            assert {int(r["iteration"]) for r in mine} >= {1, 2, 5, 10, 20, 50, 100, 200, 500, 1000}, (game, variant)
            # the SPEC asks for 1e-6; the real agreement is 1e-12 or better, so use that as the guard
            assert max(float(r["rel_diff"]) for r in mine if int(r["iteration"]) <= 1000) < 1e-9, (game, variant)
    # and the two sides are not trivially equal because both are zero: exploitability falls from uniform play
    cfr = [r for r in rows if r["game"] == "leduc" and r["variant"] == "cfr"]
    assert float(cfr[0]["openspiel_chips"]) > 100 * float(cfr[-1]["openspiel_chips"])


def test_openspiel_exploitability_of_our_policies_equals_ours():
    rows = read_csv("crosscheck_br.csv")
    assert {r["game"] for r in rows} == {"kuhn", "leduc", "leduc_merged"}
    assert {r["policy"] for r in rows} >= {"uniform", "cfr@100", "cfr_plus@1000", "es_mccfr@1e5_seed0", "analytic_alpha0.2"}
    assert max(float(r["abs_diff"]) for r in rows) < 1e-9
    # 936 OpenSpiel infosets map onto our 288 when suits are merged
    assert {(r["our_infosets"], r["openspiel_infosets"]) for r in rows if r["game"] == "leduc_merged"} == {("288", "936")}


def test_es_mccfr_median_ratio_to_openspiel_is_in_0_67_to_1_5_for_five_seeds():
    import statistics
    rows = read_csv("crosscheck_es.csv")
    for game in ("kuhn", "leduc"):
        for t in (10_000, 100_000, 1_000_000):
            med = {}
            for engine in ("ours_fast", "openspiel_cpp"):
                v = [float(r["exploitability_mbb"]) for r in rows
                     if r["game"] == game and r["engine"] == engine and int(r["iteration"]) == t]
                assert len(v) == 5, (game, engine, t)
                med[engine] = statistics.median(v)
            assert 0.67 <= med["ours_fast"] / med["openspiel_cpp"] <= 1.5, (game, t)


def test_headline_n_is_the_last_crossing_of_the_threshold_in_the_every_iteration_curve():
    head = json.loads((RESULTS / "headline.json").read_text())
    e = {int(r["iteration"]): float(r["exploitability_mbb"]) for r in read_csv("headline_every_iteration.csv")}
    assert sorted(e) == list(range(1, 10_001))  # every iteration, no grid
    for x, key in ((1.0, "N_below_1.0_mbb"), (0.1, "N_below_0.1_mbb")):
        n = head[key]
        assert all(e[t] < x for t in range(n, 10_001))  # stays below from N on
        assert e[n - 1] >= x  # and N - 1 is not below
    assert head["e_at_1000_mbb"] == pytest.approx(0.257152, rel=1e-5)  # OpenSpiel CFR+ t = 1000 (SPEC 5.0)
    assert head["value_error_vs_published"] < 1e-3
    for t in head["openspiel_cfr_plus_at_N_1mbb"].values():
        assert t["rel_diff"] < 1e-9


def test_results_table_has_twelve_rows_and_matches_openspiel_for_full_tree_variants():
    rows = read_csv("results_table.csv")
    assert len(rows) == 12
    for r in rows:
        if r["algorithm"] != "es_mccfr":
            assert float(r["rel_diff"]) < 1e-9, r
        else:
            assert float(r["rel_diff"]) < 0.5, r  # Monte Carlo: different RNG streams, only the same ballpark
