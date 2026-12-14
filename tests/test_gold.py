"""Tests for src/gold.py and for the gold tables kept in data/gold/.

The first group builds gold tables from a small simulated sales table. The
second group checks the committed gold files the dashboard reads: columns,
keys, value ranges and agreement with the result files. Neither needs the
bronze or silver data.

Run from final-nyc/:

    pytest tests/test_gold.py -v
"""
import json

import numpy as np
import pandas as pd
import pytest

from src import gold, layers


@pytest.fixture(scope="module")
def sales():
    """600 simulated sales across three groups, two tenures and 2019-2025."""
    rng = np.random.default_rng(1)
    n = 600
    dates = pd.to_datetime("2019-01-01") + pd.to_timedelta(rng.integers(0, 7 * 365, n), unit="D")
    frame = pd.DataFrame({
        "sale_date": dates,
        "sale_price": rng.integers(300_000, 3_000_000, n).astype(float),
        "group": rng.choice(["zone", "comparison", "backup", "other"], n),
        "tenure": rng.choice(["condo", "coop"], n),
        "neighborhood": rng.choice(["A", "B", "C"], n),
        "low_price_flag": rng.random(n) < 0.05,
        "latitude": 40.75 + rng.normal(0, 0.01, n),
        "longitude": -73.98 + rng.normal(0, 0.01, n),
        "gross_square_feet": np.where(rng.random(n) < 0.9, 0.0, 800.0),
        "residential_units": np.where(rng.random(n) < 0.5, np.nan, 100.0),
        "year_built": 1960.0,
        "building_units": 100.0,
        "building_floors": np.where(rng.random(n) < 0.1, np.nan, 12.0),
        "lot_area": 5000.0,
    })
    frame.loc[0, "latitude"] = np.nan
    return frame


def test_price_quarterly_counts_match_the_study_sample(sales):
    table = gold.price_quarterly(sales)
    kept = sales[sales["group"].isin(gold.STUDY_GROUPS) & ~sales["low_price_flag"]]
    assert table["n"].sum() == len(kept)
    assert set(table["group"]) <= set(gold.STUDY_GROUPS)
    assert (table["q1"] <= table["median"]).all() and (table["median"] <= table["q3"]).all()
    assert not table.duplicated(["group", "tenure", "quarter"]).any()


def test_sales_points_keep_only_mapped_zone_and_comparison_sales(sales):
    points = gold.sales_points(sales)
    assert set(points["group"]) <= {"zone", "comparison"}
    assert points[["latitude", "longitude"]].notna().all().all()
    expected = sales[sales["group"].isin(["zone", "comparison"]) & ~sales["low_price_flag"]
                     & sales["latitude"].notna()]
    assert len(points) == len(expected)


def test_missingness_counts_zero_floor_area_as_missing(sales):
    table = gold.missingness(sales)
    area = table[table["field"] == "gross_square_feet"]
    assert (area["share_missing"] > 0.8).all()
    assert table["share_missing"].between(0, 1).all()


def test_did_2x2_has_four_cells_that_add_up_to_the_policy_sample(sales):
    table = gold.did_2x2(sales)
    assert len(table) == 4
    assert set(zip(table["group"], table["period"])) == {
        (g, t) for g in ("zone", "comparison") for t in ("before", "after")}
    kept = sales[sales["group"].isin(["zone", "comparison"]) & ~sales["low_price_flag"]]
    assert table["n"].sum() == len(kept)


def test_assumption_checks_fill_missing_intervals_from_the_standard_error():
    est = {"pct": -4.0, "ci_pct": [-8.0, 0.5], "p": 0.07, "clusters": 31}
    policy = {"diagnostics": {
        "no_spillover": {"near_vs_far_comparison": est, "donuts": {}},
        "no_anticipation": {"alternative_starts": {}},
        "composition": {"top_quintile": {"coef_points": -3.0, "se_points": 1.0, "p": 0.02}}},
        "repeat_sales": {"coef": -0.04, "se": 0.02, "p": 0.05, "pct": -3.9}}
    table = gold.assumption_checks(policy).set_index("assumption")
    assert table.loc["Stable composition", "ci_low"] == pytest.approx(-4.96)
    repeat = table.loc["Other design"]
    assert repeat["ci_low"] < repeat["estimate"] < repeat["ci_high"]


def test_ledger_keeps_the_headline_first():
    est = {"pct": -4.0, "ci_pct": [-8.0, 0.5], "p": 0.07, "clusters": 31}
    policy = {"diff_in_diff": est, "robustness": {"drop_2020": est}, "supplementary": {},
              "diagnostics": {"parallel_trends": {}}}
    table = gold.did_ledger(policy)
    assert table.loc[0, "role"] == "headline"
    assert list(table["specification"]) == ["Baseline: official polygon", "Drop 2020"]


# ---- committed gold files ---------------------------------------------------

GOLD = layers.GOLD_DIR
EXPECTED_COLUMNS = {
    "price_quarterly.csv": ["group", "tenure", "quarter", "median", "q1", "q3", "n", "quarter_start"],
    "did_2x2.csv": ["group", "period", "mean_log_price", "n", "geometric_mean_price"],
    "assumption_checks.csv": ["assumption", "check", "estimate", "unit", "ci_low", "ci_high", "p", "clusters"],
    "did_ledger.csv": ["specification", "role", "estimate_pct", "ci_low_pct", "ci_high_pct", "p", "clusters"],
    "placebos.csv": ["placebo_start", "estimate_pct", "ci_low_pct", "ci_high_pct", "p"],
    "event_study.csv": ["quarter", "coef_pct", "ci_low_pct", "ci_high_pct"],
    "assumptions.csv": ["assumption", "verdict"],
    "model_metrics.csv": ["model", "selected", "cv_rmse_mean", "rmse_2024", "mae_2024", "r2_2024"],
    "feature_importance.csv": ["feature", "permutation_rmse_increase", "permutation_std", "mean_abs_shap"],
    "cleaning_steps.csv": ["step", "rows_in", "rows_out", "removed"],
    "missingness.csv": ["group", "tenure", "field", "share_missing"],
    "complaints_311.csv": ["quarter", "coef_pct", "ci_low_pct", "ci_high_pct"],
}
VERDICTS = {"warning", "inconclusive", "no clear evidence of a violation"}


@pytest.mark.parametrize("name", sorted(EXPECTED_COLUMNS))
def test_gold_table_has_expected_columns(name):
    table = pd.read_csv(GOLD / name)
    assert list(table.columns) == EXPECTED_COLUMNS[name]
    assert len(table) > 0


def test_gold_keys_are_unique_and_values_in_range():
    prices = pd.read_csv(GOLD / "price_quarterly.csv")
    assert not prices.duplicated(["group", "tenure", "quarter"]).any()
    assert (prices["n"] > 0).all() and (prices["q1"] <= prices["q3"]).all()
    assert pd.read_csv(GOLD / "missingness.csv")["share_missing"].between(0, 1).all()
    assert set(pd.read_csv(GOLD / "assumptions.csv")["verdict"]) <= VERDICTS
    ledger = pd.read_csv(GOLD / "did_ledger.csv")
    assert (ledger["ci_low_pct"] <= ledger["estimate_pct"]).all()
    assert (ledger["estimate_pct"] <= ledger["ci_high_pct"]).all()
    cells = pd.read_csv(GOLD / "did_2x2.csv")
    assert len(cells) == 4 and (cells["n"] > 0).all()
    checks = pd.read_csv(GOLD / "assumption_checks.csv")
    assert (checks["ci_low"] <= checks["estimate"]).all() and (checks["estimate"] <= checks["ci_high"]).all()
    steps = pd.read_csv(GOLD / "cleaning_steps.csv")
    assert (steps["rows_in"] - steps["rows_out"] == steps["removed"]).all()


def test_gold_agrees_with_result_files():
    with open(layers.PROJECT_DIR / "reports" / "policy_results.json") as handle:
        policy = json.load(handle)
    ledger = pd.read_csv(GOLD / "did_ledger.csv")
    headline = ledger[ledger["role"] == "headline"].iloc[0]
    assert headline["estimate_pct"] == pytest.approx(policy["diff_in_diff"]["pct"], abs=1e-3)
    cells = pd.read_csv(GOLD / "did_2x2.csv")
    assert cells["n"].sum() == policy["diff_in_diff"]["n"]
    points = pd.read_parquet(GOLD / "sales_points.parquet")
    assert len(points) == policy["diff_in_diff"]["n"]
    assert set(points["group"]) == {"zone", "comparison"}


def test_zone_polygon_is_valid_geojson():
    with open(GOLD / "zone_polygon.geojson") as handle:
        shape = json.load(handle)
    assert shape["type"] in {"FeatureCollection", "Feature", "Polygon", "MultiPolygon"}
