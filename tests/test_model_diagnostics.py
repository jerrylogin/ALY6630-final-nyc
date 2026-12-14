"""Tests for src/model_diagnostics.py.

Run from final-nyc/:

    pytest tests/test_model_diagnostics.py -v
"""
import numpy as np
import pandas as pd

from src import model_diagnostics as md


def test_vif_flags_a_near_copy():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    frame = pd.DataFrame({"a": a, "a_copy": a + rng.normal(scale=0.01, size=500),
                          "b": rng.normal(size=500)})
    vif = md.vif_table(frame)
    assert vif["a"] > 100 and vif["a_copy"] > 100
    assert vif["b"] < 2


def test_original_feature_maps_transformed_names():
    columns = ["year_built", "building_age", "lot_area", "neighborhood", "quarter_of_year"]
    assert md.original_feature("neighborhood_UPPER EAST SIDE (59-79)", columns) == "neighborhood"
    assert md.original_feature("missingindicator_lot_area", columns) == "lot_area"
    assert md.original_feature("quarter_of_year_Q3", columns) == "quarter_of_year"
    assert md.original_feature("building_age", columns) == "building_age"


def test_bootstrap_rmse_diff_sign_and_interval():
    rng = np.random.default_rng(1)
    y = rng.normal(size=2_000)
    good = y + rng.normal(scale=0.1, size=2_000)
    bad = y + rng.normal(scale=0.5, size=2_000)
    out = md.bootstrap_rmse_diff(y, bad, good, n_boot=200)
    assert out["diff"] > 0
    assert out["ci"][0] > 0
    assert out["share_a_better"] == 0


def test_error_by_group_reports_n_and_bias():
    test = pd.DataFrame({"tenure": ["condo", "condo", "coop"], "log_price": [1.0, 2.0, 3.0]})
    preds = {"random_forest": pd.Series([1.0, 2.0, 2.0]), "xgboost": pd.Series([0.0, 2.0, 3.0])}
    rows = {r["tenure"]: r for r in md.error_by_group(test, preds, "tenure")}
    assert rows["condo"]["n"] == 2
    assert rows["coop"]["random_forest_bias"] == 1.0
    assert rows["coop"]["xgboost_rmse"] == 0.0


def test_construction_period_vif_reference_and_age():
    from src.model_diagnostics import construction_period_vif
    import pandas as pd
    frame = pd.DataFrame({"year_built": [1900, 1910, 1930, 1940, 1960, 1970, 1990, 1995, 2005, 2015, None],
                          "building_age": [120, 110, 90, 80, 60, 50, 30, 25, 15, 5, None]})
    result = construction_period_vif(frame)
    assert result["status"] == "computed"
    assert result["rows"] == 10
    assert result["reference_period"] == "pre-1920"
    assert len(result["age_and_period_vif"]) == 5
    assert result["age_and_period_vif"]["building_age"] > 1
    assert sum(result["period_counts"].values()) == 10
