"""Tests for src/cleaning_effects.py and the impute option in src/model.py.

Run from final-nyc/:

    pytest tests/test_cleaning_effects.py -v
"""
import numpy as np
import pandas as pd

from src import cleaning_effects as ce, features, model


def test_field_summary_counts_missing_and_nonpositive():
    frame = pd.DataFrame({"lot_area": [0.0, -5.0, 100.0, np.nan]})
    row = ce.field_summary(frame, ["lot_area"])[0]
    assert row["rows"] == 4
    assert row["missing_share"] == 0.25
    assert row["zero_or_negative"] == 2
    assert row["max"] == 100.0


def test_missing_patterns_compare_prices_with_and_without_a_field():
    frame = pd.DataFrame({"tenure": ["condo", "coop", "coop"],
                          "lot_area": [10.0, np.nan, np.nan],
                          "log_price": [15.0, 13.0, 14.0]})
    out = ce.missing_patterns(frame, ["lot_area"])
    assert out["share_by_tenure"]["coop"]["lot_area"] == 1.0
    gap = out["log_price_gap"]["lot_area"]
    assert gap["missing_n"] == 2
    assert gap["mean_log_price_missing"] == 13.5


def test_pipeline_without_imputation_lets_trees_see_missing_values():
    rng = np.random.default_rng(0)
    n = 80
    frame = pd.DataFrame({c: rng.normal(size=n) for c in features.NUMERIC_FEATURES})
    frame.loc[:9, "lot_area"] = np.nan
    for c in features.CATEGORICAL_FEATURES:
        frame[c] = rng.choice(["a", "b"], size=n)
    frame[features.TARGET] = rng.normal(size=n)
    pipe = model.make_pipeline("xgboost", impute=False).set_params(model__n_estimators=5)
    pipe.fit(*model._xy(frame))
    prepped = pipe.named_steps["prep"].transform(model._xy(frame)[0])
    assert np.isnan(prepped).any()
    names = pipe.named_steps["prep"].get_feature_names_out()
    assert not any(name.startswith("missingindicator") for name in names)
