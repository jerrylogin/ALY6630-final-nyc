"""Tests for src/leakage.py and the numeric-feature option in src/model.py.

Run from final-nyc/:

    pytest tests/test_leakage.py -v
"""
import numpy as np
import pandas as pd

from src import features, leakage, model


def test_sale_time_features_leave_out_pluto_fields():
    assert set(features.PLUTO_FEATURES).isdisjoint(features.SALE_TIME_FEATURES)
    assert set(features.PLUTO_FEATURES) | set(features.SALE_TIME_FEATURES) == set(features.NUMERIC_FEATURES)


def test_sale_time_sales_drop_pluto_filled_year_built():
    sales = pd.DataFrame({"year": [2024, 2024, 2024], "year_built": [1990.0, 2007.0, np.nan],
                          "year_built_source": ["sales", "pluto", "missing"]})
    out = leakage.sale_time_sales(sales)
    assert out["year_built"].tolist()[0] == 1990
    assert out["year_built"].isna().tolist() == [False, True, True]
    assert out["building_age"].tolist()[0] == 34


def test_pipeline_uses_only_the_numeric_features_given():
    rng = np.random.default_rng(0)
    n = 60
    frame = pd.DataFrame({c: rng.normal(size=n) for c in features.NUMERIC_FEATURES})
    for c in features.CATEGORICAL_FEATURES:
        frame[c] = rng.choice(["a", "b"], size=n)
    frame[features.TARGET] = rng.normal(size=n)
    numeric = features.SALE_TIME_FEATURES
    pipe = model.make_pipeline("linear", numeric).fit(*model._xy(frame, numeric))
    names = set(pipe.named_steps["prep"].get_feature_names_out())
    assert not any(f in names for f in features.PLUTO_FEATURES)
