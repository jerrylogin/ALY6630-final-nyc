"""
NYC congestion pricing and Manhattan sale prices - MapPLUTO timing check.

MapPLUTO was pulled once (2026-11-02) and joined to sales from 2019 on.
Lot area, floors and building units therefore describe each building as
it is in that snapshot, not as it was on the sale date; a building that was
extended, converted or rebuilt after a sale carries its later attributes.
Year built is also filled from MapPLUTO when the sales file has none.

This module measures how much the price model and the policy estimates
depend on those fields, by repeating them with sale-time fields only:
    1. feature_sources  - each numeric feature, its source and coverage
    2. sale_time_sales  - year built (and age) from the sales file only
    3. models           - same CV protocol and grids, sale-time features
    4. policy estimates - baseline DiD with sale-time age bands, and the
                          residual DiD from the sale-time model

Functions:
    sale_time_sales  - drop MapPLUTO-filled year built
    feature_sources  - source, timing and coverage of each numeric feature
    fit_models       - tune, refit and test every model on one feature set
    run_leakage      - everything above; writes reports/leakage_results.json

Run from final-nyc/ (after python -m src.model and python -m src.event_study):
    python -m src.leakage

Author: Jerry Sun
Course: ALY6630
Date: 2026-12-13
"""

# Standard library imports
import json
import sys

# Third-party imports
import pandas as pd

# Local imports
from src import event_study, features, model, zone


RESULTS_PATH = model.REPORTS_DIR / "leakage_results.json"

SOURCES = {
    "year_built": ("sales file; MapPLUTO when missing", "sale time, or current for filled rows"),
    "building_age": ("sale year minus year built", "as year built"),
    "residential_units": ("sales file", "sale time"),
    "building_units": ("MapPLUTO", "current snapshot"),
    "building_floors": ("MapPLUTO", "current snapshot"),
    "lot_area": ("MapPLUTO", "current snapshot"),
    "quarter_index": ("sale date", "sale time"),
    "covid_2020": ("sale date", "sale time"),
}


def sale_time_sales(sales):
    """Sales with year built (and building age) from the sales file only."""
    sales = sales.copy()
    from_pluto = sales["year_built_source"] == "pluto"
    sales.loc[from_pluto, "year_built"] = float("nan")
    sales["building_age"] = (sales["year"] - sales["year_built"]).where(sales["year_built"].notna())
    return sales


def feature_sources(frame):
    """One row per numeric feature: source, timing, and share non-missing."""
    rows = []
    for column in features.NUMERIC_FEATURES:
        source, timing = SOURCES[column]
        rows.append({"feature": column, "source": source, "timing": timing,
                     "non_missing": float(frame[column].notna().mean())})
    return rows


def fit_models(frame, numeric):
    """Same protocol as model.run_models: tune on 2019-2023, test on 2024."""
    train = frame[frame["year"] <= model.TRAIN_LAST_YEAR]
    test = frame[frame["year"] == model.TEST_YEAR]
    results = {}
    for name in model.GRIDS:
        tuned = model.tune(train, name, numeric=numeric)
        pipe = model.make_pipeline(name, numeric).set_params(**tuned[0]["params"])
        pipe.fit(*model._xy(train, numeric))
        x_test, y_test = model._xy(test, numeric)
        results[name] = {"cv_rmse_mean": tuned[0]["rmse_mean"], "best_params": tuned[0]["params"],
                         "test_2024": model.evaluate(y_test, pipe.predict(x_test))}
        print(name, results[name]["test_2024"], flush=True)
    results["best_model"] = min(model.GRIDS, key=lambda n: results[n]["cv_rmse_mean"])
    return results


def run_leakage(zoned_path=zone.ZONED_PATH, results_path=RESULTS_PATH):
    """Compare the full feature set with sale-time features; write results."""
    sales = features.add_features(pd.read_parquet(zoned_path))
    frame = model.model_sample(sales)
    sale_time = sale_time_sales(sales)

    results = {
        "pluto_snapshot_pulled": "2026-11-02",
        "year_built_source": sales["year_built_source"].value_counts().to_dict(),
        "year_built_from_pluto_by_group": (
            sales.groupby("group")["year_built_source"]
            .apply(lambda s: float((s == "pluto").mean())).to_dict()),
        "feature_sources": feature_sources(frame),
    }

    # Full features: read the model and policy results already written.
    full_models = json.loads(model.RESULTS_PATH.read_text())
    policy = json.loads(event_study.RESULTS_PATH.read_text())
    results["full"] = {
        "features": features.NUMERIC_FEATURES,
        "models": {name: {"cv_rmse_mean": full_models[name]["cv"][0]["rmse_mean"],
                          "test_2024": full_models[name]["test_2024"]} for name in model.GRIDS},
        "best_model": full_models["best_model"],
        "did_baseline": policy["diff_in_diff"],
        "did_residual": policy["supplementary"]["did_residual"],
    }

    # Sale-time features only.
    numeric = features.SALE_TIME_FEATURES
    sale_models = fit_models(model.model_sample(sale_time), numeric)
    best = sale_models["best_model"]
    policy_frame = event_study.policy_sample(sale_time)
    policy_frame = event_study.cross_fitted_residuals(policy_frame, best,
                                                      sale_models[best]["best_params"], numeric)
    results["sale_time"] = {
        "features": numeric,
        "models": sale_models,
        "best_model": best,
        "did_baseline": event_study.diff_in_diff(policy_frame),
        "did_residual": event_study.diff_in_diff(policy_frame, outcome="residual"),
    }

    results_path.write_text(json.dumps(results, indent=2, default=str))
    return results


if __name__ == "__main__":
    out = run_leakage()
    for spec in ("full", "sale_time"):
        print(spec, "baseline DiD", round(out[spec]["did_baseline"]["pct"], 2),
              "residual DiD", round(out[spec]["did_residual"]["pct"], 2))
    sys.exit(0)
