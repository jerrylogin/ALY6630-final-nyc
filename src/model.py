"""
NYC congestion pricing and Manhattan sale prices - price model.

The machine learning deliverable: predict log sale price from building
and location attributes, then hand the best model to event_study.py,
which reads the 2025 residuals as the policy signal.

Protocol (PLAN.md, "Modeling" step 1):
    1. Sample: zone and comparison sales (backup areas are only used in
       the robustness check), low-price flags dropped.
    2. Expanding-window CV inside 2019-2023, RMSE per fold:
           train 2019-2020 -> validate 2021
           train 2019-2021 -> validate 2022
           train 2019-2022 -> validate 2023
       Each model gets the same small grid.
    3. Refit the best setting of each model on 2019-2023, test on 2024.
       Report RMSE, MAE and R^2 on log price.
    4. SHAP summary plot for the best model.

Functions:
    make_pipeline   - preprocessing + one regressor
    rolling_cv      - RMSE per fold for one setting
    tune            - rolling_cv over a model's grid
    evaluate        - RMSE, MAE, R^2
    model_sample    - rows the price model is trained and scored on
    run_models      - tune, refit, test, SHAP; returns the best fitted pipeline

Run from final_nyc/:
    python -m src.model

Author: Jerry Sun
Course: ALY6630
Date: 2026-11-02
"""

# Standard library imports
import json
import sys
from pathlib import Path

# Third-party imports
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

# Local imports
from src import features, zone


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_PATH = REPORTS_DIR / "model_results.json"

RANDOM_STATE = 42
CV_FOLDS = [(2020, 2021), (2021, 2022), (2022, 2023)]  # (last train year, validation year)
TRAIN_LAST_YEAR = 2023
TEST_YEAR = 2024
MODEL_GROUPS = ("zone", "comparison")

# Linear regression with a very small ridge penalty so the one-hot
# neighborhood and building-class columns stay numerically stable.
GRIDS = {
    "linear": [{"model__alpha": a} for a in (0.1, 1.0, 10.0)],
    "random_forest": [
        {"model__n_estimators": 300, "model__min_samples_leaf": leaf, "model__max_features": 0.5}
        for leaf in (2, 5, 10)
    ],
    "xgboost": [
        {"model__n_estimators": 600, "model__learning_rate": 0.05, "model__max_depth": depth}
        for depth in (4, 6, 8)
    ],
}


def make_pipeline(name, numeric=None, impute=True):
    """Preprocessing plus one regressor; everything is fitted on training rows only.

    numeric: numeric feature list (default features.NUMERIC_FEATURES).
    impute:  True fills missing numbers with the training median and adds a
             missing-indicator column; False leaves them missing for the
             tree models, which route missing values in each split.
    """
    numeric_features = features.NUMERIC_FEATURES if numeric is None else numeric
    if impute:
        numeric_steps = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                                  ("scale", StandardScaler())])
    else:
        numeric_steps = Pipeline([("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                     min_frequency=20, sparse_output=False))])
    preprocess = ColumnTransformer([("num", numeric_steps, numeric_features),
                                    ("cat", categorical, features.CATEGORICAL_FEATURES)],
                                   verbose_feature_names_out=False)
    models = {
        "linear": Ridge(),
        "random_forest": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        "xgboost": XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, subsample=0.8,
                                colsample_bytree=0.8, tree_method="hist"),
    }
    return Pipeline([("prep", preprocess), ("model", models[name])])


def _xy(frame, numeric=None):
    numeric_features = features.NUMERIC_FEATURES if numeric is None else numeric
    columns = numeric_features + features.CATEGORICAL_FEATURES
    x = frame[columns].copy()
    for column in features.CATEGORICAL_FEATURES:
        x[column] = x[column].astype("object").where(x[column].notna(), np.nan)
    return x, frame[features.TARGET]


def evaluate(y_true, y_pred):
    """RMSE, MAE and R^2 on log price."""
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred))}


def rolling_cv(frame, name, params, folds=CV_FOLDS, numeric=None):
    """RMSE on each validation year for one model setting."""
    scores = []
    for last_train, valid_year in folds:
        train = frame[frame["year"] <= last_train]
        valid = frame[frame["year"] == valid_year]
        pipe = make_pipeline(name, numeric).set_params(**params)
        pipe.fit(*_xy(train, numeric))
        x_valid, y_valid = _xy(valid, numeric)
        scores.append(evaluate(y_valid, pipe.predict(x_valid))["rmse"])
    return scores


def tune(frame, name, grid=None, numeric=None):
    """Run rolling_cv for every setting; return them sorted best first."""
    results = []
    for params in grid or GRIDS[name]:
        scores = rolling_cv(frame, name, params, numeric=numeric)
        results.append({"params": params, "rmse_mean": float(np.mean(scores)),
                        "rmse_std": float(np.std(scores)), "fold_rmse": scores})
    return sorted(results, key=lambda r: r["rmse_mean"])


def model_sample(sales, groups=MODEL_GROUPS):
    """Zone and comparison sales without a low-price flag."""
    keep = sales["group"].isin(groups) & ~sales["low_price_flag"]
    return sales[keep].reset_index(drop=True)


def shap_summary(pipe, frame, path, max_rows=5_000):
    """Save a SHAP beeswarm plot for a fitted tree pipeline."""
    import matplotlib.pyplot as plt
    import shap

    x, _ = _xy(frame.sample(min(max_rows, len(frame)), random_state=RANDOM_STATE))
    x_prepped = pipe.named_steps["prep"].transform(x)
    names = pipe.named_steps["prep"].get_feature_names_out()
    values = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(x_prepped)
    shap.summary_plot(values, pd.DataFrame(x_prepped, columns=names), show=False, max_display=15)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def run_models(zoned_path=zone.ZONED_PATH, results_path=RESULTS_PATH):
    """
    Tune, refit on 2019-2023, test on 2024, and plot SHAP for the best model.

    Returns
    -------
    tuple (str, Pipeline, dict)
        Best model name, that pipeline refit on 2019-2023, and all results.
    """
    sales = features.add_features(pd.read_parquet(zoned_path))
    frame = model_sample(sales)
    train = frame[frame["year"] <= TRAIN_LAST_YEAR]
    test = frame[frame["year"] == TEST_YEAR]

    results, fitted = {"rows": {"train": len(train), "test": len(test)}}, {}
    for name in GRIDS:
        tuned = tune(train, name)
        pipe = make_pipeline(name).set_params(**tuned[0]["params"])
        pipe.fit(*_xy(train))
        x_test, y_test = _xy(test)
        results[name] = {"cv": tuned, "best_params": tuned[0]["params"],
                         "test_2024": evaluate(y_test, pipe.predict(x_test))}
        fitted[name] = pipe
        print(name, results[name]["test_2024"], flush=True)

    # Chosen on CV, not on 2024, so the test year stays a clean check.
    best = min(GRIDS, key=lambda n: results[n]["cv"][0]["rmse_mean"])
    results["best_model"] = best
    if best != "linear":
        shap_summary(fitted[best], test, FIGURES_DIR / "shap_summary.png")

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2, default=str))
    return best, fitted[best], results


if __name__ == "__main__":
    best_name, _, model_results = run_models()
    print("best:", best_name)
    sys.exit(0)
