"""
NYC congestion pricing and Manhattan sale prices - price model diagnostics.

Checks on the three price models from src/model.py, all on the same
training years (2019-2023) and 2024 holdout:
    1. multicollinearity  - VIF of the numeric features, with and without
                            year built (building age = sale year - year built)
    2. linear diagnostics - residuals vs fitted, Q-Q, Breusch-Pagan test,
                            leverage and Cook's distance (OLS on the same
                            design matrix as the ridge model), and the
                            2021 CV fold that the linear model fails on
    3. RF vs XGBoost      - paired bootstrap of the holdout RMSE difference,
                            actual vs predicted, residuals, and errors by
                            tenure, study group and neighborhood
    4. importance         - permutation importance on the holdout and mean
                            |SHAP| per original feature, side by side

Functions:
    vif_table            - VIF for a numeric frame
    original_feature     - map a transformed column name to its source column
    fit_best             - refit one model with its CV-selected setting
    linear_diagnostics   - residual, heteroscedasticity and influence checks
    bootstrap_rmse_diff  - paired bootstrap of RMSE(a) - RMSE(b)
    error_by_group       - RMSE, bias and n per group
    importance_table     - permutation importance and mean |SHAP| per feature
    run_diagnostics      - everything; writes reports/model_diagnostics.json

Run from final-nyc/ (after python -m src.model):
    python -m src.model_diagnostics

Author: Jerry Sun
Course: ALY6630
Date: 2026-12-13
"""

# Standard library imports
import json
import sys

# Third-party imports
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.inspection import permutation_importance
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor

# Local imports
from src import features, model, zone


RESULTS_PATH = model.REPORTS_DIR / "model_diagnostics.json"
FIGURE_DIR = model.FIGURES_DIR / "models"
N_BOOT = 1_000
PERMUTATION_REPEATS = 5
SHAP_ROWS = 3_000
MIN_GROUP_SALES = 200  # neighborhoods with fewer holdout sales are pooled
TREE_MODELS = ("random_forest", "xgboost")
LABELS = {"linear": "Linear (ridge)", "random_forest": "Random forest", "xgboost": "XGBoost"}


# ---------------------------------------------------------------------------
# 1. Multicollinearity
# ---------------------------------------------------------------------------
def vif_table(frame):
    """VIF for each column of a numeric frame (complete rows, constant added)."""
    x = sm.add_constant(frame.dropna().astype(float))
    return {column: float(variance_inflation_factor(x.values, i))
            for i, column in enumerate(x.columns) if column != "const"}


def construction_period_vif(train):
    """Age versus the same five construction periods used in report EDA.

    Use complete age/year rows in the training sample, omit one reference
    period to avoid the dummy-variable trap, and remove raw year built.
    Individual dummy VIFs depend on the reference; age VIF tests the whole
    period block. Compare age-only VIF (1) with age plus period indicators.
    """
    rows = train[["building_age", "year_built"]].dropna()
    era = pd.cut(rows["year_built"], [0, 1919, 1945, 1979, 1999, 2030],
                 labels=["pre-1920", "1920–45", "1946–79", "1980–99", "2000+"])
    rows = rows.loc[era.notna()]
    era = era.loc[rows.index].cat.remove_unused_categories()
    counts = era.value_counts(sort=False)
    if len(counts) < 2 or rows["building_age"].nunique() < 2:
        return {"rows": len(rows), "status": "insufficient variation"}
    indicators = pd.get_dummies(era, prefix="period", drop_first=True, dtype=float)
    design = pd.concat([rows[["building_age"]], indicators], axis=1)
    values = vif_table(design)
    return {"rows": len(rows), "status": "computed", "reference_period": str(counts.index[0]),
            "period_counts": {str(k): int(v) for k, v in counts.items()},
            "age_only_vif": 1.0, "age_and_period_vif": {
                k: (v if np.isfinite(v) else None) for k, v in values.items()}}


def multicollinearity(train):
    """VIF with every varying numeric feature, then without year built."""
    numeric = [c for c in features.NUMERIC_FEATURES if train[c].nunique() > 1]
    without_year = [c for c in numeric if c != "year_built"]
    return {"constant_features": [c for c in features.NUMERIC_FEATURES if c not in numeric],
            "rows": int(train[numeric].dropna().shape[0]),
            "all_numeric": vif_table(train[numeric]),
            "without_year_built": vif_table(train[without_year]),
            "corr_age_year_built": float(train["building_age"].corr(train["year_built"])),
            "construction_period": construction_period_vif(train)}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def original_feature(name, columns):
    """'neighborhood_CHELSEA' -> 'neighborhood'; 'missingindicator_lot_area' -> 'lot_area'."""
    name = name.removeprefix("missingindicator_")
    matches = [c for c in columns if name == c or name.startswith(c + "_")]
    return max(matches, key=len) if matches else name


def fit_best(name, train, results):
    """Refit one model on the training years with its CV-selected setting."""
    pipe = model.make_pipeline(name).set_params(**results[name]["best_params"])
    return pipe.fit(*model._xy(train))


def rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors))))


# ---------------------------------------------------------------------------
# 2. Linear model diagnostics
# ---------------------------------------------------------------------------
def linear_diagnostics(pipe, train, path):
    """
    OLS on the ridge model's design matrix (ridge with alpha = 10 on 55,000
    rows is practically OLS): Breusch-Pagan on fitted values, leverage and
    Cook's distance, and a four-panel residual chart.
    """
    x_train, y_train = model._xy(train)
    design = sm.add_constant(pipe.named_steps["prep"].transform(x_train), has_constant="add")
    ols = sm.OLS(y_train.to_numpy(), design).fit()
    fitted, resid = ols.fittedvalues, ols.resid

    bp_lm, bp_p, _, _ = het_breuschpagan(resid, sm.add_constant(fitted))
    influence = OLSInfluence(ols)
    leverage = influence.hat_matrix_diag
    cooks = influence.cooks_distance[0]
    n, k = design.shape[0], int(ols.df_model) + 1
    cook_cut = 4 / n
    top = np.argsort(cooks)[::-1][:10]
    top_rows = train.iloc[top][["address", "neighborhood", "tenure", "sale_price",
                                "lot_area", "building_units"]].copy()
    top_rows["cooks_d"] = cooks[top]
    top_rows["residual"] = resid[top]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].hexbin(fitted, resid, gridsize=60, bins="log", cmap="Greys")
    axes[0, 0].axhline(0, color="tab:red", lw=1)
    axes[0, 0].set(title="Residuals vs fitted", xlabel="Fitted log price", ylabel="Residual")
    stats.probplot(resid, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title("Normal Q-Q of residuals")
    axes[1, 0].hexbin(fitted, np.sqrt(np.abs(resid / resid.std())), gridsize=60, bins="log", cmap="Greys")
    axes[1, 0].set(title="Scale-location", xlabel="Fitted log price", ylabel="sqrt(|standardized residual|)")
    axes[1, 1].scatter(leverage, resid / resid.std(), s=4, alpha=0.3, color="0.3")
    flagged = cooks > cook_cut
    axes[1, 1].scatter(leverage[flagged], (resid / resid.std())[flagged], s=4, color="tab:red",
                       label=f"Cook's D > 4/n ({flagged.sum():,} sales)")
    axes[1, 1].set(title="Leverage vs standardized residual", xlabel="Leverage", ylabel="Std. residual")
    axes[1, 1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Linear model diagnostics, training sales 2019-2023")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)

    return {"rows": int(n), "parameters": k, "r2_train": float(ols.rsquared),
            "breusch_pagan": {"lm": float(bp_lm), "p": float(bp_p)},
            "residual_skew": float(stats.skew(resid)), "residual_kurtosis": float(stats.kurtosis(resid)),
            "share_abs_std_resid_over_3": float(np.mean(np.abs(resid / resid.std()) > 3)),
            "cooks_cutoff": cook_cut, "cooks_over_cutoff": int(flagged.sum()),
            "max_cooks": float(cooks.max()), "max_leverage": float(leverage.max()),
            "top_influential": top_rows.astype(object).where(top_rows.notna(), None).to_dict("records")}


def linear_fold_2021(frame, results):
    """Why the linear model fails on the 2021 CV fold: values outside the training range."""
    train = frame[frame["year"] <= 2020]
    valid = frame[frame["year"] == 2021]
    pipe = fit_best("linear", train, results)
    x_valid, y_valid = model._xy(valid)
    errors = pipe.predict(x_valid) - y_valid
    outside = (valid["lot_area"] > train["lot_area"].max()) | (valid["building_units"] > train["building_units"].max())
    return {"rmse_all": rmse(errors), "sales_outside_training_range": int(outside.sum()),
            "rmse_outside": rmse(errors[outside]) if outside.any() else None,
            "rmse_inside": rmse(errors[~outside]),
            "train_max_lot_area": float(train["lot_area"].max()),
            "valid_max_lot_area": float(valid["lot_area"].max())}


# ---------------------------------------------------------------------------
# 3. Random forest vs XGBoost
# ---------------------------------------------------------------------------
def bootstrap_rmse_diff(y, pred_a, pred_b, n_boot=N_BOOT, seed=model.RANDOM_STATE):
    """Paired bootstrap of RMSE(a) - RMSE(b): same resampled rows for both."""
    rng = np.random.default_rng(seed)
    y, pred_a, pred_b = map(np.asarray, (y, pred_a, pred_b))
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        rows = rng.integers(0, len(y), len(y))
        diffs[i] = rmse(pred_a[rows] - y[rows]) - rmse(pred_b[rows] - y[rows])
    return {"diff": rmse(pred_a - y) - rmse(pred_b - y),
            "ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "share_a_better": float(np.mean(diffs < 0))}


def error_by_group(test, predictions, by):
    """RMSE, mean residual (bias) and n per group for each model."""
    rows = []
    for value, part in test.groupby(by, observed=True):
        row = {by: value, "n": int(len(part))}
        for name, pred in predictions.items():
            resid = part[features.TARGET] - pred[part.index]
            row[f"{name}_rmse"] = rmse(resid)
            row[f"{name}_bias"] = float(resid.mean())
        rows.append(row)
    return rows


def plot_rf_vs_xgb(test, predictions, path):
    """Actual vs predicted and residual vs predicted for both tree models."""
    y = test[features.TARGET]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex="col")
    lo, hi = np.percentile(y, [0.5, 99.5])
    for col, name in enumerate(TREE_MODELS):
        pred = predictions[name]
        axes[0, col].hexbin(pred, y, gridsize=60, bins="log", cmap="Greys", extent=(lo, hi, lo, hi))
        axes[0, col].plot([lo, hi], [lo, hi], color="tab:red", lw=1)
        axes[0, col].set(title=f"{LABELS[name]}: actual vs predicted (2024)", ylabel="Actual log price")
        axes[1, col].hexbin(pred, y - pred, gridsize=60, bins="log", cmap="Greys", extent=(lo, hi, -3, 3))
        axes[1, col].axhline(0, color="tab:red", lw=1)
        axes[1, col].set(title=f"{LABELS[name]}: residual vs predicted", xlabel="Predicted log price",
                         ylabel="Residual")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_error_by_group(rows, by, path, title):
    """Holdout RMSE per group for both tree models, with n in the labels."""
    table = pd.DataFrame(rows).sort_values("n", ascending=True)
    labels = [f"{v} (n={n:,})" for v, n in zip(table[by], table["n"])]
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(table) + 1.5))
    ax.barh(y - 0.2, table["random_forest_rmse"], height=0.4, label="Random forest", color="0.6")
    ax.barh(y + 0.2, table["xgboost_rmse"], height=0.4, label="XGBoost", color="tab:blue")
    ax.set_yticks(y, labels)
    ax.set(xlabel="Holdout RMSE (log price)", title=title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Importance
# ---------------------------------------------------------------------------
def shap_by_feature(pipe, test, max_rows=SHAP_ROWS):
    """Mean |SHAP| per original feature (one-hot and indicator columns summed)."""
    import shap

    x, _ = model._xy(test.sample(min(max_rows, len(test)), random_state=model.RANDOM_STATE))
    x_prepped = pipe.named_steps["prep"].transform(x)
    names = pipe.named_steps["prep"].get_feature_names_out()
    values = shap.TreeExplainer(pipe.named_steps["model"]).shap_values(x_prepped)
    columns = features.NUMERIC_FEATURES + features.CATEGORICAL_FEATURES
    per_row = pd.DataFrame(values, columns=names).T.groupby(
        lambda n: original_feature(n, columns)).sum().T
    return per_row.abs().mean().to_dict()


def importance_table(pipe, test):
    """Permutation importance (RMSE increase on the 2024 holdout) and mean |SHAP|."""
    x_test, y_test = model._xy(test)
    perm = permutation_importance(pipe, x_test, y_test, scoring="neg_root_mean_squared_error",
                                  n_repeats=PERMUTATION_REPEATS, random_state=model.RANDOM_STATE,
                                  n_jobs=1)
    shap_values = shap_by_feature(pipe, test)
    rows = [{"feature": column, "permutation_rmse_increase": float(perm.importances_mean[i]),
             "permutation_std": float(perm.importances_std[i]),
             "mean_abs_shap": float(shap_values.get(column, 0.0))}
            for i, column in enumerate(x_test.columns)]
    return sorted(rows, key=lambda r: -r["permutation_rmse_increase"])


def plot_importance(rows, path):
    """Permutation importance (with spread over repeats) next to mean |SHAP|."""
    table = pd.DataFrame(rows).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    axes[0].barh(table["feature"], table["permutation_rmse_increase"],
                 xerr=table["permutation_std"], color="tab:blue")
    axes[0].set(title="Permutation importance (2024 holdout)", xlabel="RMSE increase when shuffled")
    axes[1].barh(table["feature"], table["mean_abs_shap"], color="0.5")
    axes[1].set(title="Mean |SHAP| (3,000 holdout sales)", xlabel="Mean |SHAP| (log price)")
    fig.suptitle("XGBoost feature importance by original feature")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
def run_diagnostics(zoned_path=zone.ZONED_PATH, results_path=RESULTS_PATH):
    """All four checks; writes the JSON and the charts in reports/figures/models/."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sales = features.add_features(pd.read_parquet(zoned_path))
    frame = model.model_sample(sales)
    train = frame[frame["year"] <= model.TRAIN_LAST_YEAR]
    test = frame[frame["year"] == model.TEST_YEAR]
    results = json.loads(model.RESULTS_PATH.read_text())

    out = {"rows": {"train": int(len(train)), "test": int(len(test))},
           "multicollinearity": multicollinearity(train)}

    fitted = {name: fit_best(name, train, results) for name in model.GRIDS}
    out["linear"] = linear_diagnostics(fitted["linear"], train, FIGURE_DIR / "linear_diagnostics.png")
    out["linear"]["fold_2021"] = linear_fold_2021(frame, results)
    print("linear diagnostics done", flush=True)

    x_test, y_test = model._xy(test)
    predictions = {name: pd.Series(fitted[name].predict(x_test), index=test.index) for name in model.GRIDS}
    test = test.assign(size_band=pd.cut(test["building_units"], [0, 49, 199, np.inf],
                                        labels=["<50 units", "50-199", "200+"])
                       .astype("string").fillna("unknown"))
    neighborhood = test["neighborhood"].where(
        test["neighborhood"].map(test["neighborhood"].value_counts()) >= MIN_GROUP_SALES, "Other (pooled)")
    test = test.assign(neighborhood_grouped=neighborhood)
    tree_preds = {name: predictions[name] for name in TREE_MODELS}

    out["rf_vs_xgb"] = {
        "cv_rmse": {name: results[name]["cv"][0]["rmse_mean"] for name in model.GRIDS},
        "cv_fold_rmse": {name: results[name]["cv"][0]["fold_rmse"] for name in model.GRIDS},
        "holdout_rmse": {name: rmse(y_test - predictions[name]) for name in model.GRIDS},
        "bootstrap_rf_minus_xgb": bootstrap_rmse_diff(y_test, predictions["random_forest"],
                                                      predictions["xgboost"]),
        "prediction_corr": float(predictions["random_forest"].corr(predictions["xgboost"])),
        "by_tenure": error_by_group(test, tree_preds, "tenure"),
        "by_group": error_by_group(test, tree_preds, "group"),
        "by_size_band": error_by_group(test, tree_preds, "size_band"),
        "by_neighborhood": error_by_group(test, tree_preds, "neighborhood_grouped"),
    }
    plot_rf_vs_xgb(test, predictions, FIGURE_DIR / "rf_vs_xgb_actual_predicted.png")
    plot_error_by_group(out["rf_vs_xgb"]["by_neighborhood"], "neighborhood_grouped",
                        FIGURE_DIR / "rf_vs_xgb_by_neighborhood.png",
                        "Holdout error by neighborhood (2024)")
    print("rf vs xgb done", flush=True)

    out["importance_xgboost"] = importance_table(fitted["xgboost"], test)
    plot_importance(out["importance_xgboost"], FIGURE_DIR / "importance_xgboost.png")

    results_path.write_text(json.dumps(out, indent=2, default=str))
    return out


if __name__ == "__main__":
    run_diagnostics()
    sys.exit(0)
