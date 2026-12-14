"""
NYC congestion pricing and Manhattan sale prices - effects of cleaning
and of missing-value handling.

Part 1, cleaning: how the numeric fields change between the extracted
residential sales (category filter only, MapPLUTO joined, no screens or
corrections) and the modelling sample (zone and comparison sales after
every cleaning step). For each field: count, missing share, zero or
negative values, percentiles; histograms before and after; Spearman
correlations before and after.

Part 2, missing values: how the price model handles them and whether the
choice matters. The model fills missing numbers with the training median
and adds a missing-indicator column, inside each training fold. That is
compared, on the 2024 holdout with the CV-selected settings, with:
    complete cases   - drop any sale with a missing numeric field
    native handling  - no filling; the tree models route missing values
                       at each split (not possible for the linear model)

Functions:
    extracted_sales     - residential sales before screens and corrections
    field_summary       - count, missing, zero/negative, percentiles
    plot_distributions  - before/after histograms for every numeric field
    correlation_change  - Spearman matrices before and after, and the change
    missing_patterns    - missing share by tenure and mean log price by missing
    imputation_compare  - holdout metrics for the three treatments
    run_effects         - everything; writes reports/cleaning_effects.json

Run from final-nyc/ (after python -m src.model):
    python -m src.cleaning_effects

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

# Local imports
from src import clean, features, ingest, model, zone


RESULTS_PATH = model.REPORTS_DIR / "cleaning_effects.json"
FIGURE_DIR = model.FIGURES_DIR / "cleaning"
FIELDS = ["sale_price", "year_built", "building_age", "residential_units",
          "building_units", "building_floors", "lot_area"]
LOG_SCALE = {"sale_price", "building_units", "lot_area"}  # plotted as log10
DISPLAY_RANGE = {"year_built": (1800, 2026), "building_age": (0, 250)}  # counted, not drawn, outside
PERCENTILES = [0.01, 0.25, 0.5, 0.75, 0.99]


# ---------------------------------------------------------------------------
# Part 1: cleaning
# ---------------------------------------------------------------------------
def extracted_sales(raw_dir=ingest.BRONZE_DIR):
    """
    Residential sales with MapPLUTO attached, before the price screens,
    package collapse and numeric corrections. Year built keeps the sales
    file value (0 included); building age is computed from it.
    """
    sales = pd.read_parquet(raw_dir / ingest.SALES_PATH.name)
    pluto = pd.read_parquet(raw_dir / ingest.PLUTO_PATH.name)
    units = pd.read_parquet(raw_dir / ingest.CONDO_UNITS_PATH.name)
    billing = pd.read_parquet(raw_dir / ingest.CONDO_BILLING_PATH.name)
    sales, _ = clean.keep_residential(sales)
    sales_year = sales["year_built"].copy()
    sales, _ = clean.attach_pluto(sales, pluto, units, billing)
    sales["year_built"] = sales_year
    sales["building_age"] = sales["sale_date"].dt.year - sales["year_built"]
    return sales


def field_summary(frame, fields=FIELDS):
    """One row per field: n, missing share, zero/negative count, percentiles."""
    rows = []
    for field in fields:
        values = frame[field]
        row = {"field": field, "rows": int(len(values)),
               "missing_share": float(values.isna().mean()),
               "zero_or_negative": int((values <= 0).sum())}
        quantiles = values.dropna().quantile(PERCENTILES)
        row.update({f"p{int(q * 100)}": float(v) for q, v in quantiles.items()})
        row["max"] = float(values.max()) if values.notna().any() else None
        rows.append(row)
    return rows


def _plot_values(values, field):
    """Values as plotted: positive values on log10 for skewed fields."""
    values = values.dropna()
    if field in LOG_SCALE:
        return np.log10(values[values > 0])
    return values


def plot_distributions(before, after, path, fields=FIELDS):
    """Density histograms, before (grey) and after (blue), with n in the legend."""
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, field in zip(axes.flat, fields):
        b, a = _plot_values(before[field], field), _plot_values(after[field], field)
        outside = ""
        if field in DISPLAY_RANGE:
            lo, hi = DISPLAY_RANGE[field]
            n_b, n_a = int((~b.between(lo, hi)).sum()), int((~a.between(lo, hi)).sum())
            b, a = b[b.between(lo, hi)], a[a.between(lo, hi)]
            outside = f"\noutside {lo}-{hi}: {n_b} before, {n_a} after"
        bins = np.histogram_bin_edges(pd.concat([b, a]), bins=50)
        ax.hist(b, bins=bins, density=True, color="0.6", alpha=0.6,
                label=f"extracted (n={len(b):,})")
        ax.hist(a, bins=bins, density=True, histtype="step", color="tab:blue", lw=1.5,
                label=f"model sample (n={len(a):,})")
        ax.set_title((f"log10 {field}" if field in LOG_SCALE else field) + outside, fontsize=10)
        ax.legend(fontsize=7)
    axes.flat[-1].axis("off")
    fig.suptitle("Numeric fields before and after cleaning (densities; zeros and negatives "
                 "are not shown on log scales)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def correlation_change(before, after, path, fields=FIELDS):
    """Spearman matrices (log price in place of price) before, after, and after - before."""
    def matrix(frame):
        data = frame[fields].copy()
        data["sale_price"] = np.log(data["sale_price"].where(data["sale_price"] > 0))
        return data.rename(columns={"sale_price": "log_price"}).corr(method="spearman")

    mats = {"extracted": matrix(before), "model sample": matrix(after)}
    mats["change"] = mats["model sample"] - mats["extracted"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, (title, mat) in zip(axes, mats.items()):
        limit = 0.5 if title == "change" else 1
        image = ax.imshow(mat, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_xticks(range(len(mat)), mat.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(mat)), mat.index, fontsize=8)
        for i in range(len(mat)):
            for j in range(len(mat)):
                ax.text(j, i, f"{mat.iat[i, j]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"Spearman, {title}")
        fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {name: mat.round(4).to_dict() for name, mat in mats.items()}


# ---------------------------------------------------------------------------
# Part 2: missing values
# ---------------------------------------------------------------------------
def missing_patterns(frame, fields=features.NUMERIC_FEATURES):
    """Missing share by tenure, and mean log price with and without each field."""
    out = {"share_by_tenure": frame.groupby("tenure")[fields]
           .apply(lambda part: part.isna().mean()).round(4).to_dict(orient="index"),
           "log_price_gap": {}}
    for field in fields:
        missing = frame[field].isna()
        if missing.any() and (~missing).any():
            out["log_price_gap"][field] = {
                "missing_n": int(missing.sum()),
                "mean_log_price_missing": float(frame.loc[missing, features.TARGET].mean()),
                "mean_log_price_present": float(frame.loc[~missing, features.TARGET].mean())}
    return out


def plot_imputed(train, path, fields=("building_units", "building_floors", "lot_area", "year_built")):
    """Training distribution before and after median filling (the spike is the filled rows)."""
    fig, axes = plt.subplots(1, len(fields), figsize=(4 * len(fields), 3.5))
    for ax, field in zip(axes, fields):
        values = train[field]
        filled = values.fillna(values.median())
        plot_before, plot_after = _plot_values(values, field), _plot_values(filled, field)
        bins = np.histogram_bin_edges(plot_after, bins=50)
        ax.hist(plot_after, bins=bins, color="tab:orange", alpha=0.7,
                label=f"after filling ({values.isna().sum():,} filled)")
        ax.hist(plot_before, bins=bins, color="0.4", alpha=0.8, label="observed")
        ax.set_title(f"log10 {field}" if field in LOG_SCALE else field)
        ax.legend(fontsize=7)
    fig.suptitle("Median filling in the training years (2019-2023); the missing-indicator "
                 "column tells the model which rows were filled")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def imputation_compare(train, test, results):
    """
    2024 holdout metrics under three treatments, CV-selected settings:
    median + indicator (the model of record), complete cases, native.
    Complete cases are also scored on the same complete test rows as the
    other treatments, so that the comparison is like for like.
    """
    numeric = features.NUMERIC_FEATURES
    complete_train = train.dropna(subset=numeric)
    complete_test = test.dropna(subset=numeric)
    out = {"complete_case_rows": {"train": int(len(complete_train)), "test": int(len(complete_test)),
                                  "train_share": float(len(complete_train) / len(train)),
                                  "test_coop_share": float((complete_test["tenure"] == "coop").mean())}}
    for name in model.GRIDS:
        params = results[name]["best_params"]
        row = {}
        settings = {"median_indicator": (True, train), "complete_case": (True, complete_train)}
        if name != "linear":
            settings["native"] = (False, train)
        for label, (impute, fit_rows) in settings.items():
            pipe = model.make_pipeline(name, impute=impute).set_params(**params)
            pipe.fit(*model._xy(fit_rows))
            scored = {"all_test": test, "complete_test": complete_test}
            if label == "complete_case":
                scored = {"complete_test": complete_test}
            for rows_label, rows in scored.items():
                x, y = model._xy(rows)
                row[f"{label}__{rows_label}"] = model.evaluate(y, pipe.predict(x))
        out[name] = row
        print(name, {k: round(v["rmse"], 4) for k, v in row.items()}, flush=True)
    return out


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
def run_effects(zoned_path=zone.ZONED_PATH, results_path=RESULTS_PATH):
    """Both parts; writes the JSON and the charts in reports/figures/cleaning/."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    before = extracted_sales()
    sales = features.add_features(pd.read_parquet(zoned_path))
    after = model.model_sample(sales)
    train = after[after["year"] <= model.TRAIN_LAST_YEAR]
    test = after[after["year"] == model.TEST_YEAR]
    results = json.loads(model.RESULTS_PATH.read_text())

    out = {"rows": {"extracted": int(len(before)), "model_sample": int(len(after))},
           "summary_extracted": field_summary(before),
           "summary_model_sample": field_summary(after)}
    plot_distributions(before, after, FIGURE_DIR / "numeric_before_after.png")
    out["spearman"] = correlation_change(before, after, FIGURE_DIR / "spearman_before_after.png")

    out["missing"] = missing_patterns(after)
    plot_imputed(train, FIGURE_DIR / "median_filling.png")
    out["imputation"] = imputation_compare(train, test, results)

    results_path.write_text(json.dumps(out, indent=2, default=str))
    return out


if __name__ == "__main__":
    run_effects()
    sys.exit(0)
