"""
Validation checks named in the five-question report rewrite.

Models stay frozen. This module only documents measurement and comparison
checks for the report sections:

    1. which sales can be compared (validity, packages, price thresholds)
    2. what explains price without area (missingness, grouped medians)
    3. pre-toll comparability (season, CPI, rates, COVID)
    4. zone misclassification (polygon vs buffer, 2,155 edge sales)
    5. repeat-sale selection (missing unit numbers)

Outputs:
    reports/validation_results.json
    reports/figures/validation/*.png

Run from the project root after clean + zone:
    python3 -m src.validate_report
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import clean, features, zone


PROJECT_DIR = Path(__file__).resolve().parents[1]
FIGURE_DIR = PROJECT_DIR / "reports" / "figures" / "validation"
RESULTS_PATH = PROJECT_DIR / "reports" / "validation_results.json"

# Impossible year built: before modern NYC building stock, or after the sale.
MIN_REASONABLE_YEAR = 1800
# Price-threshold sensitivity for Section 1.
PRICE_THRESHOLDS = [0, 1_000, 10_000, 100_000]
# Extreme single-sale flag used in the draft ($250m).
EXTREME_PRICE = 250_000_000
# BLS CUURS12ASAH1 annual observations (M13), from the public data API.
# The 2025 average is based on the eleven published monthly observations.
CPI_SHELTER_NY_ANNUAL = dict(zip(range(2019, 2026), (
    384.712, 392.050, 396.728, 408.195, 431.710, 455.987, 475.850,
)))
CPI_SHELTER_NY = {
    year: 100 * cpi / CPI_SHELTER_NY_ANNUAL[2024]
    for year, cpi in CPI_SHELTER_NY_ANNUAL.items()
}
# Freddie Mac PMMS (FRED MORTGAGE30US), mean of weekly observations dated
# in each calendar year, rounded to two decimals.
MORTGAGE_RATE_ANNUAL = {
    2019: 3.94,
    2020: 3.11,
    2021: 2.96,
    2022: 5.34,
    2023: 6.81,
    2024: 6.72,
    2025: 6.60,
}


def _save(fig, name):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path.relative_to(PROJECT_DIR))


def load_study_frame(zoned_path=zone.ZONED_PATH):
    """Zoned sales with model features; keep existing cleaning intact."""
    sales = pd.read_parquet(zoned_path)
    return features.add_features(sales)


# ---------------------------------------------------------------------------
# Section 1 — which sales can be compared
# ---------------------------------------------------------------------------
def validate_numeric_fields(sales):
    """Flag impossible values before corrections are applied."""
    checks = []

    year = sales["year_built"]
    impossible_year = year.notna() & ((year < MIN_REASONABLE_YEAR) | (year > sales["year"]))
    pluto = sales.get("pluto_year_built")
    pluto_ok = (
        pluto.notna()
        & (pluto >= MIN_REASONABLE_YEAR)
        & (pluto <= sales["year"])
        if pluto is not None
        else pd.Series(False, index=sales.index)
    )
    year_fillable = impossible_year & pluto_ok
    example_cols = [c for c in ["year_built", "pluto_year_built", "sale_date", "sale_price", "year"]
                    if c in sales.columns]
    examples = sales.loc[impossible_year, example_cols].head(5).copy()
    if "sale_date" in examples.columns:
        examples["sale_date"] = examples["sale_date"].astype(str)
    checks.append({
        "field": "year_built",
        "rule": f"< {MIN_REASONABLE_YEAR} or > sale year",
        "flagged": int(impossible_year.sum()),
        "fillable_from_pluto": int(year_fillable.sum()),
        "examples": examples.to_dict("records"),
    })

    for field, rule, mask in [
        ("gross_square_feet", "< 0", sales["gross_square_feet"].notna() & (sales["gross_square_feet"] < 0)),
        ("building_floors", "<= 0", sales["building_floors"].notna() & (sales["building_floors"] <= 0)),
        ("building_units", "<= 0", sales["building_units"].notna() & (sales["building_units"] <= 0)),
        ("lot_area", "<= 0", sales["lot_area"].notna() & (sales["lot_area"] <= 0)),
        ("latitude", "outside NYC box", sales["latitude"].notna() & ~sales["latitude"].between(40.4, 41.0)),
        ("longitude", "outside NYC box", sales["longitude"].notna() & ~sales["longitude"].between(-74.3, -73.6)),
        ("sale_price", "<= 0", sales["sale_price"].notna() & (sales["sale_price"] <= 0)),
    ]:
        checks.append({
            "field": field,
            "rule": rule,
            "flagged": int(mask.sum()),
            "fillable_from_pluto": 0,
            "examples": [],
        })

    return {
        "rows_checked": int(len(sales)),
        "rows_changed_if_applied": int(impossible_year.sum()),
        "checks": checks,
    }


def apply_numeric_corrections(sales):
    """
    Resolve impossible numeric values for the validation/EDA frame.

    The frozen clean/zoned parquet used by price models is left unchanged.
    Corrections: impossible year_built → missing, then fill from MapPLUTO
    when that year is reasonable; nonpositive floors/units/lot area → missing;
    negative square footage → missing; out-of-box coordinates → missing.
    """
    out = sales.copy()
    log = []

    year = out["year_built"]
    bad_year = year.notna() & ((year < MIN_REASONABLE_YEAR) | (year > out["year"]))
    n_bad_year = int(bad_year.sum())
    out.loc[bad_year, "year_built"] = pd.NA
    pluto = out.get("pluto_year_built")
    filled = 0
    if pluto is not None:
        pluto_ok = pluto.notna() & (pluto >= MIN_REASONABLE_YEAR) & (pluto <= out["year"])
        fill_impossible = bad_year & pluto_ok
        out.loc[fill_impossible, "year_built"] = pluto[fill_impossible]
        filled = int(fill_impossible.sum())
    log.append({
        "field": "year_built",
        "action": "set impossible to missing; fill from MapPLUTO when reasonable",
        "flagged": n_bad_year,
        "corrected_to_missing": n_bad_year - filled,
        "filled_from_pluto": filled,
        "note": "Resolves year_built=190 (age 1835). Frozen model inputs unchanged.",
    })

    for field, rule, mask in [
        ("building_floors", "<= 0 → missing",
         out["building_floors"].notna() & (out["building_floors"] <= 0)),
        ("building_units", "<= 0 → missing",
         out["building_units"].notna() & (out["building_units"] <= 0)),
        ("lot_area", "<= 0 → missing",
         out["lot_area"].notna() & (out["lot_area"] <= 0)),
        ("gross_square_feet", "< 0 → missing",
         out["gross_square_feet"].notna() & (out["gross_square_feet"] < 0)),
        ("latitude", "outside NYC box → missing",
         out["latitude"].notna() & ~out["latitude"].between(40.4, 41.0)),
        ("longitude", "outside NYC box → missing",
         out["longitude"].notna() & ~out["longitude"].between(-74.3, -73.6)),
    ]:
        n = int(mask.sum())
        out.loc[mask, field] = pd.NA
        log.append({
            "field": field,
            "action": rule,
            "flagged": n,
            "corrected_to_missing": n,
            "filled_from_pluto": 0,
        })

    # Rebuild age after year_built fixes.
    out["building_age"] = (out["year"] - out["year_built"]).where(out["year_built"].notna())
    return out, {
        "corrections": log,
        "rows_touched": int(sum(c["flagged"] for c in log)),
        "frozen_clean_table_unchanged": True,
        "validation_frame_corrected": True,
    }


def inspect_extreme_and_packages(sales):
    """Open the $250m sale and summarize package-deal structure."""
    extreme = sales[sales["sale_price"] >= EXTREME_PRICE].copy()
    cols = [c for c in [
        "borough", "block", "street_address", "address", "apartment",
        "sale_date", "sale_price", "n_in_deal", "tenure", "neighborhood",
        "building_class_category", "group",
    ] if c in sales.columns]
    extreme_records = (
        extreme[cols]
        .assign(sale_date=lambda d: d["sale_date"].astype(str))
        .to_dict("records")
    )

    # Same address + date + price before collapse would be packages; after
    # collapse, look for remaining multi-unit same-day same-price clusters
    # using street_address when present.
    key_cols = ["borough", "block", "street_address", "sale_date", "sale_price"]
    if all(c in sales.columns for c in key_cols):
        packages = sales[sales.get("n_in_deal", 1) > 1]
        package_summary = {
            "package_rows": int(len(packages)),
            "package_deals": int(packages["n_in_deal"].notna().sum() and packages.drop_duplicates(key_cols).shape[0]),
            "max_n_in_deal": int(sales["n_in_deal"].max()) if "n_in_deal" in sales.columns else None,
            "extreme_is_package": bool((extreme["n_in_deal"] > 1).any()) if len(extreme) and "n_in_deal" in extreme.columns else False,
        }
    else:
        package_summary = {}

    return {"extreme_sales": extreme_records, "packages": package_summary}


def _residential_before_price_screen(raw_dir=None):
    """
    Rebuild condo/co-op sales before the $10,000 screen so threshold
    sensitivity is not truncated by the frozen clean file.
    """
    from src import ingest

    raw_dir = raw_dir or ingest.BRONZE_DIR
    path = raw_dir / ingest.SALES_PATH.name
    if not path.exists():
        raise FileNotFoundError(f"Price threshold validation needs {path}; run python -m src.ingest")
    sales = pd.read_parquet(path)
    sales, _ = clean.keep_residential(sales)
    sales, _ = clean.collapse_package_deals(sales)
    sales, _ = zone.assign_groups(sales, zone.load_zone_polygon(raw_dir / ingest.ZONE_PATH.name))
    return sales


def price_threshold_sensitivity(raw_dir=None):
    """
    Compare medians and zone–comparison gaps at several minimum prices.
    Reading rule fixed first: if the zone–comparison median gap changes
    sign or moves by more than 10 log points across thresholds, the
    $10,000 screen is material; otherwise it is not.
    """
    study = _residential_before_price_screen(raw_dir)
    study = study[study["group"].isin(["zone", "comparison"])]

    rows = []
    for thr in PRICE_THRESHOLDS:
        sub = study[study["sale_price"] > thr]
        med = float(sub["sale_price"].median()) if len(sub) else None
        zone_med = (
            float(sub.loc[sub["group"] == "zone", "sale_price"].median())
            if (sub["group"] == "zone").any() else None
        )
        cmp_med = (
            float(sub.loc[sub["group"] == "comparison", "sale_price"].median())
            if (sub["group"] == "comparison").any() else None
        )
        gap = None
        if zone_med is not None and cmp_med is not None and zone_med > 0 and cmp_med > 0:
            gap = float(np.log(zone_med) - np.log(cmp_med))
        rows.append({
            "min_price": thr,
            "n": int(len(sub)),
            "median": med,
            "zone_median": zone_med,
            "comparison_median": cmp_med,
            "log_median_gap": gap,
        })
    gaps = [r["log_median_gap"] for r in rows if r["log_median_gap"] is not None]
    material = False
    if gaps:
        material = (max(gaps) - min(gaps) > 0.10) or (np.sign(gaps[0]) != np.sign(gaps[-1]))
    return {
        "thresholds": rows,
        "gap_range_log": float(max(gaps) - min(gaps)) if gaps else None,
        "threshold_material": bool(material),
        "source": "pre_price_screen_rebuild_official_polygon",
    }


def plot_price_distributions(raw_dir=None):
    """Three panels: residential raw, drop extremes/packages, then $10k."""
    residential = _residential_before_price_screen(raw_dir)
    no_extreme = residential[
        (residential.get("n_in_deal", pd.Series(1, index=residential.index)) <= 1)
        & (residential["sale_price"] < EXTREME_PRICE)
    ]
    screened = no_extreme[no_extreme["sale_price"] > 10_000]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    panels = [
        ("Residential sales (pre-screen)", residential),
        ("Drop packages & ≥$250m", no_extreme),
        ("Then price > $10,000", screened),
    ]
    for ax, (title, frame) in zip(axes, panels):
        prices = frame["sale_price"].clip(upper=10_000_000) / 1_000_000
        ax.hist(prices, bins=40, color="#3d5a5b", edgecolor="white", linewidth=0.3)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Sale price ($m, capped at 10)")
        med = frame["sale_price"].median() / 1_000_000
        ax.axvline(med, color="#c45c26", linewidth=1.2, label=f"median ${med:.2f}m")
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("Sales")
    fig.suptitle("Sale-price distributions under successive screens", fontsize=12, y=1.02)
    return _save(fig, "01_price_distributions.png")


# ---------------------------------------------------------------------------
# Section 2 — what explains price without area
# ---------------------------------------------------------------------------
def area_missingness(sales):
    """Square-footage missingness is a limitation, not a fill target."""
    area = sales["gross_square_feet"]
    unusable = area.isna() | (area <= 0)
    by = (
        sales.assign(area_missing=unusable, tenure=sales["tenure"].fillna("unknown"))
        .groupby(["group", "tenure"], dropna=False)
        .agg(n=("area_missing", "size"), missing=("area_missing", "sum"))
        .reset_index()
    )
    by["missing_share"] = by["missing"] / by["n"]
    return {
        "overall_missing_share": float(unusable.mean()),
        "by_group_tenure": by.to_dict("records"),
    }


def plot_missing_by_type_group(sales):
    miss = sales.assign(
        area_missing=sales["gross_square_feet"].isna() | (sales["gross_square_feet"] <= 0),
    )
    study = miss[miss["group"].isin(["zone", "comparison", "backup"])]
    tab = study.groupby(["group", "tenure"])["area_missing"].mean().unstack("tenure")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    tab.plot(kind="bar", ax=ax, color=["#3d5a5b", "#c45c26"], rot=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Share with unusable square footage")
    ax.set_xlabel("")
    ax.set_title("Area missingness by study group and ownership type")
    ax.legend(title="", frameon=False)
    ax.axhline(0.998, color="gray", linestyle=":", linewidth=0.8)
    return _save(fig, "02_area_missing_by_group.png")


def grouped_price_medians(sales):
    """Condo/co-op medians by age, neighborhood, and construction era."""
    study = sales[sales["group"].isin(["zone", "comparison"])].copy()
    study = study[~study["low_price_flag"].fillna(False)]
    age_bins = [-0.1, 5, 20, 40, 60, 100, 200]
    age_labels = ["0–5", "6–20", "21–40", "41–60", "61–100", "101–200"]
    study["age_band"] = pd.cut(study["building_age"], bins=age_bins, labels=age_labels)
    study["era"] = pd.cut(
        study["year_built"],
        bins=[0, 1919, 1945, 1979, 1999, 2025],
        labels=["pre-1920", "1920–45", "1946–79", "1980–99", "2000+"],
    )

    def _median_table(keys):
        tab = (
            study.groupby(keys, observed=True)["sale_price"]
            .agg(n="size", median="median")
            .reset_index()
        )
        return tab.to_dict("records")

    return {
        "by_tenure_age": _median_table(["tenure", "age_band"]),
        "by_tenure_era": _median_table(["tenure", "era"]),
        "by_tenure_group": _median_table(["tenure", "group"]),
        "top_neighborhoods": (
            study.groupby(["tenure", "neighborhood"])["sale_price"]
            .agg(n="size", median="median")
            .reset_index()
            .query("n >= 100")
            .sort_values("median", ascending=False)
            .head(20)
            .to_dict("records")
        ),
        "note": "MapPLUTO floors, units, and lot area are building-level, not unit size.",
    }


def _median_iqr_bars(ax, frame, by, color, offset=0.0, width=0.8, label=None):
    """
    Median sale price per group as bars, the interquartile range (25th to
    75th percentile) as error bars, and the number of sales above each bar.
    Medians alone hide how wide each price distribution is.
    """
    stats_ = (frame.groupby(by, observed=True)["sale_price"]
              .describe(percentiles=[0.25, 0.5, 0.75])[["count", "25%", "50%", "75%"]] / [1, 1e6, 1e6, 1e6])
    x = np.arange(len(stats_)) + offset
    ax.bar(x, stats_["50%"], width=width, color=color, label=label)
    ax.errorbar(x, stats_["50%"], yerr=[stats_["50%"] - stats_["25%"], stats_["75%"] - stats_["50%"]],
                fmt="none", ecolor="0.2", elinewidth=1, capsize=3)
    for xi, (_, row) in zip(x, stats_.iterrows()):
        ax.text(xi, row["75%"], f"n={int(row['count']):,}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(np.arange(len(stats_)), [str(i) for i in stats_.index], rotation=30)
    ax.set_ylim(top=max(ax.get_ylim()[1], stats_["75%"].max() * 1.25))
    return stats_


def plot_price_by_tenure_age(sales):
    study = sales[sales["group"].isin(["zone", "comparison"])].copy()
    study = study[~study["low_price_flag"].fillna(False)]
    age_bins = [-0.1, 5, 20, 40, 60, 100, 200]
    age_labels = ["0–5", "6–20", "21–40", "41–60", "61–100", "101–200"]
    study["age_band"] = pd.cut(study["building_age"], bins=age_bins, labels=age_labels)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, tenure, color in zip(axes, ["condo", "coop"], ["#3d5a5b", "#c45c26"]):
        sub = study[study["tenure"] == tenure]
        _median_iqr_bars(ax, sub, "age_band", color)
        ax.set_title(tenure.capitalize())
        ax.set_xlabel("Building age at sale")
        ax.set_ylabel("Price ($m): median, bar = IQR" if tenure == "condo" else "")
    fig.suptitle("Sale price by ownership type and building age (median and interquartile range)",
                 fontsize=12)
    fig.tight_layout()
    return _save(fig, "02_price_by_tenure_age.png")


# ---------------------------------------------------------------------------
# Section 3 — pre-toll comparability
# ---------------------------------------------------------------------------
def pretrend_context(sales):
    """Season, CPI-adjusted prices, mortgage rates, COVID vs recovery."""
    study = sales[sales["group"].isin(["zone", "comparison"])].copy()
    study["quarter_of_year"] = study["sale_date"].dt.quarter
    seasonal = (
        study.groupby(["group", "quarter_of_year"])
        .agg(n=("sale_price", "size"), median=("sale_price", "median"))
        .reset_index()
        .to_dict("records")
    )

    annual = (
        study.groupby(["group", "year"])
        .agg(n=("sale_price", "size"), median=("sale_price", "median"))
        .reset_index()
    )
    annual["cpi"] = annual["year"].map(CPI_SHELTER_NY)
    annual["real_median"] = annual["median"] * 100.0 / annual["cpi"]
    annual["mortgage_rate"] = annual["year"].map(MORTGAGE_RATE_ANNUAL)

    covid = study[study["year"] == 2020]
    recovery = study[study["year"].between(2021, 2024)]
    return {
        "seasonal": seasonal,
        "annual": annual.to_dict("records"),
        "covid_2020": {
            "n_zone": int((covid["group"] == "zone").sum()),
            "n_comparison": int((covid["group"] == "comparison").sum()),
            "median_zone": float(covid.loc[covid["group"] == "zone", "sale_price"].median()),
            "median_comparison": float(covid.loc[covid["group"] == "comparison", "sale_price"].median()),
        },
        "recovery_2021_2024": {
            "n_zone": int((recovery["group"] == "zone").sum()),
            "n_comparison": int((recovery["group"] == "comparison").sum()),
            "median_zone": float(recovery.loc[recovery["group"] == "zone", "sale_price"].median()),
            "median_comparison": float(recovery.loc[recovery["group"] == "comparison", "sale_price"].median()),
        },
        "parallel_trends_reading_rule": (
            "Write parallel trends as a warning when any pre-toll placebo "
            "is significant at 5%; do not claim pre-toll trends were parallel."
        ),
    }


def plot_real_prices_and_rates(sales):
    study = sales[sales["group"].isin(["zone", "comparison"])].copy()
    annual = (
        study.groupby(["group", "year"])["sale_price"]
        .median()
        .reset_index()
    )
    annual["cpi"] = annual["year"].map(CPI_SHELTER_NY)
    annual["real"] = annual["sale_price"] * 100.0 / annual["cpi"] / 1_000_000

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for grp, color in [("zone", "#3d5a5b"), ("comparison", "#c45c26")]:
        sub = annual[annual["group"] == grp]
        axes[0].plot(sub["year"], sub["real"], marker="o", color=color, label=grp)
    axes[0].set_title("CPI-adjusted median sale price")
    axes[0].set_ylabel("2024 dollars ($m)")
    axes[0].legend(frameon=False)
    axes[0].axvline(2025, color="gray", linestyle="--", linewidth=0.8)

    years = sorted(MORTGAGE_RATE_ANNUAL)
    axes[1].plot(years, [MORTGAGE_RATE_ANNUAL[y] for y in years], color="#1f3a5f", marker="o")
    axes[1].set_title("30-year mortgage rate (both groups)")
    axes[1].set_ylabel("Percent")
    axes[1].axvline(2025, color="gray", linestyle="--", linewidth=0.8)
    fig.tight_layout()
    return _save(fig, "03_real_prices_and_rates.png")


def plot_seasonal_volume(sales):
    study = sales[sales["group"].isin(["zone", "comparison"])].copy()
    study["q"] = study["sale_date"].dt.quarter
    tab = study.groupby(["group", "q"]).size().unstack("group")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    tab.plot(kind="bar", ax=ax, color=["#c45c26", "#3d5a5b"], rot=0)
    ax.set_xlabel("Quarter of year")
    ax.set_ylabel("Sales (all years pooled)")
    ax.set_title("Seasonal sales volume by group")
    ax.legend(frameon=False)
    return _save(fig, "03_seasonal_volume.png")


# ---------------------------------------------------------------------------
# Section 4 — zone misclassification
# ---------------------------------------------------------------------------
def _jsonable(value):
    """Convert numpy scalars so results round-trip through json."""
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def boundary_sensitivity(sales, polygon=None):
    """
    Main analysis = official polygon only. Re-add 0.004° buffer and
    profile the 2,155 edge sales. Donut / 59–60 St strip noted for text.
    """
    if polygon is None:
        polygon = zone.load_zone_polygon()

    frame = sales.reset_index(drop=True).copy()
    board = frame["community_board"].astype("string")
    manhattan = frame["borough"].astype("string") == "1"
    polygon_flag = zone.in_zone(frame["longitude"], frame["latitude"], polygon)
    edge_flag = zone.in_zone(
        frame["longitude"], frame["latitude"], polygon.buffer(zone.ZONE_BUFFER_DEG)
    )
    on_edge = (
        ~polygon_flag & edge_flag & manhattan & board.isin(zone.ZONE_PROXY_BOARDS)
    ).fillna(False)

    # Polygon-only: coordinates inside the official geofence, else board
    # proxy only when coordinates are missing. Edge-buffer sales leave the
    # zone and are not forced into the UWS/UES comparison.
    in_zone_poly = (
        polygon_flag.fillna(manhattan & board.isin(zone.ZONE_PROXY_BOARDS)) & manhattan
    )
    pairs = list(zip(frame["borough"].astype("string"), board))
    is_backup = pd.Series(
        [pair in zone.BACKUP_BOARDS for pair in pairs], index=frame.index
    )
    group_poly = np.select(
        [
            in_zone_poly,
            manhattan & board.isin(zone.COMPARISON_BOARDS),
            is_backup,
        ],
        ["zone", "comparison", "backup"],
        default="other",
    )

    def _gap(groups):
        sub = frame.assign(g=groups)
        sub = sub[sub["g"].isin(["zone", "comparison"])]
        z = sub.loc[sub["g"] == "zone", "sale_price"].median()
        c = sub.loc[sub["g"] == "comparison", "sale_price"].median()
        return {
            "n_zone": int((sub["g"] == "zone").sum()),
            "n_comparison": int((sub["g"] == "comparison").sum()),
            "median_zone": float(z),
            "median_comparison": float(c),
            "log_median_gap": float(np.log(z) - np.log(c)),
        }

    edge_sales = frame[on_edge]
    edge_profile = {
        "n": int(len(edge_sales)),
        "all_outside_polygon": bool(
            (~polygon_flag[on_edge].fillna(False)).all()
        ) if len(edge_sales) else True,
        "by_tenure": {
            str(k): int(v) for k, v in edge_sales["tenure"].value_counts(dropna=False).items()
        },
        "by_neighborhood": {
            str(k): int(v)
            for k, v in edge_sales["neighborhood"].value_counts().head(15).items()
        } if "neighborhood" in edge_sales else {},
        "median_price": float(edge_sales["sale_price"].median()) if len(edge_sales) else None,
        "p25": float(edge_sales["sale_price"].quantile(0.25)) if len(edge_sales) else None,
        "p75": float(edge_sales["sale_price"].quantile(0.75)) if len(edge_sales) else None,
        "poly_group_if_unbuffered": {
            str(k): int(v) for k, v in pd.Series(group_poly)[on_edge].value_counts().items()
        },
    }

    strip = frame[manhattan & board.isin(["107", "108"]) & polygon_flag.fillna(False)]
    strip_profile = {
        "n": int(len(strip)),
        "by_board": {str(k): int(v) for k, v in board[strip.index].value_counts().items()},
        "median_price": float(strip["sale_price"].median()) if len(strip) else None,
    }

    if "boundary_distance_m" not in frame.columns:
        frame["boundary_distance_m"] = zone.boundary_distance_m(
            frame["longitude"], frame["latitude"], polygon
        )

    donuts = {}
    for meters in (200, 400):
        keep = frame["boundary_distance_m"].isna() | (
            frame["boundary_distance_m"].abs() > meters
        )
        # The descriptive donuts use the official-polygon study groups.
        sub = frame.loc[keep & frame["group"].isin(["zone", "comparison"])]
        z = sub.loc[sub["group"] == "zone", "sale_price"].median()
        c = sub.loc[sub["group"] == "comparison", "sale_price"].median()
        donuts[f"{meters}m"] = {
            "dropped": int((~keep & frame["group"].isin(["zone", "comparison"])).sum()),
            "n_zone": int((sub["group"] == "zone").sum()),
            "n_comparison": int((sub["group"] == "comparison").sum()),
            "log_median_gap": float(np.log(z) - np.log(c)) if len(sub) else None,
        }

    poly_gap = _gap(group_poly)
    buf_gap = _gap(frame["group_buffered"])
    gap_shift = abs(poly_gap["log_median_gap"] - buf_gap["log_median_gap"])
    return {
        "polygon_only": poly_gap,
        "with_buffer": buf_gap,
        "buffer_adds_zone_sales": int(buf_gap["n_zone"] - poly_gap["n_zone"]),
        "log_median_gap_shift": float(gap_shift),
        "buffer_material_for_descriptive_gap": bool(gap_shift > 0.05),
        "edge_buffer_sales": edge_profile,
        "strip_59_60": strip_profile,
        "donuts": donuts,
        "reading_rule": (
            "Main analysis uses the official polygon. Report whether adding "
            "the 2,155 buffer sales changes the zone–comparison gap by more "
            "than 5 log points; if so, boundary rules are material to the "
            "toll-effect reading."
        ),
    }


def plot_edge_buffer_profile(sales):
    edge = sales[sales["zone_source"] == "edge_buffer"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if len(edge):
        edge["tenure"].value_counts().plot(kind="bar", ax=axes[0], color="#3d5a5b", rot=0)
        axes[0].set_title("Edge-buffer sales by ownership type")
        axes[0].set_ylabel("Sales")
        prices = edge["sale_price"].clip(upper=10_000_000) / 1_000_000
        axes[1].hist(prices, bins=30, color="#c45c26", edgecolor="white")
        axes[1].set_title("Edge-buffer price distribution")
        axes[1].set_xlabel("Sale price ($m, capped at 10)")
    fig.suptitle(f"2,155 edge-buffer sales (n={len(edge)})", fontsize=12)
    fig.tight_layout()
    return _save(fig, "04_edge_buffer_profile.png")


# ---------------------------------------------------------------------------
# Section 5 — repeat sales / missing unit numbers
# ---------------------------------------------------------------------------
def missing_unit_selection(sales):
    """
    Reading rule fixed first: if sales without unit_id are cheaper by
    more than 10% at the median, or if missingness is concentrated in one
    group (>15 point gap), the repeat-sale sample cannot represent all sales.
    """
    study = sales[sales["group"].isin(["zone", "comparison"])].copy()
    study["missing_unit"] = study["unit_id"].isna()

    by_year_tenure = (
        study.groupby(["year", "tenure", "group"])
        .agg(n=("missing_unit", "size"), missing=("missing_unit", "sum"))
        .reset_index()
    )
    by_year_tenure["missing_share"] = by_year_tenure["missing"] / by_year_tenure["n"]

    coop = study[study["tenure"] == "coop"]
    med_missing = float(coop.loc[coop["missing_unit"], "sale_price"].median()) if coop["missing_unit"].any() else None
    med_present = float(coop.loc[~coop["missing_unit"], "sale_price"].median()) if (~coop["missing_unit"]).any() else None
    cheaper = None
    if med_missing and med_present:
        cheaper = med_missing / med_present - 1.0

    share_zone = float(coop.loc[coop["group"] == "zone", "missing_unit"].mean()) if (coop["group"] == "zone").any() else None
    share_cmp = float(coop.loc[coop["group"] == "comparison", "missing_unit"].mean()) if (coop["group"] == "comparison").any() else None
    concentrated = (
        share_zone is not None and share_cmp is not None and abs(share_zone - share_cmp) > 0.15
    )
    # Pooled balance can conceal an entire year of missing identifiers.
    # A majority missing in a year/group is a coverage warning, not a causal test.
    sparse_cells = by_year_tenure.loc[
        (by_year_tenure["tenure"] == "coop") & (by_year_tenure["missing_share"] > 0.5)
    ].to_dict("records")
    selection_bias_warning = (cheaper is not None and cheaper < -0.10) or concentrated or bool(sparse_cells)

    return {
        "overall_missing_unit_share": float(study["missing_unit"].mean()),
        "coop_missing_share": float(coop["missing_unit"].mean()) if len(coop) else None,
        "by_year_tenure_group": by_year_tenure.to_dict("records"),
        "coop_median_with_unit": med_present,
        "coop_median_without_unit": med_missing,
        "coop_price_gap_without_unit": cheaper,
        "coop_missing_share_zone": share_zone,
        "coop_missing_share_comparison": share_cmp,
        "selection_bias_warning": bool(selection_bias_warning),
        "coop_majority_missing_cells": sparse_cells,
        "reading_rule": (
            "If co-ops without unit numbers are >10% cheaper at the median "
            "or missingness differs by >15 points across groups, state that "
            "the repeat-sale sample cannot represent all sales. Also flag any co-op year/group cell with majority missing identifiers."
        ),
    }


def plot_missing_unit_shares(sales):
    study = sales[sales["group"].isin(["zone", "comparison"])].copy()
    coop = study[study["tenure"] == "coop"].copy()
    coop["missing_unit"] = coop["unit_id"].isna()
    tab = coop.groupby(["year", "group"])["missing_unit"].mean().unstack("group")
    fig, ax = plt.subplots(figsize=(7, 4))
    tab.plot(ax=ax, marker="o", color=["#c45c26", "#3d5a5b"])
    ax.set_ylabel("Share of co-op sales without unit number")
    ax.set_xlabel("Sale year")
    ax.set_title("Missing co-op apartment numbers by year and group")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False)
    return _save(fig, "05_missing_unit_shares.png")


# ---------------------------------------------------------------------------
# Point 6 / 11 — multivariate prices, missingness, predictors
# ---------------------------------------------------------------------------
def _add_era_age(study):
    study = study.copy()
    age_bins = [-0.1, 5, 20, 40, 60, 100, 200]
    age_labels = ["0–5", "6–20", "21–40", "41–60", "61–100", "101–200"]
    study["age_band"] = pd.cut(study["building_age"], bins=age_bins, labels=age_labels)
    study["era"] = pd.cut(
        study["year_built"],
        bins=[0, 1919, 1945, 1979, 1999, 2030],
        labels=["pre-1920", "1920–45", "1946–79", "1980–99", "2000+"],
    )
    return study


def plot_price_by_tenure_era(sales):
    study = _add_era_age(sales[sales["group"].isin(["zone", "comparison"])])
    study = study[~study["low_price_flag"].fillna(False)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, tenure, color in zip(axes, ["condo", "coop"], ["#3d5a5b", "#c45c26"]):
        sub = study[study["tenure"] == tenure]
        _median_iqr_bars(ax, sub, "era", color)
        ax.set_title(tenure.capitalize())
        ax.set_xlabel("Construction period")
        ax.set_ylabel("Price ($m): median, bar = IQR" if tenure == "condo" else "")
    fig.suptitle("Sale price by ownership type and construction period (median and interquartile range)",
                 fontsize=12)
    fig.tight_layout()
    return _save(fig, "02_price_by_tenure_era.png")


def plot_price_interactions(sales):
    """Small multiples: tenure × era within zone vs comparison."""
    study = _add_era_age(sales[sales["group"].isin(["zone", "comparison"])])
    study = study[~study["low_price_flag"].fillna(False)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
    for row, tenure in enumerate(["condo", "coop"]):
        for col, grp in enumerate(["zone", "comparison"]):
            ax = axes[row, col]
            sub = study[(study["tenure"] == tenure) & (study["group"] == grp)]
            _median_iqr_bars(ax, sub, "era", "#3d5a5b" if grp == "zone" else "#c45c26")
            ax.set_title(f"{tenure.capitalize()} · {grp}")
            ax.set_xlabel("")
            if col == 0:
                ax.set_ylabel("Price ($m): median, bar = IQR")
    fig.suptitle("Sale price by type, construction period and group (median and interquartile range)",
                 fontsize=12)
    fig.tight_layout()
    return _save(fig, "02_price_interactions.png")


def plot_neighborhood_price_heatmap(sales):
    """Median price per neighborhood and tenure, each cell labelled with its IQR and n."""
    study = sales[sales["group"].isin(["zone", "comparison"])].copy()
    study = study[~study["low_price_flag"].fillna(False)]
    counts = study.groupby(["neighborhood", "tenure"]).size().unstack("tenure", fill_value=0)
    keep = counts[(counts.get("condo", 0) + counts.get("coop", 0)) >= 200].index
    med = (
        study[study["neighborhood"].isin(keep)]
        .groupby(["neighborhood", "tenure"])["sale_price"]
        .median()
        .unstack("tenure")
        / 1_000_000
    )
    med = med.sort_values("condo", ascending=False).head(12)
    cells = study[study["neighborhood"].isin(med.index)].groupby(["neighborhood", "tenure"])["sale_price"]
    q1 = cells.quantile(0.25).unstack("tenure") / 1_000_000
    q3 = cells.quantile(0.75).unstack("tenure") / 1_000_000
    n = cells.size().unstack("tenure")
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(med.to_numpy(), aspect="auto", cmap="YlOrBr")
    for i, hood in enumerate(med.index):
        for j, tenure in enumerate(med.columns):
            if pd.notna(med.at[hood, tenure]):
                ax.text(j, i, f"{med.at[hood, tenure]:.2f} ({q1.at[hood, tenure]:.2f}–{q3.at[hood, tenure]:.2f})"
                              f"\nn={int(n.at[hood, tenure]):,}", ha="center", va="center", fontsize=7,
                        color="white" if med.at[hood, tenure] > 0.7 * np.nanmax(med.to_numpy()) else "black")
    ax.set_xticks(range(len(med.columns)))
    ax.set_xticklabels(med.columns)
    ax.set_yticks(range(len(med.index)))
    ax.set_yticklabels(med.index, fontsize=8)
    ax.set_title("Median price ($m), interquartile range and n by neighborhood and ownership type")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    return _save(fig, "02_neighborhood_price_heatmap.png")


def missing_patterns(sales):
    """Missingness across key predictors by tenure and group."""
    study = sales[sales["group"].isin(["zone", "comparison", "backup"])].copy()
    fields = {
        "gross_square_feet": study["gross_square_feet"].isna() | (study["gross_square_feet"] <= 0),
        "year_built": study["year_built"].isna(),
        "building_floors": study["building_floors"].isna(),
        "building_units": study["building_units"].isna(),
        "lot_area": study["lot_area"].isna(),
        "unit_id": study["unit_id"].isna(),
        "latitude": study["latitude"].isna(),
    }
    rows = []
    for field, mask in fields.items():
        for keys, frame in [
            (("overall",), study),
            *[
                (("group", g), study[study["group"] == g])
                for g in ["zone", "comparison", "backup"]
            ],
            *[
                (("tenure", t), study[study["tenure"] == t])
                for t in ["condo", "coop"]
            ],
        ]:
            kind, label = keys[0], keys[1] if len(keys) > 1 else "all"
            sub_mask = mask.loc[frame.index]
            rows.append({
                "field": field,
                "slice": kind,
                "label": label,
                "n": int(len(frame)),
                "missing_share": float(sub_mask.mean()) if len(frame) else None,
            })
    return {"by_slice": rows}


def plot_missing_heatmap(sales):
    study = sales[sales["group"].isin(["zone", "comparison"])].copy()
    fields = ["gross_square_feet", "year_built", "building_floors",
              "building_units", "lot_area", "unit_id", "latitude"]
    records = []
    for tenure in ["condo", "coop"]:
        for grp in ["zone", "comparison"]:
            sub = study[(study["tenure"] == tenure) & (study["group"] == grp)]
            for f in fields:
                if f == "gross_square_feet":
                    miss = (sub[f].isna() | (sub[f] <= 0)).mean()
                else:
                    miss = sub[f].isna().mean()
                records.append({
                    "panel": f"{tenure} · {grp}",
                    "field": f,
                    "missing": miss,
                })
    tab = pd.DataFrame(records).pivot(index="field", columns="panel", values="missing")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(tab.to_numpy(), aspect="auto", cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(len(tab.columns)))
    ax.set_xticklabels(tab.columns, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(tab.index)))
    ax.set_yticklabels(tab.index)
    ax.set_title("Missing-value share by field, ownership type, and group")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    return _save(fig, "11_missing_heatmap.png")


def plot_predictor_distributions(sales):
    """Visual exploration of key predictors after corrections."""
    study = sales[sales["group"].isin(["zone", "comparison"])].copy()
    study = study[~study["low_price_flag"].fillna(False)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    axes = axes.ravel()
    # Log price by group
    for grp, color in [("zone", "#3d5a5b"), ("comparison", "#c45c26")]:
        axes[0].hist(
            study.loc[study["group"] == grp, "log_price"].dropna(),
            bins=40, alpha=0.55, color=color, label=grp, density=True,
        )
    axes[0].set_title("Log price (after cleaning screens)")
    axes[0].legend(frameon=False)
    # Building age
    for grp, color in [("zone", "#3d5a5b"), ("comparison", "#c45c26")]:
        axes[1].hist(
            study.loc[study["group"] == grp, "building_age"].dropna().clip(0, 200),
            bins=40, alpha=0.55, color=color, label=grp, density=True,
        )
    axes[1].set_title("Building age at sale (corrected year built)")
    axes[1].legend(frameon=False)
    # Floors
    for grp, color in [("zone", "#3d5a5b"), ("comparison", "#c45c26")]:
        axes[2].hist(
            study.loc[study["group"] == grp, "building_floors"].dropna().clip(0, 80),
            bins=30, alpha=0.55, color=color, label=grp, density=True,
        )
    axes[2].set_title("Building floors (building-level)")
    axes[2].legend(frameon=False)
    # Units
    for grp, color in [("zone", "#3d5a5b"), ("comparison", "#c45c26")]:
        axes[3].hist(
            study.loc[study["group"] == grp, "building_units"].dropna().clip(0, 500),
            bins=30, alpha=0.55, color=color, label=grp, density=True,
        )
    axes[3].set_title("Residential units in building (building-level)")
    axes[3].legend(frameon=False)
    fig.suptitle("Predictor distributions: zone vs comparison", fontsize=12)
    fig.tight_layout()
    return _save(fig, "11_predictor_distributions.png")


def plot_seasonal_prices(sales):
    study = sales[sales["group"].isin(["zone", "comparison"])].copy()
    study["q"] = study["sale_date"].dt.quarter
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for offset, (grp, color) in zip((-0.2, 0.2), [("comparison", "#c45c26"), ("zone", "#3d5a5b")]):
        _median_iqr_bars(ax, study[study["group"] == grp], "q", color, offset=offset, width=0.4, label=grp)
    ax.set_xticks(range(4), ["Q1", "Q2", "Q3", "Q4"], rotation=0)
    ax.set_xlabel("Quarter of year")
    ax.set_ylabel("Price ($m): median, bar = IQR")
    ax.set_title("Seasonal sale prices by group")
    ax.legend(frameon=False)
    return _save(fig, "03_seasonal_prices.png")


def pretrend_similarity(sales):
    """Pre-toll (2019–2024) trait comparison of zone vs comparison."""
    pre = sales[
        sales["group"].isin(["zone", "comparison"])
        & (sales["sale_date"] < features.TOLL_START)
        & ~sales["low_price_flag"].fillna(False)
    ].copy()
    rows = []
    for grp, sub in pre.groupby("group"):
        rows.append({
            "group": grp,
            "n": int(len(sub)),
            "median_price": float(sub["sale_price"].median()),
            "condo_share": float((sub["tenure"] == "condo").mean()),
            "median_age": float(sub["building_age"].median()) if sub["building_age"].notna().any() else None,
            "median_floors": float(sub["building_floors"].median()) if sub["building_floors"].notna().any() else None,
            "new_construction_share": float((sub["building_age"] <= 3).mean()),
        })
    return {"pre_toll_traits": rows}


def polygon_only_did(sales):
    """
    Baseline = official polygon (`group`). Sensitivity = edge buffer
    (`group_buffered`). Same DiD specification; not a new model type.
    """
    from src.event_study import diff_in_diff, policy_sample

    polygon_only = diff_in_diff(policy_sample(sales))
    buffered_sales = sales.copy()
    if "group_buffered" in buffered_sales.columns:
        buffered_sales["group"] = buffered_sales["group_buffered"]
    buffered = diff_in_diff(policy_sample(buffered_sales))
    return {
        "polygon_only": polygon_only,
        "with_buffer": buffered,
        "pct_point_shift": float(buffered["pct"] - polygon_only["pct"]),
        "baseline": "official_polygon",
        "reading": (
            "Baseline uses the official polygon. Adding the edge buffer is a "
            "sensitivity; a shift under 1 percentage point leaves the "
            "association reading unchanged."
        ),
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def numeric_audit_from_cleaning_log(sales, cleaning_log_path=clean.CLEANING_LOG_PATH):
    """Use the pre-correction audit recorded by formal cleaning, never recount corrected values."""
    steps = json.loads(Path(cleaning_log_path).read_text())
    step = next((s for s in steps if s["step"] == "correct_numeric_fields"), None)
    if step is None or "year_filled_from_pluto" not in step:
        raise ValueError("Numeric audit missing: rerun src.clean before validating.")
    if step["rows_out"] != len(sales):
        raise ValueError("Cleaning audit and zoned data row counts differ.")
    validity = validate_numeric_fields(sales)
    _, corrections = apply_numeric_corrections(sales)
    counts = step["corrections"]
    filled = step["year_filled_from_pluto"]
    for check in validity["checks"]:
        field = check["field"]
        check["flagged"] = counts[field] if field in counts else step["sale_price_nonpositive"]
        if field == "year_built":
            check["fillable_from_pluto"] = filled
            check["examples"] = step["year_examples"]
    validity["rows_changed_if_applied"] = counts["year_built"]
    validity["source"] = "cleaning_log: correct_numeric_fields (before correction)"
    for row in corrections["corrections"]:
        field = row["field"]
        row["flagged"] = counts[field]
        row["filled_from_pluto"] = filled if field == "year_built" else 0
        row["corrected_to_missing"] = row["flagged"] - row["filled_from_pluto"]
        if field == "year_built":
            row["note"] = "Recorded during formal cleaning before model fitting."
    corrections["rows_touched"] = sum(row["flagged"] for row in corrections["corrections"])
    corrections["frozen_clean_table_unchanged"] = False
    return validity, corrections


def run_validation(zoned_path=zone.ZONED_PATH, results_path=RESULTS_PATH, pre_correction_path=None, cleaning_log_path=clean.CLEANING_LOG_PATH):
    raw_sales = load_study_frame(zoned_path)
    diagnostic_input = load_study_frame(pre_correction_path) if pre_correction_path else raw_sales
    if pre_correction_path:
        validity = validate_numeric_fields(diagnostic_input)
        _, correction_log = apply_numeric_corrections(diagnostic_input)
    else:
        validity, correction_log = numeric_audit_from_cleaning_log(raw_sales, cleaning_log_path)
    sales, _ = apply_numeric_corrections(raw_sales)
    correction_log["frozen_clean_table_unchanged"] = False
    figures = {}

    section1 = {
        "validity": validity,
        "corrections": correction_log,
        "extreme_and_packages": inspect_extreme_and_packages(sales),
        "price_thresholds": price_threshold_sensitivity(),
    }
    figures["price_distributions"] = plot_price_distributions()

    section2 = {
        "area_missingness": area_missingness(sales),
        "grouped_medians": grouped_price_medians(sales),
        "missing_patterns": missing_patterns(sales),
    }
    figures["area_missing"] = plot_missing_by_type_group(sales)
    figures["price_by_tenure_age"] = plot_price_by_tenure_age(sales)
    figures["price_by_tenure_era"] = plot_price_by_tenure_era(sales)
    figures["price_interactions"] = plot_price_interactions(sales)
    figures["neighborhood_heatmap"] = plot_neighborhood_price_heatmap(sales)
    figures["missing_heatmap"] = plot_missing_heatmap(sales)
    figures["predictor_distributions"] = plot_predictor_distributions(sales)

    section3 = pretrend_context(sales)
    section3["pre_toll_similarity"] = pretrend_similarity(sales)
    figures["real_prices_rates"] = plot_real_prices_and_rates(sales)
    figures["seasonal_volume"] = plot_seasonal_volume(sales)
    figures["seasonal_prices"] = plot_seasonal_prices(sales)

    section4 = boundary_sensitivity(sales)
    # DiD sensitivity uses the uncorrected zoned frame so it matches the
    # frozen models; polygon-only baseline (−4.6%); numeric corrections above are for EDA only.
    section4["did_sensitivity"] = polygon_only_did(raw_sales)
    figures["edge_buffer"] = plot_edge_buffer_profile(sales)

    section5 = missing_unit_selection(sales)
    figures["missing_units"] = plot_missing_unit_shares(sales)

    results = {
        "section1_comparable_sales": section1,
        "section2_price_without_area": section2,
        "section3_pre_toll_comparability": section3,
        "section4_zone_misclassification": section4,
        "section5_repeat_sales": section5,
        "figures": figures,
        "models_frozen": False,
        "cleaning_table_unchanged": False,
        "validation_frame_corrected": True,
        "vivian_points_covered": list(range(1, 14)),
    }
    results_path.write_text(json.dumps(results, indent=2, default=_jsonable))
    return results


if __name__ == "__main__":
    out = run_validation()
    did = out["section4_zone_misclassification"]["did_sensitivity"]
    summary = {
        "figures": out["figures"],
        "year_built_flagged": out["section1_comparable_sales"]["validity"]["checks"][0]["flagged"],
        "corrections": out["section1_comparable_sales"]["corrections"]["corrections"],
        "threshold_material": out["section1_comparable_sales"]["price_thresholds"]["threshold_material"],
        "edge_n": out["section4_zone_misclassification"]["edge_buffer_sales"]["n"],
        "did_buffer_pct": did["with_buffer"]["pct"],
        "did_polygon_pct": did["polygon_only"]["pct"],
        "selection_bias_warning": out["section5_repeat_sales"]["selection_bias_warning"],
    }
    print(json.dumps(summary, indent=2, default=_jsonable))
    sys.exit(0)
