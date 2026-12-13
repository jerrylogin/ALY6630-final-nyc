"""
NYC congestion pricing and Manhattan sale prices - gold layer.

Builds small, presentation-ready tables in data/gold/ from the silver sales
table (data/silver/sales_zoned.parquet) and the analysis result files in
reports/. The dashboard reads only these tables, and they are kept in git, so
the dashboard and the CI checks run without the raw data.

Tables (one row per ...):
    price_quarterly.csv     group x tenure x quarter: median price, IQR, n
    sales_points.parquet    zone or comparison sale with coordinates (map)
    zone_polygon.geojson    the official congestion zone boundary
    did_ledger.csv          DiD specification: estimate, CI, p, role
    placebos.csv            placebo start date: estimate, CI, p
    event_study.csv         quarter: zone-minus-comparison coefficient, CI
    assumptions.csv         DiD assumption: verdict
    model_metrics.csv       model: CV mean, 2024 RMSE, MAE, R²
    feature_importance.csv  feature: permutation importance, mean |SHAP|
    cleaning_steps.csv      cleaning step: rows in, rows out, removed
    missingness.csv         group x tenure x field: share missing
    complaints_311.csv      quarter: 311 traffic-topic coefficient, CI

Functions:
    price_quarterly, sales_points   - aggregates from the silver sales
    did_ledger, placebos, event_study, assumptions
                                    - policy results as tables
    model_metrics, feature_importance
                                    - model results as tables
    cleaning_steps, missingness     - data quality tables
    complaints_311                  - 311 event study as a table
    build_gold                      - all of the above, written to data/gold/

Run:
    python -m src.gold
"""

# Standard library imports
import json
import shutil
import sys

# Third-party imports
import numpy as np
import pandas as pd

# Local imports
from src import features, ingest, layers, zone


GOLD_DIR = layers.GOLD_DIR
REPORTS_DIR = layers.PROJECT_DIR / "reports"
STUDY_GROUPS = ["zone", "comparison", "backup"]
MISSING_FIELDS = ["gross_square_feet", "residential_units", "year_built",
                  "building_units", "building_floors", "lot_area"]
MODEL_NAMES = {"linear": "Linear (ridge)", "random_forest": "Random forest", "xgboost": "XGBoost"}


def _read_json(name, reports_dir=REPORTS_DIR):
    with open(reports_dir / f"{name}.json") as handle:
        return json.load(handle)


def _study_sales(sales):
    """Sales in the study groups with the low-price flag removed, with time columns."""
    frame = sales[sales["group"].isin(STUDY_GROUPS) & ~sales["low_price_flag"]]
    return features.add_features(frame)


def price_quarterly(sales):
    """Median sale price with quartiles and count by group, tenure and quarter."""
    frame = _study_sales(sales)
    grouped = frame.groupby(["group", "tenure", "quarter"], observed=True)["sale_price"]
    table = grouped.agg(median="median", q1=lambda s: s.quantile(0.25),
                        q3=lambda s: s.quantile(0.75), n="size").reset_index()
    table[["median", "q1", "q3"]] = table[["median", "q1", "q3"]].round().astype("int64")
    table["quarter_start"] = pd.PeriodIndex(table["quarter"], freq="Q").start_time.date
    return table.sort_values(["group", "tenure", "quarter"]).reset_index(drop=True)


def sales_points(sales):
    """One row per zone or comparison sale with coordinates, for the map."""
    frame = _study_sales(sales)
    frame = frame[frame["group"].isin(["zone", "comparison"])
                  & frame["latitude"].notna() & frame["longitude"].notna()]
    points = frame[["latitude", "longitude", "group", "tenure", "neighborhood", "year", "sale_price"]].copy()
    points["latitude"] = points["latitude"].astype(float).round(5)
    points["longitude"] = points["longitude"].astype(float).round(5)
    points["sale_price"] = points["sale_price"].astype("int64")
    return points.reset_index(drop=True)


def _estimate_row(name, est, role):
    low, high = est["ci_pct"]
    return {"specification": name, "role": role, "estimate_pct": est["pct"],
            "ci_low_pct": low, "ci_high_pct": high, "p": est.get("p"),
            "clusters": est.get("clusters")}


def did_ledger(policy):
    """Every DiD estimate in the report with the role it was given in advance."""
    did, rob, supp = policy["diff_in_diff"], policy["robustness"], policy["supplementary"]
    reweighted = policy["diagnostics"]["parallel_trends"].get("reweighted_did")
    specs = [
        ("Baseline: official polygon", did, "headline"),
        ("Same estimate, wild cluster bootstrap interval", rob.get("wild_cluster_bootstrap"), "uncertainty"),
        ("Sales from 2023 on", supp.get("did_from_2023"), "supplementary"),
        ("Cross-fitted residual DiD", supp.get("did_residual"), "supplementary"),
        ("With 0.004° edge buffer", rob.get("with_edge_buffer"), "sensitivity"),
        ("Drop 59th–60th St strip", rob.get("drop_59_60_strip"), "sensitivity"),
        ("Drop new construction (age ≤ 3)", rob.get("drop_new_construction"), "sensitivity"),
        ("Drop 2025Q1", rob.get("drop_2025q1"), "sensitivity"),
        ("Drop 2020", rob.get("drop_2020"), "sensitivity"),
        ("Condominiums only", rob.get("condo_only"), "sensitivity"),
        ("Co-ops only", rob.get("coop_only"), "sensitivity"),
        ("Reweighted comparison mix", reweighted, "diagnostic"),
        ("Backup comparison (Brooklyn, Queens)", rob.get("backup_comparison"), "sensitivity"),
    ]
    table = pd.DataFrame([_estimate_row(name, est, role) for name, est, role in specs if est])
    table["clusters"] = table["clusters"].astype("Int64")
    return table


def placebos(policy):
    """Placebo toll start dates before 2025, each estimated on pre-toll sales."""
    rows = policy["diagnostics"]["parallel_trends"]["placebos"]
    table = pd.DataFrame([{"placebo_start": r["date"], "estimate_pct": r["pct"],
                           "ci_low_pct": r["ci_pct"][0], "ci_high_pct": r["ci_pct"][1], "p": r["p"]}
                          for r in rows])
    actual = policy["diff_in_diff"]
    actual_row = {"placebo_start": str(features.TOLL_START.date()) + " (actual)",
                  "estimate_pct": actual["pct"], "ci_low_pct": actual["ci_pct"][0],
                  "ci_high_pct": actual["ci_pct"][1], "p": actual["p"]}
    return pd.concat([table, pd.DataFrame([actual_row])], ignore_index=True)


def _event_table(rows):
    table = pd.DataFrame(rows)
    for column in ("coef", "ci_low", "ci_high"):
        table[f"{column}_pct"] = 100 * np.expm1(table[column])
    return table[["quarter", "coef_pct", "ci_low_pct", "ci_high_pct"]]


def event_study(policy):
    """Zone-minus-comparison price gap by quarter, relative to the reference quarter."""
    return _event_table(policy["event_study"])


def assumptions(policy):
    """Verdict for each DiD assumption."""
    labels = {"parallel_trends": "Parallel trends", "no_anticipation": "No anticipation",
              "no_spillover": "No spillover", "composition": "Stable composition"}
    return pd.DataFrame([{"assumption": labels.get(key, key), "verdict": value["verdict"]}
                         for key, value in policy["diagnostics"].items()])


def model_metrics(models):
    """Selected setting, CV mean and 2024 holdout scores for each model."""
    rows = []
    for key, label in MODEL_NAMES.items():
        best = min(models[key]["cv"], key=lambda r: r["rmse_mean"])
        params = ", ".join(f"{k.replace('model__', '')}={v}" for k, v in best["params"].items())
        test = models[key]["test_2024"]
        rows.append({"model": label, "selected": params, "cv_rmse_mean": best["rmse_mean"],
                     "rmse_2024": test["rmse"], "mae_2024": test["mae"], "r2_2024": test["r2"]})
    return pd.DataFrame(rows)


def feature_importance(diagnostics):
    """Permutation importance and mean absolute SHAP for the XGBoost model on 2024 sales."""
    table = pd.DataFrame(diagnostics["importance_xgboost"])
    return table.sort_values("permutation_rmse_increase", ascending=False).reset_index(drop=True)


def cleaning_steps(log):
    """Rows in, rows out and rows removed at each cleaning step."""
    rows = [{"step": s["step"], "rows_in": s.get("rows_in", s["rows_out"]),
             "rows_out": s["rows_out"], "removed": s.get("dropped", 0)} for s in log]
    return pd.DataFrame(rows)


def missingness(sales):
    """Share of sales missing each numeric field, by group and tenure."""
    frame = _study_sales(sales)
    present = [f for f in MISSING_FIELDS if f in frame.columns]
    missing = frame[present].isna()
    if "gross_square_feet" in present:
        missing["gross_square_feet"] |= frame["gross_square_feet"].fillna(0) <= 0
    missing[["group", "tenure"]] = frame[["group", "tenure"]]
    table = missing.groupby(["group", "tenure"], observed=True)[present].mean()
    return table.reset_index().melt(id_vars=["group", "tenure"], var_name="field", value_name="share_missing")


def complaints_311(text311):
    """Quarterly 311 traffic-topic gap, zone minus comparison (Poisson event study)."""
    return _event_table(text311["event_study"])


def build_gold(zoned_path=zone.ZONED_PATH, reports_dir=REPORTS_DIR, gold_dir=GOLD_DIR,
               polygon_path=ingest.ZONE_PATH):
    """Write every gold table; return {file name: row count}."""
    gold_dir.mkdir(parents=True, exist_ok=True)
    sales = pd.read_parquet(zoned_path)
    policy = _read_json("policy_results", reports_dir)
    tables = {
        "price_quarterly.csv": price_quarterly(sales),
        "did_ledger.csv": did_ledger(policy),
        "placebos.csv": placebos(policy),
        "event_study.csv": event_study(policy),
        "assumptions.csv": assumptions(policy),
        "model_metrics.csv": model_metrics(_read_json("model_results", reports_dir)),
        "feature_importance.csv": feature_importance(_read_json("model_diagnostics", reports_dir)),
        "cleaning_steps.csv": cleaning_steps(_read_json("cleaning_log", reports_dir)),
        "missingness.csv": missingness(sales),
        "complaints_311.csv": complaints_311(_read_json("text311_results", reports_dir)),
    }
    counts = {}
    for name, table in tables.items():
        table.to_csv(gold_dir / name, index=False, float_format="%.4f")
        counts[name] = len(table)
    points = sales_points(sales)
    points.to_parquet(gold_dir / "sales_points.parquet", index=False)
    counts["sales_points.parquet"] = len(points)
    shutil.copyfile(polygon_path, gold_dir / "zone_polygon.geojson")
    return counts


def main():
    counts = build_gold()
    for name, rows in counts.items():
        print(f"{name:26s} {rows:>7,d} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
