"""
NYC congestion pricing and Manhattan sale prices - policy models.

Steps 2 and 3 of the modeling plan, plus the robustness checks:

    residuals       cross-fitted price-model residuals: each pre-period
                    year is predicted by a model trained on the other
                    pre-period years, 2025 by a model trained on all of
                    2019-2024. Every residual is out of sample, so the
                    pre and post residuals are on the same footing.
    event_study     residual on zone x quarter dummies with quarter fixed
                    effects; 2024Q3 is the reference quarter.
    diff_in_diff    log price ~ zone + zone x post + controls + quarter FE.
    repeat_sales    same unit sold before and after; Bailey-Muth-Nourse
                    quarter index plus zone x post on the price change.
    robustness      pre-trend slope test, placebo launch 2023-01-01, drop
                    2025Q1, drop 2020, condo/co-op split, backup comparison,
                    and the minimum detectable effect.
    diagnostics     the four DiD assumptions, each with a verdict:
                    parallel trends (condo/co-op pre-trends, several
                    placebo dates, reweighted pre-trend), no anticipation
                    (2024H2 term, alternative start dates, event study with
                    reference 2023Q3), no spillover (near vs far comparison
                    sales, boundary donuts) and composition stability
                    (zone x post on the sale mix). A verdict is a warning
                    sign or the absence of one, never proof that an
                    assumption holds.
    supplementary   reported next to the baseline DiD, whatever they show:
                    the DiD on sales from 2023 on, and the DiD on
                    cross-fitted residuals.

All standard errors are clustered by neighborhood.

Run from final_nyc/:
    python -m src.event_study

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
import statsmodels.api as sm
import statsmodels.formula.api as smf

# Local imports
from src import features, model, zone


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_PATH = model.REPORTS_DIR / "policy_results.json"
EVENT_CHART_PATH = model.FIGURES_DIR / "event_study.png"

PRE_YEARS = range(2019, 2025)
POST_YEAR = 2025
PLACEBO_START = pd.Timestamp("2023-01-01")
# 80% power at a two-sided 5% test: 1.96 + 0.84.
MDE_MULTIPLIER = 2.8
DID_CONTROLS = "C(category_code) + C(age_band)"
ALPHA = 0.05
# Between ALPHA and this level, or with fewer clusters than
# MIN_CLUSTERS, a check is reported as inconclusive.
ALPHA_INCONCLUSIVE = 0.10
MIN_CLUSTERS = 10
WARNING = "warning"
INCONCLUSIVE = "inconclusive"
NO_CLEAR_EVIDENCE = "no clear evidence of a violation"
SHORT_WINDOW_START = pd.Timestamp("2023-01-01")

# Diagnostics settings (PLAN.md, change plan step 0b).
PLACEBO_DATES = ["2021-01-01", "2021-07-01", "2022-01-01", "2022-07-01",
                 "2023-01-01", "2023-07-01"]
TOLL_PAUSED = features.KEY_DATES["Toll paused"]
TOLL_REVIVED = features.KEY_DATES["Toll revived at $9"]
DIAGNOSTIC_REFERENCE = "2023Q3"
NEAR_BOUNDARY_M = 400
DONUTS_M = [200, 400]
NEW_CONSTRUCTION_AGE = 3
DIAGNOSTIC_EVENT_CHART_PATH = model.FIGURES_DIR / "diagnostics_event_study_ref2023Q3.png"
PLACEBO_CHART_PATH = model.FIGURES_DIR / "diagnostics_placebos.png"


def pct(beta):
    """Log-point coefficient -> percent change."""
    return float(np.expm1(beta) * 100)


# ---------------------------------------------------------------------------
# Residuals
# ---------------------------------------------------------------------------
def cross_fitted_residuals(frame, name, params, numeric=None):
    """
    residual = log price - out-of-sample prediction, for every row.

    Pre-period year y: model trained on the other pre-period years.
    2025: model trained on all pre-period years.
    """
    frame = frame.copy()
    frame["predicted"] = np.nan
    pre = frame["year"].isin(PRE_YEARS)
    for year in sorted(frame["year"].unique()):
        target = frame["year"] == year
        train = frame[pre & ~target]
        pipe = model.make_pipeline(name, numeric).set_params(**params)
        pipe.fit(*model._xy(train, numeric))
        frame.loc[target, "predicted"] = pipe.predict(model._xy(frame[target], numeric)[0])
    frame["residual"] = frame["log_price"] - frame["predicted"]
    return frame


# ---------------------------------------------------------------------------
# Regressions
# ---------------------------------------------------------------------------
def _cluster_fit(formula, frame, cluster="neighborhood", weights=None):
    """OLS (or WLS when weights name a column) with SEs clustered by neighborhood."""
    frame = frame.reset_index(drop=True)
    if weights is None:
        regression = smf.ols(formula, data=frame)
    else:
        regression = smf.wls(formula, data=frame, weights=frame[weights])
    return regression.fit(cov_type="cluster",
                          cov_kwds={"groups": pd.factorize(frame[cluster])[0]})


def event_study(frame, outcome="residual", reference=features.REFERENCE_QUARTER):
    """
    Zone x quarter coefficients relative to the reference quarter.

    Returns
    -------
    tuple (pd.DataFrame, dict)
        One row per quarter (coef, ci_low, ci_high; 0 for the reference),
        and the pre-trend test (see pre_trend_test).
    """
    frame = frame.copy()
    quarters = sorted(frame["quarter"].unique())
    terms = []
    for q in quarters:
        if q == reference:
            continue
        column = f"zq_{q}"
        frame[column] = ((frame["quarter"] == q) & frame["treated"]).astype(int)
        terms.append(column)
    fit = _cluster_fit(f"{outcome} ~ treated + C(quarter) + " + " + ".join(terms), frame)

    ci = fit.conf_int()
    rows = []
    for q in quarters:
        column = f"zq_{q}"
        if q == reference:
            rows.append({"quarter": q, "coef": 0.0, "ci_low": 0.0, "ci_high": 0.0})
        else:
            rows.append({"quarter": q, "coef": fit.params[column],
                         "ci_low": ci.loc[column, 0], "ci_high": ci.loc[column, 1]})
    return pd.DataFrame(rows), pre_trend_test(frame, outcome, reference)


def pre_trend_test(frame, outcome="residual", reference=features.REFERENCE_QUARTER, weights=None):
    """
    Does the zone-comparison gap drift before the reference quarter?

    A joint test of all ~22 pre-period event-study coefficients is not
    reliable with ~30 neighborhood clusters (the clustered covariance has
    rank below the number of restrictions), so this tests one number
    instead: the slope of treated x quarter_index over the pre-period,
    in log points per year.
    """
    pre = frame[frame["quarter"] < reference]
    fit = _cluster_fit(f"{outcome} ~ treated + C(quarter) + treated:quarter_index", pre,
                       weights=weights)
    term = "treated:quarter_index"
    return {"slope_per_year": float(fit.params[term] * 4), "se_per_year": float(fit.bse[term] * 4),
            "p": float(fit.pvalues[term])}


def diff_in_diff(frame, post_column="post", outcome="log_price", controls=DID_CONTROLS,
                 weights=None):
    """
    The headline zone x post coefficient, in log points and percent,
    with the minimum detectable effect from its standard error.

    controls="" drops the building controls (used when the outcome is
    itself part of the sale mix); weights names a weight column.
    """
    extra = f" + {controls}" if controls else ""
    fit = _cluster_fit(f"{outcome} ~ treated + treated:{post_column}{extra} + C(quarter)",
                       frame, weights=weights)
    term = f"treated:{post_column}"
    beta, se = fit.params[term], fit.bse[term]
    return {"coef": float(beta), "se": float(se), "p": float(fit.pvalues[term]),
            "pct": pct(beta), "ci_pct": [pct(beta - 1.96 * se), pct(beta + 1.96 * se)],
            "mde_pct": pct(MDE_MULTIPLIER * se), "n": int(fit.nobs),
            "clusters": int(frame["neighborhood"].nunique())}


def repeat_sale_pairs(frame):
    """
    Consecutive sales of the same unit_id: one row per pair with the
    log price change and both quarters.
    """
    sales = frame.dropna(subset=["unit_id"]).sort_values(["unit_id", "sale_date"])
    nxt = sales.groupby("unit_id").shift(-1)
    pairs = pd.DataFrame({
        "unit_id": sales["unit_id"], "treated": sales["treated"],
        "neighborhood": sales["neighborhood"],
        "q1": sales["quarter"], "q2": nxt["quarter"],
        "dlog": nxt["log_price"] - sales["log_price"],
        "post2": nxt["post"], "post1": sales["post"],
    }).dropna(subset=["q2"])
    # Same-quarter resales are mostly flips or recording duplicates.
    return pairs[pairs["q1"] != pairs["q2"]].reset_index(drop=True)


def repeat_sales(frame, reference=features.REFERENCE_QUARTER):
    """
    Bailey-Muth-Nourse regression with a zone x post term:
        dlog = sum_q delta_q (D_q2 - D_q1) + b0*treated + b1*treated*post2
    on pairs whose first sale is before the toll.
    """
    pairs = repeat_sale_pairs(frame)
    pairs = pairs[pairs["post1"] == 0].reset_index(drop=True)
    quarters = sorted((set(pairs["q1"]) | set(pairs["q2"])) - {reference})
    index = pd.DataFrame(0.0, index=pairs.index, columns=[f"d_{q}" for q in quarters])
    for q in quarters:
        index[f"d_{q}"] = (pairs["q2"] == q).astype(float) - (pairs["q1"] == q).astype(float)
    x = pd.concat([index, pairs["treated"].astype(float).rename("treated"),
                   (pairs["treated"] * pairs["post2"]).astype(float).rename("treated_post")], axis=1)
    fit = sm.OLS(pairs["dlog"], x).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(pairs["neighborhood"])[0]})
    beta, se = fit.params["treated_post"], fit.bse["treated_post"]
    return {"coef": float(beta), "se": float(se), "p": float(fit.pvalues["treated_post"]),
            "pct": pct(beta), "mde_pct": pct(MDE_MULTIPLIER * se),
            "pairs": len(pairs), "post_pairs": int(pairs["post2"].sum())}


# ---------------------------------------------------------------------------
# Samples and robustness
# ---------------------------------------------------------------------------
def policy_sample(sales, comparison="comparison"):
    """Zone vs one comparison group, low-price flags dropped, treated flag added."""
    frame = sales[sales["group"].isin(["zone", comparison]) & ~sales["low_price_flag"]].copy()
    frame["treated"] = (frame["group"] == "zone").astype(int)
    decade = (frame["year_built"] // 10 * 10).astype("Int64").astype("string")
    frame["age_band"] = decade.fillna("unknown")
    return frame.reset_index(drop=True)


def wild_cluster_bootstrap(frame, post_column="post", outcome="log_price",
                           controls=DID_CONTROLS, cluster="neighborhood",
                           n_boot=399, seed=42):
    """
    Wild cluster bootstrap (Rademacher) CI for the zone x post coefficient.

    ~30 neighborhood clusters make conventional clustered SEs fragile; the
    percentile interval from re-fitting on cluster-weighted residuals is the
    preferred uncertainty for the headline association.
    """
    extra = f" + {controls}" if controls else ""
    formula = f"{outcome} ~ treated + treated:{post_column}{extra} + C(quarter)"
    term = f"treated:{post_column}"
    fit = _cluster_fit(formula, frame)
    beta = float(fit.params[term])
    fitted = fit.fittedvalues.to_numpy()
    resid = fit.resid.to_numpy()
    groups = pd.factorize(frame[cluster])[0]
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    # With a fixed design, OLS is linear in y. The relevant row of the
    # fitted design pseudoinverse reproduces each full refit exactly
    # (up to floating-point rounding), avoiding 399 formula rebuilds.
    term_row = fit.model.pinv_wexog[fit.model.exog_names.index(term)]
    contribution = np.bincount(groups, weights=term_row * resid, minlength=len(unique))
    for b in range(n_boot):
        weights = rng.choice([-1.0, 1.0], size=len(unique))
        boots[b] = beta + weights @ contribution
    boots = boots[np.isfinite(boots)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "coef": beta,
        "pct": pct(beta),
        "ci_pct": [pct(lo), pct(hi)],
        "n_boot": int(len(boots)),
        "n_clusters": int(len(unique)),
        "seed": seed,
    }


def robustness(frame, backup_frame, buffered_frame=None, strip_mask=None):
    """Headline sensitivities; none of these replace the polygon baseline."""
    placebo = frame[frame["year"].isin(PRE_YEARS)].copy()
    placebo["placebo_post"] = (placebo["sale_date"] >= PLACEBO_START).astype(int)
    out = {
        "placebo_2023": diff_in_diff(placebo, post_column="placebo_post"),
        "drop_2025q1": diff_in_diff(frame[frame["quarter"] != "2025Q1"]),
        "drop_2020": diff_in_diff(frame[frame["year"] != 2020]),
        "condo_only": diff_in_diff(frame[frame["tenure"] == "condo"]),
        "coop_only": diff_in_diff(frame[frame["tenure"] == "coop"]),
        "backup_comparison": diff_in_diff(backup_frame),
        "drop_new_construction": diff_in_diff(
            frame[~(frame["building_age"].notna() & (frame["building_age"] <= NEW_CONSTRUCTION_AGE))]
        ),
        "wild_cluster_bootstrap": wild_cluster_bootstrap(frame),
    }
    if buffered_frame is not None:
        out["with_edge_buffer"] = diff_in_diff(buffered_frame)
    if strip_mask is not None:
        # strip_mask aligns to the full sales index before policy_sample; callers
        # pass a boolean series on the policy frame instead when already sampled.
        out["drop_59_60_strip"] = diff_in_diff(frame.loc[~strip_mask])
    return out


def plot_event_study(coefs, path=EVENT_CHART_PATH, reference=features.REFERENCE_QUARTER):
    """Zone-comparison gap by quarter with 95% CIs and the key dates."""
    import matplotlib.pyplot as plt

    x = np.arange(len(coefs))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.fill_between(x, coefs["ci_low"] * 100, coefs["ci_high"] * 100, color="#4C78A8", alpha=0.2,
                    linewidth=0)
    ax.plot(x, coefs["coef"] * 100, color="#4C78A8", marker="o", markersize=3, linewidth=1.5)
    positions = {q: i for i, q in enumerate(coefs["quarter"])}
    for label, date in features.KEY_DATES.items():
        q = str(date.to_period("Q"))
        if q in positions:
            ax.axvline(positions[q], color="#555555", linestyle="--", linewidth=0.8)
            ax.annotate(label, (positions[q], ax.get_ylim()[1]), rotation=90, va="top",
                        ha="right", fontsize=8, color="#555555")
    ax.set_xticks(x[::2], coefs["quarter"].iloc[::2], rotation=90, fontsize=8)
    ax.set_ylabel("Zone minus comparison (log points x 100)")
    ax.set_title(f"Event study: price residual gap, reference {reference}")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Assumption diagnostics
# ---------------------------------------------------------------------------
def verdict(p_values, clusters=None):
    """
    Verdict for a group of checks, from their p-values:
        warning                           any p <= ALPHA
        inconclusive                      any p <= ALPHA_INCONCLUSIVE, or
                                          fewer than MIN_CLUSTERS clusters
        no clear evidence of a violation  otherwise
    Not significant does not mean the assumption holds.
    """
    if min(p_values) <= ALPHA:
        return WARNING
    if min(p_values) <= ALPHA_INCONCLUSIVE or (clusters is not None and clusters < MIN_CLUSTERS):
        return INCONCLUSIVE
    return NO_CLEAR_EVIDENCE


def placebo_dates(frame, dates=PLACEBO_DATES, end=TOLL_PAUSED):
    """
    One DiD per fake start date, on sales before `end` only (so the 2024
    pause and revival cannot leak in).

    Returns
    -------
    list of dict
        date, coef, se, p, pct, ci_pct for each placebo date.
    """
    pre = frame[frame["sale_date"] < end].copy()
    rows = []
    for date in dates:
        pre["placebo_post"] = (pre["sale_date"] >= pd.Timestamp(date)).astype(int)
        result = diff_in_diff(pre, post_column="placebo_post")
        rows.append({"date": date, **{k: result[k] for k in ("coef", "se", "p", "pct", "ci_pct")}})
    return rows


def size_band(units):
    """Building residential units -> size band; unknown when missing."""
    bands = pd.cut(units, [0, 49, 199, np.inf], labels=["<50", "50-199", "200+"])
    return bands.astype("string").fillna("unknown")


def mix_weights(frame, cells=("category_code", "age_band", "size_band")):
    """
    Reweight comparison sales so that, within each year, their mix over
    `cells` matches the zone's mix. Zone sales keep weight 1; comparison
    sales in cell c of year y get share_zone(c, y) / share_comparison(c, y).
    Sales in cells that only one group has get weight 0 (common support).
    """
    keys = ["year", *cells]
    counts = frame.groupby(keys + ["treated"]).size().unstack("treated", fill_value=0)
    years = counts.index.get_level_values("year")
    totals = frame.groupby(["year", "treated"]).size().unstack("treated")
    zone_share = counts[1] / totals[1].reindex(years).to_numpy()
    comp_share = counts[0] / totals[0].reindex(years).to_numpy()
    both = (counts[0] > 0) & (counts[1] > 0)
    ratio = (zone_share / comp_share).where(both, 0).rename("ratio")
    zone_weight = both.astype(float).rename("zone_weight")
    joined = frame.join(ratio, on=keys).join(zone_weight, on=keys)
    return joined["ratio"].where(frame["treated"] == 0, joined["zone_weight"])


def parallel_trends(frame):
    """
    Condo and co-op pre-trends, placebo dates, and the reweighted pre-trend.

    The pre-trend slopes are on the price-model residuals, not on raw log
    price, so a flat residual trend does not by itself support the
    log-price DiD; the placebo dates use log price, like the baseline.
    """
    by_tenure = {tenure: pre_trend_test(part) for tenure, part in frame.groupby("tenure")}
    placebos = placebo_dates(frame)
    weighted = frame.assign(size_band=size_band(frame["building_units"]))
    weighted["mix_weight"] = mix_weights(weighted)
    weighted = weighted[weighted["mix_weight"] > 0]
    reweighted = pre_trend_test(weighted, weights="mix_weight")
    significant = sum(row["p"] <= ALPHA for row in placebos)
    checks = ([result["p"] for result in by_tenure.values()] + [reweighted["p"]]
              + [row["p"] for row in placebos])
    return {
        "pre_trend_by_tenure": by_tenure,
        "placebos": placebos,
        "placebos_significant": significant,
        "pre_trend_reweighted": reweighted,
        "reweighted_did": diff_in_diff(weighted, weights="mix_weight"),
        "verdict": verdict(checks),
    }


def anticipation(frame):
    """
    Zone x (pause to toll start) term next to zone x post, the DiD with the
    pause and the revival as alternative start dates, and the event study
    with a 2023 reference quarter.
    """
    frame = frame.copy()
    frame["anticipation"] = ((frame["sale_date"] >= TOLL_PAUSED)
                             & (frame["sale_date"] < features.TOLL_START)).astype(int)
    fit = _cluster_fit(f"log_price ~ treated + treated:anticipation + treated:post + {DID_CONTROLS}"
                       " + C(quarter)", frame)
    term = "treated:anticipation"
    window = {"coef": float(fit.params[term]), "se": float(fit.bse[term]),
              "p": float(fit.pvalues[term]), "pct": pct(fit.params[term])}
    alternatives = {}
    for label, date in (("start_2024_06_05", TOLL_PAUSED), ("start_2024_11_14", TOLL_REVIVED)):
        frame["alt_post"] = (frame["sale_date"] >= date).astype(int)
        alternatives[label] = diff_in_diff(frame, post_column="alt_post")
    coefs, pre_trend = event_study(frame, reference=DIAGNOSTIC_REFERENCE)
    return {"window_2024h2": window, "alternative_starts": alternatives,
            "event_study_ref_2023q3": coefs.to_dict(orient="records"),
            "pre_trend_ref_2023q3": pre_trend, "coefs": coefs,
            "verdict": verdict([window["p"]])}


def spillover(frame, polygon):
    """
    Near vs far comparison sales (near = within NEAR_BOUNDARY_M of the
    polygon) as a DiD of their own, and the main DiD with donuts that drop
    sales within each distance in DONUTS_M of the boundary on either side.
    """
    frame = frame.copy()
    frame["boundary_m"] = zone.boundary_distance_m(frame["longitude"], frame["latitude"], polygon)
    comparison = frame[(frame["treated"] == 0) & frame["boundary_m"].notna()].copy()
    comparison["treated"] = (comparison["boundary_m"] < NEAR_BOUNDARY_M).astype(int)
    near_far = diff_in_diff(comparison)
    near_far["near_sales"] = int(comparison["treated"].sum())
    main = diff_in_diff(frame)
    donuts = {}
    for metres in DONUTS_M:
        kept = frame[frame["boundary_m"].abs().ge(metres) | frame["boundary_m"].isna()]
        donuts[f"donut_{metres}m"] = {**diff_in_diff(kept), "dropped": len(frame) - len(kept)}
    # A donut estimate outside the main estimate's 95% CI is a warning sign.
    close = all(main["ci_pct"][0] <= d["pct"] <= main["ci_pct"][1] for d in donuts.values())
    result = verdict([near_far["p"]], clusters=near_far["clusters"])
    return {"near_vs_far_comparison": near_far, "donuts": donuts, "donuts_inside_main_ci": close,
            "verdict": result if close else WARNING}


def composition(frame):
    """
    Linear-probability DiD (zone x post, quarter FE, no building controls)
    on three parts of the sale mix: new construction, the top price
    quintile of the year, and condo. The top quintile is defined by the
    sale price itself, so a change in it cannot separate a change in
    what sold from a change in the price of comparable homes.
    """
    frame = frame.copy()
    frame["new_construction"] = (frame["building_age"] <= NEW_CONSTRUCTION_AGE).astype(int)
    quintile = frame.groupby("year")["sale_price"].transform(
        lambda prices: pd.qcut(prices.rank(method="first"), 5, labels=False))
    frame["top_quintile"] = (quintile == 4).astype(int)
    frame["condo"] = (frame["tenure"] == "condo").astype(int)
    results = {}
    for outcome in ("new_construction", "top_quintile", "condo"):
        result = diff_in_diff(frame, outcome=outcome, controls="")
        results[outcome] = {"coef_points": result["coef"] * 100, "se_points": result["se"] * 100,
                            "p": result["p"]}
    return {**results, "verdict": verdict([r["p"] for r in results.values()])}


def plot_placebos(placebos, main, path=PLACEBO_CHART_PATH):
    """Placebo DiD estimates with 95% CIs next to the main estimate."""
    import matplotlib.pyplot as plt

    labels = [row["date"][:7] for row in placebos] + ["2025-01 (actual)"]
    estimates = [row["pct"] for row in placebos] + [main["pct"]]
    lows = [row["ci_pct"][0] for row in placebos] + [main["ci_pct"][0]]
    highs = [row["ci_pct"][1] for row in placebos] + [main["ci_pct"][1]]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.axvline(0, color="#888888", linewidth=0.8)
    colors = ["#7f8c8d"] * len(placebos) + ["#c0392b"]
    for i in range(len(labels)):
        ax.plot([lows[i], highs[i]], [y[i], y[i]], color=colors[i], linewidth=2)
        ax.plot(estimates[i], y[i], "o", color=colors[i])
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Zone x post estimate (%) with 95% CI")
    ax.set_title("Placebo start dates vs the actual toll start")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def supplementary(frame):
    """
    The two supplementary estimates, fixed before their results were
    seen: the DiD on sales from SHORT_WINDOW_START on, and the DiD on the
    cross-fitted residuals.
    """
    return {"did_from_2023": diff_in_diff(frame[frame["sale_date"] >= SHORT_WINDOW_START]),
            "did_residual": diff_in_diff(frame, outcome="residual")}


def diagnostics(frame, polygon):
    """All four assumption checks; also draws their two charts."""
    trends = parallel_trends(frame)
    timing = anticipation(frame)
    plot_event_study(timing.pop("coefs"), path=DIAGNOSTIC_EVENT_CHART_PATH,
                     reference=DIAGNOSTIC_REFERENCE)
    plot_placebos(trends["placebos"], diff_in_diff(frame))
    return {"parallel_trends": trends, "no_anticipation": timing,
            "no_spillover": spillover(frame, polygon), "composition": composition(frame)}


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
def run_policy(zoned_path=zone.ZONED_PATH, results_path=RESULTS_PATH):
    """Residuals, event study, DiD, repeat sales, robustness, supplementary
    estimates and diagnostics; write results.

    Baseline treatment uses the official polygon (`group`). The edge-buffer
    assignment is a sensitivity only (`group_buffered`).
    """
    sales = features.add_features(pd.read_parquet(zoned_path))
    best = json.loads(model.RESULTS_PATH.read_text())
    name = best["best_model"]
    params = best[name]["best_params"]

    frame = policy_sample(sales)
    frame = cross_fitted_residuals(frame, name, params)
    coefs, pre_trend = event_study(frame)
    plot_event_study(coefs)

    # Buffer sensitivity: same controls, alternative group labels.
    buffered_sales = sales.copy()
    if "group_buffered" in buffered_sales.columns:
        buffered_sales["group"] = buffered_sales["group_buffered"]
    buffered_frame = policy_sample(buffered_sales)

    # 59–60 St strip: CB 107/108 sales that the official polygon puts in zone.
    strip_mask = (
        (frame["community_board"].astype("string").isin(["107", "108"]))
        & (frame["treated"] == 1)
    ) if "community_board" in frame.columns else pd.Series(False, index=frame.index)

    results = {
        "baseline_spec": {
            "treatment": "official_polygon",
            "comparison": "MN_107_108_outside_polygon",
            "reading": "association",
            "note": (
                "Baseline uses the official MTA polygon. Edge-buffer and "
                "other checks are sensitivities and do not replace the baseline."
            ),
        },
        "price_model": {"name": name, "params": params},
        "event_study": coefs.to_dict(orient="records"),
        "pre_trend_test": pre_trend,
        "diff_in_diff": diff_in_diff(frame),
        "repeat_sales": repeat_sales(frame),
        "robustness": robustness(
            frame,
            policy_sample(sales, comparison="backup"),
            buffered_frame=buffered_frame,
            strip_mask=strip_mask,
        ),
        "supplementary": supplementary(frame),
        "diagnostics": diagnostics(frame, zone.load_zone_polygon()),
    }
    results_path.write_text(json.dumps(results, indent=2, default=str))
    return results


if __name__ == "__main__":
    policy = run_policy()
    print(json.dumps({
        "baseline_spec": policy["baseline_spec"],
        "diff_in_diff": policy["diff_in_diff"],
        "wild_bootstrap": policy["robustness"]["wild_cluster_bootstrap"],
        "with_edge_buffer": policy["robustness"].get("with_edge_buffer"),
        "drop_new_construction": policy["robustness"]["drop_new_construction"],
        "repeat_sales": policy["repeat_sales"],
    }, indent=2))
    sys.exit(0)
