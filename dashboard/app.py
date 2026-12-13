"""
NYC congestion pricing and Manhattan sale prices - interactive dashboard.

Reads only the gold layer (data/gold/), so it runs without the raw data.

Run from the project folder:
    streamlit run dashboard/app.py
"""

# Standard library imports
import json
import math
from pathlib import Path

# Third-party imports
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


GOLD_DIR = Path(__file__).resolve().parents[1] / "data" / "gold"
REPO_URL = "https://github.com/jerrylogin/ALY6630-final-nyc"
TOLL_START = "2025-01-05"

# Fixed colour per study group (identity follows the group, never its rank).
GROUP_COLORS = {"zone": "#257de0", "comparison": "#f47230", "backup": "#00b894"}
GROUP_LABELS = {"zone": "Congestion zone", "comparison": "Upper West / East Side",
                "backup": "Downtown Brooklyn / LIC (backup)"}
TENURE_LABELS = {"condo": "Condominium", "coop": "Co-op"}
VERDICT_BADGES = {"warning": "⚠️ Warning", "inconclusive": "❔ Inconclusive",
                  "no clear evidence of a violation": "✅ No clear evidence of a violation"}
MAX_MAP_POINTS = 15_000


@st.cache_data
def load(name):
    """One gold table by file name."""
    path = GOLD_DIR / name
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".geojson":
        return json.loads(path.read_text())
    return pd.read_csv(path)


def _layout(fig, height=380, y_title=None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
                      yaxis_title=y_title, xaxis_title=None)
    fig.update_xaxes(showgrid=False)
    return fig


def _toll_line(fig, x=TOLL_START):
    fig.add_vline(x=x, line_dash="dot", line_color="#666666")
    fig.add_annotation(x=x, y=1, yref="paper", text="Toll starts", showarrow=False,
                       xanchor="left", font=dict(color="#666666", size=11))


# ---- pages ----------------------------------------------------------------------------------

def page_overview():
    ledger = load("did_ledger.csv")
    headline = ledger[ledger["role"] == "headline"].iloc[0]
    placebos = load("placebos.csv")
    pre = placebos[~placebos["placebo_start"].str.contains("actual")]
    models = load("model_metrics.csv").set_index("model")
    points = load("sales_points.parquet")

    st.markdown(
        "New York's congestion pricing began on **January 5, 2025** for Manhattan south of 60th Street. "
        "This dashboard asks whether apartment sale prices inside the zone changed relative to the "
        "Upper West and Upper East Sides, and how far the data can answer that.")
    c1, c2 = st.columns(2)
    c1.metric("Zone vs comparison", f"{headline['estimate_pct']:.1f}%",
              help="Difference-in-differences on log sale price, 2019–2025.")
    c2.metric("95% interval", f"{headline['ci_low_pct']:.1f} to {headline['ci_high_pct']:+.1f}%")
    c3, c4 = st.columns(2)
    c3.metric("Placebos with p < .05", f"{(pre['p'] < 0.05).sum()} of {len(pre)}",
              help="Fake toll start dates before 2025; a suitable comparison gives estimates near zero.")
    c4.metric("Sales compared", f"{len(points):,}")

    st.warning(
        "**How to read the headline.** The same comparison already shows relative declines of similar "
        "size in years before the toll existed (see *Policy comparison*). The comparison area is not a "
        "reliable stand-in for what the zone would have done without the toll, so the estimate is an "
        "association, not the effect of congestion pricing. It does not show that the toll had no effect.")

    st.subheader("How the data flows")
    st.graphviz_chart("""
        digraph {
          rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f4f4f4", fontname="Helvetica", fontsize=11];
          src [label="NYC Open Data\\nsales, MapPLUTO,\\nzone polygon, 311"];
          bronze [label="Bronze\\nraw pulls\\n(data/bronze)", fillcolor="#f3e3cf"];
          silver [label="Silver\\ncleaned, zoned sales\\n(data/silver)", fillcolor="#e6e6e6"];
          analysis [label="Analysis\\nprice models, DiD,\\nchecks"];
          gold [label="Gold\\naggregate tables\\n(data/gold)", fillcolor="#f6e7a8"];
          dash [label="This dashboard"]; report [label="Report\\nMD / Word / PDF"];
          src -> bronze -> silver -> analysis -> gold -> dash; analysis -> report;
        }""")
    st.caption(f"Every stage runs with `python -m src.pipeline`. Code and history: {REPO_URL}. "
               f"Price model used for adjustment: XGBoost, 2024 holdout R² {models.loc['XGBoost', 'r2_2024']:.2f}.")


def page_prices():
    prices = load("price_quarterly.csv")
    prices["quarter_start"] = pd.to_datetime(prices["quarter_start"])
    f1, f2, f3 = st.columns([2, 1, 2])
    groups = f1.multiselect("Groups", list(GROUP_LABELS), default=["zone", "comparison"],
                            format_func=GROUP_LABELS.get)
    tenure = f2.radio("Ownership", list(TENURE_LABELS), format_func=TENURE_LABELS.get, horizontal=True)
    years = f3.slider("Years", 2019, 2025, (2019, 2025))
    view = prices[prices["group"].isin(groups) & (prices["tenure"] == tenure)
                  & prices["quarter_start"].dt.year.between(*years)]
    if view.empty:
        st.info("Pick at least one group.")
        return

    fig = go.Figure()
    for group in GROUP_LABELS:
        part = view[view["group"] == group]
        if part.empty:
            continue
        color = GROUP_COLORS[group]
        fig.add_trace(go.Scatter(x=list(part["quarter_start"]) + list(part["quarter_start"][::-1]),
                                 y=list(part["q3"]) + list(part["q1"][::-1]), fill="toself",
                                 fillcolor=color, opacity=0.15, line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=part["quarter_start"], y=part["median"], name=GROUP_LABELS[group],
                                 line=dict(color=color, width=2), mode="lines+markers", marker=dict(size=6),
                                 customdata=part[["q1", "q3", "n"]],
                                 hovertemplate="median $%{y:,.0f}<br>IQR $%{customdata[0]:,.0f}–"
                                               "$%{customdata[1]:,.0f}<br>n = %{customdata[2]:,}"))
    _toll_line(fig)
    fig.update_yaxes(tickprefix="$", tickformat="~s")
    st.plotly_chart(_layout(fig, y_title="Median sale price"), use_container_width=True)
    st.caption("Line: median sale price per quarter. Band: interquartile range (25th–75th percentile). "
               "Sales below the lowest 1% of prices are excluded.")

    volume = px.bar(view, x="quarter_start", y="n", color="group", barmode="group",
                    color_discrete_map=GROUP_COLORS, labels={"n": "Sales", "group": ""})
    volume.for_each_trace(lambda t: t.update(name=GROUP_LABELS[t.name]))
    st.plotly_chart(_layout(volume, height=240, y_title="Sales per quarter"), use_container_width=True)
    with st.expander("Table"):
        st.dataframe(view.drop(columns="quarter_start"), hide_index=True, use_container_width=True)


def page_map():
    points = load("sales_points.parquet")
    polygon = load("zone_polygon.geojson")
    f1, f2, f3 = st.columns([1, 1, 2])
    year = f1.selectbox("Sale year", sorted(points["year"].unique()), index=None, placeholder="All years")
    tenure = f2.selectbox("Ownership", ["all", *TENURE_LABELS],
                          format_func=lambda t: "All" if t == "all" else TENURE_LABELS[t])
    low, high = f3.select_slider("Sale price", options=[0, 500_000, 1_000_000, 2_000_000, 5_000_000,
                                                        10_000_000, 1_000_000_000],
                                 value=(0, 1_000_000_000),
                                 format_func=lambda v: "no limit" if v == 1_000_000_000 else f"${v:,.0f}")
    view = points[points["sale_price"].between(low, high)]
    if year is not None:
        view = view[view["year"] == year]
    if tenure != "all":
        view = view[view["tenure"] == tenure]
    shown = view.sample(MAX_MAP_POINTS, random_state=0) if len(view) > MAX_MAP_POINTS else view

    fig = px.scatter_map(shown, lat="latitude", lon="longitude", color="group",
                         color_discrete_map=GROUP_COLORS, opacity=0.5, zoom=11.3,
                         category_orders={"group": ["zone", "comparison"]},
                         center={"lat": 40.755, "lon": -73.975}, map_style="carto-positron",
                         hover_data={"neighborhood": True, "year": True, "sale_price": ":$,.0f",
                                     "latitude": False, "longitude": False, "group": False})
    fig.update_traces(marker=dict(size=5))
    fig.for_each_trace(lambda t: t.update(name=GROUP_LABELS[t.name]))
    fig.update_layout(map_layers=[{"source": polygon, "type": "line", "color": "#191919", "line": {"width": 2}}],
                      height=600, margin=dict(l=0, r=0, t=0, b=0),
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, title=None))
    st.plotly_chart(fig, use_container_width=True)
    note = f"Showing a random {len(shown):,} of {len(view):,} matching sales." if len(view) > len(shown) \
        else f"Showing all {len(view):,} matching sales."
    st.caption(note + " Black outline: the official congestion zone. Only zone and comparison sales are mapped.")


def did_by_hand():
    """The DiD as two differences of group means, before any controls."""
    st.subheader("The two differences, step by step")
    cells = load("did_2x2.csv").set_index(["group", "period"])
    mean = cells["mean_log_price"]
    zone_change = mean["zone", "after"] - mean["zone", "before"]
    comp_change = mean["comparison", "after"] - mean["comparison", "before"]
    raw_did = zone_change - comp_change

    def pct(x):
        return f"{100 * (math.exp(x) - 1):+.1f}%"

    table = pd.DataFrame({
        "Before toll": [cells.loc[(g, "before"), "geometric_mean_price"] for g in ("zone", "comparison")],
        "After toll": [cells.loc[(g, "after"), "geometric_mean_price"] for g in ("zone", "comparison")],
        "Change": [pct(zone_change), pct(comp_change)],
        "Sales (before / after)": [f"{cells.loc[(g, 'before'), 'n']:,} / {cells.loc[(g, 'after'), 'n']:,}"
                                   for g in ("zone", "comparison")],
    }, index=[GROUP_LABELS["zone"], GROUP_LABELS["comparison"]])
    left, right = st.columns([3, 2])
    left.dataframe(table.style.format({"Before toll": "${:,.0f}", "After toll": "${:,.0f}"}),
                   use_container_width=True)
    left.markdown(
        f"1. Zone change: **{pct(zone_change)}**  \n"
        f"2. Comparison change (what the zone would have done, *if* trends were parallel): **{pct(comp_change)}**  \n"
        f"3. Difference of the two changes: **{pct(raw_did)}**")
    headline = load("did_ledger.csv").iloc[0]
    left.caption(
        f"Prices are geometric means (the average of log prices, converted back to dollars). This raw "
        f"comparison does not hold the type of home, building age or quarter fixed; the regression does, "
        f"and gives {headline['estimate_pct']:.1f}%, which suggests part of the raw gap comes from "
        f"differences in what was sold. Either way, the arithmetic only reads as an effect if trends were "
        f"parallel, which the checks below question.")

    before = [cells.loc[(g, "before"), "geometric_mean_price"] for g in ("zone", "comparison")]
    after = [cells.loc[(g, "after"), "geometric_mean_price"] for g in ("zone", "comparison")]
    counterfactual = before[0] * math.exp(comp_change)
    fig = go.Figure()
    for i, group in enumerate(("zone", "comparison")):
        fig.add_trace(go.Scatter(x=["Before toll", "After toll"], y=[before[i], after[i]], name=GROUP_LABELS[group],
                                 mode="lines+markers", line=dict(color=GROUP_COLORS[group], width=2),
                                 marker=dict(size=9), hovertemplate="$%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=["Before toll", "After toll"], y=[before[0], counterfactual],
                             name="Zone if it followed the comparison", mode="lines+markers",
                             line=dict(color=GROUP_COLORS["zone"], width=2, dash="dash"),
                             marker=dict(size=9, symbol="circle-open"), hovertemplate="$%{y:,.0f}"))
    fig.add_shape(type="line", x0=1, x1=1, y0=after[0], y1=counterfactual, xref="x", yref="y",
                  line=dict(color="#191919", width=1.5, dash="dot"))
    fig.add_annotation(x="After toll", y=counterfactual, text=f"DiD {pct(raw_did)}",
                       showarrow=False, xanchor="left", xshift=10, font=dict(color="#191919"))
    fig.update_yaxes(tickprefix="$", tickformat="~s")
    fig.update_xaxes(range=[-0.25, 2.1], tickangle=0)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None))
    right.plotly_chart(_layout(fig, height=360), use_container_width=True)


def page_policy():
    st.markdown(
        "**Difference-in-differences.** Compare how much zone prices changed with how much comparison "
        "prices changed over the same period. The comparison removes citywide movements only if the two "
        "areas would otherwise have moved together (parallel trends).")
    did_by_hand()

    verdicts = load("assumptions.csv").copy()
    verdicts["verdict"] = verdicts["verdict"].map(VERDICT_BADGES).fillna(verdicts["verdict"])
    st.subheader("Assumption checks")
    st.dataframe(verdicts, hide_index=True, use_container_width=True)
    with st.expander("The checks behind each verdict, and repeat sales"):
        checks = load("assumption_checks.csv")
        chosen = st.selectbox("Assumption", checks["assumption"].unique())
        rows = checks[checks["assumption"] == chosen].copy()
        rows["estimate"] = rows.apply(lambda r: f"{r['estimate']:+.1f}{' pts' if r['unit'] == 'points' else '%'}",
                                      axis=1)
        rows["95% CI"] = rows.apply(lambda r: f"{r['ci_low']:.1f} to {r['ci_high']:+.1f}", axis=1)
        st.dataframe(rows[["check", "estimate", "95% CI", "p", "clusters"]]
                     .style.format({"p": "{:.3f}"}, na_rep="—"), hide_index=True, use_container_width=True)
        repeat = checks[checks["assumption"] == "Other design"].iloc[0]
        st.caption("Percentages are relative price changes; points are changes in a share of sales. "
                   "Repeat sales compare the same unit sold before and after tolling, so the mix of homes "
                   f"cannot shift; it gives {repeat['estimate']:.1f}% (95% CI {repeat['ci_low']:.1f} to "
                   f"{repeat['ci_high']:+.1f}%).")

    st.subheader("Placebo starts: the gap was already there")
    placebos = load("placebos.csv")
    placebos["kind"] = placebos["placebo_start"].str.contains("actual").map({True: "Actual toll start",
                                                                            False: "Placebo (no toll yet)"})
    fig = px.scatter(placebos, x="estimate_pct", y="placebo_start", color="kind",
                     error_x=placebos["ci_high_pct"] - placebos["estimate_pct"],
                     error_x_minus=placebos["estimate_pct"] - placebos["ci_low_pct"],
                     color_discrete_map={"Actual toll start": "#257de0", "Placebo (no toll yet)": "#666666"},
                     hover_data={"p": ":.3f", "kind": False}, labels={"estimate_pct": "Estimate (%)"})
    fig.update_traces(marker=dict(size=10))
    fig.update_yaxes(type="category", title=None)
    fig.add_vline(x=0, line_color="#999999")
    fig.update_layout(hovermode="closest")
    st.plotly_chart(_layout(fig, height=320), use_container_width=True)
    st.caption("Each placebo pretends the toll started on that date and uses only pre-toll sales. "
               "A suitable comparison would give estimates near zero. Bars: 95% intervals.")

    st.subheader("Quarter by quarter")
    events = load("event_study.csv")
    events["date"] = pd.PeriodIndex(events["quarter"], freq="Q").start_time
    band = go.Figure([
        go.Scatter(x=list(events["date"]) + list(events["date"][::-1]),
                   y=list(events["ci_high_pct"]) + list(events["ci_low_pct"][::-1]), fill="toself",
                   fillcolor="#257de0", opacity=0.15, line=dict(width=0), hoverinfo="skip", showlegend=False),
        go.Scatter(x=events["date"], y=events["coef_pct"], mode="lines+markers", name="Zone minus comparison",
                   line=dict(color="#257de0", width=2), marker=dict(size=6),
                   customdata=events[["quarter", "ci_low_pct", "ci_high_pct"]],
                   hovertemplate="%{customdata[0]}: %{y:.1f}%<br>95% CI %{customdata[1]:.1f}% to "
                                 "%{customdata[2]:.1f}%<extra></extra>")])
    band.add_hline(y=0, line_color="#999999")
    _toll_line(band)
    st.plotly_chart(_layout(band, height=320, y_title="Price gap vs reference quarter (%)"),
                    use_container_width=True)

    st.subheader("Every estimate, with the role fixed in advance")
    ledger = load("did_ledger.csv")
    roles = st.multiselect("Roles", sorted(ledger["role"].unique()), default=sorted(ledger["role"].unique()))
    shown = ledger[ledger["role"].isin(roles)]
    st.dataframe(shown.style.format({"estimate_pct": "{:.1f}%", "ci_low_pct": "{:.1f}%",
                                     "ci_high_pct": "{:.1f}%", "p": "{:.3f}"}, na_rep="—"),
                 hide_index=True, use_container_width=True)

    with st.expander("Context: 311 traffic complaints"):
        complaints = load("complaints_311.csv")
        complaints["date"] = pd.PeriodIndex(complaints["quarter"], freq="Q").start_time
        fig311 = px.line(complaints, x="date", y="coef_pct", markers=True,
                         labels={"coef_pct": "Zone minus comparison (%)"})
        fig311.update_traces(line_color="#257de0")
        fig311.add_hline(y=0, line_color="#999999")
        _toll_line(fig311)
        st.plotly_chart(_layout(fig311, height=280), use_container_width=True)
        st.caption("Traffic-topic 311 requests, Poisson event study. Complaints are not traffic counts; "
                   "this is context, not evidence of a mechanism.")


def page_model_quality():
    st.subheader("Price models (2024 holdout)")
    metrics = load("model_metrics.csv")
    st.dataframe(metrics.style.format({"cv_rmse_mean": "{:.3f}", "rmse_2024": "{:.3f}",
                                       "mae_2024": "{:.3f}", "r2_2024": "{:.3f}"}),
                 hide_index=True, use_container_width=True)
    st.caption("RMSE and MAE in log price. Settings chosen by expanding-window cross-validation "
               "(validate on 2021, 2022, 2023), then refitted on 2019–2023.")

    st.subheader("What the XGBoost model relies on")
    importance = load("feature_importance.csv").head(10)
    measure = st.radio("Measure", ["permutation_rmse_increase", "mean_abs_shap"], horizontal=True,
                       format_func={"permutation_rmse_increase": "Permutation (RMSE increase)",
                                    "mean_abs_shap": "Mean |SHAP|"}.get)
    bar = px.bar(importance.sort_values(measure), x=measure, y="feature", orientation="h",
                 labels={measure: "", "feature": ""})
    bar.update_traces(marker_color="#257de0")
    bar.update_layout(hovermode="closest")
    st.plotly_chart(_layout(bar, height=360), use_container_width=True)
    st.caption("Importance shows what predicts price, not what causes it.")

    st.subheader("Data quality")
    left, right = st.columns(2)
    steps = load("cleaning_steps.csv")
    left.markdown("**Cleaning steps**")
    left.dataframe(steps, hide_index=True, use_container_width=True)
    missing = load("missingness.csv")
    missing = missing[missing["group"] != "backup"]
    missing["column"] = missing["group"] + " · " + missing["tenure"]
    grid = missing.pivot(index="field", columns="column", values="share_missing")
    heat = px.imshow(grid, text_auto=".0%", color_continuous_scale="Blues", zmin=0, zmax=1, aspect="auto",
                     labels={"color": "Share missing", "x": "", "y": ""})
    heat.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
    right.markdown("**Share of sales missing each field**")
    right.plotly_chart(heat, use_container_width=True)


PAGES = {"Overview": page_overview, "Prices over time": page_prices, "Map": page_map,
         "Policy comparison": page_policy, "Models and data quality": page_model_quality}


def main():
    st.set_page_config(page_title="Manhattan prices and congestion pricing", layout="wide")
    st.title("Manhattan sale prices around congestion pricing")
    page = st.sidebar.radio("Page", list(PAGES))
    st.sidebar.caption("ALY6630 final project · data: NYC Department of Finance, MapPLUTO, MTA, NYC 311")
    PAGES[page]()


main()
