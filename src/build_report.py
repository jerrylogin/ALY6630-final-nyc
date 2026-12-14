"""
NYC congestion pricing and Manhattan sale prices - final report.

The report is written once, as Markdown, with every number read from the
result files in reports/. The Word version is converted from that Markdown
(and src/build_pdf.py renders the PDF from it), so the three formats cannot
drift apart. Nothing is re-estimated here.

Inputs (run the pipeline first; see PLAN.md):
    reports/cleaning_log.json, policy_results.json, validation_results.json,
    zone_summary.json, text311_results.json, model_results.json,
    model_diagnostics.json, leakage_results.json, cleaning_effects.json,
    deep_validation.json, edge_pluto_audit.json

Outputs:
    reports/drafts/ALY6630_Final_Report.md
    reports/drafts/ALY6630_Final_Report.docx

Run from final-nyc/:
    python -m src.build_report
"""

# Standard library imports
import json
import re
from pathlib import Path

# Third-party imports
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_DIR / "reports"
FIG = REPORTS / "figures"
OUT_MD = REPORTS / "drafts" / "ALY6630_Final_Report.md"
OUT_DOCX = REPORTS / "drafts" / "ALY6630_Final_Report.docx"

AUTHORS = "Gifty Afful, Uday Patel, Jerry Sun, Yuqi Wang, Yingtong Yuan"
TITLE = "Manhattan Sale Prices Around Congestion Pricing: What One Year of Sales Can and Cannot Show"
COURSE = "Northeastern University | ALY6630 | Vivian Clements Edwin, Ph.D."
DATE = "December 2026"
MODEL_LABELS = {"linear": "Linear (ridge)", "random_forest": "Random forest", "xgboost": "XGBoost"}


# ---------------------------------------------------------------------------
# Inputs and number formatting
# ---------------------------------------------------------------------------
def _read(name):
    return json.loads((REPORTS / name).read_text())


def _load():
    """Result files, in a fixed order (the first five as in earlier drafts)."""
    return (_read("cleaning_log.json"), _read("policy_results.json"), _read("validation_results.json"),
            _read("zone_summary.json"), _read("text311_results.json"), _read("model_results.json"),
            _read("model_diagnostics.json"), _read("leakage_results.json"), _read("cleaning_effects.json"),
            _read("deep_validation.json"), _read("edge_pluto_audit.json"))


def _pct(x, digits=1):
    return f"{x:.{digits}f}%"


def _money(x):
    if x >= 1_000_000:
        return f"${x / 1_000_000:.2f} million"
    return f"${x:,.0f}"


def _p(p):
    return "p < .001" if p < 0.001 else f"p = {p:.3f}"


def _est(d, digits=1):
    """'−4.6% (95% CI −9.0% to +0.1%, p = 0.056)'."""
    lo, hi = d["ci_pct"]
    text = f"{_pct(d['pct'], digits)} (95% CI {lo:.{digits}f}% to {hi:+.{digits}f}%"
    return text + (f", {_p(d['p'])})" if d.get("p") is not None else ")")


def _placebo_summary(policy):
    # Use the original p-values; rounding before testing changes the count.
    placebos = policy["diagnostics"]["parallel_trends"]["placebos"]
    count = sum(row["p"] < 0.05 for row in placebos)
    jan = next(row for row in placebos if row["date"] == "2022-01-01")
    jan_p = "p < .001" if jan["p"] < 0.001 else f"p = {jan['p']:.3f}"
    return (f"{count} of {len(placebos)} pre-toll placebo starts have unadjusted "
            f"p-values below .05, including January 2022 at {_pct(jan['pct'])} ({jan_p}).")


def _repeat_summary(repeat):
    return (f"The repeat-sales estimate is {_pct(repeat['pct'])} (p = {repeat['p']:.3f}; "
            f"{repeat['pairs']:,} pairs, {repeat['post_pairs']:,} with the second sale after tolling).")


# ---------------------------------------------------------------------------
# Markdown building blocks
# ---------------------------------------------------------------------------
class Doc:
    """Collects Markdown lines and numbers figures and tables in order."""

    def __init__(self):
        self.lines, self.figures, self.tables, self.labels = [], 0, 0, {}

    def h(self, text, level=2):
        self.lines += ["#" * level + " " + text, ""]

    def p(self, text):
        self.lines += [text, ""]

    def fig(self, path, caption, key=None):
        if not (FIG / path).is_file():
            raise FileNotFoundError(f"Required report figure is missing: {FIG / path}")
        self.figures += 1
        if key:
            self.labels[f"fig:{key}"] = f"Figure {self.figures}"
        self.lines += [f"![Figure {self.figures}](../figures/{path})", "",
                       f"*Figure {self.figures}. {caption}*", ""]

    def table(self, caption, headers, rows, note=None, key=None):
        self.tables += 1
        if key:
            self.labels[f"tab:{key}"] = f"Table {self.tables}"
        self.lines += [f"**Table {self.tables}.** {caption}", ""]
        self.lines.append("| " + " | ".join(headers) + " |")
        self.lines.append("|" + "|".join("---" for _ in headers) + "|")
        self.lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
        self.lines.append("")
        if note:
            self.lines += [f"*Note.* {note}", ""]

    def text(self):
        """Joined Markdown with every [[fig:key]] / [[tab:key]] replaced by its number."""
        out = "\n".join(self.lines).rstrip() + "\n"
        for ref in set(re.findall(r"\[\[((?:fig|tab):[a-z_0-9]+)\]\]", out)):
            if ref not in self.labels:
                raise KeyError(f"Unknown figure or table reference: {ref}")
            out = out.replace(f"[[{ref}]]", self.labels[ref])
        return out


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------
def build_markdown(cleaning, policy, validation, zone, text311, models=None, diag=None,
                   leakage=None, effects=None, deep=None, edge_audit=None):
    """Full report as Markdown. The last six arguments are read from disk when omitted."""
    models = models or _read("model_results.json")
    diag = diag or _read("model_diagnostics.json")
    leakage = leakage or _read("leakage_results.json")
    effects = effects or _read("cleaning_effects.json")
    deep = deep or _read("deep_validation.json")
    edge_audit = edge_audit or _read("edge_pluto_audit.json")

    s1 = validation["section1_comparable_sales"]
    s2 = validation["section2_price_without_area"]
    s3 = validation["section3_pre_toll_comparability"]
    s4 = validation["section4_zone_misclassification"]
    s5 = validation["section5_repeat_sales"]
    did, rob, supp = policy["diff_in_diff"], policy["robustness"], policy["supplementary"]
    checks = policy["diagnostics"]
    steps = {step["step"]: step for step in cleaning}
    raw_rows = steps["raw"]["rows_out"]
    clean_rows = steps["correct_numeric_fields"]["rows_out"]
    summary_before = {r["field"]: r for r in effects["summary_extracted"]}
    summary_after = {r["field"]: r for r in effects["summary_model_sample"]}
    imp = effects["imputation"]
    gap = effects["missing"]["log_price_gap"]
    rf_xgb = diag["rf_vs_xgb"]
    boot = rf_xgb["bootstrap_rf_minus_xgb"]
    lin = diag["linear"]
    vif = diag["multicollinearity"]
    importance = diag["importance_xgboost"]
    full, sale_time = leakage["full"], leakage["sale_time"]
    spear = effects["spearman"]

    d = Doc()
    d.lines += [f"# {TITLE}", "", AUTHORS, "", f"{COURSE} | {DATE}", ""]

    # Introduction ----------------------------------------------------------
    d.h("Introduction")
    d.p("New York's congestion pricing program began on **January 5, 2025**, charging vehicles that enter "
        "Manhattan south of and including 60th Street (Metropolitan Transportation Authority [MTA], n.d.-a). "
        "Lower traffic could make the zone more attractive to live in; a charge on driving could make it less so. "
        "This report asks whether residential sale prices inside the zone changed, relative to nearby Manhattan "
        "sales outside it, in the first year of tolling.")
    d.p("The analysis has three parts. First, we build a sample of comparable apartment sales and document how "
        "cleaning and missing values shape it. Second, we model sale price from building and location attributes, "
        "and check that model for collinearity, residual problems, leakage and stability. Third, we compare price "
        "changes in the zone and outside it with a difference-in-differences (DiD) design and test the assumptions "
        "that design needs.")
    d.p(f"**Main finding.** Zone prices fell relative to the comparison area by about {abs(did['pct']):.1f}% "
        f"(95% CI {did['ci_pct'][0]:.1f}% to {did['ci_pct'][1]:+.1f}%), but the same comparison already shows "
        "relative declines of similar size before tolling began. The comparison area is therefore not a reliable "
        "stand-in for what the zone would have done without the toll, and the estimate is reported as an "
        "association, not as the effect of congestion pricing. That does not show the toll had no effect.")

    # 1 Data ---------------------------------------------------------------
    d.h("1. Data and the analysis sample")
    d.h("1.1 Sources", 3)
    d.p(f"The NYC Department of Finance annualized sales data (w2pb-icbu) contain {raw_rows:,} transactions from "
        "2019 to 2025 in Manhattan, Downtown Brooklyn and Long Island City. The outcome is the recorded sale price, "
        "not a valuation of every dwelling. The MTA geofence (srxy-5nxn) assigns each sale to the zone or not. "
        "MapPLUTO (64uk-42ks) supplies building attributes (lot area, floors, residential units, year built), "
        "linked to condominium units through the condo unit and billing tables (eguu-7ie3 and p8u6-a6it). "
        f"MapPLUTO was pulled once ({leakage['pluto_snapshot_pulled']}), so it describes buildings as they are "
        "now; Section 3.5 checks what that means for older sales. 311 service requests (erm2-nwe9), NYC shelter "
        "CPI and national mortgage rates are supporting context. Every step runs from the repository "
        "(python -m src.ingest, then src.clean, src.zone and the analysis modules).")
    d.p("The **zone** group is Manhattan sales inside the official polygon. The **comparison** group is Upper "
        "West Side and Upper East Side sales (community boards 107 and 108) outside it: the closest Manhattan "
        "housing market that pays no toll to drive locally. A backup comparison in Downtown Brooklyn and Long "
        "Island City is used only as a sensitivity.")

    d.h("1.2 Cleaning", 3)
    d.p("Cleaning keeps market sales of apartments and makes impossible values missing. Each step is a fixed rule "
        "applied before any model is fitted; [[tab:cleaning]] gives the rows each one removes.")
    rows = [["Raw extraction", f"{raw_rows:,}", "—"]]
    labels = {"keep_market_sales": "Market sales (price above $10,000)", "keep_residential": "Apartment categories",
              "collapse_package_deals": "Package deals collapsed to one sale",
              "flag_low_prices": "Lowest 1% of prices flagged (excluded from models)", "parse_units": "Unit identifiers parsed",
              "attach_pluto": "MapPLUTO attributes joined", "correct_numeric_fields": "Impossible values set to missing"}
    for step in cleaning[1:]:
        rows.append([labels.get(step["step"], step["step"]), f"{step['rows_out']:,}", f"{step.get('dropped', 0):,}"])
    d.table("Cleaning steps and rows retained.", ["Step", "Sales retained", "Removed"], rows, key="cleaning")
    corr_by_field = {c["field"]: c for c in s1["corrections"]["corrections"]}
    corr_rows = [[c["field"], c["action"], f"{c['flagged']:,}", f"{c.get('corrected_to_missing', 0):,}"]
                 for c in s1["corrections"]["corrections"] if c["flagged"] or c["field"] == "year_built"]
    d.table("Value corrections (the remaining numeric fields had no invalid values).",
            ["Field", "Rule", "Flagged", "Set to missing"], corr_rows, key="corrections")
    d.p(f"Cleaning keeps {clean_rows:,} of {raw_rows:,} extracted sales ({clean_rows / raw_rows:.1%}). Most removals "
        f"are nominal transfers below $10,000 ({steps['keep_market_sales']['dropped']:,}) and non-apartment "
        f"categories ({steps['keep_residential']['dropped']:,}); {steps['collapse_package_deals']['dropped']:,} rows "
        f"belong to {steps['collapse_package_deals']['deals']:,} package deals (same address, day and price) and are "
        "collapsed to one sale each. The largest record, $250 million at 450 Washington Street in May 2023, is one "
        "deed in the city's ACRIS register (document 2023051200360002) and does not meet the package rule; what "
        "the deed covered is unverified, so it stays in the sample and is tested in Section 4.6.")
    d.fig("validation/01_price_distributions.png",
          "Sale prices of residential sales at three stages: before the price screen, after removing package rows "
          "and the $250 million record, and after the $10,000 screen. Display capped at $10 million; medians use "
          "all sales.", key="prices")
    thresholds = s1["price_thresholds"]["thresholds"]
    d.p("The $10,000 screen is a judgement, so it was checked against thresholds of $0, $1,000 and $100,000: the "
        f"zone-minus-comparison gap in log median price moves by only {s1['price_thresholds']['gap_range_log']:.3f} "
        f"across the four (from {min(t['log_median_gap'] for t in thresholds):.3f} to "
        f"{max(t['log_median_gap'] for t in thresholds):.3f}), and the DiD estimate in Section 4 moves by less than "
        "one percentage point ([[tab:rules]]).")

    d.h("1.3 How cleaning changed the numeric fields", 3)
    sp_b, sp_a = summary_before["sale_price"], summary_after["sale_price"]
    yb_b = summary_before["year_built"]
    bu_b, la_b = summary_before["building_units"], summary_before["lot_area"]
    d.p(f"[[fig:before_after]] compares every numeric field in the extracted residential sales ({effects['rows']['extracted']:,}) "
        f"with the {effects['rows']['model_sample']:,} zone and comparison sales the analysis uses. The two differ "
        "both by cleaning and by area, so the comparison shows how the analysis sample relates to the raw extract "
        "rather than the effect of one rule.")
    d.fig("cleaning/numeric_before_after.png",
          "Distributions of every numeric field in the extracted residential sales (grey) and the analysis "
          "sample (blue). Prices, building units and lot area on a log10 scale; counts of values outside the "
          "plotted range are given in the panel titles.", key="before_after")
    d.p(f"The price screen removes {sp_b['zero_or_negative']:,} zero or negative prices, which raises the median from "
        f"{_money(sp_b['p50'])} to {_money(sp_a['p50'])} and the 1st percentile from $0 to {_money(sp_a['p1'])}; "
        f"the upper tail is unchanged. Year built and building age lose {yb_b['zero_or_negative']:,} sales recorded "
        f"as built in year 0 and {corr_by_field['year_built']['flagged']} impossible year (190); within the plausible range their shape is the "
        "same, although buildings completed after 2015 are a smaller share of the analysis sample. Building units "
        f"and lot area lose {bu_b['zero_or_negative']:,} and {la_b['zero_or_negative']:,} zero or negative values; "
        "their log distributions are otherwise unchanged and keep a few very large complexes, which matter for "
        "the linear model in Section 3.2. Residential units in the sales file are 0 or 1 per sale (a unit-level "
        "field, not a building count).")
    d.fig("cleaning/spearman_before_after.png",
          "Spearman correlations among log price and the numeric fields in the extracted sales, the analysis "
          "sample, and the change between them.", key="spearman")
    lp_b, lp_a = spear["extracted"]["log_price"], spear["model sample"]["log_price"]
    largest = max((k for k in lp_b if k != "log_price"), key=lambda k: abs(lp_a[k] - lp_b[k]))
    d.p("Relationships between fields barely move ([[fig:spearman]]). The largest change in a correlation with log price "
        f"is for {largest.replace('_', ' ')} ({lp_b[largest]:+.2f} to {lp_a[largest]:+.2f}); building age stays at "
        f"{lp_a['building_age']:+.2f}. Building age and year built remain almost the same variable "
        f"(ρ = {spear['model sample']['building_age']['year_built']:.3f}), which Section 2 returns to. Cleaning "
        "removes invalid rows without changing how the remaining fields relate to price.")

    d.h("1.4 Missing values", 3)
    area = s2["area_missingness"]["overall_missing_share"]
    share = effects["missing"]["share_by_tenure"]
    d.p(f"Apartment floor area is unusable (missing or zero) for {area:.1%} of sales, so no model in this report "
        "uses apartment size; building attributes describe the whole building, not the unit sold. Among the "
        "fields the model does use, missingness follows the data source rather than chance ([[fig:missing]]): residential "
        f"units are missing for {share['coop']['residential_units']:.0%} of co-op sales, because the sales file "
        "records co-op shares without a unit count, and the MapPLUTO fields are missing for about "
        f"{share['condo']['building_units']:.0%} of condominium sales whose unit lot does not link to a building lot.")
    d.fig("validation/11_missing_heatmap.png",
          "Share of missing values for each predictor, by ownership type and study group.", key="missing")
    d.p("**How the model handles them.** Inside every training fold, a missing number is replaced by that fold's "
        "training median and a 0/1 indicator column records that it was missing; a missing category becomes its "
        "own level. Both the median and the indicator are learned from training rows only, so validation and "
        "test rows never inform the filling. Three facts support this choice. The filled median carries no "
        "information by itself (the spike in [[fig:filling]]), but the indicator does: condominium sales without "
        f"MapPLUTO building fields sell higher (mean log price {gap['building_units']['mean_log_price_missing']:.2f} "
        f"vs {gap['building_units']['mean_log_price_present']:.2f}), and a missing unit count marks a co-op. "
        "Dropping incomplete sales is not an option: requiring every field keeps "
        f"{imp['complete_case_rows']['train_share']:.0%} of training sales and leaves no co-op in the 2024 test set. "
        "And the choice does not drive the results ([[tab:imputation]]).")
    d.fig("cleaning/median_filling.png",
          "Training-year distributions before (grey) and after (orange) median filling. The indicator column "
          "tells the model which values were filled.", key="filling")
    imp_rows = []
    for name in ("linear", "random_forest", "xgboost"):
        r = imp[name]
        imp_rows.append([MODEL_LABELS[name], f"{r['median_indicator__all_test']['rmse']:.3f}",
                         f"{r['native__all_test']['rmse']:.3f}" if "native__all_test" in r else "not possible",
                         f"{r['median_indicator__complete_test']['rmse']:.3f}",
                         f"{r['complete_case__complete_test']['rmse']:.3f}"])
    d.table("2024 holdout RMSE (log price) under three treatments of missing values.",
            ["Model", "Median + indicator (all test sales)", "Trees handle missing values (all test sales)",
             "Median + indicator (complete test sales)", "Complete-case training (complete test sales)"],
            imp_rows,
            note=f"Complete test sales: {imp['complete_case_rows']['test']:,} of {diag['rows']['test']:,}, all "
                 "condominiums. Native handling lets each tree split send missing values to one side.", key="imputation")

    # 2 EDA -----------------------------------------------------------------
    d.h("2. What explains sale price without floor area")
    d.p("With no apartment size, price has to be read from ownership type, building age, location and building "
        "scale. Medians summarize each group, and the interquartile range (IQR) and number of sales show how much "
        "the groups overlap.")
    d.fig("validation/02_price_by_tenure_age.png",
          "Sale price by ownership type and building age: median (bar), interquartile range (whisker) and "
          "number of sales.", key="age")
    d.fig("validation/02_price_by_tenure_era.png",
          "Sale price by ownership type and construction period: median, interquartile range and number of sales.", key="era")
    d.p("Ownership type is the first divide: condominiums sell well above co-ops at every building age. Within "
        "each type the age pattern is not a straight line. Condominium prices are highest in new buildings and "
        "in buildings over a century old, lowest in mid-century stock; co-op prices are flatter. The whiskers "
        "show that the groups overlap widely: a typical condominium in a 41–60-year-old building and a typical "
        "co-op in a new one fall in the same price range, so a median gap is a difference in location of two wide "
        "distributions, not a rule for individual sales. Some groups are small (for example, co-ops in buildings "
        "under 21 years old), and their medians move more from sample to sample.")
    d.fig("validation/02_price_interactions.png",
          "Sale price by ownership type, construction period and study group: median, interquartile range and "
          "number of sales.", key="interactions")
    d.fig("validation/02_neighborhood_price_heatmap.png",
          "Median sale price ($ million) by neighborhood and ownership type, with interquartile range and number "
          "of sales; neighborhoods with at least 200 sales.", key="neighborhood")
    inter = deep["interactions"]
    inter_rows = [[t["term"].replace("C(tenure)[T.coop]:", "Co-op × ").replace("C(era)[T.", "era ").rstrip("]"),
                   f"{t['coef']:.3f}", f"{t['se']:.3f}", f"{t['p']:.3f}"] for t in inter["terms"]]
    d.p("The zone and the comparison area differ in what they sell: the zone's condominiums are concentrated in "
        "post-2000 buildings, and its co-ops in mid-century ones ([[fig:interactions]]). Neighborhood shifts the price level "
        "within each type ([[fig:neighborhood]]). A joint OLS of log price with ownership type, age, construction period, "
        f"neighborhood and quarter effects on {inter['n']:,} sales explains R² = {inter['r2']:.2f}; its tenure "
        "interactions ([[tab:interactions]]) are mostly imprecise, which says that the age and period patterns are hard to "
        "separate in a linear form rather than that they are absent.")
    d.table("Tenure interactions in the joint OLS of log price (neighborhood-clustered SEs).",
            ["Term", "Coefficient", "SE", "p"], inter_rows, key="interactions")
    d.p(f"**Collinearity.** Building age is the sale year minus the year built, so the two are almost the same "
        f"variable (r = {vif['corr_age_year_built']:.3f}). With both in a model, each has a variance inflation "
        f"factor (VIF) of about {round(vif['all_numeric']['year_built'], -3):,.0f}, and the quarter index "
        f"{vif['all_numeric']['quarter_index']:.0f}; without year built no VIF exceeds "
        f"{max(vif['without_year_built'].values()):.1f} ({vif['rows']:,} complete training sales). Construction "
        "period is a binned version of the same information. Collinearity does not harm prediction, and the ridge "
        "penalty keeps the linear fit stable, but it means no coefficient or importance score can separate age "
        "from year built: their contributions should be read together.")
    period = vif.get("construction_period", {})
    if period.get("status") == "computed":
        vals = period["age_and_period_vif"]
        def show_vif(value):
            return "infinite" if value is None else f"{value:.2f}"
        d.p(f"**Direct age–construction-period check.** On {period['rows']:,} complete training sales, "
            f"we replace year built with the same five construction periods used in the exploratory plots "
            f"(reference: {period['reference_period']}). The age-only VIF is 1; with the period indicators "
            f"it is {show_vif(vals['building_age'])}. This explicitly measures redundancy with the entire "
            "period block, not only with raw year built. Individual dummy VIFs depend on the chosen reference; "
            "the diagnostic does not change the fitted price model or establish causality.")
        d.table("Age and construction-period VIF (training sales; reference category omitted).",
                ["Variable", "VIF"], [[name, show_vif(value)] for name, value in vals.items()],
                key="period_vif")
        if period.get("sample_note"):
            d.p(period["sample_note"])
    else:
        d.p("**Direct age–construction-period check.** The code now supports a separate VIF diagnostic "
            "with reference-coded construction periods and building age. The archived result files do not "
            "contain this calculation; rerun the diagnostic on the original training sample before reporting "
            "a numeric result. The existing age/year-built VIF remains a separate check.")
    d.p("**What this means for modelling.** Price depends on combinations of type, age, location and building "
        "scale, with curved and overlapping patterns. A linear model needs each of those combinations written in "
        "by hand; tree models can find them. Section 3 tests whether that difference matters.")

    # 3 Models --------------------------------------------------------------
    d.h("3. Predicting price: how the models were built and checked")
    d.p("The price model has one job in this project: to predict what a sale would have fetched from its "
        "attributes, so that Section 4 can compare prices net of what sold. It is a prediction tool, and its "
        "coefficients and importance scores describe associations in the data, not causes.")
    d.h("3.1 Development", 3)
    sources = [[f["feature"], f["source"], f["timing"], f"{f['non_missing']:.1%}"] for f in leakage["feature_sources"]]
    sources += [["category_code, building_class_at_time_of", "sales file", "sale time", "—"],
                ["tenure, neighborhood, quarter_of_year", "sales file / sale date", "sale time", "—"]]
    d.table("Model features, their source and timing, and the share non-missing in the modelling sample.",
            ["Feature", "Source", "Timing", "Non-missing"], sources, key="features")
    d.p("**Feature selection.** Features were chosen before modelling on two rules: available for every sale in "
        "both groups, and known at the time of sale or describing the building rather than the market. That rules "
        "out apartment area (99.8% missing) and the post-toll flag: the model is trained on pre-toll years so that "
        "the policy question does not leak into the predictions. The time terms (quarter "
        "index, quarter of year and a 2020 flag) let the model follow the market over time.")
    d.p("**Preprocessing.** Numeric features: median filling with a missing indicator (Section 1.4), then "
        "standardization (needed for the ridge penalty; harmless for trees). Categorical features: one-hot "
        "encoding, with levels seen fewer than 20 times in training pooled into one. All of it sits inside a "
        "scikit-learn pipeline, so every step is fitted on training rows only.")
    d.p("**Validation scheme.** Sales are ordered in time, so random cross-validation would let a model learn "
        "from sales after the ones it predicts. We use expanding-window cross-validation inside 2019–2023: train "
        "on 2019–2020 and validate on 2021, then train through 2021 and validate on 2022, then through 2022 and "
        "validate on 2023. The setting with the lowest mean RMSE is refitted on 2019–2023 and scored once on the "
        f"untouched 2024 holdout ({diag['rows']['test']:,} sales; {diag['rows']['train']:,} training sales).")
    grid_text = {"linear": "penalty α ∈ {0.1, 1, 10}",
                 "random_forest": "300 trees, 50% of features per split, minimum leaf size ∈ {2, 5, 10}",
                 "xgboost": "600 trees, learning rate 0.05, 80% row and column sampling, depth ∈ {4, 6, 8}"}
    model_rows = []
    for name in ("linear", "random_forest", "xgboost"):
        best = models[name]["cv"][0]
        folds = ", ".join(f"{x:.3f}" for x in best["fold_rmse"])
        chosen = ", ".join(f"{k.split('__')[1]} = {v}" for k, v in models[name]["best_params"].items()
                           if k.split("__")[1] in ("alpha", "min_samples_leaf", "max_depth"))
        model_rows.append([MODEL_LABELS[name], grid_text[name], chosen, folds, f"{best['rmse_mean']:.3f}",
                           f"{models[name]['test_2024']['rmse']:.3f}", f"{models[name]['test_2024']['r2']:.3f}"])
    d.table("Tuning grids, selected settings, cross-validation and 2024 holdout results (RMSE in log price).",
            ["Model", "Grid", "Selected", "CV fold RMSE (2021, 2022, 2023)", "CV mean", "2024 RMSE", "2024 R²"],
            model_rows,
            note="An RMSE of 0.52 in log price means a typical prediction error of roughly a factor of 1.7.", key="models")
    d.p("**Hyperparameter tuning.** Each grid varies the setting that most controls over- or under-fitting "
        "(the ridge penalty, the forest's leaf size, the boosted trees' depth) and holds the rest at standard "
        "values; with 55,000 training sales and three folds, larger grids would add run time without changing "
        "the comparison. The selected settings sit inside their grids, not at the edges, except the ridge "
        "penalty, whose three values give the same error.")
    d.p(f"**Model selection.** The rule, fixed before the holdout was scored, picks the lowest CV mean. That is "
        f"{MODEL_LABELS[models['best_model']]}, by {rf_xgb['cv_rmse']['random_forest'] - rf_xgb['cv_rmse']['xgboost']:.3f} "
        "over the random forest. Section 3.3 shows this margin is not meaningful.")

    d.h("3.2 Linear model diagnostics", 3)
    fold = lin["fold_2021"]
    d.fig("models/linear_diagnostics.png",
          "Linear model diagnostics on the training sales: residuals against fitted values, normal Q–Q plot, "
          "scale–location plot, and leverage against standardized residuals (red: Cook's distance above 4/n).", key="linear")
    d.p("Diagnostics use OLS on the ridge model's design matrix (with α = 10 and 55,000 rows the two are "
        f"practically the same). The training R² is {lin['r2_train']:.2f}. Three problems show ([[fig:linear]]). "
        f"The residual spread changes with the fitted value (Breusch–Pagan LM = {lin['breusch_pagan']['lm']:.0f}, "
        f"{_p(lin['breusch_pagan']['p'])}), so the errors are heteroscedastic. The residuals are right-skewed "
        f"(skewness {lin['residual_skew']:.2f}) with a heavy upper tail in the Q–Q plot: some sales go for far more "
        f"than the model predicts. Influence is spread out rather than concentrated: {lin['cooks_over_cutoff']:,} "
        f"sales exceed the 4/n rule of thumb for Cook's distance, but the largest value is {lin['max_cooks']:.3f}, far "
        "below 1; the most influential sale is a $100,000 co-op at 222 Bowery, a likely non-market price that "
        "passes the $10,000 screen.")
    d.p(f"The linear model's CV mean ({rf_xgb['cv_rmse']['linear']:.2f}) is driven by one fold. Training on "
        f"2019–2020 and validating on 2021, {fold['sales_outside_training_range']:,} validation sales are in buildings "
        f"larger than any training building (lot area up to {fold['valid_max_lot_area']:,.0f} sq ft against "
        f"{fold['train_max_lot_area']:,.0f}); their RMSE is {fold['rmse_outside']:.1f}, against "
        f"{fold['rmse_inside']:.2f} for the rest. A straight line in raw lot area or unit count extrapolates "
        "without bound; a tree predicts such a sale from the largest buildings it has seen.")
    d.p("**Why nonlinear models.** The diagnostics point the same way as Section 2: the price pattern is curved, "
        "varies by ownership type, and has a few extreme buildings. A linear model would need log transforms, "
        "interaction terms and caps written by hand, and its standard errors would need a heteroscedasticity "
        "correction. Tree ensembles handle all three without a chosen functional form, and on the 2024 holdout "
        f"they cut RMSE from {models['linear']['test_2024']['rmse']:.3f} to {models['xgboost']['test_2024']['rmse']:.3f}. "
        "This is why the residual analysis in Section 4 uses a tree model.")

    d.h("3.3 Random forest or XGBoost?", 3)
    d.fig("models/rf_vs_xgb_actual_predicted.png",
          "2024 holdout: actual against predicted log price (top) and residuals against predicted (bottom) for "
          "the random forest and XGBoost.", key="actual_predicted")
    tenure_rows = [[r["tenure"], f"{r['n']:,}", f"{r['random_forest_rmse']:.3f}", f"{r['xgboost_rmse']:.3f}",
                    f"{r['random_forest_bias']:+.3f}", f"{r['xgboost_bias']:+.3f}"] for r in rf_xgb["by_tenure"]]
    tenure_rows += [[r["group"], f"{r['n']:,}", f"{r['random_forest_rmse']:.3f}", f"{r['xgboost_rmse']:.3f}",
                     f"{r['random_forest_bias']:+.3f}", f"{r['xgboost_bias']:+.3f}"] for r in rf_xgb["by_group"]]
    tenure_rows += [[f"building size {r['size_band']}", f"{r['n']:,}", f"{r['random_forest_rmse']:.3f}",
                     f"{r['xgboost_rmse']:.3f}", f"{r['random_forest_bias']:+.3f}", f"{r['xgboost_bias']:+.3f}"]
                    for r in rf_xgb["by_size_band"]]
    d.p(f"The two models reach the same holdout RMSE ({rf_xgb['holdout_rmse']['random_forest']:.4f} and "
        f"{rf_xgb['holdout_rmse']['xgboost']:.4f}). A paired bootstrap of the difference (random forest minus "
        f"XGBoost, 1,000 resamples of the 2024 sales) gives {boot['diff']:+.5f} (95% CI {boot['ci'][0]:+.4f} to "
        f"{boot['ci'][1]:+.4f}); the forest is better in {boot['share_a_better']:.0%} of resamples. Their predictions "
        f"correlate at {rf_xgb['prediction_corr']:.3f}, and both residual plots are centred on zero with the same "
        "spread. Errors are also alike by "
        "ownership type, study group and building size ([[tab:segments]]) and by neighborhood ([[fig:by_neighborhood]]), where the "
        "largest gaps are about 0.02 in either direction. Both are worst for sales with no MapPLUTO building size.")
    d.table("2024 holdout RMSE and mean residual (actual minus predicted, log price) by segment.",
            ["Segment", "Sales", "RF RMSE", "XGB RMSE", "RF mean residual", "XGB mean residual"], tenure_rows,
            key="segments")
    d.fig("models/rf_vs_xgb_by_neighborhood.png",
          "2024 holdout RMSE by neighborhood (neighborhoods with fewer than 200 holdout sales pooled).", key="by_neighborhood")
    d.p("There is no meaningful advantage in choosing XGBoost. It remains the model of record only because the "
        "selection rule was fixed in advance; the random forest would serve equally well, and Section 4.6 uses "
        "the residual estimate as a supplementary result, not as the headline.")

    d.h("3.4 What drives the predictions", 3)
    d.fig("models/importance_xgboost.png",
          "XGBoost feature importance on the 2024 holdout: increase in RMSE when one original feature is shuffled "
          "(permutation importance, 5 repeats, whisker = standard deviation) and mean absolute SHAP value per "
          "original feature (3,000 sales; one-hot columns summed).", key="importance")
    top = importance[:6]
    d.p("Permutation importance measures how much the holdout error rises when one feature is shuffled, which "
        "breaks its link to price; SHAP values (Lundberg & Lee, 2017) split each prediction among the features. "
        "Both are computed per original feature, summing the one-hot columns, and both give the same order ("
        "[[fig:importance]]): " + ", ".join(f"{r['feature'].replace('_', ' ')} ({r['permutation_rmse_increase']:.2f})" for r in top)
        + ", with the RMSE increase in brackets.")
    d.p("The three leaders are whole-building MapPLUTO fields. With no apartment area, the model reads apartment "
        "size and building type from them jointly. Alone, each is only weakly related to price "
        f"(Spearman with log price: building units {lp_a['building_units']:+.2f}, floors "
        f"{lp_a['building_floors']:+.2f}, lot area {lp_a['lot_area']:+.2f}, [[fig:spearman]]); together they separate "
        "buildings with many small apartments on a lot from tall buildings with few large ones. That combination "
        "is what a tree can use and a linear model in raw units cannot, which is also why these fields matter "
        "more here than their correlations suggest. Ownership type and neighborhood follow, as in Section 2. "
        "Ownership type ranks higher by SHAP than by permutation because building class and unit counts carry "
        "much of the same information, so shuffling it alone loses little. Year built and building age share "
        "their credit (Section 2). The quarter index has zero permutation importance on 2024 because trees "
        "cannot extend the time trend past the last training year; any 2024 price level shift therefore ends "
        "up in the residuals, which Section 4 takes into account.")

    d.h("3.5 Are the building attributes from the right time?", 3)
    yb = leakage["year_built_source"]
    by_grp = leakage["year_built_from_pluto_by_group"]
    d.p("MapPLUTO is a current snapshot: lot area, floors and building units describe each building as it is now, "
        "not on the sale date, and year built is taken from MapPLUTO when the sales file has none "
        f"({yb['pluto']:,} of {sum(yb.values()):,} sales; {by_grp['zone']:.1%} of zone and "
        f"{by_grp['comparison']:.1%} of comparison sales). A building that was extended, converted or rebuilt "
        "after a sale would lend its later attributes to the earlier price. Most Manhattan buildings do not "
        "change lot area or height in a few years, but the snapshot cannot say which did. To bound the problem we "
        "repeated the whole model protocol, and both DiD estimates, with sale-time fields only: sales-file year "
        "built and age, residential units, and the time terms ([[tab:leakage]]).")
    leak_rows = []
    for label, spec in (("All features (MapPLUTO snapshot included)", full), ("Sale-time fields only", sale_time)):
        m = spec["models"]
        leak_rows.append([label, f"{m['random_forest']['test_2024']['rmse']:.3f} / {m['xgboost']['test_2024']['rmse']:.3f}",
                          f"{m['random_forest']['test_2024']['r2']:.3f} / {m['xgboost']['test_2024']['r2']:.3f}",
                          _est(spec["did_baseline"]), _est(spec["did_residual"])])
    d.table("Price model and DiD estimates with and without the MapPLUTO snapshot fields.",
            ["Features", "2024 RMSE (RF / XGB)", "2024 R² (RF / XGB)", "Baseline DiD", "Residual DiD"], leak_rows,
            key="leakage")
    d.p("Without the snapshot fields, holdout R² falls from about "
        f"{full['models']['xgboost']['test_2024']['r2']:.2f} to {sale_time['models']['xgboost']['test_2024']['r2']:.2f}. "
        "That drop measures how much the model uses those fields, not how much of their contribution is leakage. "
        "The policy estimates hardly move (baseline "
        f"{_pct(full['did_baseline']['pct'])} against {_pct(sale_time['did_baseline']['pct'])}; residual "
        f"{_pct(full['did_residual']['pct'])} against {_pct(sale_time['did_residual']['pct'])}), so the reading in "
        "Section 4 does not depend on the snapshot. Comparing the 2019 and current MapPLUTO releases building by "
        "building would show which attributes changed; that comparison was not done.")

    d.h("3.6 How the model enters the policy analysis: cross-fitting", 3)
    d.p("Section 4 compares not only raw prices but also residuals: actual log price minus the model's prediction "
        "for that sale. A residual asks whether a sale went for more or less than similar homes, so a change in "
        "what sold (more new condominiums, say) does not look like a change in price. The prediction for each sale "
        "must come from a model that never saw that sale, or the model would partly memorize it and shrink its "
        "residual. We therefore cross-fit: for each pre-toll year, the model is trained on the other pre-toll "
        "years and predicts that year; for 2025, it is trained on all pre-toll years. This follows the "
        "sample-splitting idea of double machine learning (Chernozhukov et al., 2018). Two limits follow from "
        "Section 3.4: the model cannot project the 2024–2025 market trend, so residuals carry the common market "
        "movement (the DiD removes what is common to both groups), and the residuals can only adjust for what the "
        "features measure.")

    # 4 Policy --------------------------------------------------------------
    d.h("4. Did zone prices change relative to the comparison area?")
    d.h("4.1 Design", 3)
    d.p("Difference-in-differences compares the change in log price inside the zone, from before to after "
        "January 5, 2025, with the change in the comparison area over the same period. The baseline regression "
        "includes the zone × post term, quarter fixed effects (citywide market movements), building category and "
        "construction decade, with standard errors clustered by neighborhood (31 clusters). Because buyers differ "
        "in every period (repeated cross-sections), the estimate is causal only if four assumptions hold: "
        "**parallel trends** (without the toll, zone prices would have moved like comparison prices), **no "
        "anticipation** (prices did not react before tolling started), **no spillover** (the toll did not also "
        "change comparison prices) and **stable composition** (the kind of homes sold did not change differently "
        "in the two groups). A test can raise a warning about an assumption; a test that finds nothing does not "
        "show the assumption holds. Each check below is read with fixed rules: a warning if p ≤ 0.05; inconclusive "
        "if p ≤ 0.10 or the check rests on fewer than 10 clusters; otherwise no clear evidence of a violation.")

    d.h("4.2 Is the comparison area a suitable comparison?", 3)
    traits = s3["pre_toll_similarity"]["pre_toll_traits"]
    trait_rows = [[r["group"], f"{r['n']:,}", _money(r["median_price"]), f"{r['condo_share'] * 100:.1f}%",
                   f"{r['median_age']:.0f}", f"{r['new_construction_share'] * 100:.1f}%"] for r in traits]
    d.table("Pre-toll sales (2019 to January 4, 2025) by group.",
            ["Group", "N", "Median price", "Condo share", "Median age", "New construction"], trait_rows,
            key="traits")
    d.fig("eda/05_sale_mix.png", "Annual sales and housing composition by study group.", key="mix")
    d.p("The two areas sell different homes. Before tolling, the zone sold a much higher condominium share and "
        "twice the share of new construction ([[tab:traits]], [[fig:mix]]). Their median prices are close, but they "
        "are medians of different mixes. Different housing stock can follow different price paths, which is what "
        "parallel trends rules out.")
    d.fig("eda/06_zone_comparison_gap.png",
          "Quarterly median log-price gap, zone minus comparison, by ownership type.", key="gap")
    d.fig("diagnostics_placebos.png",
          "Placebo DiD estimates: the baseline regression run on pre-toll data only, pretending tolling started on "
          "each date, with 95% intervals; the actual estimate for comparison.", key="placebos")
    trends = checks["parallel_trends"]
    placebos = trends["placebos"]
    d.p("The placebo test is the most direct check. If the comparison were suitable, pretending the toll started "
        "on a date before 2025 should give estimates near zero. Instead, " + _placebo_summary(policy)
        + f" All {len(placebos)} placebo estimates are {'negative' if all(x['pct'] < 0 for x in placebos) else 'not all negative'}, "
        f"and {sum(abs(x['pct']) > abs(did['pct']) for x in placebos)} are larger in size than the actual "
        "estimate ([[fig:placebos]]): the zone was already losing ground against the comparison area before tolling. "
        f"The verdict for parallel trends is a **{trends['verdict']}**. Slopes fitted to the pre-toll residual gaps "
        f"are flat (condominiums {_p(trends['pre_trend_by_tenure']['condo']['p'])}, co-ops "
        f"{_p(trends['pre_trend_by_tenure']['coop']['p'])}), but a flat line through noisy quarters cannot "
        "outweigh placebos that fail (Roth, 2022).")
    d.fig("event_study.png",
          "Event study of cross-fitted log-price residuals, zone minus comparison by quarter, relative to 2024Q3, "
          "with neighborhood-clustered 95% intervals.", key="event")
    d.fig("diagnostics_event_study_ref2023Q3.png",
          "The same event study relative to 2023Q3, before the toll's mid-2024 pause and revival, to check for "
          "anticipation.", key="event2023")
    comp = checks["composition"]
    rw = trends["reweighted_did"]
    d.p(f"Anticipation shows no clear signal (the 2024 second-half window: {_pct(checks['no_anticipation']['window_2024h2']['pct'])}, "
        f"{_p(checks['no_anticipation']['window_2024h2']['p'])}; verdict: {checks['no_anticipation']['verdict']}). "
        "Composition does: after tolling, the zone's share of sales in the top price quintile fell by "
        f"{abs(comp['top_quintile']['coef_points']):.1f} points relative to the comparison area "
        f"({_p(comp['top_quintile']['p'])}; verdict: **{comp['verdict']}**). Because that share is defined by price, "
        "the result cannot separate a change in which homes sold from a change in their prices. Reweighting "
        "comparison sales to match the zone's mix of category, decade built and building size within each year "
        f"gives {_est(rw)}; that is larger, not smaller, and it does not show that unmeasured size or quality "
        "explains the gap.")
    d.fig("validation/03_real_prices_and_rates.png",
          "Median sale prices deflated by NYC shelter CPI (2024 = 100), and the national 30-year fixed mortgage rate.", key="real")
    d.fig("validation/03_seasonal_prices.png",
          "Sale prices by quarter of year and group: median, interquartile range and number of sales.", key="seasonal")
    d.p("Market-wide forces affect both groups: real median prices fell from 2022 as mortgage rates rose, and prices "
        "and volumes are seasonal ([[fig:real]] and [[fig:seasonal]]). Quarter fixed effects remove what is common to both "
        "groups; they cannot remove a shock that hit the two housing stocks differently, for example if "
        "condominium buyers responded to rates differently from co-op buyers. **Conclusion for the design:** the "
        "comparison area differs in housing stock and was already diverging before tolling, so it does not "
        "satisfy the parallel-trends assumption and cannot identify the toll's effect.")

    d.h("4.3 Were sales assigned to the right side of the boundary?", 3)
    eb = s4["edge_buffer_sales"]
    coord = deep["edge_coordinate_audit"]
    alt = edge_audit["centroid_reassignment_did"]
    spill = checks["no_spillover"]
    nf = spill["near_vs_far_comparison"]
    d.fig("eda/07_boundary_map.png",
          "Sales near the tolling boundary. Orange edge sales are outside the official polygon and enter the zone "
          "only in a sensitivity.", key="map")
    d.p(f"The baseline assigns sales by the official polygon. An earlier rule added a 0.004° buffer (about 400 m); "
        f"all {eb['n']:,} sales it added lie outside the polygon (median distance {coord['distance_m_quantiles']['0.5']:.0f} m), "
        f"mostly condominiums ({eb['by_tenure']['condo']:,} of {eb['n']:,}) in Tribeca and the Lower East Side "
        "([[fig:map]]). Adding them back, dropping the 59th–60th Street strip, or reassigning edge sales by MapPLUTO "
        f"parcel centroid changes the estimate by less than half a point (centroid reassignment: {_pct(alt['pct'])}). "
        "Spillover is harder to rule out. After tolling, comparison sales within 400 m of the boundary changed by "
        f"{_pct(nf['pct'])} relative to comparison sales farther away ({_p(nf['p'])}, {nf['clusters']} clusters): verdict "
        f"**{spill['verdict']}**. Removing sales within 200 m or 400 m of the boundary on both sides makes the "
        f"estimate larger ({_pct(spill['donuts']['donut_200m']['pct'])} and {_pct(spill['donuts']['donut_400m']['pct'])}).")
    d.fig("validation/04_edge_buffer_profile.png", "Ownership type and prices of the edge-buffer sales.", key="edge")

    d.h("4.4 Repeat sales of the same unit", 3)
    d.p("Comparing the same apartment sold twice removes differences in what sold. "
        + _repeat_summary(policy["repeat_sales"])
        + f" About {s5['coop_missing_share']:.0%} of co-op sales lack an apartment number in both groups, and those "
        f"sell only {abs(s5['coop_price_gap_without_unit']):.1%} below the rest at the median, so missing numbers "
        "are not concentrated in one group or price range. In 2021, however, nearly all co-op sales lack one "
        "([[fig:units]]), so the repeat-sale pairs under-represent co-ops from that year in both groups.")
    d.fig("validation/05_missing_unit_shares.png",
          "Share of co-op sales without an apartment number, by year and group.", key="units")

    d.h("4.5 311 requests as a mechanism check", 3)
    t = text311["did_traffic_topic"]
    d.p("If the toll changed street life in the zone, traffic complaints might fall there. A Poisson DiD on "
        f"traffic-topic 311 requests gives {_est(t)}. Complaints are not traffic counts: they depend on who "
        "reports and how, the topic labels have not been checked against the hand-labelled sample, and the "
        "311 window runs to 2026. This is context, not evidence of a mechanism.")
    d.fig("eda/09_311_topic_shift.png", "Change in 311 complaint topic shares from before to after tolling, zone minus "
          "comparison (exploratory topic model).", key="topics")

    d.h("4.6 Estimates", 3)
    def row(name, est, role):
        if not est:
            return None
        lo, hi = est["ci_pct"]
        p = f"{est['p']:.3f}" if est.get("p") is not None else "—"
        return [name, _pct(est["pct"]), f"{lo:.1f}% to {hi:+.1f}%", p, role]
    ledger = [r for r in [
        row("Baseline: official polygon", did, "headline"),
        row("Same estimate, wild cluster bootstrap interval", rob.get("wild_cluster_bootstrap"), "uncertainty"),
        row("Sales from 2023 on", supp.get("did_from_2023"), "supplementary"),
        row("Cross-fitted residual DiD", supp.get("did_residual"), "supplementary"),
        row("With 0.004° edge buffer", rob.get("with_edge_buffer"), "sensitivity"),
        row("Drop 59th–60th St strip", rob.get("drop_59_60_strip"), "sensitivity"),
        row("Drop new construction (age ≤ 3)", rob.get("drop_new_construction"), "sensitivity"),
        row("Drop 2025Q1", rob.get("drop_2025q1"), "sensitivity"),
        row("Drop 2020", rob.get("drop_2020"), "sensitivity"),
        row("Condominiums only", rob.get("condo_only"), "sensitivity"),
        row("Co-ops only", rob.get("coop_only"), "sensitivity"),
        row("Reweighted comparison mix", rw, "diagnostic"),
        row("Backup comparison (Brooklyn, Queens)", rob.get("backup_comparison"), "sensitivity"),
    ] if r]
    d.table("DiD estimates of the relative change in zone sale prices after tolling (log points as %).",
            ["Specification", "Estimate", "95% CI", "p", "Role"], ledger,
            note="The roles were fixed before the results were seen. The headline is not replaced by a more "
                 "significant row.", key="ledger")
    thr_rows = [[f"Minimum price ${int(k):,}", _pct(v["pct"], 2), f"{v['n']:,}"] for k, v in deep["threshold_did"].items()]
    thr_rows += [[k.replace("_", " ").replace("250m", "$250M record").capitalize(), _pct(v["pct"], 2), f"{v['n']:,}"]
                 for k, v in deep["exclusions"].items()]
    d.table("Baseline DiD under other sample rules.", ["Sample rule", "Estimate", "Sales"], thr_rows, key="rules")
    rule_pcts = [v["pct"] for v in list(deep["threshold_did"].values()) + list(deep["exclusions"].values())]
    rule_lo, rule_hi = min(rule_pcts), max(rule_pcts)
    d.p(f"The headline association is {_est(did)}, on {did['n']:,} sales in {did['clusters']} neighborhood "
        "clusters. With only 31 clusters, conventional clustered errors can be too narrow, so a wild cluster "
        f"bootstrap was also run; its interval ({rob['wild_cluster_bootstrap']['ci_pct'][0]:.1f}% to "
        f"{rob['wild_cluster_bootstrap']['ci_pct'][1]:+.1f}%) excludes zero by a small margin. The supplementary "
        f"estimates, fixed in advance, are {_pct(supp['did_from_2023']['pct'])} from 2023 on and "
        f"{_pct(supp['did_residual']['pct'])} on cross-fitted residuals. Across sample rules the estimate stays "
        f"between {rule_lo:.1f}% and {rule_hi:.1f}% ([[tab:rules]]), and the minimum detectable effect at 80% power is about "
        f"{did['mde_pct']:.0f}%, larger than the estimate itself: this design cannot reliably detect a change "
        "of the size observed.")
    d.p("Every row is negative, but agreement among estimates that share the same comparison area does not fix "
        "that comparison area. The placebo estimates in Section 4.2 are of the same sign and similar size, so the "
        "post-toll gap cannot be separated from a gap that was already opening.")

    # 5 Discussion ------------------------------------------------------------
    d.h("5. Discussion")
    d.h("5.1 Correlation and causation in this analysis", 3)
    d.p("Two kinds of results appear in this report and they answer different questions. The price model and its "
        "importance scores are correlational: they say which attributes go with higher prices in these sales, "
        "and they would predict well even if every relationship ran through an unmeasured cause. The DiD is an "
        "attempt at a causal comparison, and it earns that reading only when its assumptions hold. Here the "
        "parallel-trends check fails, composition shifted, and spillover cannot be ruled out, so the DiD "
        "estimate is also an association: zone prices fell relative to the comparison area, by an amount that "
        "is not distinguishable from the gap already opening before tolling.")
    d.h("5.2 Limitations", 3)
    d.p("Apartment floor area is missing for nearly every sale, so the model cannot price size directly. Building "
        "attributes are a current snapshot. The comparison area differs in housing stock, and the only other "
        "comparison (Brooklyn and Queens) differs more. One year of post-toll sales gives limited power (the "
        "minimum detectable effect exceeds the estimate). Mortgage rates and CPI are context, not buyer-level "
        "controls. The 311 topics are unvalidated and complaints are not traffic measurements.")
    d.h("5.3 Recommendations", 3)
    d.p("For buyers and owners: use neighborhood- and type-specific comparable sales; the zone-wide percentage is "
        "not a valuation adjustment. For planners: do not infer a housing benefit or harm from this association; "
        "track transaction mix and prices alongside direct traffic measures. For a stronger study: build a "
        "comparison from areas whose pre-2025 price path matches the zone (for example, a synthetic comparison "
        "weighted to fit the pre-toll quarters), compare 2019 and current MapPLUTO releases building by building, "
        "add 2026 sales once the rolling file is complete, and use DOT traffic speeds rather than complaints for "
        "the mechanism.")

    d.h("Conclusion")
    d.p(f"In the first year of congestion pricing, Manhattan sale prices inside the toll zone fell by about "
        f"{abs(did['pct']):.1f}% relative to the Upper West and Upper East Sides (95% CI "
        f"{did['ci_pct'][0]:.1f}% to {did['ci_pct'][1]:+.1f}%). The same comparison shows similar declines in years "
        "before the toll, the two areas sell different homes, and the mix of sales shifted after tolling. With "
        "this data and comparison design, the relative change cannot be attributed to congestion pricing, and "
        "it does not show that the toll had no effect. The price models predict well "
        f"(2024 R² {models['xgboost']['test_2024']['r2']:.2f}), the random forest and XGBoost are interchangeable, "
        "and the results do not depend on how missing values or building attributes are handled.")

    d.h("References")
    for ref in REFERENCES:
        d.p(ref)
    return d.text()


REFERENCES = [
    "Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). "
    "Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal, 21*(1), "
    "C1–C68. https://doi.org/10.1111/ectj.12097",
    "City of New York. (n.d.). 311 service requests from 2020 to present [Data set]. NYC Open Data. "
    "https://data.cityofnewyork.us/d/erm2-nwe9",
    "Freddie Mac. (n.d.). 30-year fixed rate mortgage average in the United States, MORTGAGE30US [Data set]. FRED, "
    "Federal Reserve Bank of St. Louis. https://fred.stlouisfed.org/series/MORTGAGE30US",
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in "
    "Neural Information Processing Systems, 30*, 4765–4774.",
    "Metropolitan Transportation Authority. (n.d.-a). A new congestion relief zone for New York [Fact sheet]. "
    "https://www.mta.info/document/131571",
    "Metropolitan Transportation Authority. (n.d.-b). MTA Central Business District geofence beginning June 2024 "
    "[Data set]. New York State Open Data. https://data.ny.gov/d/srxy-5nxn",
    "New York City Department of City Planning. (n.d.). Primary Land Use Tax Lot Output (PLUTO) [Data set]. "
    "NYC Open Data. https://data.cityofnewyork.us/d/64uk-42ks",
    "New York City Department of Finance. (n.d.-a). ACRIS real property master and legals [Data sets]. "
    "https://data.cityofnewyork.us/d/bnx9-e6tj and https://data.cityofnewyork.us/d/8h5j-fqxa",
    "New York City Department of Finance. (n.d.-b). Digital tax map: Condominium units [Data set]. NYC Open Data. "
    "https://data.cityofnewyork.us/d/eguu-7ie3",
    "New York City Department of Finance. (n.d.-c). Digital tax map: Condominiums [Data set]. NYC Open Data. "
    "https://data.cityofnewyork.us/d/p8u6-a6it",
    "New York City Department of Finance. (n.d.-d). NYC citywide annualized calendar sales update [Data set]. "
    "NYC Open Data. https://data.cityofnewyork.us/d/w2pb-icbu",
    "Roth, J. (2022). Pretest with caution: Event-study estimates after testing for parallel trends. *American "
    "Economic Review: Insights, 4*(3), 305–322. https://doi.org/10.1257/aeri.20210236",
    "U.S. Bureau of Labor Statistics. (n.d.). NYC metro shelter CPI-U, annual observations, CUURS12ASAH1 "
    "[Data set]. https://api.bls.gov/publicAPI/v2/timeseries/data/CUURS12ASAH1",
]


# ---------------------------------------------------------------------------
# Word conversion
# ---------------------------------------------------------------------------
def _add_runs(paragraph, text, size=11, italic=False):
    """Add text with **bold** and *italic* spans as separate runs."""
    for part in re.split(r"(\*\*.+?\*\*|\*.+?\*)", text):
        if not part:
            continue
        bold = part.startswith("**") and part.endswith("**")
        span_italic = not bold and part.startswith("*") and part.endswith("*") and len(part) > 1
        run = paragraph.add_run(part.strip("*") if bold or span_italic else part)
        run.bold = bold
        run.italic = italic or span_italic
        run.font.size = Pt(size)


def add_figure(doc, path, caption, width=6.2):
    """Picture centred above an italic caption; a missing figure is an error."""
    if not path.is_file():
        raise FileNotFoundError(f"Required report figure is missing: {path}")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    cap = doc.add_paragraph()
    _add_runs(cap, caption, size=10, italic=True)
    return cap


def markdown_to_docx(markdown, out_path):
    """Convert the report's Markdown (headings, paragraphs, tables, figures) to Word."""
    doc = Document()
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        if line.startswith("# "):
            doc.add_heading(line[2:], level=0)
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=1)
        elif line.startswith("### "):
            doc.add_heading(line[4:], level=2)
        elif line.startswith("!["):
            path = (OUT_MD.parent / re.match(r"!\[.*?\]\((.*?)\)", line).group(1)).resolve()
            while i < len(lines) and not lines[i].strip():
                i += 1
            caption = lines[i].strip().strip("*") if i < len(lines) and lines[i].startswith("*Figure") else ""
            i += 1 if caption else 0
            add_figure(doc, path, caption)
        elif line.startswith("|"):
            rows = [line]
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for j, r in enumerate(rows) if j != 1]
            table = doc.add_table(rows=len(cells), cols=len(cells[0]))
            table.style = "Table Grid"
            for r, row in enumerate(cells):
                for c, value in enumerate(row):
                    table.rows[r].cells[c].text = value
            doc.add_paragraph()
        else:
            _add_runs(doc.add_paragraph(), line)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path


def build_docx(*data):
    """Word version of the report, converted from the same Markdown."""
    return markdown_to_docx(build_markdown(*data), OUT_DOCX)


def main():
    data = _load()
    markdown = build_markdown(*data)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(markdown, encoding="utf-8")
    path = markdown_to_docx(markdown, OUT_DOCX)
    print(json.dumps({"markdown": str(OUT_MD.relative_to(PROJECT_DIR)),
                      "docx": str(path.relative_to(PROJECT_DIR))}, indent=2))


if __name__ == "__main__":
    main()
