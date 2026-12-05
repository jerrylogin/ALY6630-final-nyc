"""
Build the five-question Word draft with figures placed in each section.

Reads refreshed policy/cleaning results plus reports/validation_results.json.
Does not re-estimate models.

    python3 -m src.build_report
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from src import report_supplement
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUT_DOCX = PROJECT_DIR / "reports" / "drafts" / "ALY6630_Five_Questions_Draft.docx"
OUT_MD = PROJECT_DIR / "reports" / "drafts" / "ALY6630_Five_Questions_Draft.md"
FIG = PROJECT_DIR / "reports" / "figures"


AUTHORS = "Gifty Afful, Uday Patel, Jerry Sun, Yuqi Wang, Yingtong Yuan"
TITLE = "Exploratory Analysis of Manhattan Residential Sales Around Congestion Pricing"
INTRO = ("Owners and prospective buyers need to understand relative sale-price changes, while city planners "
         "need to distinguish housing-market responses from other economic shocks. Reduced traffic may improve "
         "neighborhood attractiveness; higher driving costs may instead reduce demand. We compare these competing "
         "hypotheses using descriptive distributions, stratified comparisons, a hedonic price model, and "
         "difference-in-differences (DiD), not a randomized experiment.")
DATA = ("The public NYC Department of Finance annualized sales data (w2pb-icbu) contain 151,996 transactions "
        "from 2019–2025 in Manhattan, Downtown Brooklyn and Long Island City. The outcome is recorded "
        "transaction price, not a valuation of every dwelling. The MTA geofence (srxy-5nxn) assigns treatment; "
        "MapPLUTO (64uk-42ks) supplies building attributes linked through condo unit and billing tables "
        "(eguu-7ie3 and p8u6-a6it). Public 311 requests (erm2-nwe9), NYC shelter CPI and national mortgage rates "
        "are supporting context. Extraction and joins are reproducible via python -m src.ingest, "
        "python -m src.clean and python -m src.zone; the repository includes source code, refreshed housing figures "
        "and result JSONs, but not the raw transaction snapshot. This revision independently downloaded and processed "
        "all five housing inputs and reran the housing models; 311 remains archived.")
RECOMMENDATIONS = ("For buyers and owners, use neighborhood- and tenure-specific comparable transactions rather "
                   "than applying the observed zone-wide percentage as a valuation adjustment. For planners, "
                   "monitor transaction mix and price trends alongside direct traffic measures; do not infer a "
                   "housing benefit or harm from the observed association alone. Before a stronger policy claim, "
                   "validate the comparison group, manually audit ambiguous boundary and package transactions, "
                   "and investigate the remaining coordinate discrepancies. If the "
                   "association remains negative after these checks, it would strengthen evidence of a relative "
                   "decline, but not remove all confounding; if it attenuates or reverses, the conclusion should "
                   "emphasize sensitivity to sample construction.")
LIMITATIONS = ("Housing models now use corrected measurements. "
               "The threshold exercise includes both descriptive gaps and refitted DiD coefficients. "
               "The adjusted interaction model is associational, not causal. Unit-level area "
               "remains unavailable; building attributes cannot substitute for apartment size. Annual shelter CPI "
               "and national mortgage rates provide context, not household financing controls. The 311 labels "
               "remain unvalidated. These limitations prevent a confident causal interpretation.")


def _load():
    return (
        json.loads((PROJECT_DIR / "reports" / "cleaning_log.json").read_text()),
        json.loads((PROJECT_DIR / "reports" / "policy_results.json").read_text()),
        json.loads((PROJECT_DIR / "reports" / "validation_results.json").read_text()),
        json.loads((PROJECT_DIR / "reports" / "zone_summary.json").read_text()),
        json.loads((PROJECT_DIR / "reports" / "text311_results.json").read_text()),
    )


def _pct(x, digits=1):
    return f"{x:.{digits}f}%"


def _money(x):
    if x >= 1_000_000:
        return f"${x/1_000_000:.2f} million"
    return f"${x:,.0f}"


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


def _traffic_summary(text311):
    d = text311["did_traffic_topic"]
    lo, hi = d["ci_pct"]
    return (f"The frozen Poisson DiD on traffic-topic counts gives {_pct(d['pct'])} "
            f"(95% CI {lo:.1f}% to {hi:+.1f}%, p = {d['p']:.3f}). The 311 window "
            "ends in 2026Q3, later than the housing analysis, and counts all of 2025Q1 as post.")


def add_heading(doc, text, level=1):
    return doc.add_heading(text, level=level)


def add_para(doc, text, *, bold=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(11)
    return p


def add_figure(doc, path, caption, width=6.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if not path.is_file():
        raise FileNotFoundError(f"Required report figure is missing: {path}")
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    cap = doc.add_paragraph()
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(10)
    return cap


def add_table(doc, headers, rows):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        table.rows[0].cells[i].text = h
    for r, row in enumerate(rows, start=1):
        for c, val in enumerate(row):
            table.rows[r].cells[c].text = str(val)
    doc.add_paragraph()
    return table


def build_markdown(cleaning, policy, validation, zone, text311):
    s1 = validation["section1_comparable_sales"]
    s2 = validation["section2_price_without_area"]
    s3 = validation["section3_pre_toll_comparability"]
    s4 = validation["section4_zone_misclassification"]
    s5 = validation["section5_repeat_sales"]
    did = policy["diff_in_diff"]
    repeat = policy["repeat_sales"]
    rob = policy.get("robustness", {})
    corrections = s1.get("corrections", {}).get("corrections", [])
    pre_traits = s3.get("pre_toll_similarity", {}).get("pre_toll_traits", [])
    baseline_pct = did["pct"]
    boot = rob.get("wild_cluster_bootstrap", {})

    def _spec_row(name, d, main="no"):
        if not d:
            return ""
        ci = d.get("ci_pct")
        ci_txt = f"{ci[0]:.1f}% to {ci[1]:.1f}%" if ci else "—"
        p = d.get("p")
        p_txt = f"{p:.3f}" if p is not None else "—"
        return f"| {name} | {_pct(d['pct'])} | {ci_txt} | {p_txt} | {main} |"

    spec_rows = "\n".join(r for r in [
        _spec_row("Baseline: official polygon", did, "yes"),
        _spec_row("Wild cluster bootstrap CI (same point)", boot, "no"),
        _spec_row("With 0.004° edge buffer", rob.get("with_edge_buffer"), "no"),
        _spec_row("Drop 59–60 St strip", rob.get("drop_59_60_strip"), "no"),
        _spec_row("Drop new construction (age ≤ 3)", rob.get("drop_new_construction"), "no"),
        _spec_row("Drop 2025Q1", rob.get("drop_2025q1"), "no"),
        _spec_row("Drop 2020", rob.get("drop_2020"), "no"),
        _spec_row("Condo only", rob.get("condo_only"), "no"),
        _spec_row("Co-op only", rob.get("coop_only"), "no"),
        _spec_row("Short window from 2023", policy.get("supplementary", {}).get("did_from_2023"), "no"),
        _spec_row("Cross-fitted residual DiD", policy.get("supplementary", {}).get("did_residual"), "no"),
        _spec_row("Backup BK/QN comparison", rob.get("backup_comparison"), "no"),
    ] if r)

    thr_rows = "\n".join(
        f"| ${t['min_price']:,} | {t['n']:,} | {_money(t['median'])} | "
        f"{t['log_median_gap']:.3f} |"
        for t in s1["price_thresholds"]["thresholds"]
    )
    validity_rows = "\n".join(
        f"| {c['field']} | {c['rule']} | {c['flagged']:,} | {c.get('fillable_from_pluto', 0)} |"
        for c in s1["validity"]["checks"]
    )
    correction_rows = "\n".join(
        f"| {c['field']} | {c['action']} | {c['flagged']:,} | "
        f"{c.get('corrected_to_missing', 0):,} | {c.get('filled_from_pluto', 0):,} |"
        for c in corrections
    )
    pre_trait_rows = "\n".join(
        f"| {r['group']} | {r['n']:,} | {_money(r['median_price'])} | "
        f"{r['condo_share']*100:.1f}% | {r['median_age']:.0f} | "
        f"{r['new_construction_share']*100:.1f}% |"
        for r in pre_traits
    )
    clean_rows = []
    for step in cleaning:
        if step["step"] == "raw":
            clean_rows.append(f"| Raw extraction | {step['rows_out']:,} | — |")
        else:
            clean_rows.append(
                f"| {step['step']} | {step['rows_out']:,} | {step.get('dropped', 0):,} |"
            )

    md = f"""# Congestion Pricing and Manhattan Sale Prices: Five Questions

{AUTHORS}

Northeastern University | ALY6630 | Vivian Clements Edwin, Ph.D. | December 5, 2026

## Introduction

{INTRO}

New York’s congestion pricing program began on **January 5, 2025**, covering Manhattan local streets south of and including 60th Street (Metropolitan Transportation Authority [MTA], n.d.-a). This report asks one question in five ways: **did residential sale prices inside the toll zone change, relative to nearby areas outside it, after tolling began?** Each section follows a fixed reading order: what is being checked, the figure for that check, what the figure shows, and what that implies for reading a toll effect. 311 evidence is one supporting paragraph, not its own section. Housing models have been re-estimated using corrected inputs.

## Data sources and extraction

{DATA}

---

## 1. Which sales can be compared?

**What we are checking.** Before any toll comparison, the sample must be market apartment sales with usable prices and building fields. Cleaning decisions are reported only as row counts. Impossible values are flagged with a fixed rule: year built before 1800 or after the sale year is missing (and filled from MapPLUTO only when that year is reasonable). The same validity pass covers area, floors, units, lot area, coordinates, and price. The $250 million sale is opened as a possible package. Price screens are judged by whether the zone–comparison median gap moves materially across thresholds of $0, $1,000, $10,000, and $100,000.

Sale-price distributions under successive screens, plus the cleaning and validity tables.

![Price distributions](../figures/validation/01_price_distributions.png)

*Figure 1. Sale-price distributions: residential sales before the price screen; after dropping package rows and sales at or above $250 million; then after the $10,000 screen. Display is capped at $10 million; medians use the uncapped sample.*

![Original price distribution from EDA](../figures/eda/03_price_distribution.png)

*Figure 2. Original and log sale-price distributions in the cleaned sample (EDA). Median price is about $1.08 million; the right tail reaches $250 million.*

**What the figures show.** Cleaning keeps 99,708 of 151,996 extracted rows (65.6%). The decisive cuts are the market-price screen (−32,491), apartment-category selection (−16,480), and package collapse (3,317 rows removed across 1,346 candidate package groups). Year built = 190 (118 West 13th Street, 2025-07-30) is resolved in formal cleaning: set to missing (MapPLUTO has no usable replacement), so building age is no longer 1,835 years. Table 2a documents the same rule applied to other numeric fields (419 nonpositive building-unit values and 153 nonpositive lot-area values set to missing). Corrections are applied in the formal cleaning pipeline before model fitting. The $250 million record appears once in the raw sales and does not trigger the same-address, same-day, same-price package rule. That does not establish what the deed covered. Across price thresholds of $0, $1,000, $10,000, and $100,000, the zone–comparison log-median gap ranges only {s1['price_thresholds']['gap_range_log']:.3f} (not material under the pre-fixed rule).

**What this means for a toll-effect reading.** The comparison sample is usable apartment market sales after transparent screens. Extreme building-level transfers are measurement flags, not evidence about congestion pricing. Table 3 compares pooled median price gaps using the official-polygon groups. The additional sensitivity results below refit DiD at each threshold.

### Table 1. Cleaning decisions (rows only)

| Stage | Records retained | Removed |
|---|---:|---:|
{chr(10).join(clean_rows)}

### Table 2. Validity flags (before correction)

| Field | Rule | Flagged | Fillable from MapPLUTO |
|---|---|---:|---:|
{validity_rows}

### Table 2a. Corrections applied in the validation frame

| Field | Action | Flagged | Set to missing | Filled from MapPLUTO |
|---|---|---:|---:|---:|
{correction_rows}

*Note. Price-model inputs and EDA use the corrected formal clean table; the validity table documents pre-correction flags.*

### Table 3. Descriptive price-screen comparison (zone vs comparison)

| Minimum price | N | Median | Log median gap (zone − comparison) |
|---|---:|---:|---:|
{thr_rows}

---

## 2. Without square footage, what still explains price?

**What we are checking.** Usable unit area is almost entirely absent. The correlation matrix is retained as a descriptive map, not as a multivariate model. Prices are read as grouped medians: condominiums and cooperatives separately, then by building age, neighborhood, and construction era. MapPLUTO floors, residential units, and lot area are whole-building fields; they do not measure the size of the apartment sold.

![Area missingness](../figures/eda/02_sqft_missing_by_year.png)

*Figure 3. Square-footage unavailability by year and ownership type (EDA). Area is unusable when null or zero; overall share is 99.8%.*

![Area missing by group](../figures/validation/02_area_missing_by_group.png)

*Figure 4. Area missingness by study group and ownership type.*

![Price by tenure and age](../figures/validation/02_price_by_tenure_age.png)

*Figure 5. Median price by ownership type and building age (zone and comparison sales).*

![Price by tenure and era](../figures/validation/02_price_by_tenure_era.png)

*Figure 5b. Median price by ownership type and construction period.*

![Price interactions](../figures/validation/02_price_interactions.png)

*Figure 5c. Type × construction period × group interactions.*

![Neighborhood heatmap](../figures/validation/02_neighborhood_price_heatmap.png)

*Figure 5d. Median price by neighborhood and ownership type.*

![Missing heatmap](../figures/validation/11_missing_heatmap.png)

*Figure 5e. Missing-value shares across predictors by type and group (point 11).*

![Predictor distributions](../figures/validation/11_predictor_distributions.png)

*Figure 5f. Distributions of log price, building age, floors, and units after cleaning/transforms.*

![Correlations](../figures/eda/04_correlations.png)

*Figure 6. Spearman correlations among log price and building fields (descriptive only; not a substitute for the interaction panels above).*

**What the figures show.** Unusable square footage is 99.8% overall and remains near-complete in every study group and ownership type; it is a limitation, not a variable to impute. Missingness for other predictors is far lower but still varies by tenure (unit identifiers especially for co-ops). Condominium medians sit well above cooperatives. Age and construction-period medians are nonlinear (U-shaped for condominiums). Type × era × group panels show that zone–comparison gaps are not uniform across construction periods. Neighborhood medians reinforce that location and ownership type jointly structure prices. Building-level floors and unit counts are whole-building fields and are not apartment size.

**What this means for a toll-effect reading.** Any zone–outside price gap mixes ownership mix, building age, neighborhood, and construction period with possible toll effects. Pairwise correlations alone understate those interactions. Missing unit size blocks a size-adjusted comparison; building attributes cannot stand in for apartment area.

---

## 3. Before tolling, were the two groups comparable?

**What we are checking.** Whether the {_pct(baseline_pct)} polygon baseline can be read as a toll effect depends on three pre-toll checks: similar homes, similar sale mix, and prices that moved together. Reading rule: if any pre-toll placebo DiD is significant at 5%, parallel trends are reported as a **warning**, not as “pre-toll trends were parallel.” Seasonality uses quarterly volume and prices; prices are also shown CPI-adjusted; mortgage rates are a shared macro backdrop; 2020 is separated from 2021–2024 recovery.

![Sale mix](../figures/eda/05_sale_mix.png)

*Figure 7. Annual volume and housing composition by study group (EDA).*

![Zone–comparison gap](../figures/eda/06_zone_comparison_gap.png)

*Figure 8. Quarterly median log-price gap, zone minus comparison, by ownership type (EDA).*

![Event study](../figures/event_study.png)

*Figure 9. Event study of cross-fitted log-price residuals, with neighborhood-clustered intervals (reference 2024Q3).*

![Diagnostics event study](../figures/diagnostics_event_study_ref2023Q3.png)

*Figure 9b. Diagnostic event study of cross-fitted log-price residuals (reference 2023Q3).*

![Placebos](../figures/diagnostics_placebos.png)

*Figure 10. Pre-toll placebo DiD estimates.*

![Real prices and rates](../figures/validation/03_real_prices_and_rates.png)

*Figure 11. Median sale prices deflated by NYC shelter CPI (2024 = 100) and the national 30-year fixed mortgage rate.*

![Seasonal volume](../figures/validation/03_seasonal_volume.png)

*Figure 12. Seasonal sales volume by group (quarters pooled across years).*

![Seasonal prices](../figures/validation/03_seasonal_prices.png)

*Figure 12b. Seasonal median prices by group.*

### Table 4. Pre-toll trait comparison (2019 through 2025-01-04)

| Group | N | Median price | Condo share | Median age | New construction |
|---|---:|---:|---:|---:|---:|
{pre_trait_rows}

**What the figures show.** Before tolling, the zone already sold a higher condominium share and a somewhat different age mix than the Upper West/East Side comparison (Table 4). Unadjusted condominium gaps move before 2025; cooperative gaps are flatter. {_placebo_summary(policy)} Residual pre-trend slopes are insignificant, but those tests do not certify parallel trends for the log-price DiD. The selected anticipation checks show no clear signal. Seasonal volume and seasonal median prices both vary by quarter in both groups. 2020 volumes fall in both groups; 2021–2024 recovery restores higher counts. CPI-adjusted medians and mortgage rates show a shared financing backdrop after 2021.

**What this means for a toll-effect reading.** Pre-toll placebos that are already negative and significant are a warning against treating {_pct(baseline_pct)} as the toll’s causal effect. Pre-toll trait and mix differences, plus pandemic disruption, further weaken a simple parallel-trends story. Section 3 therefore limits, rather than licenses, a causal reading of the baseline.

---

## 4. Were homes assigned to the wrong side of the zone?

**What we are checking.** **Baseline treatment uses the official MTA polygon.** The 0.004° edge buffer is sensitivity only. The 2,155 buffer sales are profiled on their own. 200 m and 400 m donuts and the 59th–60th Street strip stay in this section.

![Boundary map](../figures/eda/07_boundary_map.png)

*Figure 13. Sales near the tolling geofence. Orange edge sales are excluded from the baseline zone and added only in the buffer sensitivity.*

![Edge buffer profile](../figures/validation/04_edge_buffer_profile.png)

*Figure 14. Ownership type and prices for the 2,155 edge-buffer sales.*

**What the figures show.** All 2,155 buffer sales lie outside the official polygon. They are mostly condominiums, concentrated in Tribeca and the Lower East Side. Under the locked baseline they are **not** in the zone (they sit in `other`); adding them back is the `with_edge_buffer` sensitivity ({_pct(rob.get('with_edge_buffer', {}).get('pct', float('nan')))} vs baseline {_pct(baseline_pct)}). Dropping the 59–60 St strip yields {_pct(rob.get('drop_59_60_strip', {}).get('pct', float('nan')))}. Donut sensitivity is documented in the refreshed policy diagnostics.

**What this means for a toll-effect reading.** Edge sales are a real classification issue, but moving them in or out of the zone does not flip the association reading. Spillover diagnostics remain inconclusive. Boundary rules are therefore documented as sensitivities around a polygon baseline, not as a search for a preferred estimate.

---

## 5. What do repeat sales of the same unit show?

**What we are checking.** Repeat sales ask whether the homes sold after tolling are different units from those sold before. Reading rule fixed first: if co-ops without unit numbers are more than 10% cheaper at the median, or missingness differs by more than 15 points across groups, the repeat-sale sample cannot represent all sales.

![Missing unit shares](../figures/validation/05_missing_unit_shares.png)

*Figure 15. Share of co-op sales without an apartment number, by year and group.*

**What the figure shows.** {_repeat_summary(repeat)} About 18.6% of co-op sales lack a unit number in both the zone and the comparison group. Those without numbers are only about 1.8% cheaper at the median ({_money(s5['coop_median_without_unit'])} vs {_money(s5['coop_median_with_unit'])}), so the price and group-concentration rules do not trip a selection warning. The year pattern does: in 2021, about 98% of zone co-ops and 95% of comparison co-ops lack apartment numbers, so almost no 2021 co-op sales can enter repeat-sale pairs.

**What this means for a toll-effect reading.** The repeat-sales association is in the same direction as the baseline and also insignificant. It answers “same identified units” only for units that can be identified. The 2021 co-op identifier collapse means the repeat-sale panel under-represents co-ops from that year in both groups; the sample is not the full market even though missingness is balanced across zone and comparison.

---

## 311 (supporting paragraph)

Traffic-related 311 complaints are supporting context only. {_traffic_summary(text311)} Topic labels have not been validated against the hand-label sample, and complaint shares are not vehicle counts. This paragraph does not identify a housing-price mechanism.

![311 topic shift](../figures/eda/09_311_topic_shift.png)

*Figure 16. Relative changes in complaint topic shares (archived exploratory 311 output; not directly comparable to the housing sample).*

---

## Results and discussion

### Locked baseline and sensitivity ledger

The 2019–2025 log-price DiD compares the official-polygon zone with Upper West/East Side sales outside it. It controls for building class category, construction decade and quarter fixed effects, with standard errors clustered by neighborhood.

| Specification | Estimate | 95% CI | p | Main result? |
|---|---:|---|---:|---|
{spec_rows}

*Reading rule: the official-polygon DiD is the only main result. More-significant rows (for example drop-new-construction, backup BK/QN, or a bootstrap interval that excludes zero) are sensitivities or alternative uncertainty—not replacements. Causal language stays off because pre-toll placebos already warn against parallel trends.*

The locked baseline association is **{_pct(baseline_pct)}** (clustered 95% CI **{_pct(did['ci_pct'][0])} to {_pct(did['ci_pct'][1])}**, p = {did['p']:.3f}; n = {did['n']:,}). Wild cluster bootstrap (399 draws, 31 neighborhoods) gives a percentile interval of **{_pct(boot.get('ci_pct', [float('nan'), float('nan')])[0])} to {_pct(boot.get('ci_pct', [0.0, float('nan')])[1])}** for the same point estimate. That bootstrap interval is reported as uncertainty under few clusters; it does **not** overturn the parallel-trends warning or authorize a causal claim.

Four checks weaken a causal reading: (1) several pre-toll placebos are themselves significantly negative; (2) edge-buffer and strip assignment can move sales across the boundary without changing the association story; (3) sale composition differs across groups and shifts after tolling on price-defined top-quintile share; (4) repeat sales omit most 2021 co-ops because apartment numbers are missing. Unexpected or more-significant sensitivities (including drop-new-construction at about {_pct(rob.get('drop_new_construction', {}).get('pct', float('nan')))}) are retained in the ledger and are not promoted. The insignificant repeat-sales check (about {_pct(repeat['pct'])}, p = {repeat['p']:.3f}) and the insignificant 311 traffic DiD stay as estimated. With the current comparison design, the relative price change cannot be reliably attributed to the toll; that does not show the toll had no effect.

---

## Additional validation: corrected-data sensitivity and interactions

{report_supplement.markdown()}

## Limitations and recommendations

{LIMITATIONS}

{RECOMMENDATIONS}

## Conclusion

The official-polygon comparison indicates a relative price decline of {_pct(baseline_pct)}, but the clustered confidence interval includes zero and pre-policy placebos warn against causal attribution. The first-year evidence therefore supports a cautious descriptive association, not a reliable estimate of the toll’s causal impact.

## References

New York City Department of Finance. (n.d.). ACRIS real property master and legals [Data sets]. https://data.cityofnewyork.us/d/bnx9-e6tj and https://data.cityofnewyork.us/d/8h5j-fqxa

Callaway, B., & Sant’Anna, P. H. C. (2026, July 30). Introduction to DiD with multiple time periods. *did*. https://bcallaway11.github.io/did/articles/multi-period-did.html

City of New York. (n.d.). 311 service requests from 2020 to present [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/erm2-nwe9

U.S. Bureau of Labor Statistics. (n.d.). NYC metro shelter CPI-U, annual observations, CUURS12ASAH1 [Data set; 2025 average covers 11 published months]. https://api.bls.gov/publicAPI/v2/timeseries/data/CUURS12ASAH1?startyear=2019&endyear=2025&annualaverage=true

Freddie Mac. (n.d.). 30-Year Fixed Rate Mortgage Average in the United States, MORTGAGE30US [Data set]. FRED, Federal Reserve Bank of St. Louis. https://fred.stlouisfed.org/series/MORTGAGE30US

Metropolitan Transportation Authority. (n.d.-a). A new congestion relief zone for New York [Fact sheet]. https://www.mta.info/document/131571

Metropolitan Transportation Authority. (n.d.-b). MTA Central Business District geofence beginning June 2024 [Data set]. New York State Open Data. https://data.ny.gov/d/srxy-5nxn

New York City Department of City Planning. (n.d.). Primary Land Use Tax Lot Output (PLUTO) [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/64uk-42ks

New York City Department of Finance. (n.d.-a). Digital tax map: Condominium units [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/eguu-7ie3

New York City Department of Finance. (n.d.-b). Digital tax map: Condominiums [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/p8u6-a6it

New York City Department of Finance. (n.d.-c). NYC citywide annualized calendar sales update [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/w2pb-icbu

Roth, J. (2022). Pretest with caution: Event-study estimates after testing for parallel trends. *American Economic Review: Insights, 4*(3), 305–322. https://doi.org/10.1257/aeri.20210236
"""
    return md


def build_docx(cleaning, policy, validation, zone, text311):
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)

    s1 = validation["section1_comparable_sales"]
    s2 = validation["section2_price_without_area"]
    s3 = validation["section3_pre_toll_comparability"]
    s4 = validation["section4_zone_misclassification"]
    s5 = validation["section5_repeat_sales"]
    did = policy["diff_in_diff"]
    repeat = policy["repeat_sales"]
    rob = policy.get("robustness", {})
    boot = rob.get("wild_cluster_bootstrap", {})
    corrections = s1.get("corrections", {}).get("corrections", [])
    pre_traits = s3.get("pre_toll_similarity", {}).get("pre_toll_traits", [])

    add_heading(doc, TITLE, 0)
    for line in (AUTHORS, "Northeastern University", "ALY6630", "Vivian Clements Edwin, Ph.D.", "December 5, 2026"):
        add_para(doc, line).alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()
    add_heading(doc, "Introduction", 1)
    add_para(doc, INTRO)

    add_para(
        doc,
        "New York’s congestion pricing program began on January 5, 2025, covering "
        "Manhattan local streets south of and including 60th Street (Metropolitan "
        "Transportation Authority [MTA], n.d.-a). This report asks one question in "
        "five ways: did residential sale prices inside the toll zone change, relative "
        "to nearby areas outside it, after tolling began? Each section follows a fixed "
        "reading order—what is being checked, the figure for that check, what the figure "
        "shows, and what that implies for a toll-effect reading. 311 evidence is one "
        "supporting paragraph. Housing models have been re-estimated using corrected inputs.",
    )

    add_heading(doc, "Data sources and extraction", 1)
    add_para(doc, DATA)

    # --- Section 1 ---
    add_heading(doc, "1. Which sales can be compared?", 1)
    add_para(
        doc,
        "What we are checking. Before any toll comparison, the sample must be market "
        "apartment sales with usable prices and building fields. Cleaning decisions are "
        "reported only as row counts. Impossible values use a fixed rule: year built "
        "before 1800 or after the sale year is treated as missing, and filled from "
        "MapPLUTO only when that year is reasonable. The same validity pass covers area, "
        "floors, units, lot area, coordinates, and price. The $250 million sale is opened "
        "as a possible package. Price screens are judged by whether the zone–comparison "
        "median gap moves materially across thresholds of $0, $1,000, $10,000, and $100,000.",
    )

    add_figure(
        doc,
        FIG / "validation" / "01_price_distributions.png",
        "Figure 1. Sale-price distributions under successive screens (display capped at $10 million).",
    )
    add_figure(
        doc,
        FIG / "eda" / "03_price_distribution.png",
        "Figure 2. Original and log sale-price distributions in the cleaned sample (EDA). "
        "Median ≈ $1.08 million; maximum = $250 million.",
    )
    add_para(
        doc,
        "What the figures show. Cleaning keeps 99,708 of 151,996 extracted rows. The "
        "decisive cuts are the market-price screen (−32,491), apartment-category selection "
        "(−16,480), and package collapse (3,317 rows removed across 1,346 candidate groups). Year built = 190 (118 West 13th Street) "
        "is resolved in formal cleaning by setting it to missing (MapPLUTO has no "
        "usable fill), so age is no longer 1,835 years. Nonpositive building-unit and "
        f"lot-area values ({s1['validity']['checks'][3]['flagged']} and "
        f"{s1['validity']['checks'][4]['flagged']}) are set to missing. The formal clean "
        "table used by price models is corrected. The $250 million record appears once "
        "in the raw sales and does not trigger the package rule; that does not establish "
        "what the deed covered. Across the four price thresholds, "
        f"the zone–comparison log-median gap ranges only {s1['price_thresholds']['gap_range_log']:.3f}.",
    )
    add_para(
        doc,
        "What this means for a toll-effect reading. The comparison sample is usable "
        "apartment market sales after transparent screens. Extreme building-level "
        "transfers are measurement flags, not evidence about congestion pricing. Table 3 "
        "compares pooled median gaps; additional estimates below refit DiD at each threshold.",
    )

    add_para(doc, "Table 1. Cleaning decisions (rows only)", bold=True)
    clean_rows = []
    for step in cleaning:
        if step["step"] == "raw":
            clean_rows.append(["Raw extraction", f"{step['rows_out']:,}", "—"])
        else:
            clean_rows.append(
                [step["step"], f"{step['rows_out']:,}", f"{step.get('dropped', 0):,}"]
            )
    add_table(doc, ["Stage", "Retained", "Removed"], clean_rows)

    add_para(doc, "Table 2. Validity flags (before correction)", bold=True)
    add_table(
        doc,
        ["Field", "Rule", "Flagged", "Fillable from MapPLUTO"],
        [
            [c["field"], c["rule"], f"{c['flagged']:,}", str(c.get("fillable_from_pluto", 0))]
            for c in s1["validity"]["checks"]
        ],
    )
    add_para(doc, "Table 2a. Corrections in the validation frame", bold=True)
    add_table(
        doc,
        ["Field", "Action", "Flagged", "Set to missing", "Filled from MapPLUTO"],
        [
            [
                c["field"],
                c["action"],
                f"{c['flagged']:,}",
                f"{c.get('corrected_to_missing', 0):,}",
                f"{c.get('filled_from_pluto', 0):,}",
            ]
            for c in corrections
        ],
    )

    add_para(doc, "Table 3. Descriptive price-screen comparison", bold=True)
    add_table(
        doc,
        ["Minimum price", "N", "Median", "Log median gap"],
        [
            [
                f"${t['min_price']:,}",
                f"{t['n']:,}",
                _money(t["median"]),
                f"{t['log_median_gap']:.3f}",
            ]
            for t in s1["price_thresholds"]["thresholds"]
        ],
    )

    # --- Section 2 ---
    add_heading(doc, "2. Without square footage, what still explains price?", 1)
    add_para(
        doc,
        "What we are checking. Usable unit area is almost entirely absent. The correlation "
        "matrix stays as a descriptive map, not a multivariate analysis. Prices are read as "
        "grouped medians—condominiums and cooperatives separately, then by building age, "
        "neighborhood, and construction era. MapPLUTO floors, residential units, and lot "
        "area are whole-building fields; they do not measure the size of the apartment sold.",
    )

    add_figure(
        doc,
        FIG / "eda" / "02_sqft_missing_by_year.png",
        "Figure 3. Square-footage unavailability by year and ownership type (EDA). Overall unusable share = 99.8%.",
    )
    add_figure(
        doc,
        FIG / "validation" / "02_area_missing_by_group.png",
        "Figure 4. Area missingness by study group and ownership type.",
    )
    add_figure(
        doc,
        FIG / "validation" / "02_price_by_tenure_age.png",
        "Figure 5. Median price by ownership type and building age.",
    )
    add_figure(
        doc,
        FIG / "validation" / "02_price_by_tenure_era.png",
        "Figure 5b. Median price by ownership type and construction period.",
    )
    add_figure(
        doc,
        FIG / "validation" / "02_price_interactions.png",
        "Figure 5c. Type × construction period × group interactions.",
    )
    add_figure(
        doc,
        FIG / "validation" / "02_neighborhood_price_heatmap.png",
        "Figure 5d. Median price by neighborhood and ownership type.",
    )
    add_figure(
        doc,
        FIG / "validation" / "11_missing_heatmap.png",
        "Figure 5e. Missing-value shares by field, ownership type, and group.",
    )
    add_figure(
        doc,
        FIG / "validation" / "11_predictor_distributions.png",
        "Figure 5f. Predictor distributions after cleaning and transforms.",
    )
    add_figure(
        doc,
        FIG / "eda" / "04_correlations.png",
        "Figure 6. Spearman correlations (descriptive only; not a substitute for interactions).",
    )
    add_para(
        doc,
        f"What the figures show. Unusable square footage is "
        f"{s2['area_missingness']['overall_missing_share']*100:.1f}% overall and remains "
        "near-complete in every study group and ownership type; it is a limitation, not a "
        "variable to impute. Interaction panels show that type, age/era, neighborhood, and "
        "group jointly structure prices; pairwise correlations alone are insufficient. "
        "Building floors and units are whole-building fields, not apartment size.",
    )
    add_para(
        doc,
        "What this means for a toll-effect reading. Any zone–outside price gap mixes "
        "ownership mix, building age, neighborhood, and construction period with possible "
        "toll effects. Missing unit size blocks a size-adjusted comparison.",
    )

    # --- Section 3 ---
    add_heading(doc, "3. Before tolling, were the two groups comparable?", 1)
    add_para(
        doc,
        f"What we are checking. Whether the {_pct(did['pct'])} baseline can be read as a toll effect "
        "depends on three pre-toll checks: similar homes, similar sale mix, and prices that "
        "moved together. Reading rule: if any pre-toll placebo DiD is significant "
        "at 5%, parallel trends are reported as a warning, not as “pre-toll trends were "
        "parallel.” Seasonality uses quarterly volume and prices; prices are also shown "
        "CPI-adjusted; mortgage rates are a shared macro backdrop; 2020 is separated from "
        "the 2021–2024 recovery.",
    )

    add_figure(doc, FIG / "eda" / "05_sale_mix.png",
               "Figure 7. Annual volume and housing composition by study group (EDA).")
    add_figure(doc, FIG / "eda" / "06_zone_comparison_gap.png",
               "Figure 8. Quarterly median log-price gap, zone minus comparison (EDA).")
    add_figure(doc, FIG / "event_study.png",
               "Figure 9. Event study of cross-fitted log-price residuals, with clustered intervals (reference 2024Q3).")
    add_figure(doc, FIG / "diagnostics_event_study_ref2023Q3.png",
               "Figure 9b. Diagnostic event study of cross-fitted log-price residuals (reference 2023Q3).")
    add_figure(doc, FIG / "diagnostics_placebos.png",
               "Figure 10. Pre-toll placebo DiD estimates.")
    add_figure(doc, FIG / "validation" / "03_real_prices_and_rates.png",
               "Figure 11. Median prices deflated by NYC shelter CPI (2024 = 100) and the national 30-year fixed mortgage rate.")
    add_figure(doc, FIG / "validation" / "03_seasonal_volume.png",
               "Figure 12. Seasonal sales volume by group.")
    add_figure(doc, FIG / "validation" / "03_seasonal_prices.png",
               "Figure 12b. Seasonal median prices by group.")
    if pre_traits:
        add_para(doc, "Table 4. Pre-toll trait comparison", bold=True)
        add_table(
            doc,
            ["Group", "N", "Median price", "Condo share", "Median age", "New construction"],
            [
                [
                    r["group"],
                    f"{r['n']:,}",
                    _money(r["median_price"]),
                    f"{r['condo_share']*100:.1f}%",
                    f"{r['median_age']:.0f}",
                    f"{r['new_construction_share']*100:.1f}%",
                ]
                for r in pre_traits
            ],
        )
    add_para(
        doc,
        "What the figures show. Before tolling, the zone already differed from the "
        "comparison group in condominium share and age mix. Unadjusted condominium gaps "
        f"move before 2025. {_placebo_summary(policy)} Seasonal volume and seasonal "
        "prices both vary by quarter. 2020 volumes fall in both groups; 2021–2024 restores "
        "higher counts. Mortgage rates rise into the mid-6% range as a shared backdrop.",
    )
    add_para(
        doc,
        f"What this means for a toll-effect reading. Pre-toll placebos that are already "
        f"negative and significant are a warning against treating {_pct(did['pct'])} as the "
        "toll’s causal effect. Sale-mix differences and pandemic disruption further weaken "
        "a simple parallel-trends story. Section 3 limits, rather than licenses, a causal reading.",
    )

    # --- Section 4 ---
    add_heading(doc, "4. Were homes assigned to the wrong side of the zone?", 1)
    add_para(
        doc,
        "What we are checking. Baseline treatment uses the official MTA polygon. The "
        "0.004° edge buffer is sensitivity only. The 2,155 buffer sales are profiled on "
        "their own. 200 m and 400 m donuts and the 59th–60th Street strip stay in this section.",
    )

    add_figure(doc, FIG / "eda" / "07_boundary_map.png",
               "Figure 13. Sales near the tolling geofence. Orange edge sales enter only in the buffer sensitivity.")
    add_figure(doc, FIG / "validation" / "04_edge_buffer_profile.png",
               "Figure 14. Ownership type and prices for the 2,155 edge-buffer sales.")
    edge = s4["edge_buffer_sales"]
    add_para(
        doc,
        f"What the figures show. All {edge['n']:,} buffer sales lie outside the official "
        f"polygon. Under the locked baseline they are not in the zone. Adding them back "
        f"gives {_pct(rob.get('with_edge_buffer', {}).get('pct', float('nan')))} versus "
        f"baseline {_pct(did['pct'])}. Dropping the 59–60 St strip yields "
        f"{_pct(rob.get('drop_59_60_strip', {}).get('pct', float('nan')))}. Prior DiD "
        "donut estimates are reported in the refreshed policy diagnostics.",
    )
    add_para(
        doc,
        "What this means for a toll-effect reading. Edge misclassification is real, but "
        "moving those sales in or out does not flip the association reading. Spillover "
        "diagnostics remain inconclusive.",
    )

    # --- Section 5 ---
    add_heading(doc, "5. What do repeat sales of the same unit show?", 1)
    add_para(
        doc,
        "What we are checking. Repeat sales ask whether the homes sold after tolling are "
        "different units from those sold before. Reading rule fixed first: if co-ops without "
        "unit numbers are more than 10% cheaper at the median, or missingness differs by "
        "more than 15 points across groups, the repeat-sale sample cannot represent all sales.",
    )

    add_figure(doc, FIG / "validation" / "05_missing_unit_shares.png",
               "Figure 15. Share of co-op sales without an apartment number, by year and group.")
    add_para(
        doc,
        f"What the figure shows. {_repeat_summary(repeat)} "
        f"About {s5['coop_missing_share']*100:.1f}% of "
        "co-op sales lack a unit number in both groups. Those without numbers are only "
        f"about {abs(s5['coop_price_gap_without_unit'])*100:.1f}% cheaper at the median, "
        "so the price and group-concentration rules do not trip a selection warning. The "
        "year pattern does: in 2021, about 98% of zone co-ops and 95% of comparison co-ops "
        "lack apartment numbers.",
    )
    add_para(
        doc,
        "What this means for a toll-effect reading. The repeat-sales association matches "
        "the baseline direction and is also insignificant. It answers “same identified "
        "units” only where identifiers exist. The 2021 co-op collapse means the repeat-sale "
        "panel under-represents that year’s co-ops in both groups.",
    )

    # --- 311 ---
    add_heading(doc, "311 (supporting paragraph)", 1)
    add_para(
        doc,
        f"Traffic-related 311 complaints are supporting context only. {_traffic_summary(text311)} "
        "Topic labels have not been validated against the hand-label sample, and "
        "complaint shares are not vehicle counts. This paragraph "
        "does not identify a housing-price mechanism.",
    )
    add_figure(doc, FIG / "eda" / "09_311_topic_shift.png",
               "Figure 16. Archived exploratory 311 topic shares; not directly comparable to the housing sample.")

    # --- Closing ---
    add_heading(doc, "Results and discussion", 1)
    add_para(doc, "Locked baseline and sensitivity ledger", bold=True)
    add_para(doc, "The 2019–2025 log-price DiD compares the official-polygon zone with Upper West/East Side sales outside it. It controls for building class category, construction decade and quarter fixed effects, with standard errors clustered by neighborhood.")
    ledger = [
        ("Baseline: official polygon", did, "yes"),
        ("Wild cluster bootstrap CI (same point)", boot, "no"),
        ("With 0.004° edge buffer", rob.get("with_edge_buffer"), "no"),
        ("Drop 59–60 St strip", rob.get("drop_59_60_strip"), "no"),
        ("Drop new construction (age ≤ 3)", rob.get("drop_new_construction"), "no"),
        ("Drop 2025Q1", rob.get("drop_2025q1"), "no"),
        ("Drop 2020", rob.get("drop_2020"), "no"),
        ("Condo only", rob.get("condo_only"), "no"),
        ("Co-op only", rob.get("coop_only"), "no"),
        ("Short window from 2023", policy.get("supplementary", {}).get("did_from_2023"), "no"),
        ("Cross-fitted residual DiD", policy.get("supplementary", {}).get("did_residual"), "no"),
        ("Backup BK/QN comparison", rob.get("backup_comparison"), "no"),
    ]
    add_table(
        doc,
        ["Specification", "Estimate", "95% CI", "p", "Main?"],
        [
            [
                name,
                _pct(d["pct"]),
                (f"{d['ci_pct'][0]:.1f}% to {d['ci_pct'][1]:.1f}%" if d.get("ci_pct") else "—"),
                (f"{d['p']:.3f}" if d.get("p") is not None else "—"),
                main,
            ]
            for name, d, main in ledger if d
        ],
    )
    add_para(
        doc,
        "Reading rule: only the official-polygon DiD is "
        "the main result. More-significant rows are sensitivities, not replacements.",
    )
    add_para(
        doc,
        f"The locked baseline association is {_pct(did['pct'])} "
        f"(clustered 95% CI {_pct(did['ci_pct'][0])} to {_pct(did['ci_pct'][1])}, "
        f"p = {did['p']:.3f}; n = {did['n']:,}). Wild cluster bootstrap "
        f"({boot.get('n_boot', 399)} draws) gives "
        f"{_pct(boot.get('ci_pct', [float('nan')])[0])} to "
        f"{_pct(boot.get('ci_pct', [0.0, float('nan')])[1])} for the same point estimate. "
        "The bootstrap interval does not overturn the parallel-trends warning or authorize "
        "a causal claim.",
    )
    add_para(
        doc,
        "Four checks weaken a causal reading: (1) several pre-toll placebos are themselves "
        "significantly negative; (2) edge-buffer and strip assignment can move sales across "
        "the boundary without changing the association story; (3) sale composition differs "
        "across groups and shifts after tolling on the price-defined top-quintile share; "
        "(4) repeat sales omit most 2021 co-ops because apartment numbers are missing. "
        "Unexpected or more-significant sensitivities are retained in the ledger and are "
        f"not promoted. Repeat sales are about {_pct(repeat['pct'])} (p = {repeat['p']:.3f}). "
        "With the current comparison design, the relative price change cannot be reliably "
        "attributed to the toll; that does not show the toll had no effect.",
    )

    add_heading(doc, "Additional validation: corrected-data sensitivity and interactions", 1)
    paragraphs, rows, model_rows, terms = report_supplement.results()
    add_para(doc, paragraphs[0])
    add_para(doc, paragraphs[1])
    add_figure(doc, FIG / "validation" / "deep_sensitivity.png", "Figure 17. Refitted DiD and clustered intervals.")
    add_table(doc, ["Specification","Estimate","95% CI","p","N"], rows)
    add_para(doc, paragraphs[2])
    add_table(doc, ["Interaction","Coefficient","SE","p"], terms)
    add_para(doc, paragraphs[3])
    add_para(doc, paragraphs[4])
    add_table(doc, ["Model","CV RMSE","2024 RMSE","2024 R²"], model_rows)
    add_heading(doc, "Limitations and recommendations", 1)
    add_para(doc, LIMITATIONS)
    add_para(doc, RECOMMENDATIONS)
    add_heading(doc, "Conclusion", 1)
    add_para(doc, f"The official-polygon comparison indicates a relative price decline of {_pct(did['pct'])}, "
             "but the clustered confidence interval includes zero and pre-policy placebos warn against causal attribution. "
             "The first-year evidence supports a cautious descriptive association, not a reliable estimate of the toll’s causal impact.")
    add_heading(doc, "References", 1)
    refs = [
        "New York City Department of Finance. (n.d.). ACRIS real property master and legals [Data sets]. https://data.cityofnewyork.us/d/bnx9-e6tj and https://data.cityofnewyork.us/d/8h5j-fqxa",
        "Callaway, B., & Sant’Anna, P. H. C. (2026, July 30). Introduction to DiD with multiple time periods. did. https://bcallaway11.github.io/did/articles/multi-period-did.html",
        "City of New York. (n.d.). 311 service requests from 2020 to present [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/erm2-nwe9",
        "U.S. Bureau of Labor Statistics. (n.d.). NYC metro shelter CPI-U, annual observations, CUURS12ASAH1 [Data set; 2025 average covers 11 published months]. https://api.bls.gov/publicAPI/v2/timeseries/data/CUURS12ASAH1?startyear=2019&endyear=2025&annualaverage=true",
        "Freddie Mac. (n.d.). 30-Year Fixed Rate Mortgage Average in the United States, MORTGAGE30US [Data set]. FRED, Federal Reserve Bank of St. Louis. https://fred.stlouisfed.org/series/MORTGAGE30US",
        "Metropolitan Transportation Authority. (n.d.-a). A new congestion relief zone for New York [Fact sheet]. https://www.mta.info/document/131571",
        "Metropolitan Transportation Authority. (n.d.-b). MTA Central Business District geofence beginning June 2024 [Data set]. New York State Open Data. https://data.ny.gov/d/srxy-5nxn",
        "New York City Department of City Planning. (n.d.). Primary Land Use Tax Lot Output (PLUTO) [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/64uk-42ks",
        "New York City Department of Finance. (n.d.-a). Digital tax map: Condominium units [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/eguu-7ie3",
        "New York City Department of Finance. (n.d.-b). Digital tax map: Condominiums [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/p8u6-a6it",
        "New York City Department of Finance. (n.d.-c). NYC citywide annualized calendar sales update [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/w2pb-icbu",
        "Roth, J. (2022). Pretest with caution: Event-study estimates after testing for parallel trends. American Economic Review: Insights, 4(3), 305–322. https://doi.org/10.1257/aeri.20210236",
    ]
    for ref in refs:
        add_para(doc, ref)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    return OUT_DOCX


def main():
    cleaning, policy, validation, zone, text311 = _load()
    md = build_markdown(cleaning, policy, validation, zone, text311)
    path = build_docx(cleaning, policy, validation, zone, text311)
    OUT_MD.write_text(md, encoding="utf-8")
    print(json.dumps({"markdown": str(OUT_MD.relative_to(PROJECT_DIR)),
                      "docx": str(path.relative_to(PROJECT_DIR))}, indent=2))


if __name__ == "__main__":
    main()
