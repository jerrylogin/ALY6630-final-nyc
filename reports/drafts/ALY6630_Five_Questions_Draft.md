# Congestion Pricing and Manhattan Sale Prices: Five Questions

Gifty Afful, Uday Patel, Jerry Sun, Yuqi Wang, Yingtong Yuan

Northeastern University | ALY6630 | Vivian Clements Edwin, Ph.D. | December 5, 2026

## Introduction

Owners and prospective buyers need to understand relative sale-price changes, while city planners need to distinguish housing-market responses from other economic shocks. Reduced traffic may improve neighborhood attractiveness; higher driving costs may instead reduce demand. We compare these competing hypotheses using descriptive distributions, stratified comparisons, a hedonic price model, and difference-in-differences (DiD), not a randomized experiment.

New York’s congestion pricing program began on **January 5, 2025**, covering Manhattan local streets south of and including 60th Street (Metropolitan Transportation Authority [MTA], n.d.-a). This report asks one question in five ways: **did residential sale prices inside the toll zone change, relative to nearby areas outside it, after tolling began?** Each section follows a fixed reading order: what is being checked, the figure for that check, what the figure shows, and what that implies for reading a toll effect. 311 evidence is one supporting paragraph, not its own section. Housing models have been re-estimated using corrected inputs.

## Data sources and extraction

The public NYC Department of Finance annualized sales data (w2pb-icbu) contain 151,996 transactions from 2019–2025 in Manhattan, Downtown Brooklyn and Long Island City. The outcome is recorded transaction price, not a valuation of every dwelling. The MTA geofence (srxy-5nxn) assigns treatment; MapPLUTO (64uk-42ks) supplies building attributes linked through condo unit and billing tables (eguu-7ie3 and p8u6-a6it). Public 311 requests (erm2-nwe9), NYC shelter CPI and national mortgage rates are supporting context. Extraction and joins are reproducible via python -m src.ingest, python -m src.clean and python -m src.zone; the repository includes source code, refreshed housing figures and result JSONs, but not the raw transaction snapshot. This revision independently downloaded and processed all five housing inputs and reran the housing models; 311 remains archived.

---

## 1. Which sales can be compared?

**What we are checking.** Before any toll comparison, the sample must be market apartment sales with usable prices and building fields. Cleaning decisions are reported only as row counts. Impossible values are flagged with a fixed rule: year built before 1800 or after the sale year is missing (and filled from MapPLUTO only when that year is reasonable). The same validity pass covers area, floors, units, lot area, coordinates, and price. The $250 million sale is opened as a possible package. Price screens are judged by whether the zone–comparison median gap moves materially across thresholds of $0, $1,000, $10,000, and $100,000.

Sale-price distributions under successive screens, plus the cleaning and validity tables.

![Price distributions](../figures/validation/01_price_distributions.png)

*Figure 1. Sale-price distributions: residential sales before the price screen; after dropping package rows and sales at or above $250 million; then after the $10,000 screen. Display is capped at $10 million; medians use the uncapped sample.*

![Original price distribution from EDA](../figures/eda/03_price_distribution.png)

*Figure 2. Original and log sale-price distributions in the cleaned sample (EDA). Median price is about $1.08 million; the right tail reaches $250 million.*

**What the figures show.** Cleaning keeps 99,708 of 151,996 extracted rows (65.6%). The decisive cuts are the market-price screen (−32,491), apartment-category selection (−16,480), and package collapse (3,317 rows removed across 1,346 candidate package groups). Year built = 190 (118 West 13th Street, 2025-07-30) is resolved in formal cleaning: set to missing (MapPLUTO has no usable replacement), so building age is no longer 1,835 years. Table 2a documents the same rule applied to other numeric fields (419 nonpositive building-unit values and 153 nonpositive lot-area values set to missing). Corrections are applied in the formal cleaning pipeline before model fitting. The $250 million record appears once in the raw sales and does not trigger the same-address, same-day, same-price package rule. That does not establish what the deed covered. Across price thresholds of $0, $1,000, $10,000, and $100,000, the zone–comparison log-median gap ranges only 0.009 (not material under the pre-fixed rule).

**What this means for a toll-effect reading.** The comparison sample is usable apartment market sales after transparent screens. Extreme building-level transfers are measurement flags, not evidence about congestion pricing. Table 3 compares pooled median price gaps using the official-polygon groups. The additional sensitivity results below refit DiD at each threshold.

### Table 1. Cleaning decisions (rows only)

| Stage | Records retained | Removed |
|---|---:|---:|
| Raw extraction | 151,996 | — |
| keep_market_sales | 119,505 | 32,491 |
| keep_residential | 103,025 | 16,480 |
| collapse_package_deals | 99,708 | 3,317 |
| flag_low_prices | 99,708 | 0 |
| parse_units | 99,708 | 0 |
| attach_pluto | 99,708 | 0 |
| correct_numeric_fields | 99,708 | 0 |

### Table 2. Validity flags (before correction)

| Field | Rule | Flagged | Fillable from MapPLUTO |
|---|---|---:|---:|
| year_built | < 1800 or > sale year | 1 | 0 |
| gross_square_feet | < 0 | 0 | 0 |
| building_floors | <= 0 | 0 | 0 |
| building_units | <= 0 | 419 | 0 |
| lot_area | <= 0 | 153 | 0 |
| latitude | outside NYC box | 0 | 0 |
| longitude | outside NYC box | 0 | 0 |
| sale_price | <= 0 | 0 | 0 |

### Table 2a. Corrections applied in the validation frame

| Field | Action | Flagged | Set to missing | Filled from MapPLUTO |
|---|---|---:|---:|---:|
| year_built | set impossible to missing; fill from MapPLUTO when reasonable | 1 | 1 | 0 |
| building_floors | <= 0 → missing | 0 | 0 | 0 |
| building_units | <= 0 → missing | 419 | 419 | 0 |
| lot_area | <= 0 → missing | 153 | 153 | 0 |
| gross_square_feet | < 0 → missing | 0 | 0 | 0 |
| latitude | outside NYC box → missing | 0 | 0 | 0 |
| longitude | outside NYC box → missing | 0 | 0 | 0 |

*Note. Price-model inputs and EDA use the corrected formal clean table; the validity table documents pre-correction flags.*

### Table 3. Descriptive price-screen comparison (zone vs comparison)

| Minimum price | N | Median | Log median gap (zone − comparison) |
|---|---:|---:|---:|
| $0 | 77,334 | $1.17 million | 0.030 |
| $1,000 | 76,749 | $1.19 million | 0.028 |
| $10,000 | 76,715 | $1.19 million | 0.027 |
| $100,000 | 76,309 | $1.20 million | 0.021 |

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

**What we are checking.** Whether the -4.6% polygon baseline can be read as a toll effect depends on three pre-toll checks: similar homes, similar sale mix, and prices that moved together. Reading rule: if any pre-toll placebo DiD is significant at 5%, parallel trends are reported as a **warning**, not as “pre-toll trends were parallel.” Seasonality uses quarterly volume and prices; prices are also shown CPI-adjusted; mortgage rates are a shared macro backdrop; 2020 is separated from 2021–2024 recovery.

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
| comparison | 27,775 | $1.16 million | 33.1% | 64 | 2.5% |
| zone | 37,152 | $1.20 million | 52.0% | 61 | 5.4% |

**What the figures show.** Before tolling, the zone already sold a higher condominium share and a somewhat different age mix than the Upper West/East Side comparison (Table 4). Unadjusted condominium gaps move before 2025; cooperative gaps are flatter. 4 of 6 pre-toll placebo starts have unadjusted p-values below .05, including January 2022 at -8.6% (p < .001). Residual pre-trend slopes are insignificant, but those tests do not certify parallel trends for the log-price DiD. The selected anticipation checks show no clear signal. Seasonal volume and seasonal median prices both vary by quarter in both groups. 2020 volumes fall in both groups; 2021–2024 recovery restores higher counts. CPI-adjusted medians and mortgage rates show a shared financing backdrop after 2021.

**What this means for a toll-effect reading.** Pre-toll placebos that are already negative and significant are a warning against treating -4.6% as the toll’s causal effect. Pre-toll trait and mix differences, plus pandemic disruption, further weaken a simple parallel-trends story. Section 3 therefore limits, rather than licenses, a causal reading of the baseline.

---

## 4. Were homes assigned to the wrong side of the zone?

**What we are checking.** **Baseline treatment uses the official MTA polygon.** The 0.004° edge buffer is sensitivity only. The 2,155 buffer sales are profiled on their own. 200 m and 400 m donuts and the 59th–60th Street strip stay in this section.

![Boundary map](../figures/eda/07_boundary_map.png)

*Figure 13. Sales near the tolling geofence. Orange edge sales are excluded from the baseline zone and added only in the buffer sensitivity.*

![Edge buffer profile](../figures/validation/04_edge_buffer_profile.png)

*Figure 14. Ownership type and prices for the 2,155 edge-buffer sales.*

**What the figures show.** All 2,155 buffer sales lie outside the official polygon. They are mostly condominiums, concentrated in Tribeca and the Lower East Side. Under the locked baseline they are **not** in the zone (they sit in `other`); adding them back is the `with_edge_buffer` sensitivity (-4.3% vs baseline -4.6%). Dropping the 59–60 St strip yields -4.3%. Donut sensitivity is documented in the refreshed policy diagnostics.

**What this means for a toll-effect reading.** Edge sales are a real classification issue, but moving them in or out of the zone does not flip the association reading. Spillover diagnostics remain inconclusive. Boundary rules are therefore documented as sensitivities around a polygon baseline, not as a search for a preferred estimate.

---

## 5. What do repeat sales of the same unit show?

**What we are checking.** Repeat sales ask whether the homes sold after tolling are different units from those sold before. Reading rule fixed first: if co-ops without unit numbers are more than 10% cheaper at the median, or missingness differs by more than 15 points across groups, the repeat-sale sample cannot represent all sales.

![Missing unit shares](../figures/validation/05_missing_unit_shares.png)

*Figure 15. Share of co-op sales without an apartment number, by year and group.*

**What the figure shows.** The repeat-sales estimate is -3.6% (p = 0.121; 14,204 pairs, 1,814 with the second sale after tolling). About 18.6% of co-op sales lack a unit number in both the zone and the comparison group. Those without numbers are only about 1.8% cheaper at the median ($835,000 vs $850,000), so the price and group-concentration rules do not trip a selection warning. The year pattern does: in 2021, about 98% of zone co-ops and 95% of comparison co-ops lack apartment numbers, so almost no 2021 co-op sales can enter repeat-sale pairs.

**What this means for a toll-effect reading.** The repeat-sales association is in the same direction as the baseline and also insignificant. It answers “same identified units” only for units that can be identified. The 2021 co-op identifier collapse means the repeat-sale panel under-represents co-ops from that year in both groups; the sample is not the full market even though missingness is balanced across zone and comparison.

---

## 311 (supporting paragraph)

Traffic-related 311 complaints are supporting context only. The frozen Poisson DiD on traffic-topic counts gives -6.7% (95% CI -17.5% to +5.5%, p = 0.270). The 311 window ends in 2026Q3, later than the housing analysis, and counts all of 2025Q1 as post. Topic labels have not been validated against the hand-label sample, and complaint shares are not vehicle counts. This paragraph does not identify a housing-price mechanism.

![311 topic shift](../figures/eda/09_311_topic_shift.png)

*Figure 16. Relative changes in complaint topic shares (archived exploratory 311 output; not directly comparable to the housing sample).*

---

## Results and discussion

### Locked baseline and sensitivity ledger

The 2019–2025 log-price DiD compares the official-polygon zone with Upper West/East Side sales outside it. It controls for building class category, construction decade and quarter fixed effects, with standard errors clustered by neighborhood.

| Specification | Estimate | 95% CI | p | Main result? |
|---|---:|---|---:|---|
| Baseline: official polygon | -4.6% | -9.0% to 0.1% | 0.056 | yes |
| Wild cluster bootstrap CI (same point) | -4.6% | -8.9% to -0.2% | — | no |
| With 0.004° edge buffer | -4.3% | -8.7% to 0.4% | 0.073 | no |
| Drop 59–60 St strip | -4.3% | -8.7% to 0.2% | 0.064 | no |
| Drop new construction (age ≤ 3) | -5.6% | -9.4% to -1.6% | 0.007 | no |
| Drop 2025Q1 | -5.0% | -9.6% to -0.2% | 0.041 | no |
| Drop 2020 | -3.8% | -8.4% to 1.1% | 0.123 | no |
| Condo only | -7.4% | -15.4% to 1.3% | 0.093 | no |
| Co-op only | -2.7% | -7.6% to 2.6% | 0.315 | no |
| Short window from 2023 | -2.7% | -7.9% to 2.9% | 0.340 | no |
| Cross-fitted residual DiD | -4.4% | -8.1% to -0.6% | 0.023 | no |
| Backup BK/QN comparison | -12.4% | -20.2% to -3.9% | 0.005 | no |

*Reading rule: the official-polygon DiD is the only main result. More-significant rows (for example drop-new-construction, backup BK/QN, or a bootstrap interval that excludes zero) are sensitivities or alternative uncertainty—not replacements. Causal language stays off because pre-toll placebos already warn against parallel trends.*

The locked baseline association is **-4.6%** (clustered 95% CI **-9.0% to 0.1%**, p = 0.056; n = 76,049). Wild cluster bootstrap (399 draws, 31 neighborhoods) gives a percentile interval of **-8.9% to -0.2%** for the same point estimate. That bootstrap interval is reported as uncertainty under few clusters; it does **not** overturn the parallel-trends warning or authorize a causal claim.

Four checks weaken a causal reading: (1) several pre-toll placebos are themselves significantly negative; (2) edge-buffer and strip assignment can move sales across the boundary without changing the association story; (3) sale composition differs across groups and shifts after tolling on price-defined top-quintile share; (4) repeat sales omit most 2021 co-ops because apartment numbers are missing. Unexpected or more-significant sensitivities (including drop-new-construction at about -5.6%) are retained in the ledger and are not promoted. The insignificant repeat-sales check (about -3.6%, p = 0.121) and the insignificant 311 traffic DiD stay as estimated. With the current comparison design, the relative price change cannot be reliably attributed to the toll; that does not show the toll had no effect.

---

## Additional validation: corrected-data sensitivity and interactions

The official ACRIS master record (document 2023051200360002, CRFN 2023000120128) confirms a $250 million DEED dated May 11, 2023. Its legal record matches Manhattan block 224, lot 1304, 450 Washington Street, unit COOP. The deed image and allocation across individual dwellings remain unverified. The record is not a confirmed ordinary apartment sale.

The refitted DiD range across thresholds is -5.07% to -4.52%; excluding both the $250m record and candidate packages gives -4.46%. This supports the $10,000 screen as a pragmatic nominal-transfer exclusion, not proof of causal identification.

![Refitted sensitivity](../figures/validation/deep_sensitivity.png)

*Figure 17. Refitted DiD and clustered intervals.*

| Specification | Estimate | 95% CI | p | N |
| --- | --- | --- | --- | --- |
| Minimum USD 0 | -5.07% | -10.74% to 0.97% | 0.098 | 76,813 |
| Minimum USD 1,000 | -4.52% | -8.95% to 0.13% | 0.056 | 76,082 |
| Minimum USD 10,000 | -4.57% | -9.04% to 0.12% | 0.056 | 76,049 |
| Minimum USD 100,000 | -4.60% | -9.13% to 0.15% | 0.058 | 75,622 |
| exclude 250m | -4.55% | -9.03% to 0.15% | 0.057 | 76,048 |
| exclude packages | -4.47% | -8.88% to 0.16% | 0.058 | 74,979 |
| exclude both | -4.46% | -8.87% to 0.18% | 0.059 | 74,978 |

Joint OLS on 75,921 complete records includes tenure interactions with age, construction era and neighborhood plus quarter effects (R² = 0.327). Age and era are correlated; coefficients describe conditional associations, not causal effects.

| Interaction | Coefficient | SE | p |
| --- | --- | --- | --- |
| C(tenure)[T.coop]:C(era)[T.1981–2000] | 0.021 | 0.166 | 0.902 |
| C(tenure)[T.coop]:C(era)[T.2001+] | -0.260 | 0.312 | 0.404 |
| C(tenure)[T.coop]:C(era)[T.pre1946] | -0.353 | 0.176 | 0.044 |
| C(tenure)[T.coop]:age10 | 0.014 | 0.032 | 0.653 |

Coordinate audit: 2,155 of 2,155 buffered transactions are outside the polygon; median distance 47.3 m, maximum 328.6 m. There are 1,556 distinct recorded addresses and 13 addresses with multiple coordinate pairs. MapPLUTO parcel centroids match 2,137 records, of which 1,043 fall inside. Reassigning these records gives -4.17% (95% CI -8.69% to 0.58%, p = 0.085). Parcel centroids are not verified street entrances; the polygon baseline is retained.

The three price models were retrained with corrected inputs using the original expanding-window CV and 2024 holdout. The CV-selected model is xgboost; prediction metrics are not causal estimates.

| Model | CV RMSE | 2024 RMSE | 2024 R² |
| --- | --- | --- | --- |
| linear | 0.922 | 0.704 | 0.362 |
| random_forest | 0.538 | 0.517 | 0.655 |
| xgboost | 0.531 | 0.517 | 0.656 |

## Limitations and recommendations

Housing models now use corrected measurements. The threshold exercise includes both descriptive gaps and refitted DiD coefficients. The adjusted interaction model is associational, not causal. Unit-level area remains unavailable; building attributes cannot substitute for apartment size. Annual shelter CPI and national mortgage rates provide context, not household financing controls. The 311 labels remain unvalidated. These limitations prevent a confident causal interpretation.

For buyers and owners, use neighborhood- and tenure-specific comparable transactions rather than applying the observed zone-wide percentage as a valuation adjustment. For planners, monitor transaction mix and price trends alongside direct traffic measures; do not infer a housing benefit or harm from the observed association alone. Before a stronger policy claim, validate the comparison group, manually audit ambiguous boundary and package transactions, and investigate the remaining coordinate discrepancies. If the association remains negative after these checks, it would strengthen evidence of a relative decline, but not remove all confounding; if it attenuates or reverses, the conclusion should emphasize sensitivity to sample construction.

## Conclusion

The official-polygon comparison indicates a relative price decline of -4.6%, but the clustered confidence interval includes zero and pre-policy placebos warn against causal attribution. The first-year evidence therefore supports a cautious descriptive association, not a reliable estimate of the toll’s causal impact.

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
