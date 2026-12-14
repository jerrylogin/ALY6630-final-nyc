# ALY6630 Final Project: Congestion Pricing and Manhattan Sale Prices

Draft pipeline, 2026-11-02. Team plan: *Team Plan: Congestion Pricing and Manhattan Sale Prices* (Nov 2, 2026).

## Question
Did Manhattan residential sale prices inside the congestion-pricing toll zone change, relative to nearby areas outside it, in the first year after tolling began on **January 5, 2025**? Framing: early impact in the first year, not the long-run effect.

## Data engineering, dashboard and CI/CD (requested by the instructor, plan agreed 2026-12-13)

The instructor asked for an interactive dashboard, a GitHub workflow that shows version control and team collaboration, data layers from a public source (bronze, silver, gold), a pipeline, and a simple CI/CD setup. Work is on the branch `data-layers-dashboard` (stacked on `final-draft-revisions` until PR #3 merges).

| Phase | Requirement | Change | Status |
|---|---|---|---|
| 1 | CI | `.github/workflows/ci.yml`: install requirements, run pytest (synthetic data only), gold schema tests, dashboard smoke test, on every push and pull request | Done: four checks, see README |
| 2 | Data layers | `data/raw` → `data/bronze` (API pulls), `data/processed` → `data/silver` (cleaned, zoned); new `src/gold.py` writes small aggregate tables to `data/gold/` (committed; the dashboard reads only these); `tests/test_gold.py` checks their schema | Done: 11 gold tables (0.6 MB), 17 tests |
| 3 | Pipeline | `src/pipeline.py`: one command for bronze → silver → gold → analysis → report, with `--from` to start at a later stage | Done: full run from silver in about 2.5 min |
| 4 | Dashboard | Streamlit app in `dashboard/` reading `data/gold/`: overview, price trends with filters, map, policy results with caveats, model and data quality | Done: 5 pages, smoke-tested in CI |
| 5 | CD | Streamlit Community Cloud deploys `main` on every merge (needs a team member's sign-in) | Setup steps in README; needs sign-in |
| 6 | Collaboration | README (layers, how to run, dashboard link, roles), pull request template, issues per phase, branch protection on `main` (CI must pass, one review) | README and PR template done; issues and branch protection to do |

Bronze and silver stay out of git (128 MB, reproducible from the API); gold is small and versioned so CI and the deployed dashboard can use it without the raw data.

Rerun check (2026-12-13): `python -m src.pipeline --from silver` reproduced every policy result exactly. The 311 Poisson DiD moved from −6.7% to −6.9% (95% CI −17.8% to +5.4%). The earlier value came from a run on another machine; two runs here give the same value. The report and presentation notes now use this run.

## Change plan after final-draft feedback (2026-12-13)

The instructor's ten comments on the final draft ask for clearer model development, model diagnostics and a report built around one analytical story. Work happens on the branch `final-draft-revisions`; each step lands as its own commit.

**Order of work:** 1 MapPLUTO timing → 2 model diagnostics → 3 cleaning and missing values → 4 report structure → 5 presentation. Step 1 comes first because it can change the model and the residual DiD, and every later figure depends on them.

| Step | Comments | Current state | Change | Status |
|---|---|---|---|---|
| 1 | 6 (MapPLUTO leakage) | Lot area, floors and building units come from the current MapPLUTO snapshot and are joined to 2019–2024 sales; missing year built is filled from it | Label each feature by source and timing; refit the tree models and the residual DiD with sale-time fields only; compare with the full feature set; if feasible, compare one archived PLUTO release with the current one | Done (2026-12-13), results below; archived-release comparison open |
| 2 | 4, 5, 7, 9 (models) | Expanding-window CV with one tuned parameter per model; one SHAP plot; no linear diagnostics | VIF (age vs year built vs era); linear residual, heteroscedasticity and influence diagnostics; RF vs XGBoost with bootstrap RMSE difference, actual vs predicted, errors by tenure and area; permutation importance next to SHAP | Done (2026-12-13), results below |
| 3 | 1, 2 (cleaning) | Before/after only for price; imputation in code but not explained | Before/after distributions and correlations for every corrected numeric field; explain median + missing-indicator imputation fitted inside each training fold; compare with complete cases and native missing handling | Done (2026-12-13), results below |
| 4 | 3, 8, 9 (report) | Validation in a separate section; caption cites a feedback point; medians without spread | Move each check into the section it supports; frame the policy result around the comparison-group problem; add IQR and n to grouped plots; remove feedback numbers | Done (2026-12-13), see below |
| 5 | 10 (presentation) | — | Talking points and Q&A on DiD assumptions, cross-fitting and correlation vs causation, for every team member | Done (2026-12-13): `reports/presentation_notes.md` |

### Step 1 · MapPLUTO timing (`src/leakage.py`, `reports/leakage_results.json`)
MapPLUTO was pulled on 2026-11-02 and describes each building as it is in that snapshot. Three model features come only from it (lot area, floors, building units), and 8,192 of 99,708 clean sales (8.2%) take their year built from it: 9.3% of zone sales and 8.3% of comparison sales. `clean.attach_pluto` now records `year_built_source` ("sales", "pluto" or "missing"). The check repeats the model protocol (same grids, expanding-window CV, 2024 holdout) and the two DiD estimates with sale-time fields only: sales-file year built and age, residential units, and the time terms.

| Feature set | Best model (CV) | 2024 RMSE (RF / XGB) | 2024 R² (RF / XGB) | Baseline DiD | Residual DiD |
|---|---|---|---|---|---|
| Full (with MapPLUTO fields) | XGBoost | 0.517 / 0.517 | 0.655 / 0.655 | −4.6% (−9.0% to +0.1%), p = 0.056 | −4.7% (−8.3% to −1.0%), p = 0.012 |
| Sale-time fields only | XGBoost | 0.632 / 0.636 | 0.486 / 0.479 | −4.7% (−9.1% to −0.2%), p = 0.043 | −4.3% (−8.7% to +0.3%), p = 0.068 |

**Reading.** The prediction model leans heavily on the MapPLUTO building fields: without them, holdout R² falls from about 0.66 to about 0.48. That drop measures how much the model uses these fields, not how much of it is leakage; most Manhattan buildings do not change lot area or floor count between 2019 and 2026, but the snapshot cannot show which ones did. The policy estimates barely move (baseline −4.6% vs −4.7%, residual −4.7% vs −4.3%), so the DiD reading does not depend on the current-snapshot fields. The linear model's CV RMSE is much worse with the MapPLUTO fields (0.92 vs 0.75) than without them, while its 2024 RMSE is better; this goes to step 2. Archived PLUTO releases would show which buildings changed, but their download location could not be confirmed and the comparison stays open.

**Rerun note.** All numbers above come from one fresh run of `src.clean`, `src.zone`, `src.model` and `src.event_study` on the raw pull of 2026-11-02. Everything that does not use model residuals (baseline DiD, placebos, repeat sales) matches the committed results exactly, and model metrics match to three decimals. The residual DiD is the same in two runs on one machine (−4.7%) but differs from the committed run made on another machine (−4.4%), and the supplementary table below (−3.7%) predates the numeric corrections; small differences between XGBoost fits add up across the seven cross-fitted years. The report must use one run throughout.

### Step 2 · Model diagnostics (`src/model_diagnostics.py`, `reports/model_diagnostics.json`, `reports/figures/models/`)
Same training years (2019–2023, 54,953 sales) and 2024 holdout (9,940 sales) as `src.model`; each model refit with its CV-selected setting.

**Multicollinearity.** Building age is sale year minus year built, so the two are almost the same variable (r = −0.999). With both in the model, VIF is about 24,000 for each and 29 for the quarter index; without year built every VIF is below 3.1 (21,696 complete training rows). The ridge penalty keeps the linear fit stable, and trees split on either one, so this affects how coefficients and importance are read, not predictions: in the importance table, the credit for building age is split between the two columns. Construction-era dummies (used only in the descriptive OLS of `src.validate_report`) carry the same information as age and are read the same way.

**Linear model.** OLS on the ridge design matrix (ridge with α = 10 on 55,000 rows is practically OLS): training R² 0.37. Residuals are heteroscedastic (Breusch–Pagan on fitted values, LM = 695, p < 0.001), right-skewed (skew 0.51, excess kurtosis 1.2) with a heavy upper tail in the Q–Q plot, and 0.8% of standardized residuals exceed 3. Influence is spread out: 1,759 sales have Cook's D above 4/n, but the largest is 0.036, far below 1; the most influential sale is a $100,000 co-op at 222 Bowery, a likely non-market price that passes the $10,000 screen. The linear model's poor CV mean (0.92) comes from one fold: training on 2019–2020 and validating on 2021, 118 sales lie in buildings larger than any training building (lot area up to 4.2 million sq ft vs 358,000), and their RMSE is 12.8 against 0.69 for the rest. A linear term in raw lot area or unit count extrapolates without bound; trees cannot. Together with the curved age pattern in the EDA and tenure × age interactions, this is the reason for the nonlinear models: they do not need a hand-built functional form and do not extrapolate outside the training range.

**Random forest vs XGBoost.** Holdout RMSE is 0.5173 for both; the paired bootstrap difference (RF − XGB, 1,000 resamples) is +0.00003 (95% CI −0.0034 to +0.0038), and the forest is better in 48% of resamples. Predictions correlate at 0.975. Errors are nearly the same by tenure (condo 0.53 / 0.52, co-op 0.51 / 0.52), by study group (zone 0.49 / 0.49, comparison 0.55 / 0.55), by building size (worst for sales with unknown building size, 0.69 / 0.69) and by neighborhood (largest gaps about 0.02 in Greenwich Village-Central and Upper East Side 59–79, in opposite directions). There is no meaningful advantage to XGBoost. It stays the model of record because it had the lower CV mean (0.532 vs 0.537) under the rule fixed before the holdout was scored; the report should say the two are interchangeable, and the random forest is a sensitivity for the residual DiD.

**Importance (XGBoost, 2024 holdout).** Permutation importance (RMSE increase when one original feature is shuffled, 5 repeats) and mean |SHAP| per original feature (one-hot columns summed) agree on the order: building units (0.59), lot area (0.30) and floors (0.28) lead, then neighborhood (0.10) and tenure (0.09), then year built and age. The three leaders are MapPLUTO whole-building fields; with no apartment area (99.8% missing), the model reads apartment size and building type from them jointly. Alone, each is weakly related to price (Spearman with log price: units −0.18, floors +0.16, lot area +0.04): many units on a given lot or per floor point to smaller apartments, while tall buildings with few units point to large, expensive ones. That interaction is what a tree can use and a linear model in raw units cannot. Tenure and location match the EDA (condo median $1.78M vs co-op $0.85M; neighborhood shifts the level). Tenure ranks higher in SHAP than in permutation because building class and units carry much of the same information, so shuffling tenure alone loses little. The quarter index has zero permutation importance on 2024: trees cannot extrapolate the time trend beyond 2023, so the 2024 level shift ends up in the residuals. Step 1 showed that dropping the MapPLUTO fields lowers R² from 0.66 to 0.48 but barely moves the DiD.

### Step 3 · Cleaning and missing values (`src/cleaning_effects.py`, `reports/cleaning_effects.json`, `reports/figures/cleaning/`)
"Extracted" is every residential-category sale with MapPLUTO attached (126,498 sales, no price screen, package collapse or numeric correction); "model sample" is the 76,049 zone and comparison sales the price model uses. The two differ both by cleaning and by area, so the comparison shows what the analysis sample looks like relative to the raw extract, not the effect of one rule.

**Distributions (comment 1).** Sale price: 22,619 zero or negative prices (nominal transfers) leave with the $10,000 screen; the median rises from $865,000 to $1.2M and the 1st percentile from $0 to $243,000, while the top is unchanged (the single $250M sale stays and is examined separately). Year built and age: 149 impossible values (year 0 or before 1800, age up to 2,019 years) are gone; within the plausible range the shape is the same, except that buildings completed after 2015 are a smaller share of the model sample. Building units and lot area: 544 and 222 zero or negative values become missing; their log distributions are otherwise unchanged, including the one 8,018-unit, 4.2-million-sq-ft complex that breaks the linear model (step 2). Floors had no invalid values. Residential units in the sales file are 0 or 1 per sale (a unit-level field, not a building count) and are missing for 99% of co-op sales in the model sample.

**Relationships (comment 1).** Spearman correlations with log price change by at most 0.06 (building units −0.13 → −0.18, floors +0.21 → +0.16, lot area +0.02 → +0.04, age −0.18 both); age and year built stay at −0.996. Cleaning removes invalid rows without changing how the fields relate to price.

**How missing values are handled (comment 2).** In the model sample, missing shares are 0.2% for year built and age, 4–5% for the MapPLUTO fields and 55% for residential units. Inside every training fold, the pipeline fills a missing number with that fold's training median and adds a 0/1 missing-indicator column; categorical gaps become a "missing" level. The median and the indicator are learned from training rows only, so validation and 2024 rows never inform the filling. Reasons:
- Missingness is not random. Residential units are missing for co-ops by construction, so the indicator works as a co-op flag. The MapPLUTO fields are missing mostly for condos (about 10% of condo sales) whose unit lot does not link to a building lot, and those sales are dearer (mean log price 14.79 vs 14.05, about twice the price); the indicator lets the model learn that difference instead of treating the filled median as real.
- Complete-case analysis is not an option: requiring every numeric field keeps 39% of training sales, drops nearly every co-op from training and leaves no co-op among the 2024 test rows.
- The filled median itself carries no information (the spike in `median_filling.png`); the indicator does.

**Does the choice matter? (2024 holdout, CV-selected settings).**

| Model | Median + indicator, all test rows | Native missing handling, all test rows | Median + indicator, complete test rows | Complete-case training, complete test rows |
|---|---|---|---|---|
| Linear (ridge) | 0.704 | not possible | 0.703 | 0.677 |
| Random forest | 0.517 | 0.517 | 0.498 | 0.497 |
| XGBoost | 0.517 | 0.520 | 0.493 | 0.497 |

For the tree models the treatment changes RMSE by at most 0.004. Complete-case training scores well only on complete rows, which are all condos; it cannot predict co-ops at all. The linear model scores better on condo-only data, plausibly because it no longer has to fit co-ops and condos with one set of slopes.

### Step 4 · Report structure (`src/build_report.py` → `reports/drafts/ALY6630_Final_Report.{md,docx,pdf}`)
The report is now written once, as Markdown, with every number read from the result JSONs; the Word file is converted from that Markdown and `src.build_pdf` renders the PDF from it, so the formats cannot disagree. Figures and tables are numbered automatically and cross-references are filled in at build time. `src/report_supplement.py` (the appended "additional validation" block) is removed; its content now sits in the sections it supports. The 2026-12-05 drafts (`ALY6630_Five_Questions_Draft.*`) are kept as the previous version.

One story, in order: **1 Data and sample** (sources, cleaning with the $250M record and price-screen check, before/after of every numeric field, missing values and how they are handled) → **2 What explains price without floor area** (grouped medians now with IQR whiskers and n, neighborhood heatmap with IQR and n, tenure interactions, VIF) → **3 Price model** (feature sources and timing, preprocessing, expanding-window CV, grids and selection rule, linear diagnostics and why nonlinear, RF vs XGBoost, permutation importance and SHAP linked to the EDA, MapPLUTO timing, cross-fitting explained) → **4 Policy comparison** (DiD and its four assumptions; suitability of the comparison area with placebos, event studies, composition and macro context; boundary and spillover; repeat sales; 311 as context; one ledger of estimates with fixed roles) → **5 Discussion** (correlation vs causation, limitations, recommendations) → conclusion. No figure caption or heading cites a feedback number.

Build: `python -m src.validate_report` (grouped plots), `python -m src.build_report`, then `FONT_DIR=<folder with DejaVuSerif*.ttf> python -m src.build_pdf` (matplotlib ships these fonts in `mpl-data/fonts/ttf`).

## Change plan after instructor feedback (2026-11-16)

Entries in the original change plan and first-run tables are historical; use the locked specification below and the current generated report for the submitted results.
The instructor's comments on the team plan ask for a more defensible policy analysis and more validation, not more models. The question and pipeline stay; the changes below come first, and the price models are frozen (no new model types).

**Order of work:** 0 EDA → 0b assumption diagnostics → 1 boundary → 2 pre-trends and comparison groups → 3 rolling 2026 sales → 4 traffic validation for 311 → 5 confounders and square footage → 6 report.

| # | Feedback | Current state | Change | Kind | Status |
|---|---|---|---|---|---|
| 0 | (supports 2, 3, 4, 8) | Profiling only in the team data profile | Comprehensive EDA notebook: data quality, missingness, distributions, raw price and volume trends by group, sale mix over time, boundary geography, 311 overview | EDA | Done (`notebooks/01_eda.ipynb`) |
| 0b | (supports 1, 2, 4, 7) | Partial checks only: pre-trend slope (p = 0.92), one placebo (2023-01-01), drop 2025Q1 | Systematic DiD assumption diagnostics before any other estimation change; see the table below | Code | Done (2026-11-20); results below |
| 1 | Sales near the boundary may be misclassified | CB 101–106 sales within 0.004° (~330–440 m) of the polygon count as in the zone (2,155 sales, 4.7% of zone sales) | Main spec uses the official polygon only. Sensitivity: buffer added back; donut excluding sales within 200 m and 400 m on either side of the boundary; drop the 59th–60th St strip | Code | Done (2026-12-04): `group` = polygon; `group_buffered` = sensitivity |
| 2 | Show similar pre-2025 trends; other comparisons, matching, placebos | 1-df pre-trend slope test (p = 0.92), one placebo (2023-01-01), backup group BK 302 + QN 402 | Raw quarterly price-trend chart by group; several placebo dates; reweight comparison sales to match the zone's mix (category, price tier, building age); widen the backup group; wild cluster bootstrap (~30 clusters) | Code | Partly done: placebos/reweight/diagnostics done earlier; wild cluster bootstrap added; widen backup still open |
| 3 | Square footage missing (93% in the team plan; 99.8% of clean condo and co-op sales in the EDA) | Left out; PLUTO building fields used instead | Check DOF assessment data for unit-level area; add PLUTO building area ÷ residential units as an average-unit-size proxy; otherwise state as a limitation | Data + write-up | To do |
| 4 | Mortgage rates, inventory, volume, new development | Quarter fixed effects absorb citywide shocks only | Test whether volume and sale mix (condo vs co-op, new construction share) changed differently in the zone; rerun without new construction; discuss rates (common to both groups, but cash-buyer share may differ) | Analysis + write-up | To do |
| 5 | 311 analysis beyond traffic | NMF (k = 9) built, only the 2 traffic topics are tested | DiD on every topic's share, to see whether the kind of complaint changed | Code (small) | To do |
| 6 | 311 reporting bias; validate with traffic data | Only check: confirmed share rose equally in both groups | Add NYC DOT traffic speeds (pre-period available) and MTA zone entry data (likely 2025 on); 311 becomes supporting evidence only | New data | To do |
| 7 | Uncertainty and causal language | CIs reported, SEs clustered by neighborhood | Add bootstrap CIs (from 2); report results as associations | Write-up | To do |
| 8 | Is the 2026 rolling sales data complete? | `usep-8jbt` not pulled yet | Before using it: compare monthly counts with the same months of prior years, drop months visibly incomplete; de-duplicate Oct–Dec 2025 overlap | Data | To do |
| 9 | Validation over model count | 3 price models, several text methods | Freeze models; put time into 1, 2, 6, 8 and the 311 hand labels | Scope | Adopted |

### 0b · DiD assumption diagnostics (`diagnostics` in `reports/policy_results.json`)
Zone and comparison buyers are different people in each period (repeated cross-sections), so DiD does not need the same buyers; it needs the four assumptions below. Each check can only raise a warning sign or fail to raise one: a non-significant result does not show that an assumption holds.

Verdicts (`verdict` in `src/event_study.py`): **warning** if any p ≤ 0.05; **inconclusive** if any p ≤ 0.10 or fewer than 10 clusters; otherwise **no clear evidence of a violation**.

| Assumption | Checks |
|---|---|
| Parallel trends | Pre-trend slope of the price-model residuals, separately for condos and co-ops; placebo start dates 2021-01, 2021-07, 2022-01, 2022-07, 2023-01, 2023-07 (log-price DiD, sales before 2024-06-05); residual pre-trend after reweighting comparison sales to the zone's mix (category × decade built × building size, within each year) |
| No anticipation | DiD with a separate zone × (2024-06-05 to 2025-01-04) term; start dates 2024-06-05 and 2024-11-14 as alternatives; event study with reference quarter 2023Q3 |
| No spillover (SUTVA) | Within the comparison group, sales < 400 m from the boundary vs farther ones (near × post DiD); main DiD with a 200 m and a 400 m donut around the boundary (warning if a donut estimate falls outside the main 95% CI) |
| Composition stability | Linear-probability DiD (zone × post, quarter FE) on new-construction share (age ≤ 3), top price quintile of the year, and condo share |

**Results (run of 2026-11-20; charts `reports/figures/diagnostics_*.png`)**

| Assumption | Result | Verdict |
|---|---|---|
| Parallel trends | Placebo DiDs on log price: 2021-01 −5.4% (p = 0.06), 2021-07 −5.9% (p = 0.01), 2022-01 −8.0% (p < 0.001), 2022-07 −5.9% (p = 0.03), 2023-01 −4.2% (p = 0.10), 2023-07 −2.0% (p = 0.45); 3 of 6 significant. Residual pre-trend slopes: condo p = 0.62, co-op p = 0.39, reweighted p = 0.79. These test a linear trend in the residuals, not in raw log price, so they do not by themselves support parallel trends for the log-price DiD | Warning |
| No anticipation | Zone × (2024-06-05 to 2025-01-04) +1.9% (p = 0.31); start 2024-06-05 −1.8% (p = 0.31); start 2024-11-14 −3.0% (p = 0.17); event study vs 2023Q3: every 2024 quarter's CI covers 0 | No clear evidence of anticipation |
| No spillover (SUTVA) | Near (< 400 m, 3,311 sales) vs far comparison sales −7.9% (95% CI −15.1% to 0.0%, p = 0.051, 8 clusters). Donut 200 m −5.8% (p = 0.03, 12,479 sales dropped); donut 400 m −7.2% (p = 0.02, 24,103 dropped); both inside the main CI | Inconclusive: the evidence does not support assuming no spillover |
| Composition stability | Zone × post on top price quintile −3.2 points (p = 0.02); new construction −2.8 points (p = 0.14); condo −3.8 points (p = 0.16). The top quintile is defined by the sale price itself, so it cannot separate a change in what sold from a change in the price of comparable homes | Warning |

Reweighting comparison sales to the zone's mix of observed building traits (category × decade built × building size, within year) gives a DiD of −7.4% (95% CI −11.6% to −3.0%). The negative estimate remains after rebalancing on the observed traits; its cause is not identified.

### Headline specification and supplementary analyses (updated 2026-12-04)
- **Baseline: official-polygon DiD**, reported as an association, not as the causal effect of the toll.
- Edge buffer, strip drop, drop-new-construction, wild cluster bootstrap, and other checks are **sensitivities only** and do not replace the baseline—even when more significant.
- **Supplementary, reported in full whatever they show** (`supplementary` in `reports/policy_results.json`); fixed before their results were seen:

| Estimate | Effect | 95% CI | p | Sales | Clusters |
|---|---|---|---|---|---|
| Baseline DiD, official polygon, 2019–2025 | −4.6% | −9.1% to +0.1% (clustered) | 0.054 | 76,049 | 31 |
| Same point, wild cluster bootstrap | −4.6% | −8.9% to −0.2% (percentile) | — | 76,049 | 31 |
| With 0.004° edge buffer (sensitivity) | −4.3% | −8.7% to +0.4% | 0.070 | 78,197 | 31 |
| (a) DiD on sales from 2023-01-01 | −2.7% | −7.9% to +2.8% | 0.333 | 30,882 | 30 |
| (b) DiD on cross-fitted residuals | −3.7% | −6.8% to −0.4% | 0.028 | 76,049 | 31 |

**Reading for the report.** The locked baseline is −4.6% under the official polygon. Pre-policy placebos remain a parallel-trends **warning**: 4 of 6 current tests have unadjusted p < .05; the January 2022 placebo is −8.6% (p < .001). The locked repeat-sales result is −3.6% (p = 0.121; 14,204 pairs, 1,814 with the second sale after tolling). More-significant sensitivities (e.g. drop new construction ≈ −5.6%) are shown in the ledger and not promoted. The relative price change cannot be reliably attributed to congestion pricing; that does not show the toll had no effect.

## Data (pulled by `src/ingest.py`)
| Source | ID | Use |
|---|---|---|
| NYC Citywide Annualized Calendar Sales | `w2pb-icbu` | Sales 2019–2025: all of Manhattan, plus BK CB 302 (Downtown Brooklyn) and QN CB 402 (Long Island City) |
| MTA CBD geofence | `srxy-5nxn` (data.ny.gov) | Toll zone polygon (152 vertices) |
| MapPLUTO | `64uk-42ks` | Lot area, floors, residential units, year built |
| DOF condo units | `eguu-7ie3` | Condo unit BBL → condo key |
| DOF condo billing | `p8u6-a6it` | Condo key → billing BBL (the BBL MapPLUTO uses) |

Set `SOCRATA_APP_TOKEN` for faster pulls (works without one). The pull on 2026-11-02 returned 128,912 Manhattan rows, which matches the team data profile.

Added 2026-11-05:
| Source | ID | Use | Status |
|---|---|---|---|
| 311 Service Requests from 2020 to Present | `erm2-nwe9` | Text analysis; `python -m src.ingest --311` writes `data/raw/311/YYYY-MM.parquet`, resumable | Pulled: 3,313,376 rows, MN CB 1–8 + BK 2 + QN 2, 2020-01 to 2026-09 |
| NYC Citywide Rolling Calendar Sales | `usep-8jbt` | Sales Oct 2025 – Sep 2026 (19,615 Manhattan rows); de-duplicate the Oct–Dec 2025 overlap | **Not in `ingest.py` yet** |

The 311 pull filters to the 10 boards the study uses, so requests filed as "Unspecified MANHATTAN" (~2%) are left out. Without `SOCRATA_APP_TOKEN` the API throttles (HTTP 429); `_get` retries with backoff.

## 311 text analysis (`src/text311.py`, approved by the team 2026-11-05)
Mechanism check: did traffic-related complaints fall in the zone vs UWS/UES after the toll?
- **Text available:** 180 complaint types, 855 descriptors and 600 distinct resolution texts (Manhattan, 2025). All are short and agency-written, so no sentiment analysis. Resolution text has mojibake (`â€™`) → repaired with `ftfy` 6.3.
- **Coverage:** `erm2-nwe9` starts 2020-01-01, so the 311 pre-period is 2020–2024, not 2019.
- **Prep:** same polygon/edge-buffer zone assignment as sales; duplicate calls (same type, address, hour) collapsed: 306,417 dropped, 3,006,959 kept.
- **Decision, document = complaint type + descriptor.** With location type added, "street"/"sidewalk" glued encampment, sidewalk and driveway complaints into one topic, which was then flagged as traffic (48% of all requests). Location type is kept as a column, not in the text.
- **Themes:** TF-IDF + NMF on the 1,357 distinct documents (rows weighted by √count), k = 8–15 by UMass coherence → **k = 9**. A topic is traffic if ≥ 2 of its top 8 words are traffic terms. Two topics qualify: illegal parking (posted/permit/double-parked) and blocked hydrant/bike lane/driveway. Topic flag 23.3% of requests, keyword rule 23.9%.
- **Decision, taxi/for-hire complaints are not traffic** (service complaints, not congestion); "taxi"/"hire" are not traffic terms.
- **Validation:** `reports/text311_label_sample.csv` has 400 random requests with blank `label_a`/`label_b`. **Two team members need to fill these in** (1 = about traffic/vehicles). The file is never overwritten; rerunning `src.text311` then reports kappa and precision/recall/F1 for both flags.
- **Outcomes, decision:** naming k-means clusters from their top terms failed. "Police action was *not* necessary" was named "action taken", and the 2025 NYPD wording ("observed no criminal violation") fell into "other", halving the confirmed share. Each resolution text is now named by ordered phrase rules (negation first). k-means stays as the discovery step, reported with each cluster's purity (`reports/text311_outcomes.csv`). Among traffic complaints: no violation 19%, no action needed 15%, action taken 15%, summons 14%, gone on arrival 11%, other/none ~25%.
- **Test:** Poisson DiD on traffic counts by area (ZIP × group) × quarter, area + quarter FE, clustered by area; areas with < 50 traffic requests dropped.

### 311 first-run results (2026-11-05, unvalidated until the hand labels are in)
| Estimate | Change in zone | 95% CI | p | Areas |
|---|---|---|---|---|
| Traffic topic flag (main) | −6.7% | −17.5% to +5.5% | 0.27 | 52 |
| Keyword flag | −4.6% | −16.5% to +8.9% | 0.49 | 54 |
| Confirmed traffic (summons or action taken) | −7.9% | −26.1% to +14.8% | 0.46 | 39 |
| Placebo start 2023-01-01 | +1.3% | −10.8% to +15.1% | 0.84 | 52 |

Confirmed share of traffic complaints rose about 5 points in both groups after 2025 (zone 26% → 31%, comparison 25% → 30%), so there is no sign of a zone-specific change in reporting.

Reading: traffic complaints fell a little in the zone, but not significantly, and the 2023 placebo is not significant (+1.3%, p = 0.84). In the event-study chart most quarters sit near −10% because 2024Q3, the reference, was a high quarter. The DiD compares pre and post averages, so it shows the smaller −6.7%. 2020Q2 is a COVID outlier (−30%).

## Pipeline
Run from the repository root with an activated Python 3.12 virtual environment
and install the dependencies with `python -m pip install -r requirements.txt`.
To rebuild the report from committed figures and result JSONs, run
`python -m src.build_report`. The build fails if a required figure is missing.
To refresh descriptive validation, first run the housing ingest, clean, and zone
commands below, then `python -m src.validate_report`. Refresh the housing EDA
figures by running the housing cells in `notebooks/01_eda.ipynb` before
rebuilding the report. Cells tagged `optional-311` and the frozen prediction,
policy and 311 re-estimation steps are not needed for a descriptive refresh.
The new reports use published annual BLS shelter CPI (CUURS12ASAH1, rebased to
2024) and annual means of Freddie Mac weekly rates (FRED MORTGAGE30US).

```
python -m src.ingest        # data/raw/
python -m src.clean         # data/processed/sales_clean.parquet, reports/cleaning_log.json
python -m src.zone          # data/processed/sales_zoned.parquet, reports/zone_summary.json
python -m src.model         # reports/model_results.json, reports/figures/shap_summary.png
python -m src.event_study   # reports/policy_results.json, reports/figures/event_study.png
python -m src.ingest --311  # data/raw/311/ (slow without an app token)
python -m src.text311       # reports/text311_*.csv|json, reports/figures/text311_event_study.png
python -m src.validate_report
python -m src.build_report
python -m pytest
```

### Cleaning (rows kept, run of 2026-11-02)
| Step | Rows out | Note |
|---|---|---|
| Raw (MN + BK 302 + QN 402) | 151,996 | |
| Price > $10,000 | 119,505 | |
| Condo/co-op categories 09, 10, 12, 13, 15, 17 | 103,025 | Category matched on its 2-digit code; the text has spacing variants (`13 CONDOS` vs `13  CONDOS`) |
| Package deals collapsed | 99,708 | Key: borough + block + street address + date + price; 1,346 deals |
| Low-price flag (< 1st pct of price per unit by category) | 99,708 | 997 flagged, dropped from the models |
| unit_id built | 99,708 | Condo: unit BBL. Co-op: BBL + apartment. 20% of co-op sales have no apartment number, so no unit_id |
| MapPLUTO joined | 99,708 | 92,375 matched; year built filled for 8,192, still missing for 247 |

### Groups (`src/zone.py`)
| Group | Definition | Sales 2019–2025 |
|---|---|---|
| zone | Inside the geofence polygon | 43,741 |
| comparison | MN CB 107 (UWS) + 108 (UES), outside the polygon | 32,974 |
| backup | BK CB 302 + QN CB 402 | 12,229 |
| other | Rest of Manhattan and excluded edge sales; not used | 10,764 |

**Buffer sensitivity only:** the 2,155 CB 101–106 sales within 0.004° of but outside
the geofence remain in `other` for the baseline. The separate `group_buffered`
assignment brings the zone to 45,896. The 604 CB 107/108 sales just inside the
polygon stay in the baseline zone. In this housing snapshot, all 1,532 records
using the missing-coordinate fallback are outside both baseline study groups.

## Models
1. **Price model** (`src/model.py`, the ML deliverable). Target is log price. Features: building class category, tenure, building class, neighborhood, year built, building age, residential units (sale row and building), floors, lot area, quarter index, quarter of year, 2020 flag. No square footage (93% missing). Models: linear (ridge with a small penalty), random forest, XGBoost. Expanding-window CV on 2019–2023 (validate 2021, 2022, 2023), refit on 2019–2023, test on 2024. **The best model is chosen on CV RMSE, not on 2024**, so 2024 stays a clean test. Sample: zone and comparison sales.
2. **Event study** (`src/event_study.py`). **Decision, cross-fitted residuals:** each pre-period year is predicted by a model trained on the other pre-period years, and 2025 by a model trained on all of 2019–2024. A single in-sample fit would shrink the pre-period residuals (random forests nearly memorize training rows) and make 2025 look different for that reason alone. Then: residual ~ zone + quarter FE + zone × quarter, reference 2024Q3, SEs clustered by neighborhood.
3. **Difference-in-differences.** log price ~ zone + zone × post + building class category + decade built + quarter FE; clustered by neighborhood. The zone × post coefficient is the headline (in %).
4. **Repeat sales.** Consecutive sales of the same unit (first sale before the toll), Bailey-Muth-Nourse quarter index plus zone × post on the price change. Same-quarter resales are dropped.

## Robustness
- **Pre-trend:** **Decision:** a 1-df test of the pre-period zone × time slope instead of a joint test of every pre-period quarter. With ~30 neighborhood clusters the clustered covariance cannot support a 22-restriction F-test (it over-rejects even on simulated data with no pre-trend).
- Placebo launch 2023-01-01 on 2019–2024 data.
- Drop 2025Q1 (closings lag agreed prices by 1–3 months); drop 2020 (COVID).
- Condo only, co-op only.
- Backup comparison: zone vs BK 302 + QN 402.
- Minimum detectable effect = 2.8 × SE (80% power, 5% two-sided), This is a power benchmark, not an equivalence test or a bound on the true effect.

Key dates on every chart: toll paused 2024-06-05, revived at $9 2024-11-14, toll starts 2025-01-05.

## First-run results (2026-11-02, draft, not checked yet)
Price model, 2024 test (train 56,595 / test 10,173 sales; log price):

| Model | CV RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| Linear (ridge) | 0.876 | 0.712 | 0.555 | 0.35 |
| Random forest | 0.534 | 0.513 | 0.376 | 0.66 |
| **XGBoost** (best on CV) | 0.530 | 0.516 | 0.380 | 0.66 |

Policy (zone vs UWS/UES, 31 neighborhood clusters):

| Estimate | Effect | 95% CI | p | MDE |
|---|---|---|---|---|
| Diff-in-diff | −4.3% | −8.7% to +0.4% | 0.07 | 7.0% |
| Repeat sales (14,701 pairs, 1,845 post) | −3.7% | | 0.11 | 6.8% |
| Pre-trend slope (per year) | −0.04 pts | | 0.92 | |
| Placebo 2023-01-01 | −2.6% | −6.5% to +1.5% | 0.21 | |
| Drop 2025Q1 | −4.6% | | 0.07 | |
| Drop 2020 | −3.5% | | 0.15 | |
| Condo only / co-op only | −6.5% / −3.4% | | 0.15 / 0.17 | |
| Backup comparison (BK 302 + QN 402) | −12.0% | −19.7% to −3.5% | 0.007 | |

Reading so far: a small negative gap that is not significant against UWS/UES, with no pre-trend. A placebo of −2.6% is about half the main estimate, so some of the gap may be ordinary noise. The backup comparison is much larger, probably because Downtown Brooklyn and LIC had their own new-construction boom, not because of the toll. Treat it with care.

## Open questions for the team
- Backup comparison is only two boards. Widen to more Brooklyn/Queens waterfront boards?
- Co-op sales without apartment numbers (20%) can't enter repeat sales. Worth parsing the address harder?
- Neighborhood clusters number about 30, so clustered SEs are on the edge. Wild cluster bootstrap added (399 draws); still report as uncertainty only.
- The CB 107/108 strip between 59th and 60th St is in the zone by the polygon. Keep it there, or drop it as a border band?

## Deliverables
- [x] Cleaning log: `reports/cleaning_log.json`
- [x] Model comparison table and SHAP plot (`reports/model_results.json`, `reports/figures/shap_summary.png`)
- [x] Event-study chart and diff-in-diff table (`reports/figures/event_study.png`, `reports/policy_results.json`)
- [x] Report rewrite around five business questions (models frozen): `reports/drafts/ALY6630_Five_Questions_Draft.docx` (+ `.md`); validation in `src/validate_report.py` → `reports/validation_results.json`
- [ ] Slides

### Five-question report structure (Vivian Clements Edwin, 2025-11-25)
Each section answers the same sentence—zone prices vs outside after 2025-01-05—with a fixed four-beat reading (check → figure → finding → implication). Existing cleaning, event-study, and diagnostic results are reused; named validations are new; price-model artifacts stay frozen.

| Vivian # | Ask | Status |
|---|---|---|
| 1 | Restructure EDA around business questions | Done (five sections) |
| 2 | Figures inside sections, not after references | Done |
| 3 | Resolve year_built=190; numeric validity + document corrections | Done in validation frame (Table 2a); frozen clean parquet unchanged |
| 4 | $250m / packages; distributions; $10k sensitivity | Done |
| 5 | Alternatives when 99.8% area missing; building ≠ unit | Done |
| 6 | Interactions: type × age × neighborhood × era × price | Done (era, interaction, neighborhood panels) |
| 7 | Pre-toll treatment/control comparability; CIs; event study | Done (+ pre-toll trait table; ref-2023Q3 chart) |
| 8 | Buffer vs polygon; inspect 2,155 | Done (polygon locked as main; buffer ≈ −4.3% sensitivity) |
| 9 | Season, CPI prices, mortgage rates, pandemic/recovery | Done (volume + seasonal prices) |
| 10 | Repeat sales; missing unit-id selection bias | Done |
| 11 | Predictor visuals; missingness by type/region; outliers; cleaning/transform viz | Done (`11_*.png`) |
| 12 | Cut repetitive methods; reproducible sensitivity; keep unexpected findings | Done |
| 13 | Two weeks: validation + multivariate + storytelling, not more models | Adopted |

311 is one supporting paragraph. Closing locks baseline −4.6% (p = 0.054; clustered CI −9.1% to +0.1%; wild bootstrap −8.9% to −0.2%) as an association with a sensitivity ledger. Report p-values to three decimals. Build: `python3 -m src.validate_report && python3 -m src.build_report`.

## December 5 independent review

See [the instructor feedback audit](reports/INSTRUCTOR_FEEDBACK_REVIEW.md) for the
13-point review and unresolved data-dependent validation. It supersedes the
unqualified "Done" labels above where archived evidence is incomplete.
The revised Markdown, Word and PDF drafts are in `reports/drafts/`; regenerate
with `python -m src.build_report` and `python -m src.build_pdf` (DejaVu Serif
fonts; override FONT_DIR if needed). The review does not re-estimate frozen models.

## Corrected housing-data rerun

Formal numeric corrections now occur in `src.clean` before model fitting.
Run `python -m src.clean`, `python -m src.zone`, `python -m src.model`,
`python -m src.event_study`, `python -m src.leakage`, `python -m src.model_diagnostics`,
`python -m src.cleaning_effects`, `python -m src.deep_validation`,
`python -m src.validate_report`, `python -m src.build_report`, and
`python -m src.build_pdf`. The latest audit and new diagnostic JSONs supersede
the historical frozen-model notes above. The 311 analysis remains archived.

### Reproducing Tables 2 and 2a

After formal cleaning, `reports/cleaning_log.json` stores the pre-correction
flag counts, MapPLUTO replacement count and year examples. `src.validate_report`
reads that audit rather than recounting the already corrected zoned data.
Run `python -m src.clean` before validation if the audit is missing or stale;
no model refit is required for this reporting-only fix.

## Follow-up review (2026-12-14; zoe-review-v2)

- Added direct age–construction-period VIF using the five exploratory construction periods, reference-coded, without raw year built. Public sources were re-pulled and cleaned; training/holdout counts match the archived run (54,953/9,940). Age VIF is 27.85 on 54,851 complete training sales. Source snapshots may differ; other saved model results were not replaced.
- The public Streamlit URL is now in README. Deployment is confirmed live, but the configured production branch and branch protection must be verified by the owner/admin. Merge the existing PR #3 before PR #4; review this follow-up branch against PR #4 before merging it.
- Preserve the distinction between sale-time sensitivity and historical MapPLUTO verification. The latter remains unperformed; do not claim zero leakage.
- Presentation notes now cover the direct period VIF and reinforce the MapPLUTO caveat.
