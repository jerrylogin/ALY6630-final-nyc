# Manhattan Sale Prices Around Congestion Pricing: What One Year of Sales Can and Cannot Show

Gifty Afful, Uday Patel, Jerry Sun, Yuqi Wang, Yingtong Yuan

Northeastern University | ALY6630 | Vivian Clements Edwin, Ph.D. | December 2026

## Introduction

New York's congestion pricing program began on **January 5, 2025**, charging vehicles that enter Manhattan south of and including 60th Street (Metropolitan Transportation Authority [MTA], n.d.-a). Lower traffic could make the zone more attractive to live in; a charge on driving could make it less so. This report asks whether residential sale prices inside the zone changed, relative to nearby Manhattan sales outside it, in the first year of tolling.

The analysis has three parts. First, we build a sample of comparable apartment sales and document how cleaning and missing values shape it. Second, we model sale price from building and location attributes, and check that model for collinearity, residual problems, leakage and stability. Third, we compare price changes in the zone and outside it with a difference-in-differences (DiD) design and test the assumptions that design needs.

**Main finding.** Zone prices fell relative to the comparison area by about 4.6% (95% CI -9.0% to +0.1%), but the same comparison already shows relative declines of similar size before tolling began. The comparison area is therefore not a reliable stand-in for what the zone would have done without the toll, and the estimate is reported as an association, not as the effect of congestion pricing. That does not show the toll had no effect.

## 1. Data and the analysis sample

### 1.1 Sources

The NYC Department of Finance annualized sales data (w2pb-icbu) contain 151,996 transactions from 2019 to 2025 in Manhattan, Downtown Brooklyn and Long Island City. The outcome is the recorded sale price, not a valuation of every dwelling. The MTA geofence (srxy-5nxn) assigns each sale to the zone or not. MapPLUTO (64uk-42ks) supplies building attributes (lot area, floors, residential units, year built), linked to condominium units through the condo unit and billing tables (eguu-7ie3 and p8u6-a6it). MapPLUTO was pulled once (2026-11-02), so it describes buildings as they are now; Section 3.5 checks what that means for older sales. 311 service requests (erm2-nwe9), NYC shelter CPI and national mortgage rates are supporting context. Every step runs from the repository (python -m src.ingest, then src.clean, src.zone and the analysis modules).

The **zone** group is Manhattan sales inside the official polygon. The **comparison** group is Upper West Side and Upper East Side sales (community boards 107 and 108) outside it: the closest Manhattan housing market that pays no toll to drive locally. A backup comparison in Downtown Brooklyn and Long Island City is used only as a sensitivity.

### 1.2 Cleaning

Cleaning keeps market sales of apartments and makes impossible values missing. Each step is a fixed rule applied before any model is fitted; Table 1 gives the rows each one removes.

**Table 1.** Cleaning steps and rows retained.

| Step | Sales retained | Removed |
|---|---|---|
| Raw extraction | 151,996 | — |
| Market sales (price above $10,000) | 119,505 | 32,491 |
| Apartment categories | 103,025 | 16,480 |
| Package deals collapsed to one sale | 99,708 | 3,317 |
| Lowest 1% of prices flagged (excluded from models) | 99,708 | 0 |
| Unit identifiers parsed | 99,708 | 0 |
| MapPLUTO attributes joined | 99,708 | 0 |
| Impossible values set to missing | 99,708 | 0 |

**Table 2.** Value corrections (the remaining numeric fields had no invalid values).

| Field | Rule | Flagged | Set to missing |
|---|---|---|---|
| year_built | set impossible to missing; fill from MapPLUTO when reasonable | 1 | 1 |
| building_units | <= 0 → missing | 419 | 419 |
| lot_area | <= 0 → missing | 153 | 153 |

Cleaning keeps 99,708 of 151,996 extracted sales (65.6%). Most removals are nominal transfers below $10,000 (32,491) and non-apartment categories (16,480); 3,317 rows belong to 1,346 package deals (same address, day and price) and are collapsed to one sale each. The largest record, $250 million at 450 Washington Street in May 2023, is one deed in the city's ACRIS register (document 2023051200360002) and does not meet the package rule; what the deed covered is unverified, so it stays in the sample and is tested in Section 4.6.

![Figure 1](../figures/validation/01_price_distributions.png)

*Figure 1. Sale prices of residential sales at three stages: before the price screen, after removing package rows and the $250 million record, and after the $10,000 screen. Display capped at $10 million; medians use all sales.*

The $10,000 screen is a judgement, so it was checked against thresholds of $0, $1,000 and $100,000: the zone-minus-comparison gap in log median price moves by only 0.009 across the four (from 0.021 to 0.030), and the DiD estimate in Section 4 moves by less than one percentage point (Table 12).

### 1.3 How cleaning changed the numeric fields

Figure 2 compares every numeric field in the extracted residential sales (126,498) with the 76,049 zone and comparison sales the analysis uses. The two differ both by cleaning and by area, so the comparison shows how the analysis sample relates to the raw extract rather than the effect of one rule.

![Figure 2](../figures/cleaning/numeric_before_after.png)

*Figure 2. Distributions of every numeric field in the extracted residential sales (grey) and the analysis sample (blue). Prices, building units and lot area on a log10 scale; counts of values outside the plotted range are given in the panel titles.*

The price screen removes 22,619 zero or negative prices, which raises the median from $865,000 to $1.20 million and the 1st percentile from $0 to $243,000; the upper tail is unchanged. Year built and building age lose 148 sales recorded as built in year 0 and 1 impossible year (190); within the plausible range their shape is the same, although buildings completed after 2015 are a smaller share of the analysis sample. Building units and lot area lose 544 and 222 zero or negative values; their log distributions are otherwise unchanged and keep a few very large complexes, which matter for the linear model in Section 3.2. Residential units in the sales file are 0 or 1 per sale (a unit-level field, not a building count).

![Figure 3](../figures/cleaning/spearman_before_after.png)

*Figure 3. Spearman correlations among log price and the numeric fields in the extracted sales, the analysis sample, and the change between them.*

Relationships between fields barely move (Figure 3). The largest change in a correlation with log price is for building units (-0.13 to -0.18); building age stays at -0.18. Building age and year built remain almost the same variable (ρ = -0.996), which Section 2 returns to. Cleaning removes invalid rows without changing how the remaining fields relate to price.

### 1.4 Missing values

Apartment floor area is unusable (missing or zero) for 99.8% of sales, so no model in this report uses apartment size; building attributes describe the whole building, not the unit sold. Among the fields the model does use, missingness follows the data source rather than chance (Figure 4): residential units are missing for 99% of co-op sales, because the sales file records co-op shares without a unit count, and the MapPLUTO fields are missing for about 10% of condominium sales whose unit lot does not link to a building lot.

![Figure 4](../figures/validation/11_missing_heatmap.png)

*Figure 4. Share of missing values for each predictor, by ownership type and study group.*

**How the model handles them.** Inside every training fold, a missing number is replaced by that fold's training median and a 0/1 indicator column records that it was missing; a missing category becomes its own level. Both the median and the indicator are learned from training rows only, so validation and test rows never inform the filling. Three facts support this choice. The filled median carries no information by itself (the spike in Figure 5), but the indicator does: condominium sales without MapPLUTO building fields sell higher (mean log price 14.79 vs 14.05), and a missing unit count marks a co-op. Dropping incomplete sales is not an option: requiring every field keeps 39% of training sales and leaves no co-op in the 2024 test set. And the choice does not drive the results (Table 3).

![Figure 5](../figures/cleaning/median_filling.png)

*Figure 5. Training-year distributions before (grey) and after (orange) median filling. The indicator column tells the model which values were filled.*

**Table 3.** 2024 holdout RMSE (log price) under three treatments of missing values.

| Model | Median + indicator (all test sales) | Trees handle missing values (all test sales) | Median + indicator (complete test sales) | Complete-case training (complete test sales) |
|---|---|---|---|---|
| Linear (ridge) | 0.704 | not possible | 0.702 | 0.677 |
| Random forest | 0.517 | 0.517 | 0.498 | 0.497 |
| XGBoost | 0.517 | 0.520 | 0.493 | 0.497 |

*Note.* Complete test sales: 3,770 of 9,940, all condominiums. Native handling lets each tree split send missing values to one side.

## 2. What explains sale price without floor area

With no apartment size, price has to be read from ownership type, building age, location and building scale. Medians summarize each group, and the interquartile range (IQR) and number of sales show how much the groups overlap.

![Figure 6](../figures/validation/02_price_by_tenure_age.png)

*Figure 6. Sale price by ownership type and building age: median (bar), interquartile range (whisker) and number of sales.*

![Figure 7](../figures/validation/02_price_by_tenure_era.png)

*Figure 7. Sale price by ownership type and construction period: median, interquartile range and number of sales.*

Ownership type is the first divide: condominiums sell well above co-ops at every building age. Within each type the age pattern is not a straight line. Condominium prices are highest in new buildings and in buildings over a century old, lowest in mid-century stock; co-op prices are flatter. The whiskers show that the groups overlap widely: a typical condominium in a 41–60-year-old building and a typical co-op in a new one fall in the same price range, so a median gap is a difference in location of two wide distributions, not a rule for individual sales. Some groups are small (for example, co-ops in buildings under 21 years old), and their medians move more from sample to sample.

![Figure 8](../figures/validation/02_price_interactions.png)

*Figure 8. Sale price by ownership type, construction period and study group: median, interquartile range and number of sales.*

![Figure 9](../figures/validation/02_neighborhood_price_heatmap.png)

*Figure 9. Median sale price ($ million) by neighborhood and ownership type, with interquartile range and number of sales; neighborhoods with at least 200 sales.*

The zone and the comparison area differ in what they sell: the zone's condominiums are concentrated in post-2000 buildings, and its co-ops in mid-century ones (Figure 8). Neighborhood shifts the price level within each type (Figure 9). A joint OLS of log price with ownership type, age, construction period, neighborhood and quarter effects on 75,921 sales explains R² = 0.33; its tenure interactions (Table 4) are mostly imprecise, which says that the age and period patterns are hard to separate in a linear form rather than that they are absent.

**Table 4.** Tenure interactions in the joint OLS of log price (neighborhood-clustered SEs).

| Term | Coefficient | SE | p |
|---|---|---|---|
| Co-op × era 1981–2000 | 0.021 | 0.166 | 0.902 |
| Co-op × era 2001+ | -0.260 | 0.312 | 0.404 |
| Co-op × era pre1946 | -0.353 | 0.176 | 0.044 |
| Co-op × age10 | 0.014 | 0.032 | 0.653 |

**Collinearity.** Building age is the sale year minus the year built, so the two are almost the same variable (r = -0.999). With both in a model, each has a variance inflation factor (VIF) of about 24,000, and the quarter index 29; without year built no VIF exceeds 3.0 (21,696 complete training sales). Construction period is a binned version of the same information. Collinearity does not harm prediction, and the ridge penalty keeps the linear fit stable, but it means no coefficient or importance score can separate age from year built: their contributions should be read together.

**Direct age–construction-period check.** On 54,851 complete training sales, we replace year built with the same five construction periods used in the exploratory plots (reference: pre-1920). The age-only VIF is 1; with the period indicators it is 27.85. This explicitly measures redundancy with the entire period block, not only with raw year built. Individual dummy VIFs depend on the chosen reference; the diagnostic does not change the fitted price model or establish causality.

**Table 5.** Age and construction-period VIF (training sales; reference category omitted).

| Variable | VIF |
|---|---|
| building_age | 27.85 |
| period_1920–45 | 3.96 |
| period_1946–79 | 16.26 |
| period_1980–99 | 12.68 |
| period_2000+ | 38.20 |

Public sources re-pulled 2026-12-14; cleaned with the branch pipeline. Training and holdout counts match the archived run (54,953 and 9,940); source snapshots may differ.

**What this means for modelling.** Price depends on combinations of type, age, location and building scale, with curved and overlapping patterns. A linear model needs each of those combinations written in by hand; tree models can find them. Section 3 tests whether that difference matters.

## 3. Predicting price: how the models were built and checked

The price model has one job in this project: to predict what a sale would have fetched from its attributes, so that Section 4 can compare prices net of what sold. It is a prediction tool, and its coefficients and importance scores describe associations in the data, not causes.

### 3.1 Development

**Table 6.** Model features, their source and timing, and the share non-missing in the modelling sample.

| Feature | Source | Timing | Non-missing |
|---|---|---|---|
| year_built | sales file; MapPLUTO when missing | sale time, or current for filled rows | 99.8% |
| building_age | sale year minus year built | as year built | 99.8% |
| residential_units | sales file | sale time | 44.6% |
| building_units | MapPLUTO | current snapshot | 95.4% |
| building_floors | MapPLUTO | current snapshot | 94.8% |
| lot_area | MapPLUTO | current snapshot | 95.7% |
| quarter_index | sale date | sale time | 100.0% |
| covid_2020 | sale date | sale time | 100.0% |
| category_code, building_class_at_time_of | sales file | sale time | — |
| tenure, neighborhood, quarter_of_year | sales file / sale date | sale time | — |

**Feature selection.** Features were chosen before modelling on two rules: available for every sale in both groups, and known at the time of sale or describing the building rather than the market. That rules out apartment area (99.8% missing) and the post-toll flag: the model is trained on pre-toll years so that the policy question does not leak into the predictions. The time terms (quarter index, quarter of year and a 2020 flag) let the model follow the market over time.

**Preprocessing.** Numeric features: median filling with a missing indicator (Section 1.4), then standardization (needed for the ridge penalty; harmless for trees). Categorical features: one-hot encoding, with levels seen fewer than 20 times in training pooled into one. All of it sits inside a scikit-learn pipeline, so every step is fitted on training rows only.

**Validation scheme.** Sales are ordered in time, so random cross-validation would let a model learn from sales after the ones it predicts. We use expanding-window cross-validation inside 2019–2023: train on 2019–2020 and validate on 2021, then train through 2021 and validate on 2022, then through 2022 and validate on 2023. The setting with the lowest mean RMSE is refitted on 2019–2023 and scored once on the untouched 2024 holdout (9,940 sales; 54,953 training sales).

**Table 7.** Tuning grids, selected settings, cross-validation and 2024 holdout results (RMSE in log price).

| Model | Grid | Selected | CV fold RMSE (2021, 2022, 2023) | CV mean | 2024 RMSE | 2024 R² |
|---|---|---|---|---|---|---|
| Linear (ridge) | penalty α ∈ {0.1, 1, 10} | alpha = 10.0 | 1.334, 0.716, 0.717 | 0.922 | 0.704 | 0.362 |
| Random forest | 300 trees, 50% of features per split, minimum leaf size ∈ {2, 5, 10} | min_samples_leaf = 5 | 0.535, 0.538, 0.539 | 0.537 | 0.517 | 0.655 |
| XGBoost | 600 trees, learning rate 0.05, 80% row and column sampling, depth ∈ {4, 6, 8} | max_depth = 6 | 0.530, 0.527, 0.539 | 0.532 | 0.517 | 0.655 |

*Note.* An RMSE of 0.52 in log price means a typical prediction error of roughly a factor of 1.7.

**Hyperparameter tuning.** Each grid varies the setting that most controls over- or under-fitting (the ridge penalty, the forest's leaf size, the boosted trees' depth) and holds the rest at standard values; with 55,000 training sales and three folds, larger grids would add run time without changing the comparison. The selected settings sit inside their grids, not at the edges, except the ridge penalty, whose three values give the same error.

**Model selection.** The rule, fixed before the holdout was scored, picks the lowest CV mean. That is XGBoost, by 0.005 over the random forest. Section 3.3 shows this margin is not meaningful.

### 3.2 Linear model diagnostics

![Figure 10](../figures/models/linear_diagnostics.png)

*Figure 10. Linear model diagnostics on the training sales: residuals against fitted values, normal Q–Q plot, scale–location plot, and leverage against standardized residuals (red: Cook's distance above 4/n).*

Diagnostics use OLS on the ridge model's design matrix (with α = 10 and 55,000 rows the two are practically the same). The training R² is 0.37. Three problems show (Figure 10). The residual spread changes with the fitted value (Breusch–Pagan LM = 695, p < .001), so the errors are heteroscedastic. The residuals are right-skewed (skewness 0.51) with a heavy upper tail in the Q–Q plot: some sales go for far more than the model predicts. Influence is spread out rather than concentrated: 1,759 sales exceed the 4/n rule of thumb for Cook's distance, but the largest value is 0.036, far below 1; the most influential sale is a $100,000 co-op at 222 Bowery, a likely non-market price that passes the $10,000 screen.

The linear model's CV mean (0.92) is driven by one fold. Training on 2019–2020 and validating on 2021, 118 validation sales are in buildings larger than any training building (lot area up to 4,227,757 sq ft against 357,935); their RMSE is 12.8, against 0.69 for the rest. A straight line in raw lot area or unit count extrapolates without bound; a tree predicts such a sale from the largest buildings it has seen.

**Why nonlinear models.** The diagnostics point the same way as Section 2: the price pattern is curved, varies by ownership type, and has a few extreme buildings. A linear model would need log transforms, interaction terms and caps written by hand, and its standard errors would need a heteroscedasticity correction. Tree ensembles handle all three without a chosen functional form, and on the 2024 holdout they cut RMSE from 0.704 to 0.517. This is why the residual analysis in Section 4 uses a tree model.

### 3.3 Random forest or XGBoost?

![Figure 11](../figures/models/rf_vs_xgb_actual_predicted.png)

*Figure 11. 2024 holdout: actual against predicted log price (top) and residuals against predicted (bottom) for the random forest and XGBoost.*

The two models reach the same holdout RMSE (0.5173 and 0.5173). A paired bootstrap of the difference (random forest minus XGBoost, 1,000 resamples of the 2024 sales) gives +0.00003 (95% CI -0.0034 to +0.0038); the forest is better in 48% of resamples. Their predictions correlate at 0.975, and both residual plots are centred on zero with the same spread. Errors are also alike by ownership type, study group and building size (Table 8) and by neighborhood (Figure 12), where the largest gaps are about 0.02 in either direction. Both are worst for sales with no MapPLUTO building size.

**Table 8.** 2024 holdout RMSE and mean residual (actual minus predicted, log price) by segment.

| Segment | Sales | RF RMSE | XGB RMSE | RF mean residual | XGB mean residual |
|---|---|---|---|---|---|
| condo | 4,339 | 0.526 | 0.520 | +0.011 | +0.006 |
| coop | 5,601 | 0.511 | 0.515 | -0.008 | +0.006 |
| comparison | 4,388 | 0.546 | 0.551 | -0.001 | +0.014 |
| zone | 5,552 | 0.493 | 0.489 | +0.001 | -0.000 |
| building size 200+ | 2,898 | 0.459 | 0.455 | -0.007 | -0.007 |
| building size 50-199 | 4,346 | 0.515 | 0.518 | -0.010 | +0.007 |
| building size <50 units | 2,165 | 0.545 | 0.546 | -0.006 | +0.001 |
| building size unknown | 531 | 0.692 | 0.685 | +0.143 | +0.085 |

![Figure 12](../figures/models/rf_vs_xgb_by_neighborhood.png)

*Figure 12. 2024 holdout RMSE by neighborhood (neighborhoods with fewer than 200 holdout sales pooled).*

There is no meaningful advantage in choosing XGBoost. It remains the model of record only because the selection rule was fixed in advance; the random forest would serve equally well, and Section 4.6 uses the residual estimate as a supplementary result, not as the headline.

### 3.4 What drives the predictions

![Figure 13](../figures/models/importance_xgboost.png)

*Figure 13. XGBoost feature importance on the 2024 holdout: increase in RMSE when one original feature is shuffled (permutation importance, 5 repeats, whisker = standard deviation) and mean absolute SHAP value per original feature (3,000 sales; one-hot columns summed).*

Permutation importance measures how much the holdout error rises when one feature is shuffled, which breaks its link to price; SHAP values (Lundberg & Lee, 2017) split each prediction among the features. Both are computed per original feature, summing the one-hot columns, and both give the same order (Figure 13): building units (0.59), lot area (0.30), building floors (0.28), neighborhood (0.10), tenure (0.09), year built (0.05), with the RMSE increase in brackets.

The three leaders are whole-building MapPLUTO fields. With no apartment area, the model reads apartment size and building type from them jointly. Alone, each is only weakly related to price (Spearman with log price: building units -0.18, floors +0.16, lot area +0.04, Figure 3); together they separate buildings with many small apartments on a lot from tall buildings with few large ones. That combination is what a tree can use and a linear model in raw units cannot, which is also why these fields matter more here than their correlations suggest. Ownership type and neighborhood follow, as in Section 2. Ownership type ranks higher by SHAP than by permutation because building class and unit counts carry much of the same information, so shuffling it alone loses little. Year built and building age share their credit (Section 2). The quarter index has zero permutation importance on 2024 because trees cannot extend the time trend past the last training year; any 2024 price level shift therefore ends up in the residuals, which Section 4 takes into account.

### 3.5 Are the building attributes from the right time?

MapPLUTO is a current snapshot: lot area, floors and building units describe each building as it is now, not on the sale date, and year built is taken from MapPLUTO when the sales file has none (8,192 of 99,708 sales; 9.3% of zone and 8.3% of comparison sales). A building that was extended, converted or rebuilt after a sale would lend its later attributes to the earlier price. Most Manhattan buildings do not change lot area or height in a few years, but the snapshot cannot say which did. To bound the problem we repeated the whole model protocol, and both DiD estimates, with sale-time fields only: sales-file year built and age, residential units, and the time terms (Table 9).

**Table 9.** Price model and DiD estimates with and without the MapPLUTO snapshot fields.

| Features | 2024 RMSE (RF / XGB) | 2024 R² (RF / XGB) | Baseline DiD | Residual DiD |
|---|---|---|---|---|
| All features (MapPLUTO snapshot included) | 0.517 / 0.517 | 0.655 / 0.655 | -4.6% (95% CI -9.0% to +0.1%, p = 0.056) | -4.7% (95% CI -8.3% to -1.0%, p = 0.012) |
| Sale-time fields only | 0.632 / 0.636 | 0.486 / 0.479 | -4.7% (95% CI -9.1% to -0.2%, p = 0.043) | -4.3% (95% CI -8.7% to +0.3%, p = 0.068) |

Without the snapshot fields, holdout R² falls from about 0.66 to 0.48. That drop measures how much the model uses those fields, not how much of their contribution is leakage. The policy estimates hardly move (baseline -4.6% against -4.7%; residual -4.7% against -4.3%), so the reading in Section 4 does not depend on the snapshot. Comparing the 2019 and current MapPLUTO releases building by building would show which attributes changed; that comparison was not done.

### 3.6 How the model enters the policy analysis: cross-fitting

Section 4 compares not only raw prices but also residuals: actual log price minus the model's prediction for that sale. A residual asks whether a sale went for more or less than similar homes, so a change in what sold (more new condominiums, say) does not look like a change in price. The prediction for each sale must come from a model that never saw that sale, or the model would partly memorize it and shrink its residual. We therefore cross-fit: for each pre-toll year, the model is trained on the other pre-toll years and predicts that year; for 2025, it is trained on all pre-toll years. This follows the sample-splitting idea of double machine learning (Chernozhukov et al., 2018). Two limits follow from Section 3.4: the model cannot project the 2024–2025 market trend, so residuals carry the common market movement (the DiD removes what is common to both groups), and the residuals can only adjust for what the features measure.

## 4. Did zone prices change relative to the comparison area?

### 4.1 Design

Difference-in-differences compares the change in log price inside the zone, from before to after January 5, 2025, with the change in the comparison area over the same period. The baseline regression includes the zone × post term, quarter fixed effects (citywide market movements), building category and construction decade, with standard errors clustered by neighborhood (31 clusters). Because buyers differ in every period (repeated cross-sections), the estimate is causal only if four assumptions hold: **parallel trends** (without the toll, zone prices would have moved like comparison prices), **no anticipation** (prices did not react before tolling started), **no spillover** (the toll did not also change comparison prices) and **stable composition** (the kind of homes sold did not change differently in the two groups). A test can raise a warning about an assumption; a test that finds nothing does not show the assumption holds. Each check below is read with fixed rules: a warning if p ≤ 0.05; inconclusive if p ≤ 0.10 or the check rests on fewer than 10 clusters; otherwise no clear evidence of a violation.

### 4.2 Is the comparison area a suitable comparison?

**Table 10.** Pre-toll sales (2019 to January 4, 2025) by group.

| Group | N | Median price | Condo share | Median age | New construction |
|---|---|---|---|---|---|
| comparison | 27,775 | $1.16 million | 33.1% | 64 | 2.5% |
| zone | 37,152 | $1.20 million | 52.0% | 61 | 5.4% |

![Figure 14](../figures/eda/05_sale_mix.png)

*Figure 14. Annual sales and housing composition by study group.*

The two areas sell different homes. Before tolling, the zone sold a much higher condominium share and twice the share of new construction (Table 10, Figure 14). Their median prices are close, but they are medians of different mixes. Different housing stock can follow different price paths, which is what parallel trends rules out.

![Figure 15](../figures/eda/06_zone_comparison_gap.png)

*Figure 15. Quarterly median log-price gap, zone minus comparison, by ownership type.*

![Figure 16](../figures/diagnostics_placebos.png)

*Figure 16. Placebo DiD estimates: the baseline regression run on pre-toll data only, pretending tolling started on each date, with 95% intervals; the actual estimate for comparison.*

The placebo test is the most direct check. If the comparison were suitable, pretending the toll started on a date before 2025 should give estimates near zero. Instead, 4 of 6 pre-toll placebo starts have unadjusted p-values below .05, including January 2022 at -8.6% (p < .001). All 6 placebo estimates are negative, and 4 are larger in size than the actual estimate (Figure 16): the zone was already losing ground against the comparison area before tolling. The verdict for parallel trends is a **warning**. Slopes fitted to the pre-toll residual gaps are flat (condominiums p = 0.408, co-ops p = 0.489), but a flat line through noisy quarters cannot outweigh placebos that fail (Roth, 2022).

![Figure 17](../figures/event_study.png)

*Figure 17. Event study of cross-fitted log-price residuals, zone minus comparison by quarter, relative to 2024Q3, with neighborhood-clustered 95% intervals.*

![Figure 18](../figures/diagnostics_event_study_ref2023Q3.png)

*Figure 18. The same event study relative to 2023Q3, before the toll's mid-2024 pause and revival, to check for anticipation.*

Anticipation shows no clear signal (the 2024 second-half window: 1.1%, p = 0.506; verdict: no clear evidence of a violation). Composition does: after tolling, the zone's share of sales in the top price quintile fell by 3.2 points relative to the comparison area (p = 0.023; verdict: **warning**). Because that share is defined by price, the result cannot separate a change in which homes sold from a change in their prices. Reweighting comparison sales to match the zone's mix of category, decade built and building size within each year gives -7.7% (95% CI -11.7% to -3.4%, p < .001); that is larger, not smaller, and it does not show that unmeasured size or quality explains the gap.

![Figure 19](../figures/validation/03_real_prices_and_rates.png)

*Figure 19. Median sale prices deflated by NYC shelter CPI (2024 = 100), and the national 30-year fixed mortgage rate.*

![Figure 20](../figures/validation/03_seasonal_prices.png)

*Figure 20. Sale prices by quarter of year and group: median, interquartile range and number of sales.*

Market-wide forces affect both groups: real median prices fell from 2022 as mortgage rates rose, and prices and volumes are seasonal (Figure 19 and Figure 20). Quarter fixed effects remove what is common to both groups; they cannot remove a shock that hit the two housing stocks differently, for example if condominium buyers responded to rates differently from co-op buyers. **Conclusion for the design:** the comparison area differs in housing stock and was already diverging before tolling, so it does not satisfy the parallel-trends assumption and cannot identify the toll's effect.

### 4.3 Were sales assigned to the right side of the boundary?

![Figure 21](../figures/eda/07_boundary_map.png)

*Figure 21. Sales near the tolling boundary. Orange edge sales are outside the official polygon and enter the zone only in a sensitivity.*

The baseline assigns sales by the official polygon. An earlier rule added a 0.004° buffer (about 400 m); all 2,155 sales it added lie outside the polygon (median distance 47 m), mostly condominiums (1,815 of 2,155) in Tribeca and the Lower East Side (Figure 21). Adding them back, dropping the 59th–60th Street strip, or reassigning edge sales by MapPLUTO parcel centroid changes the estimate by less than half a point (centroid reassignment: -4.2%). Spillover is harder to rule out. After tolling, comparison sales within 400 m of the boundary changed by -7.9% relative to comparison sales farther away (p = 0.051, 8 clusters): verdict **inconclusive**. Removing sales within 200 m or 400 m of the boundary on both sides makes the estimate larger (-5.7% and -7.1%).

![Figure 22](../figures/validation/04_edge_buffer_profile.png)

*Figure 22. Ownership type and prices of the edge-buffer sales.*

### 4.4 Repeat sales of the same unit

Comparing the same apartment sold twice removes differences in what sold. The repeat-sales estimate is -3.6% (p = 0.121; 14,204 pairs, 1,814 with the second sale after tolling). About 19% of co-op sales lack an apartment number in both groups, and those sell only 1.8% below the rest at the median, so missing numbers are not concentrated in one group or price range. In 2021, however, nearly all co-op sales lack one (Figure 23), so the repeat-sale pairs under-represent co-ops from that year in both groups.

![Figure 23](../figures/validation/05_missing_unit_shares.png)

*Figure 23. Share of co-op sales without an apartment number, by year and group.*

### 4.5 311 requests as a mechanism check

If the toll changed street life in the zone, traffic complaints might fall there. A Poisson DiD on traffic-topic 311 requests gives -6.9% (95% CI -17.8% to +5.4%, p = 0.261). Complaints are not traffic counts: they depend on who reports and how, the topic labels have not been checked against the hand-labelled sample, and the 311 window runs to 2026. This is context, not evidence of a mechanism.

![Figure 24](../figures/eda/09_311_topic_shift.png)

*Figure 24. Change in 311 complaint topic shares from before to after tolling, zone minus comparison (exploratory topic model).*

### 4.6 Estimates

**Table 11.** DiD estimates of the relative change in zone sale prices after tolling (log points as %).

| Specification | Estimate | 95% CI | p | Role |
|---|---|---|---|---|
| Baseline: official polygon | -4.6% | -9.0% to +0.1% | 0.056 | headline |
| Same estimate, wild cluster bootstrap interval | -4.6% | -8.9% to -0.2% | — | uncertainty |
| Sales from 2023 on | -2.7% | -7.9% to +2.9% | 0.340 | supplementary |
| Cross-fitted residual DiD | -4.7% | -8.3% to -1.0% | 0.012 | supplementary |
| With 0.004° edge buffer | -4.3% | -8.7% to +0.4% | 0.073 | sensitivity |
| Drop 59th–60th St strip | -4.3% | -8.7% to +0.2% | 0.064 | sensitivity |
| Drop new construction (age ≤ 3) | -5.6% | -9.4% to -1.6% | 0.007 | sensitivity |
| Drop 2025Q1 | -5.0% | -9.6% to -0.2% | 0.041 | sensitivity |
| Drop 2020 | -3.8% | -8.4% to +1.1% | 0.123 | sensitivity |
| Condominiums only | -7.4% | -15.4% to +1.3% | 0.093 | sensitivity |
| Co-ops only | -2.7% | -7.6% to +2.6% | 0.315 | sensitivity |
| Reweighted comparison mix | -7.7% | -11.7% to -3.4% | 0.001 | diagnostic |
| Backup comparison (Brooklyn, Queens) | -12.4% | -20.2% to -3.9% | 0.005 | sensitivity |

*Note.* The roles were fixed before the results were seen. The headline is not replaced by a more significant row.

**Table 12.** Baseline DiD under other sample rules.

| Sample rule | Estimate | Sales |
|---|---|---|
| Minimum price $0 | -5.07% | 76,813 |
| Minimum price $1,000 | -4.52% | 76,082 |
| Minimum price $10,000 | -4.57% | 76,049 |
| Minimum price $100,000 | -4.60% | 75,622 |
| Exclude $250m record | -4.55% | 76,048 |
| Exclude packages | -4.47% | 74,979 |
| Exclude both | -4.46% | 74,978 |

The headline association is -4.6% (95% CI -9.0% to +0.1%, p = 0.056), on 76,049 sales in 31 neighborhood clusters. With only 31 clusters, conventional clustered errors can be too narrow, so a wild cluster bootstrap was also run; its interval (-8.9% to -0.2%) excludes zero by a small margin. The supplementary estimates, fixed in advance, are -2.7% from 2023 on and -4.7% on cross-fitted residuals. Across sample rules the estimate stays between -5.1% and -4.5% (Table 12), and the minimum detectable effect at 80% power is about 7%, larger than the estimate itself: this design cannot reliably detect a change of the size observed.

Every row is negative, but agreement among estimates that share the same comparison area does not fix that comparison area. The placebo estimates in Section 4.2 are of the same sign and similar size, so the post-toll gap cannot be separated from a gap that was already opening.

## 5. Discussion

### 5.1 Correlation and causation in this analysis

Two kinds of results appear in this report and they answer different questions. The price model and its importance scores are correlational: they say which attributes go with higher prices in these sales, and they would predict well even if every relationship ran through an unmeasured cause. The DiD is an attempt at a causal comparison, and it earns that reading only when its assumptions hold. Here the parallel-trends check fails, composition shifted, and spillover cannot be ruled out, so the DiD estimate is also an association: zone prices fell relative to the comparison area, by an amount that is not distinguishable from the gap already opening before tolling.

### 5.2 Limitations

Apartment floor area is missing for nearly every sale, so the model cannot price size directly. Building attributes are a current snapshot. The comparison area differs in housing stock, and the only other comparison (Brooklyn and Queens) differs more. One year of post-toll sales gives limited power (the minimum detectable effect exceeds the estimate). Mortgage rates and CPI are context, not buyer-level controls. The 311 topics are unvalidated and complaints are not traffic measurements.

### 5.3 Recommendations

For buyers and owners: use neighborhood- and type-specific comparable sales; the zone-wide percentage is not a valuation adjustment. For planners: do not infer a housing benefit or harm from this association; track transaction mix and prices alongside direct traffic measures. For a stronger study: build a comparison from areas whose pre-2025 price path matches the zone (for example, a synthetic comparison weighted to fit the pre-toll quarters), compare 2019 and current MapPLUTO releases building by building, add 2026 sales once the rolling file is complete, and use DOT traffic speeds rather than complaints for the mechanism.

## Conclusion

In the first year of congestion pricing, Manhattan sale prices inside the toll zone fell by about 4.6% relative to the Upper West and Upper East Sides (95% CI -9.0% to +0.1%). The same comparison shows similar declines in years before the toll, the two areas sell different homes, and the mix of sales shifted after tolling. With this data and comparison design, the relative change cannot be attributed to congestion pricing, and it does not show that the toll had no effect. The price models predict well (2024 R² 0.66), the random forest and XGBoost are interchangeable, and the results do not depend on how missing values or building attributes are handled.

## References

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal, 21*(1), C1–C68. https://doi.org/10.1111/ectj.12097

City of New York. (n.d.). 311 service requests from 2020 to present [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/erm2-nwe9

Freddie Mac. (n.d.). 30-year fixed rate mortgage average in the United States, MORTGAGE30US [Data set]. FRED, Federal Reserve Bank of St. Louis. https://fred.stlouisfed.org/series/MORTGAGE30US

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*, 4765–4774.

Metropolitan Transportation Authority. (n.d.-a). A new congestion relief zone for New York [Fact sheet]. https://www.mta.info/document/131571

Metropolitan Transportation Authority. (n.d.-b). MTA Central Business District geofence beginning June 2024 [Data set]. New York State Open Data. https://data.ny.gov/d/srxy-5nxn

New York City Department of City Planning. (n.d.). Primary Land Use Tax Lot Output (PLUTO) [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/64uk-42ks

New York City Department of Finance. (n.d.-a). ACRIS real property master and legals [Data sets]. https://data.cityofnewyork.us/d/bnx9-e6tj and https://data.cityofnewyork.us/d/8h5j-fqxa

New York City Department of Finance. (n.d.-b). Digital tax map: Condominium units [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/eguu-7ie3

New York City Department of Finance. (n.d.-c). Digital tax map: Condominiums [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/p8u6-a6it

New York City Department of Finance. (n.d.-d). NYC citywide annualized calendar sales update [Data set]. NYC Open Data. https://data.cityofnewyork.us/d/w2pb-icbu

Roth, J. (2022). Pretest with caution: Event-study estimates after testing for parallel trends. *American Economic Review: Insights, 4*(3), 305–322. https://doi.org/10.1257/aeri.20210236

U.S. Bureau of Labor Statistics. (n.d.). NYC metro shelter CPI-U, annual observations, CUURS12ASAH1 [Data set]. https://api.bls.gov/publicAPI/v2/timeseries/data/CUURS12ASAH1
