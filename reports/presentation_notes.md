# Final presentation: talking points and Q&A

Speaker notes for the team. The presentation tells one story: what the data shows, what it cannot show, and why. Every number below comes from the final report (`reports/drafts/ALY6630_Final_Report.md`) and the result files behind it; if the pipeline is rerun, check the numbers again before presenting.

## The story in one minute

1. Congestion pricing started on January 5, 2025, for Manhattan south of 60th Street.
2. We compared apartment sale prices inside the zone with the Upper West and Upper East Sides, before and after.
3. Zone prices fell by about 4.6% relative to the comparison area (95% CI −9.0% to +0.1%).
4. But the same comparison shows declines of similar size in years before the toll existed. The two areas sell different homes, and the mix of sales shifted after tolling.
5. So the comparison area is not a reliable stand-in for what the zone would have done without the toll. We report an association, not an effect. That is not evidence that the toll had no effect either.
6. Along the way: a price model that predicts well (2024 R² 0.66), whose results hold up under different handling of missing values and building data.

## Suggested flow (about 12 minutes)

| Part | Message | Key visual | Time |
|---|---|---|---|
| 1. Question | Did zone prices change relative to similar areas outside it? | Boundary map | 1 min |
| 2. Data | 151,996 sales, cleaned to 99,708; no apartment floor area (99.8% missing) | Cleaning table, missing-value heatmap | 2 min |
| 3. What drives price | Ownership type, age, location and building scale, with wide overlap | Price by type and age (median, IQR, n) | 2 min |
| 4. Price model | Trees beat linear because the patterns are curved; RF and XGBoost are interchangeable | Linear diagnostics, importance | 2 min |
| 5. Policy comparison | −4.6%, but placebos before the toll show the same | Placebo chart | 3 min |
| 6. What we conclude | Association, not effect; what a stronger study needs | Ledger of estimates | 2 min |

Spend the time on parts 5 and 6. The model is a tool for the policy question, not the headline.

## Numbers to know

| What | Value |
|---|---|
| Toll start | January 5, 2025 |
| Sales extracted / kept after cleaning | 151,996 / 99,708 (65.6%) |
| Zone and comparison sales in the analysis | 76,049, in 31 neighborhood clusters |
| Apartment floor area missing | 99.8% |
| Baseline DiD | −4.6% (95% CI −9.0% to +0.1%, p = 0.056) |
| Same estimate, wild cluster bootstrap | −8.9% to −0.2% |
| Placebo starts with p < .05 | 4 of 6; January 2022 placebo −8.6% |
| DiD on sales from 2023 / on cross-fitted residuals | −2.7% / −4.7% |
| Repeat sales | −3.6% (p = 0.121) |
| Minimum detectable effect | about 7% |
| 2024 holdout RMSE (linear / RF / XGBoost) | 0.704 / 0.517 / 0.517 |
| RF minus XGBoost RMSE, bootstrap 95% CI | −0.0034 to +0.0038 |
| R² without the MapPLUTO snapshot fields | 0.48 (baseline DiD −4.7%) |

## Concepts every team member should be able to explain

### Difference-in-differences (DiD)

**In one sentence:** compare how much zone prices changed with how much comparison prices changed over the same period; the difference between those two changes is the estimate.

**Why two differences.** A before-and-after comparison in the zone alone mixes the toll with everything else that happened (interest rates, the post-COVID market). The comparison area went through the same citywide changes, so subtracting its change removes them, if the two areas would otherwise have moved together.

**Worked example (made-up numbers for illustration).** Zone prices go from 100 to 95 (−5). Comparison prices go from 100 to 99 (−1). DiD = −5 − (−1) = −4. The −1 is our guess of what would have happened in the zone anyway.

**The assumptions, in plain words:**
- *Parallel trends:* without the toll, zone prices would have followed the comparison path. This is the one that fails here.
- *No anticipation:* prices did not move early because buyers expected the toll. No clear sign of it.
- *No spillover:* the toll did not also change prices in the comparison area. Inconclusive (comparison sales near the boundary changed −7.9%, p = 0.051, only 8 clusters).
- *Stable composition:* the kind of homes sold did not change differently in the two groups. Warning (the zone's share of top-quintile sales fell 3.2 points, p = 0.023).

**How we tested parallel trends: placebos.** Pretend the toll started on a date when it did not exist (2021, 2022, 2023) and run the same regression on pre-toll data. A good comparison gives estimates near zero. Ours gives negative estimates, 4 of 6 significant, January 2022 at −8.6%. The zone was already falling behind before the toll, so the post-toll gap cannot be pinned on the toll.

**What a non-significant test means.** If a check finds nothing, it does not prove the assumption holds; it only failed to raise a warning. Flat pre-trend slopes do not outweigh placebos that fail.

### Cross-fitting

**Why residuals.** The zone sold more new condominiums than the comparison area. If prices are compared raw, a change in what sold can look like a change in price. A residual (actual price minus the model's prediction for that home) asks whether a sale went for more or less than similar homes.

**Why cross-fit.** If the model has seen a sale during training, it partly memorizes it and the residual shrinks toward zero. So each year's predictions come from a model trained on the other pre-toll years, and 2025 from a model trained on all pre-toll years. No sale is predicted by a model that saw it.

**Its limits.** Residuals only adjust for what the features measure (no floor area). Trees cannot project the market trend beyond the training years, so residuals also carry the common market movement; the DiD removes the part common to both groups.

### Correlation and causation

- The price model is **correlational**: building units, lot area and floors predict price, but the model says nothing about what would happen if a building had more floors. It would predict well even if every pattern came from something unmeasured.
- The DiD is an **attempt at a causal comparison**, and it only earns a causal reading if its assumptions hold. Ours do not (parallel trends fails, composition shifted), so the DiD result is also an association.
- Say "zone prices fell relative to the comparison area", not "the toll lowered prices". And not "the toll had no effect": an unreliable comparison cannot prove a zero either.

## Likely questions and short answers

**Why should we believe −4.6% is not the toll's effect?**
Because the same method gives −6% to −9% for fake start dates in 2021 and 2022, before any toll existed. The gap was already opening.

**Then why report the number at all?**
It is the pre-planned headline, and hiding it would be choosing results after seeing them. We report it with its interval and the evidence that limits it.

**The wild bootstrap interval excludes zero. Isn't that significant?**
Barely (−8.9% to −0.2%), and it only fixes the uncertainty from having 31 clusters. It does nothing about the placebo problem: a precise estimate from a biased comparison is still biased.

**Why the Upper West and Upper East Sides as the comparison?**
They are the nearest Manhattan housing markets outside the zone that pay no toll to drive locally. The backup (Downtown Brooklyn, Long Island City) is even less similar and gives −12.4%.

**What would a better comparison look like?**
Areas whose pre-2025 price path matches the zone's, for example a synthetic comparison weighted to fit the pre-toll quarters, plus 2026 sales and direct traffic data.

**Why not use apartment square footage?**
It is missing or zero for 99.8% of sales. Building-level fields (units, floors, lot area) stand in for size, which is why they top the importance ranking.

**How did you handle missing values, and why?**
Median filling plus a 0/1 missing indicator, learned inside each training fold. The indicator matters because missingness is informative (missing unit counts mark co-ops; condos missing building data sell higher). Dropping incomplete rows would remove almost every co-op. Tree results change by at most 0.004 RMSE under other treatments.

**Is there data leakage from MapPLUTO?**
MapPLUTO is a 2026 snapshot, so for older sales it can describe a building as it is now. Refitting with sale-time fields only lowers R² from 0.66 to 0.48 but moves the DiD from −4.6% to −4.7%. The policy reading is insensitive to this exclusion, but we did not match individual buildings to archived MapPLUTO versions. This is a sensitivity check, not proof that the historical attributes were accurate.

**Why did the linear model do so badly in cross-validation?**
In the fold that trains on 2019–2020 and validates on 2021, 118 sales are in a building complex larger than anything in training (4.2 million sq ft of lot area). A straight line extrapolates without limit (RMSE 12.8 on those sales); trees do not.

**Why XGBoost over random forest?**
There is no real difference: same holdout RMSE, bootstrap interval of the difference straddles zero, predictions correlate at 0.975. XGBoost was picked by a rule fixed in advance (lowest CV mean), and either would do.

**Building age and year built are almost identical. Is that a problem?**
For prediction, no. For interpretation, yes: VIF is about 24,000 with both, so their importance has to be read together. Without year built, every VIF is at most 3.0.

**Why is permutation importance different from SHAP for ownership type?**
Building class and unit counts carry much of the same information as ownership type. Shuffling ownership type alone loses little, but SHAP still credits it inside each prediction.

**What does the 311 analysis add?**
Context only. Traffic-topic complaints changed by −6.9% relative to the comparison (95% CI −17.8% to +5.4%), but complaints are not traffic counts and the topic labels are not validated.

**What should a buyer or the city take from this?**
Buyers: use local comparable sales, not a zone-wide percentage. The city: no housing benefit or harm can be claimed from this evidence; track prices and sale mix alongside traffic measures.

## Words to use and to avoid

| Say | Avoid |
|---|---|
| "relative decline", "association" | "the toll caused", "impact of the toll" |
| "no clear evidence of a violation" | "the assumption holds", "passes" |
| "the comparison area was already diverging" | "pre-trends are parallel" |
| "the models perform the same" | "XGBoost is better" |
| "predicts", "is associated with" (for features) | "drives", "increases price" (for features) |

### Follow-up review: age and construction period
The five-period dummy-variable check on 54,851 complete training sales (fresh source pull; training counts match the archived run) gives an age VIF of 27.85 versus 1 for age alone. The reference is pre-1920; the four period VIFs are 3.96, 16.26, 12.68 and 38.20. Age and period contain overlapping information; do not interpret their individual coefficients as independent effects. This check does not change the selected model.
