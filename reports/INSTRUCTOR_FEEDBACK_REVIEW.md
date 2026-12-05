# Instructor feedback review — corrected housing-data rerun

All five public inputs were retrieved; the two uploaded condo CSVs matched the API mapping records after borough filtering. Rebuilt 151,996 raw and 99,708 clean records, including 43,741 polygon zone and 32,974 comparison records. The correction step retains the sample while invalidating impossible measurements.

| Point | Evidence | Status |
|---|---|---|
| 1 | Five business questions, competing hypotheses, stakeholder framing. | Addressed |
| 2 | Figures embedded in relevant analysis sections and additional validation section. | Addressed |
| 3 | Formal cleaning invalidates year 190, 419 nonpositive building-unit values, 153 nonpositive lot areas; housing models refit. | Addressed |
| 4 | ACRIS master and legal record match $250m deed; four refitted thresholds and three exclusion tests. Underlying deed image and unit allocation unverified. | Addressed with limitation |
| 5 | Building characteristics used as alternatives, not unit size. 99.8% unusable area. | Addressed |
| 6 | Joint adjusted OLS tenure × age, era and neighborhood plus quarter effects, alongside stratified panels. | Addressed |
| 7 | Pre-toll composition, clustered event-study intervals and placebos; causal warning retained. | Addressed |
| 8 | All 2,155 edge records recomputed, distances and repeated-address coordinate conflicts audited; MapPLUTO centroids match 2,137 records; 1,043 change classification, alternative DiD −4.17%, p=.085. Street-entrance geocoding remains unverified. | Addressed with limitation |
| 9 | Seasonal and real-price plots, mortgage rates, pandemic and recovery. | Addressed descriptively |
| 10 | Repeat-sales and year-specific identifier bias; coverage warning regression tested. | Addressed |
| 11 | Missingness by type/group, distributions and corrected features; housing EDA figures refreshed. | Addressed |
| 12 | Reproducible outputs, sensitivity results, stakeholder interpretation and unexpected findings. | Addressed |
| 13 | Three original prediction models preserved; validate and clarify, no causal overclaim. | Adopted |

## 100-point rubric check

| Criterion | Points | Evidence |
|---|---:|---|
| Introduction | 10 | Research question, hypotheses, scope and methods |
| Data extraction | 5 | Public datasets and reproducible commands |
| Data cleanup | 10 | Filtering, category harmonization, package handling, joins, invalid values, derived variables |
| Visualization | 10 | Embedded charts with interpretable trends and captions |
| Numerical/statistical analysis | 20 | Descriptive tables, refitted prediction models, adjusted interactions, DiD and sensitivities |
| Results/discussion | 20 | Stakeholder interpretation, estimates, uncertainty and limitations |
| Conclusion | 15 | Direct answer and causal caution |
| Writing/title/references | 10 | Cover, citations and reference list; PDF |
| Total | 100 | Rubric coverage, not a predicted grade |

The 311 analysis is supporting archived evidence; raw 311 files and human labels were not supplied. Independent address geocoding and the deed image are not verified. The report does not claim causal identification.
