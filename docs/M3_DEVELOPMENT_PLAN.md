# SI 618 Milestone 3 — Development Plan

- **Project** · Weather and Hourly NYC Citi Bike Ridership
- **Group** · Group 11 — Yanran Chen (`yanranc`), Hanyang Liu (`hanyliu`)
- **Version** · 1.2 · December 1, 2026
- **Deadline** · Wednesday, December 2, 2026, before **3:30 p.m. Eastern time**
- **Status** · 2024 model selection, holdout evaluation and interpretation are complete. The 2023 Q4 input passed validation and the frozen-model backtest is complete. The summary and three decision-log entries are complete. The standalone notebook ran from a clean directory and the final HTML export is ready.

## 1. Objective and scope

**Prediction question.** How accurately can we predict the number of NYC Citi Bike rides starting in the next hour, and how much does recently observed weather improve predictions over a calendar-only model?

M2 found that rainy hours had lower ridership after adjustment, that the association with temperature was curved, and that the rain estimates differed between weekdays and weekends. M3 carries the first two questions into a single prediction task and revisits the third through errors on rainy weekdays and weekends. Weather measured before the prediction may contribute less than the weather measured during an hour in M2. Compare the results with that difference in mind.

The core deliverable is a reproducible **2024 time-ordered evaluation** of a calendar baseline, Ridge regression and random forest regression, with a calendar-only versus calendar-plus-weather comparison. Add an earlier-year backtest once its input checks pass. PCA and clustering are outside this prediction task. [M3 instructions](https://raw.githubusercontent.com/cteplovs/si618-fa2026-student/main/project/milestone-3.md)

## 2. Starting inputs

| Input | Use in M3 | Current state |
|---|---|---|
| [M2 notebook](../SI618_M2_Group_11.py) and [development plan](M2_DEVELOPMENT_PLAN.md) | Prior findings, cleaning rules, station and timestamp conventions | Available |
| [2024 merged hourly table](../data/processed/hourly_bike_weather_2024.csv) and [validation audit](../data/processed/hourly_validation.csv) | Development and primary test data | 8,784 UTC-hour rows. All 16 M2 pipeline gates passed. |
| [Ride pipeline](../src/pipeline.py), [weather ingestion](../src/fetch_hourly_weather.py) and [hourly merge and validation](../src/validate_hourly.py) | Reuse the trip rules and NOAA LCD alignment for 2023 | The 2023 builder reuses the M2 cleaning and NOAA parsing functions with a Q4 date window. |
| NYC Citi Bike trip archives and Central Park NOAA LCD hourly records for 2023 Q4 | Earlier-year evaluation on the same season as the primary test | The validated hourly table covers 2,209 elapsed hours, with 2,202 eligible for scoring. |

In the current M2 table, 8,736 hours have a ride count, same-hour rain and same-hour temperature. Of those, 2,175 are in Q4, including 159 rainy hours and 38 rainy weekend hours under the M2 rain rule. These are data-planning counts. Recompute M3 sample sizes after shifting weather features and applying the final inclusion rules.

## 3. Response to M2 feedback

| Teaching-team feedback | M3 response to document |
|---|---|
| The shift to hourly data and the every-second-day check were useful. The check included only 13 rainy hours and 6 rainy weekend hours. | Keep the hourly unit and evaluate on a contiguous held-out period. Report sample counts and errors for wet and dry weekday/weekend groups. Consecutive rainy hours can belong to the same storm, so avoid treating subgroup counts as independent evidence. |
| Testing the model on an earlier year was encouraged. | Reserve October–December 2023 for a separate retrospective backtest of the frozen 2024 model. Report the result if the full planned window passes validation. If that backtest is unavailable at handoff, state the concrete reason and which time-ordered evaluation was completed. |

Use the Canvas feedback supplied by the group as the source for this section. Update the final wording to describe the work actually completed.

## 4. Prediction target and feature availability

**Unit and cutoff.** At the start of elapsed hour `t`, predict the number of valid rides beginning in `[t, t + 1 hour)`. Use `hour_start_utc` as the unique key and derive calendar features in `America/New_York`. Keep the same ride cleaning, start-time attribution and fall DST treatment as M2.

| Field | Use | Availability check |
|---|---|---|
| Hour of day and day of week | Calendar inputs. Capture commuting schedules and weekends. | Known before the hour starts. Use the local clock. |
| Seasonal position | Calendar input. Start with cyclical month encoding so Q4 can be encoded even when those months are absent from training. | Known before the hour starts. Q4 still tests seasonal extrapolation. |
| NOAA LCD temperature and precipitation | Weather inputs from past hours. Start with the report assigned to `t − 2 hours`, and retain the observation timestamp for audit where available. | Verify the report's observation interval ends before `t` and document the assumed reporting delay. The historical archive may not preserve actual publication times. Describe any unverified timing assumption in the notebook. |
| `hourly_rides` | Prediction target | Known once the target hour has elapsed. |
| Same-hour weather and `is_rainy` | Retrospective error grouping only | Target-hour conditions are known after the cutoff. |
| `member_rides`, `casual_rides` and any same-hour count-derived fields | Exclude from the model feature list | These are components of, or are computed from, the target. |

Build weather lags on the complete UTC grid before filtering rows. Use an exact UTC key offset so gaps do not silently change the lag. Retain missing precipitation and temperature as missing, and exclude missing ride targets. Use the same eligible rows for all main scored comparisons and publish an inclusion audit by period. For a wet/dry error breakdown, report the count of scored hours with unknown same-hour rain separately. Review the feature allowlist and the timestamp cutoff in the notebook.

## 5. Data preparation and validation

### 5.1 Primary dataset

Read the existing 2024 hourly table and verify its provenance from the M2 ride aggregation and NOAA LCD merge. Check the key uniqueness, expected 8,784-hour grid, numeric units, timezone and two unknown ride counts during the repeated fall hour. Record the source file fingerprint and the row counts before and after creating lagged features.

### 5.2 Earlier-year dataset

**Source check.** The official [2023 Citi Bike archive](https://s3.amazonaws.com/tripdata/2023-citibike-tripdata.zip) is 1,602,415,356 bytes and contains separate monthly ZIPs, including September through December. The sampled October CSV contains the four ride fields required by the existing aggregator. A [NOAA LCD request for station 72505394728](https://www.ncei.noaa.gov/access/services/data/v1?dataset=local-climatological-data&stations=72505394728&startDate=2023-09-30&endDate=2024-01-01&dataTypes=HourlyPrecipitation,HourlyDryBulbTemperature,REPORT_TYPE&format=csv) included weather before the Q4 boundary. Applying the M2 LCD parsing and a two-hour UTC lag yielded both weather features for **2,204 of 2,209 elapsed Q4 hours** before checking ride targets.

**Completed backtest.** The [rebuild script](../src/build_2023_backtest.py) produced the [hourly table](../data/processed/hourly_bike_weather_2023_q4.csv) and [archive, DST and monthly coverage audit](../data/processed/backtest_2023_q4_audit.json). All 92 daily totals reconciled, including 410 eligible trip starts recovered from the January 2024 archive. The frozen weather forest scored 854.2 MAE versus 1,407.6 for the calendar baseline on 2,202 common hours. Mean signed error changed from −807.3 on the 2024 holdout to +133.7 on the earlier quarter.

1. Start with one 2023 month. Verify that the official NYC archives contain the input columns expected by `aggregate_trips`, inspect all ZIP members and confirm that NOAA's Central Park LCD fields and timestamps are compatible.
2. Parameterize the existing hourly path for the study year and date range. Derive daylight-saving transitions from `America/New_York` and write year-specific raw weather, processed data and audits. Use the same deduplication, positive-duration and start-time rules. Check adjacent archives when needed for rides whose local start dates fall outside the archive's month. Request enough preceding weather hours to populate the lag at the Q4 boundary.
3. Build the full October–December 2023 UTC grid. Verify 2,209 elapsed hours, a unique key and the 25-hour local day on November 5. If offset-naive ride timestamps leave the repeated hour ambiguous, keep both target counters missing and reconcile the combined rides through the audit. Check matches, source coverage, missingness, units and hourly-to-daily ride totals.
4. Hand over an audited `data/processed/hourly_bike_weather_2023_q4.csv` with the same modelling columns as the 2024 input. Record source coverage and exclusions by month. Keep the NOAA station and processing policy comparable between years.

2023 Q4 is a backtest of a model fitted on later data. Include it as evidence about transfer to a different year in the same season. The 2024 split supplies the forward-in-time result.

## 6. Splits, baseline and models

| Dataset role | Period in New York local time | Rule |
|---|---|---|
| Development | January–September 2024 | Use expanding-window cross-validation. Proposed validation blocks are Apr–May, Jun–Jul and Aug–Sep, with each training fold ending before its validation block. |
| Primary test | October–December 2024 | Score once after selecting model settings and features. M2 already examined 2024, so describe this as held out from M3 fitting and tuning. |
| External test | October–December 2023 | Score the same fitted models and baseline after data validation. Keep training and model selection inside the 2024 development window. |

Define fold boundaries by timestamp before dropping rows. Use a 24-hour gap before each cross-validation block to reduce immediate adjacency at the boundary. Fit encoders, scalers and any learned preprocessing inside each training fold. Record per-fold dates, sample sizes and scores. After tuning, refit the selected variants on January–September 2024 and freeze the evaluation protocol.

| Comparison | Implementation | What it answers |
|---|---|---|
| Calendar baseline | Mean ride starts for the same day-of-week × local hour in the fit data, with the overall fit mean as fallback | How far a weekly schedule gets on its own |
| Ridge regression | Encode calendar categories and scale continuous inputs in a pipeline. Try `alpha` values of 0.1, 1 and 10. Compare with the default setting. | Whether a regularized regression improves on the simple rule |
| Random forest regression | Fix the random seed and use a small grid over tree depth and minimum leaf size. Start with 200 trees and include the chosen reference configuration in the comparison. | Whether nonlinear splits and interactions improve predictions |
| Weather comparison | Fit calendar-only and calendar-plus-weather versions of one model family using the same dates, rows and validation procedure. Select the family and settings on training folds. | How much earlier observed weather adds beyond the calendar |

Tune using mean validation MAE. Clip negative count predictions to zero during both validation and testing. Show how the tried settings compare across folds and name the final settings. Choose the preferred model using validation performance, then report the held-out scores for both model families, the baseline and the selected weather comparison.

## 7. Evaluation and interpretation

- **Scores.** MAE is the primary metric, expressed as the average absolute error in ride starts per hour. Use RMSE to show sensitivity to large errors and report scores, compared row counts and improvement versus the baseline on a common set of hours. Keep 2024 and 2023 results in distinct panels or tables.
- **Errors.** Plot predicted versus actual rides with an equality line for the preferred model. Compare MAE and mean signed error (prediction minus actual) by target-hour rain, weekday/weekend and a predefined local peak window. Include the group counts and inspect a few well-dated large errors. Interpret clustered storms and sparse groups cautiously.
- **Weather value.** Report the MAE change for the paired calendar-only and weather models. Use suitable model evidence to explain the result, such as standardized continuous Ridge coefficients or grouped feature importance calculated with a documented evaluation method. Check whether rain and temperature add information beyond recurring time patterns, then connect those findings to M2's same-hour associations.
- **Limits.** Explain how the chosen station, past weather measurements, seasonal extrapolation and differences in the Citi Bike system across years could affect performance. Treat subgroup errors and feature contributions as predictive evidence. Claims about what causes a ride require a different design.

## 8. Required marimo notebook order

| Heading | Expected output |
|---|---|
| Title and group | Working title and both members' names and uniqnames |
| Response to feedback | Short responses to both points in §3, reflecting the completed work |
| The prediction task | Target, cutoff, allowed features, leakage checks, data provenance, split and baseline definition. Link to the measured baseline score in Evaluation. |
| Models | Two fitted model families, training-only fold scores, settings and how much tuning changed performance |
| Evaluation | Held-out baseline and model scores, predicted-versus-actual plot, error groups and sample counts |
| Answer | Numeric answer about prediction and the added value of weather, feature evidence, comparison with M2 and limits |
| Summary of findings | About 200 words in plain English for the presentation audience, covering target, baseline comparison, what drove predictions and the main limitation |
| Decision log | Three complete, evidence-based modelling decisions |

The notebook should load its aggregate inputs and execute the feature preparation, training and evaluation. Document how the aggregate inputs were generated.

## 9. Decision log

Each entry has four separate paragraphs headed **Decision**, **Alternative**, **Evidence** and **Consequence**. Use outputs from notebook cells for evidence and run at least one genuine alternative. [Decision log instructions](https://raw.githubusercontent.com/cteplovs/si618-fa2026-student/main/project/decision-log.md)

| Planned entry | Alternative to evaluate | Evidence to capture |
|---|---|---|
| Time-ordered validation | Shuffled validation confined to the development window | Compare validation scores if the alternative is run, and show fold dates and any split-boundary effects. |
| Adding earlier weather observations | Calendar features alone in the same model family | Paired MAE difference on the same rows, with subgroup counts where useful. |
| Regularization or forest complexity | The default or a simpler valid setting | Training-window validation scores across settings and the practical size of the difference. |

Choose the three entries after reviewing the evidence. Derive quoted figures from the live model outputs. Keep any shuffled validation out of model selection and the main evaluation protocol.

## 10. Execution and handoff

| Window | Workstream A — data | Workstream B — modelling and notebook |
|---|---|---|
| December 1, parallel start | Run the 2023 one-month check, parameterize and validate the full slice if feasible. | Build the 2024 model table, chronological folds and baseline. Fit Ridge and forest and run the weather comparison. |
| December 1, integration | Hand over the 2023 file, input manifest, coverage and DST/merge audit. Flag any unresolved boundary issue. | Freeze the model settings. Complete the 2024 evaluation, then score the audited 2023 slice when ready. |
| December 2, before class | Cross-check the data claims and filenames against the audit. | Finish the interpretation and decision log, run the notebook end to end, and inspect the exported HTML. |

Both workstreams can start immediately. The 2024 notebook is the submission path if 2023 data cannot be obtained or validated before the final export review. Record the 2023 status in **Response to feedback** and **Answer**. One member submits the two files for the group.

## 11. Dependencies and export

Use the existing Python and marimo setup and add `scikit-learn` to `requirements.txt` and the M3 notebook's inline script dependencies. Record the tested environment. Follow the M1/M2 pattern for portability by embedding the compact, permitted hourly analysis inputs in the notebook, with documented provenance and a checksum. Verify execution from a clean directory containing only the notebook so the submitted pair can be checked without downloading the raw archives.

Verified with Python 3.13.5, marimo 0.25.2, NumPy 2.5.5, pandas 2.3.3, scikit-learn 1.9.1 and Matplotlib 3.11.2. A clean-directory export ran all 32 cells. The export contains all eight main headings, the two test results, 12 tables, and the predicted-versus-actual plot.

To reproduce the export, run from the project root.

```bash
uvx marimo export html --sandbox SI618_M3_Group_11.py -o SI618_M3_Group_11.html
```

Open the exported HTML. Check the input summary, baseline and model scores, plot, error breakdown, result prose and Decision log. Submit `SI618_M3_Group_11.py` and `SI618_M3_Group_11.html` under **Project Milestone 3** before the deadline.

## 12. Submission checklist and grading alignment

- [ ] **Response to feedback (10).** Address the small rainy subset and the earlier-year test.
- [ ] **The prediction task (40).** Explain the unit, cutoff, target, features, leakage audit, chronological split and baseline.
- [ ] **Models (40).** Fit Ridge and random forest, tune on training folds only, and record the selected settings and their impact.
- [ ] **Evaluation (40).** Score all models and baseline on common held-out rows, justify MAE, show the plot and examine errors.
- [ ] **Answer (40).** Quantify performance and the contribution of prior weather, compare with M2 and describe the key limits.
- [x] **Summary of findings (10).** Write an approximately 200-word summary for the class with the comparison and the main limitation.
- [x] **Decision log (20).** Include three entries with four parts each and at least one consequence measured by running its alternative.
- [ ] Confirm the title, group details, required heading order, clean notebook execution and visual HTML check. Submit the two named files by **December 2 at 3:30 p.m. Eastern time**.

## 13. References

- [SI 618 M3 brief and rubric](https://raw.githubusercontent.com/cteplovs/si618-fa2026-student/main/project/milestone-3.md)
- [SI 618 Decision log](https://raw.githubusercontent.com/cteplovs/si618-fa2026-student/main/project/decision-log.md)
- [Group 11 M2 development plan](M2_DEVELOPMENT_PLAN.md) and the November 28 M2 Canvas feedback shared by the group
- [Citi Bike System Data](https://citibikenyc.com/system-data)
- [NOAA Local Climatological Data](https://www.ncei.noaa.gov/products/land-based-station/local-climatological-data)
