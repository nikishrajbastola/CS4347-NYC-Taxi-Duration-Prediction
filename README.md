# NYC Yellow Taxi Trip Duration Prediction
### Time-aware machine learning on 89.9 million trip records | January 2024–December 2025

**Texas State University · CS 4347 · Fall 2026**  
**Instructor:** Dr. Jelena Tešić  
**Project team:** Nikish Bastola · Dhiraj Karki · Nojan Devkota

> **Research question:** How well can we predict the duration of an NYC yellow taxi trip *at pickup*, using time and geographic features, while avoiding information leakage and evaluating generalization to later months?

**Project at a glance:** The analysis audits nearly **90 million trip records**, trains a constant-median baseline, a tuned Decision Tree and several Random Forest specifications, then evaluates the selected Random Forest on **8.28 million previously held-out trips**. A separate, leakage-aware geographic feature experiment examines whether prior trips along the same pickup–destination route improve predictions.

**A report-style research overview:** Complete methodology, dataset accounting, comparisons, visual evidence, diagnostic analysis, reproducibility, individual contributions, and references are provided below, with links to code and results.

**Start here:** [Key results](#executive-summary) · [Methods and leakage controls](#study-design-and-methods) · [Figures](#primary-results) · [What the findings mean](#interpretation-and-limitations) · [Reproduction](#reproducibility) · [Evidence map](#evidence-and-project-files)

---

## Executive summary

| Quantity | Verified outcome | Why it matters |
|---|---:|---|
| Raw TLC Yellow Taxi trip records | **89,892,322** | Covers 24 source months (2024–2025) |
| Cleaned, eligible records | **88,455,411** | Sequential quality filters retained 98.40% |
| Model-development training population | **71,689,412** | Earlier months, before Sep 2025 |
| Main validation population | **8,478,809** | Sep–Oct 2025; same records for model comparison |
| **Locked final test population** | **8,281,855** | **Nov–Dec 2025; kept out of model selection** |
| **Best validation model** | **Random Forest (7.715-min MAE)** | Better MAE than both study baselines |
| **Final held-out performance** | **7.953-min MAE; 11.936-min RMSE** | RF performance on future test months |
| Final test within ±5 minutes | **44.40%** | Practical prediction tolerance |
| Separate route-history experiment | **7.403 → 4.641-min MAE** | **37.3%** improvement in paired *development* folds |

**Principal findings**

1. On the same September–October validation period, Random Forest improved MAE from **9.795** minutes (constant median) and **8.005** minutes (tuned tree) to **7.715** minutes.
2. The **selected and frozen** compact Random Forest produced **7.953-minute MAE** on November–December 2025. Test error was slightly higher than validation error: the holdout did not simply reproduce the development score.
3. A separate experiment using **historical pickup–destination median duration with fallback statistics** reduced Decision Tree forward-fold MAE by **37.3%**. It was not deployed as the final test model; treating its **4.641-minute** development result as a held-out test score would be incorrect.

**Interpretive caution:** The work predicts durations for **cleaned trips lasting more than 0 and at most 120 minutes**, and assumes the recorded destination zone is known at pickup. Results are not a claim about all possible taxi journeys or all seasons.

---

## Primary results

### 1. Model comparison — same validation set

![Model MAE on September–October 2025 validation: median 9.795, Decision Tree 8.005, Random Forest 7.715 minutes](figures/validation_mae.svg)

*Figure 1. Validation-period MAE (minutes; lower is better), evaluated on all **8,478,809** eligible trips from September–October 2025.*

| Model | MAE ↓ | RMSE ↓ | Predictions within ±5 min ↑ |
|---|---:|---:|---:|
| Constant median | 9.795 min | 15.292 min | 40.64% |
| Tuned Decision Tree | 8.005 min | 11.823 min | 43.42% |
| **Selected Random Forest** | **7.715 min** | **11.497 min** | **45.52%** |

The selected Random Forest reduced mean absolute error by approximately **21.24% relative to the constant predictor** and **3.62% relative to the tuned Decision Tree**. These are **validation** comparisons, made before the final holdout was scored.

**Evidence:** [Validation model results CSV](results/validation_model_comparison.csv) · [Decision Tree notebook](notebooks/04_Baseline_Models_Nikish.ipynb) · [Random Forest notebook](notebooks/05_Random_Forest_Feature_Selection.ipynb).

### 2. Final locked model — future-period test

![Final held-out November–December 2025 Random Forest MAE: 7.953 minutes](figures/final_test_mae.svg)

*Figure 2. Frozen model evaluated on **8,281,855** held-out November–December 2025 trips.*

| Frozen specification | Final refit size | Test MAE ↓ | Test RMSE ↓ | Within ±5 min ↑ |
|---|---:|---:|---:|---:|
| **RF_C_compact** | 440,000 rows | **7.953 min** | **11.936 min** | **44.40%** |

The final test MAE was **0.238 minute** (about **3.1%**) higher than the same model's September–October validation MAE. This is a useful, observable generalization difference across time periods, not evidence of universally stable accuracy. The recorded final run took approximately **236.46 seconds** to refit and **45.85 seconds** to evaluate on its hardware; these timings are not portable benchmarks.

**Evidence:** [Held-out metrics CSV](results/final_model/final_test_metrics.csv) · [Pre-test frozen selection](results/final_model/frozen_model_selection.json) · [Final evaluation notebook](notebooks/06_Final_Model_And_Test.ipynb).

### Random Forest candidate selection across forward-time folds

![Random Forest tuning comparison: weighted May–August MAE for RF_A_full, RF_B_full and RF_C_compact](figures/rf_candidate_tuning.svg)

*Figure 3. Three pre-specified RF configurations evaluated over May–August 2025 expanding development folds. The full-versus-compact performance gap is effectively zero (0.000007 minute).*



### 3. Historical route statistics — a separate development experiment

![Decision Tree MAE on paired May–August 2025 forward folds decreases from 7.403 to 4.641 minutes using historical route duration](figures/route_history_mae.svg)

*Figure 3. Paired historical-feature experiment: **four May–August 2025 forward-time folds** and **16,006,278 scored trips** per model.*

| Decision Tree variant | Weighted MAE ↓ | Weighted RMSE ↓ |
|---|---:|---:|
| Original inputs | 7.403 min | 10.607 min |
| Original inputs + historical route median | **4.641 min** | **7.411 min** |
| Relative MAE reduction | **37.3%** | — |

The historical signal uses the median duration for the observed **(pickup zone, destination zone)** pair. Where that route has insufficient previous history, the feature falls back to the pickup-zone median, then the global historical median. For training samples, the historical feature uses **earlier labeled calendar months** rather than each trip's own target; scoring folds use only history available prior to their scoring period.

The gain appears across the individual fold comparisons:

| Scored month (2025) | Original tree MAE | Route-feature tree MAE |
|---|---:|---:|
| May | 7.544 | **4.771** |
| June | 7.375 | **4.598** |
| July | 7.303 | **4.582** |
| August | 7.363 | **4.591** |

> **Important separation:** These are paired **development-fold** results for the Decision Tree, **not** a November–December 2025 held-out test result. We did not test this enhanced tree against the selected Random Forest on identical September–October validation data, or replace the frozen final model with it. Thus **4.641 minutes must not be presented as the final test MAE**.

**Evidence:** [Saved experiment summary](results/route_feature_summary.csv) · [Route feature notebook](notebooks/08_Route_History_Experiment.ipynb).

---

### Fold-by-fold robustness of the historical route feature

![Side-by-side fold comparison for May, June, July and August 2025](figures/route_fold_comparison.svg)

*Figure 5. The historical route statistic improves Decision Tree MAE in every tested development fold. This figure does not represent a separate final held-out evaluation.*



## Study design and methods

### Target, problem framing and source

This is a **supervised regression** task. The response variable is the elapsed time between the recorded drop-off and pickup timestamps, expressed in **minutes**. The intended estimate is produced at pickup time, when the traveler may be deciding when to depart or planning an arrival.

The data come from the **NYC Taxi and Limousine Commission (TLC)** public Yellow Taxi Trip Record releases for **January 2024–December 2025**. Trip records include timestamps and zone identifiers alongside other journey information. Post-trip outcomes, such as total paid fare or measured trip distance, were **not supplied as predictors**.

**Source:** [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) · [TLC data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf).

### Preprocessing and population accounting

Notebook 02 implements sequential data-quality checks: timestamp integrity, problematic local clock changes, pickup-month membership, allowable trip duration, valid pickup and destination zone identifiers, and exact duplicates.

| Dataset accounting | Number of records |
|---|---:|
| Total raw records | 89,892,322 |
| Invalid/nonpositive duration removed | 557,205 |
| Duration above 120 minutes removed | 81,133 |
| Invalid pickup zone removed | 246,804 |
| Invalid destination zone removed | 525,289 |
| Unresolved local-clock issue removed | 25,841 |
| Out-of-month pickup removed | 634 |
| Exact duplicates removed | 5 |
| **Total sequential exclusions** | **1,436,911** |
| **Cleaned retained records** | **88,455,411** |

These are **sequential exclusion categories**: counts correspond to the filter at which a row was removed, not independent overlapping error flags. They must not be summed as if each problem were measured against the original dataset separately.

**Duration-based exclusion on evaluation months:**

| Evaluation period | Raw rows | Duration (≤0 or >120 min) excluded | Share of raw |
|---|---:|---:|---:|
| Sep–Oct 2025 | 8,679,714 | 133,383 | 1.54% |
| Nov–Dec 2025 | 8,486,450 | 128,864 | 1.52% |

These rates refer specifically to **duration filtering**, not all cleaning reasons. The duration filter uses the outcome itself, so the resulting evaluation population is restricted to eligible durations.

**Evidence:** [EDA notebook](notebooks/01_Exploratory_Data_Analysis.ipynb) · [Cleaning audit notebook](notebooks/02_Data_Cleaning.ipynb).

### Chronological evaluation at a glance

![Research evaluation timeline showing separate training, validation and held-out test periods](figures/temporal_evaluation_design.svg)

*Figure 6. All observed periods and the number of eligible trips in each partition. May–August forward folds were used inside development; November–December remained held out for final evaluation.*



### Data quality across all 24 source months

![Monthly raw versus cleaned TLC Yellow Taxi trips, January 2024–December 2025](figures/monthly_raw_clean_counts.svg)

*Figure. Official monthly TLC record counts before and after the study's sequential cleaning rules. Reproduced from [monthly cleaning counts](results/monthly_cleaning_counts.csv), not from a sampled dataset.*

The average retained share across the entire corpus was **98.40%** (88,455,411 of 89,892,322 records). Monthly variation is also documented in the [retention chart](figures/monthly_retention.svg). The study distinguished removal due to observed duration from other integrity and boundary checks; excluding long trips narrows the population to which reported accuracy applies.

### Chronological partitioning and label availability

To avoid estimating performance with future information in training, the project uses **chronological rather than random** splits.

| Partition | Calendar range | Eligible records | Purpose |
|---|---|---:|---|
| Development training | Jan 2024–Aug 2025 | 71,689,412 | Earlier training observations |
| Model-selection validation | Sep–Oct 2025 | 8,478,809 | Compare models and lock final selection |
| **Held-out final test** | **Nov–Dec 2025** | **8,281,855** | One final generalization estimate |
| Eligible final refit pool | Jan 2024–Oct 2025 | 80,169,654 | Training pool available at final cutoff |

**Why some totals differ:** An initial training boundary excluded **1,433** trips whose drop-off labels crossed September 1. Those observations were eligible before the later November 1 refit cutoff. Consequently:

`71,689,412 + 8,478,809 + 1,433 = 80,169,654`.

The September–October validation also applies additional label-availability or boundary purging (3,902 otherwise cleaned records). These cutoffs are documented instead of silently treating all trips near a boundary as immediately labeled.

Within development, four expanding forward folds score May, June, July and August 2025. Features derived from labels must respect the available history *at the time of each fold*. The final test remains outside the tuning workflow.

**Evidence:** [Chronological split notebook](notebooks/03_Chronological_Splits.ipynb).

### Data retention across source months

![Twenty-four-month data-cleaning retention percentages](figures/monthly_retention.svg)

*Figure 7. Retention after sequential quality filters, calculated separately for each month. The chart documents changing data quality rather than concealing it behind a corpus-wide average. [Cleaning notebook](notebooks/02_Data_Cleaning.ipynb).*



### Feature design

The core candidate inputs describe **when** and **where** the ride begins and where it is recorded as going:

| Input | Purpose | Availability assumption |
|---|---|---|
| Pickup hour | Time-of-day effects | Known at pickup |
| Pickup weekday | Weekly patterns | Known at pickup |
| Pickup month | Calendar and seasonal patterns | Known at pickup |
| Weekend indicator | Calendar abstraction in full candidate | Derivable at pickup |
| Season | Calendar abstraction in full candidate | Derivable at pickup |
| PULocationID | Origin taxi-zone category | Known at pickup |
| DOLocationID | Destination taxi-zone category | **Assumed known at pickup** |

Zone identifiers are **categorical**, not numeric distances. The Decision Tree pipeline used one-hot encoding for categories; Random Forest comparisons likewise treated categorical expansion inside the modeling pipeline.

**Not used as ordinary prediction features:** recorded completed-trip distance, drop-off timestamp, recorded fare, tips, payment or any variables that would only be known after the trip.

### Models and hyperparameter selection

**Constant median:** Predicts the training-sample median trip duration (**12.95 minutes**) for every eligible ride. The median is a natural absolute-error benchmark because it minimizes the sum of absolute deviations.

**Decision Tree:** A supervised partition-based regressor with hyperparameters chosen using weighted forward-fold MAE. Four depth/leaf configurations were compared; the selected baseline used `max_depth=16` and `min_samples_leaf=100` (weighted forward-fold MAE approximately **7.388 minutes**).

**Random Forest:** An ensemble of decision trees, tested with **three fixed candidate configurations** and a focused comparison between full (seven predictors) and compact (five predictors) representations:

| Candidate | Trees | Maximum depth | Minimum leaf | Predictor set | Weighted May–Aug MAE ↓ |
|---|---:|---:|---:|---|---:|
| RF_A_full | 60 | 18 | 20 | 7 features | 7.230882 |
| RF_B_full | 80 | 24 | 50 | 7 features | 7.123516 |
| **RF_C_compact** | **80** | **24** | **50** | **5 features** | **7.123509** |

RF_C_compact additionally used `max_features=0.7`; its retained features were pickup hour, weekday, month and both zone identifiers. The difference between RF_B_full and RF_C_compact is approximately **0.000007 minute**—effectively a **tie**, *not* a meaningful demonstration that five features are more accurate. The smaller feature specification was therefore selected without overstating the advantage.

The main September–October validation then compared the tuned tree and selected RF on the **same full evaluation partition**; the RF was frozen for the November–December final test.

**Study scope:** This is a focused full-versus-compact feature ablation. A broader multi-stage ablation grid envisioned earlier was not fully executed and is not reported as though it were.

**Evidence:** [Baseline notebook](notebooks/04_Baseline_Models_Nikish.ipynb) · [RF notebook](notebooks/05_Random_Forest_Feature_Selection.ipynb) · [Model config](results/rf_selected_config.json).

### Training scale and metrics

Model-fitting samples were deliberately smaller than the raw corpus to control computational cost:

- **Model development:** month-balanced training sample of **400,000** trips (up to 20,000 observations per year-month; seed 4347).
- **Final refit:** **440,000** eligible training records.
- **Validation and test:** **all eligible trips** in their respective periods, not 400,000-row samples.

The month-balanced fitting sample improves temporal coverage for training, but its month frequencies **do not represent actual passenger demand**.

The study reports three complementary accuracy measures:

| Metric | Definition | Interpretation |
|---|---|---|
| **MAE** | Mean absolute difference between predicted and observed minutes | Average absolute error, easy to interpret in minutes |
| **RMSE** | Square root of mean squared error | Penalizes larger mistakes more strongly |
| **Within ±5 minutes** | Share of predictions with absolute error at most five minutes | An operationally understandable tolerance measure |

The main selection criterion was **MAE**, with RMSE and within-five-minute accuracy used for complementary evaluation.

---

## Exploratory findings and grouped error analysis

### EDA before modeling

The exploratory analysis investigated trip counts, duration distribution, time-of-day patterns, seasonal distributions, missing values and schema variation.

- The training-period exploratory sample's trip durations were **right-skewed**: many short trips and a smaller long-duration tail.
- Its descriptive duration summary included a median of **12.75 minutes**, 95th percentile **41.82 minutes**, and 99th percentile **67.50 minutes**, prior to later eligibility restrictions.
- Pickup-hour median durations were generally higher in the afternoon than overnight in the exploratory sample.
- Seasonal duration distributions were visualized descriptively. Those figures should **not** be mistaken for four-season held-out model evaluations.
- Recorded trip distance was used diagnostically during exploration but excluded from pickup-time model predictors.

### Variation in error across the day

![Selected Random Forest validation MAE across the 24 pickup hours](figures/mae_by_pickup_hour.svg)

*Figure 8. Pickup-hour MAE from the full September–October validation evaluation. Errors are lower at several overnight hours and higher during some morning and afternoon periods. This is descriptive association, not a direct causal traffic analysis.*



### Observed training-period duration distribution and seasonality

The exploratory sample used **5,000 randomly selected source records per available training month**, collected before the main model development. The early exploratory notebook reports 79,155 positive-duration, known-zone records before the final 120-minute duration restriction. Its duration distribution was right-skewed.

![Quantiles of observed trip durations from the exploratory sample](figures/training_duration_quantiles.svg)

*Figure. Training-period descriptive quantiles: median **12.75 min**, 95th percentile **41.82 min**, 99th percentile **67.50 min**, and 99.9th percentile **111.75 min**. This depicts quantile landmarks, not a histogram or held-out test distribution.*

![Median trip duration by season in the training exploration sample](figures/training_seasonal_medians.svg)

*Figure. Exploratory seasonal medians range from winter (**12.10 min**) to fall (**13.68 min**). Sample counts and medians are available in [seasonal summary CSV](results/training_seasonal_duration_summary.csv). Seasonal boxplots in Notebook 01 show substantial overlap, so these descriptive differences alone cannot demonstrate a model-accuracy advantage.*

The full exploratory plots (duration histogram, median duration by pickup hour, four-season boxplot and distance-duration diagnostic) are recorded in [Notebook 01](notebooks/01_Exploratory_Data_Analysis.ipynb). Completed meter distance was explored diagnostically but not used as an input to the pickup-time prediction models.

### Error diagnostics of the selected Random Forest

Notebook 07 assessed validation errors by several subgroup definitions:

| Grouping | Saved groups |
|---|---:|
| Pickup hour | 24 |
| Pickup month | 2 |
| Pickup zone | 259 |
| Destination zone | 260 |
| Pickup–destination pair | 44,866 |

Across the **15 highest-volume pickup zones**, the selected Random Forest's validation MAE ranged from approximately **5.43 to 11.65 minutes** (zone **237** near the lower end and zone **132** near the upper end). Some morning and afternoon hours also had larger errors than overnight periods. These associations are **not causal evidence** that congestion alone produced the differences, since actual traffic conditions were not measured.

**Evidence:** [Grouped-error notebook](notebooks/07_Grouped_Error_Analysis.ipynb).

---

### Geographic heterogeneity in the selected model's errors

![Validation error for the fifteen busiest pickup zones](figures/mae_by_pickup_zone.svg)

*Figure. Random Forest MAE (minutes) by the **15 largest pickup-zone groups**, ranked by validation trip count. Each bar is supported by the [zone-group metrics CSV](results/validation_mae_by_pickup_zone_top15.csv). The contrast is substantial: zone **237 = 5.43 min MAE** (384,291 validation trips), compared with zone **132 = 11.65 min MAE** (358,590 trips).*

The grouped-error evaluation also measured all **24 pickup hours**, **two pickup months**, **259 pickup zones**, **260 destination zones** and **44,866 observed zone pairs**. [Hourly metrics](results/errors_by_pickup_hour.csv) and [Notebook 07](notebooks/07_Grouped_Error_Analysis.ipynb) provide the underlying measurements. These results establish subgroup differences, but do not identify congestion or geography as verified causal explanations.

## Interpretation and limitations

**What the results support**

- Calendar and categorical geography contain useful signal for trip-duration prediction, even without post-trip variables.
- A compact Random Forest outperforms the studied median and tree baselines on the full September–October validation set.
- A past-only historical route-duration statistic can substantially improve tree-based predictions on the tested development folds.
- Period-specific and zone-specific error analysis is necessary: a single global MAE obscures where models struggle.

**What these results do not establish**

1. **Unfiltered population accuracy:** Duration-based cleaning omits genuine trips that may exceed 120 minutes; conclusions are restricted to the reported eligible population.
2. **Fully verified pickup-time availability:** Destination zone is modeled as available at pickup, but the TLC dataset does not independently verify when that destination became known.
3. **Causal mechanism:** Higher rush-hour or route errors do not independently establish that traffic, weather or incidents caused them.
4. **Year-round held-out performance:** The final untouched test covers only **November–December 2025**. Seasonal model performance needs future-period evaluation.
5. **Route feature as the final model:** The 37.3% gain is a **separate May–August development experiment**. It cannot be substituted for the Random Forest's **7.953-minute final test MAE**.
6. **Statistical significance of the RF ablation:** A **0.000007-minute** fold difference does not support a meaningful superiority claim.

**Next research steps:** Compare route-history features and Random Forest on matched forward folds; test on *new* chronological months not used in this project; integrate permitted pre-trip road-distance estimates or traffic and weather covariates; inspect model calibration and fairness of performance across zones. These are **proposed extensions**, not completed experiments.

---

## Evidence and project files

All eight executed notebooks are linked in reading order. Each corresponds to a research phase; readers can navigate directly to the relevant experiment.

| Research question or deliverable | Primary evidence |
|---|---|
| What does the raw data look like? | [01 · Exploratory data analysis](notebooks/01_Exploratory_Data_Analysis.ipynb) |
| What was excluded and why? | [02 · Cleaning and auditing](notebooks/02_Data_Cleaning.ipynb) |
| How were future labels isolated? | [03 · Chronological splitting](notebooks/03_Chronological_Splits.ipynb) |
| How strong are the initial baselines? | [04 · Median and Decision Tree](notebooks/04_Baseline_Models_Nikish.ipynb) |
| How was the Random Forest selected? | [05 · Forest tuning and feature comparison](notebooks/05_Random_Forest_Feature_Selection.ipynb) |
| What happened on the final held-out months? | [06 · Frozen model evaluation](notebooks/06_Final_Model_And_Test.ipynb) |
| Where are errors concentrated? | [07 · Grouped error analysis](notebooks/07_Grouped_Error_Analysis.ipynb) |
| Does historical route context help? | [08 · Past-only geographic features](notebooks/08_Route_History_Experiment.ipynb) |

**Machine-readable results:** [Full validation comparisons](results/validation_model_comparison.csv) · [Final test metrics](results/final_model/final_test_metrics.csv) · [Frozen selection](results/final_model/frozen_model_selection.json) · [Route-feature metrics](results/route_feature_summary.csv) · [RF specification](results/rf_selected_config.json).

**Rendered research figures:** [Validation comparison](figures/validation_mae.svg) · [Locked test](figures/final_test_mae.svg) · [Random Forest tuning](figures/rf_candidate_tuning.svg) · [Route-history comparison](figures/route_history_mae.svg) · [Route experiment per fold](figures/route_fold_comparison.svg) · [Chronological evaluation](figures/temporal_evaluation_design.svg) · [Monthly data retention](figures/monthly_retention.svg) · [Raw vs cleaned monthly volume](figures/monthly_raw_clean_counts.svg) · [Training duration quantiles](figures/training_duration_quantiles.svg) · [Training seasonal medians](figures/training_seasonal_medians.svg) · [Hourly error analysis](figures/mae_by_pickup_hour.svg) · [Zone-level errors](figures/mae_by_pickup_zone.svg).

**Additional audit files:** [RF forward folds](results/rf_forward_folds.csv) · [Route-feature fold results](results/route_feature_folds.csv) · [Monthly cleaning counts](results/monthly_cleaning_counts.csv) · [Seasonal EDA](results/training_seasonal_duration_summary.csv) · [Errors by pickup hour](results/errors_by_pickup_hour.csv) · [Errors by pickup zone](results/validation_mae_by_pickup_zone_top15.csv).

The formal **final report PDF, presentation PowerPoint and additional exported charts/audits** are included in the team's separate Canvas submission package; **they have not yet been uploaded to this GitHub repository**. The README intentionally points only to repository files that are available here.

### Team responsibilities

| Researcher | Completed contribution |
|---|---|
| **Dhiraj Karki (zkx14)** | TLC acquisition and source inventory; EDA and charts; sequential cleaning, monthly auditing and chronological partitions (Notebooks 01–03) |
| **Nikish Bastola (pjd64)** | Median and Decision Tree baselines; final-model evaluation; grouped error and historical route-duration analyses; interpretation and report integration (Notebooks 04, 06–08) |
| **Nojan Devkota (fwk14)** | Random Forest implementation and hyperparameter tuning; forward-fold evaluation and full-versus-compact feature analysis (Notebook 05) |

---

## Reproducibility

### 1. Environment

- **Python:** 3.12
- **Packages:** [Pinned requirements](requirements.txt) — pandas, NumPy, PyArrow, matplotlib, scikit-learn and ipykernel.
- **Storage/compute:** The full raw and intermediate Parquet corpus is large. Reserve adequate storage, memory and execution time. Do not expect the source dataset to fit inside a GitHub repository.

### 2. Get the data

- [Official NYC TLC trip-record portal](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
- [Dataset access and download guide](DATASET_ACCESS.md).
- [24-month source manifest](data_manifest/NYC_TLC_2024_2025_download_manifest.csv).
- [Taxi zone lookup](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv).
- [TLC Yellow Taxi data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf).

The study uses **all 24 Yellow Taxi monthly Parquet files**, January 2024–December 2025. Full original and cleaned trip tables are **linked, not committed**, because of their size.

### 3. Run in chronological analysis order

From the repository root:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place downloads under `data/raw/` and the zone lookup under `data/reference/` as described in [DATASET_ACCESS.md](DATASET_ACCESS.md). Then run notebooks **01 through 08** in their numeric order, using the **repository root as the working directory**. Generated intermediate datasets are expected in locations including `data/cleaned/` and `data/splits/`.

**Reproduction caveat:** Raw input downloads and substantial intermediate partitions are not versioned here. Full-scale recomputation will require access to the archived TLC releases and sufficient machine resources; this repository provides the scripts/notebooks, selected machine-readable outputs and source manifest rather than a one-command packaged dataset.

### 4. Validate the numbers

Compare the new outputs to:

- [September–October comparison](results/validation_model_comparison.csv): **median 9.795; tree 8.005; RF 7.715 min MAE**.
- [Frozen November–December test](results/final_model/final_test_metrics.csv): **RF 7.953 min MAE**, **11.936 min RMSE**, **44.40% within ±5 min**.
- [May–August paired experiment](results/route_feature_summary.csv): **tree 7.403 → 4.641 min MAE**.

Do not use the final test partition for any new tuning or model changes; report new experiments on appropriately separated future data instead.

---

## References

1. New York City Taxi and Limousine Commission. [TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), Yellow Taxi monthly Parquet releases.
2. NYC TLC. [Yellow Taxi Trip Records Data Dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf).
3. NYC TLC. [Taxi Zone Lookup and documentation](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
4. Scikit-learn developers. [DecisionTreeRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html) and [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html).

---

**Research record:** Fall 2026 CS 4347 final project. The README distinguishes model selection, held-out evaluation and follow-up development experiments so that no result is represented as evidence from a test period on which it was not measured.
