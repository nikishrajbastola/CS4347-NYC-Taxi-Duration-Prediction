# Predicting NYC Yellow Taxi Trip Duration

**Time-aware machine learning on 89.9 million NYC taxi records (2024–2025)**

*CS 4347 · Texas State University · Fall 2026 · Instructor: Dr. Jelena Tešić*

**Authors:** Nikish Bastola · Dhiraj Karki · Nojan Devkota

> **Research question.** How accurately can we estimate a yellow taxi trip's duration **at pickup**, using pickup time and geographic information, without letting future trips or post-trip variables enter model fitting?

## Findings at a glance

| Research result | Value | Evaluation setting |
|:---|---:|:---|
| Cleaned study population | **88,455,411 trips** | Jan 2024–Dec 2025 |
| Selected Random Forest validation MAE | **7.715 min** | Sep–Oct 2025, 8,478,809 trips |
| **Locked Random Forest test MAE** | **7.953 min** | **Nov–Dec 2025, 8,281,855 trips** |
| Test trips predicted within ±5 min | **44.40%** | Same locked test |
| Historical route feature: tree MAE reduction | **37.3%** | **Separate** May–Aug 2025 development experiment |

**Main conclusion:** A compact Random Forest improved validation MAE over both a constant-median benchmark and a tuned Decision Tree. In a separate forward-time experiment, a leakage-aware historical origin–destination duration feature substantially reduced Decision Tree errors. **The route-feature improvement is not a held-out test result.**

---

## 1. Results: three comparisons worth seeing

### A. Baselines versus selected Random Forest

![Bar chart comparing validation MAE of median baseline 9.795 minutes, Decision Tree 8.005 minutes, and Random Forest 7.715 minutes](figures/validation_mae.svg)

*Figure 1. Lower is better. Each model was scored on the same 8,478,809 eligible trips from September–October 2025.*

| Model | MAE ↓ (min) | RMSE ↓ (min) | Within ±5 min ↑ |
|---|---:|---:|---:|
| Constant median | 9.795 | 15.292 | 40.64% |
| Tuned Decision Tree | 8.005 | 11.823 | 43.42% |
| **Selected Random Forest** | **7.715** | **11.497** | **45.52%** |

The selected Random Forest reduced validation MAE by approximately **21.2%** relative to the constant median and **3.6%** relative to the tuned tree. See the [source metrics](results/validation_model_comparison.csv) and [modeling notebooks](notebooks/).

### B. Final evaluation on previously held-out months

![Bar chart showing selected Random Forest locked test MAE of 7.953 minutes](figures/final_test_mae.svg)

*Figure 2. The selected model was frozen before evaluating the November–December 2025 holdout.*

| Final model | Test rows | MAE (min) | RMSE (min) | Within ±5 min |
|---|---:|---:|---:|---:|
| RF_C_compact | 8,281,855 | **7.953** | **11.936** | **44.40%** |

The test MAE exceeded the September–October validation MAE by **0.238 minute**, consistent with some period-to-period performance variation. The test period covers only two months, so this is **not** evidence of accuracy in every season.

**Audit trail:** [Final test output](results/final_model/final_test_metrics.csv) · [Frozen selection record](results/final_model/frozen_model_selection.json) · [Test notebook](notebooks/06_Final_Model_And_Test.ipynb).

### C. Follow-up feature experiment: past-only route history

![Bar chart showing historical route-duration feature improves tree MAE from 7.403 to 4.641 minutes](figures/route_history_mae.svg)

*Figure 3. Paired May–August 2025 forward folds, with 16,006,278 scored trips in each condition.*

| Decision Tree specification | Forward-fold weighted MAE |
|---|---:|
| Original features | 7.403 min |
| + Past-only route-duration median | **4.641 min** |
| **Relative MAE reduction** | **37.3%** |

The added feature is the historical median duration for a **pickup-zone → destination-zone** pair, falling back to a pickup-zone median and then a global median when history is sparse. Training-row values use **earlier labeled months only**; scoring mappings use only history available before each scored fold.

**Interpretation boundary:** This compares two trees on identical *development* folds. We did **not** claim that the enhanced tree achieved 4.641-minute MAE on the November–December holdout or that it beat the final RF on an identical held-out test. See [experiment metrics](results/route_feature_summary.csv) and [Notebook 08](notebooks/08_Route_History_Experiment.ipynb).

---

## 2. Study design and leakage controls

| Stage | Period | Eligible records | Purpose |
|---|---|---:|---|
| Source data | Jan 2024–Dec 2025 | **89,892,322 raw** | Original TLC monthly Parquet files |
| After preprocessing | Jan 2024–Dec 2025 | **88,455,411 cleaned** | Data integrity and eligible durations |
| Development training | Jan 2024–Aug 2025 | 71,689,412 | Earlier observations for model development |
| Model comparison | Sep–Oct 2025 | 8,478,809 | Select model before test |
| **Locked holdout** | **Nov–Dec 2025** | **8,281,855** | Final one-time evaluation |

**Chronological validation:** Model selection additionally used four expanding forward folds with scored months **May, June, July, and August 2025**. Fold preprocessing was refit without accessing future scoring rows or labels. Boundary records whose drop-off labels were not available at a cutoff were purged.

**Computational design:** Model fitting used a month-balanced sample of **400,000 rows**; the final refit used **440,000**. Validation and test metrics used the **entire eligible** period, not the balanced fitting sample. The final refit eligibility pool differs from the simple training-plus-validation sum by **1,433** previously label-purged trips that became available before the later cutoff.

**Available at pickup:** Pickup hour, weekday, month and pickup/destination zone identifiers. The compact RF used **five predictors**, 80 trees, maximum depth 24, minimum leaf 50, and `max_features=0.7`. **Excluded:** drop-off time, recorded completed-trip distance, fare, tip, payment and other post-trip variables. See the [saved model specification](results/rf_selected_config.json).

**Cleaning scope:** Invalid timestamps and zones, duplicates, problematic local clock changes, and durations outside **(0, 120] minutes** were excluded. Accuracy results describe this cleaned population, not all raw trips.

---

## 3. Error analysis and what remains hard

Grouped validation diagnostics in [Notebook 07](notebooks/07_Grouped_Error_Analysis.ipynb) examined pickup hour, month, pickup zone, destination zone and zone-pair routes. Across the **15 busiest pickup zones**, Random Forest MAE ranged approximately **5.43–11.65 minutes**, revealing meaningful differences in difficulty across locations.

**Key limits and threats to validity:**

- **Destination-known assumption:** `DOLocationID` is treated as a stated destination known at pickup; the TLC records cannot establish when the passenger communicated it.
- **Selection by target duration:** Filtering rides outside (0, 120] minutes means scores do not describe every taxi trip. In the two final evaluation periods, duration filtering removed approximately **1.54%** and **1.52%** of raw trips, respectively.
- **Incomplete predictors:** Traffic, weather, incidents and within-zone road paths were not directly observed.
- **Restricted test horizon:** November–December 2025 does not establish year-round generalization.
- **Further research:** Reevaluate route-history features on a *new future* untouched test period, and compare them against the Random Forest on matched folds.

---

## 4. Inspect the analysis in one click

| Analysis | Evidence |
|---|---|
| Source inventory and EDA | [01 · Exploration](notebooks/01_Exploratory_Data_Analysis.ipynb) |
| Data quality and exclusion audit | [02 · Cleaning](notebooks/02_Data_Cleaning.ipynb) |
| Chronological splits and purging | [03 · Splits](notebooks/03_Chronological_Splits.ipynb) |
| Median and Decision Tree baselines | [04 · Baselines](notebooks/04_Baseline_Models_Nikish.ipynb) |
| RF search and full/compact ablation | [05 · Random Forest](notebooks/05_Random_Forest_Feature_Selection.ipynb) |
| Locked RF test and metrics | [06 · Final test](notebooks/06_Final_Model_And_Test.ipynb) |
| Grouped-error diagnostics | [07 · Error analysis](notebooks/07_Grouped_Error_Analysis.ipynb) |
| Historical origin–destination feature | [08 · Route feature](notebooks/08_Route_History_Experiment.ipynb) |

### Team contributions

| Contributor | Primary completed responsibilities |
|---|---|
| **Dhiraj Karki** | Data inventory, exploratory analysis, sequential cleaning audits, chronological splits (Notebooks 01–03) |
| **Nikish Bastola** | Median and tree baselines, final-model evaluation, grouped errors, route-history experiment, report integration (04, 06–08) |
| **Nojan Devkota** | Random Forest implementation and hyperparameter tuning; forward folds and full-versus-compact comparison (05) |

---

## 5. Reproduction and data access

**Data:** Official [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), monthly Yellow Taxi Parquet files from **January 2024 through December 2025**. The raw and processed full datasets are intentionally **not committed** because of their size.

1. Follow [DATASET_ACCESS.md](DATASET_ACCESS.md) or the [24-file download manifest](data_manifest/NYC_TLC_2024_2025_download_manifest.csv) to obtain the source records and taxi-zone lookup.
2. Use **Python 3.12** and install the pinned packages in [requirements.txt](requirements.txt).
3. From the repository's root directory, run the eight notebooks in order. The expected locations include `data/raw/`, `data/reference/`, and generated `data/cleaned/` and `data/splits/`. Substantial local memory, storage, and processing time may be needed.
4. Compare generated output with the tracked [validation](results/validation_model_comparison.csv), [test](results/final_model/final_test_metrics.csv), and [route-feature](results/route_feature_summary.csv) summaries.

**Available repository evidence:** executed notebooks, selected model/result files and three summary figures. The complete Canvas submission package contains the final report, presentation, and additional exported audits/plots; those attachments have not yet been uploaded to this repository.

### References

- NYC Taxi & Limousine Commission. [TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
- NYC TLC. [Yellow Taxi Trip Records Data Dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf).
- [scikit-learn documentation](https://scikit-learn.org/stable/).

*CS 4347 final project · Fall 2026. All reported comparisons are labeled by evaluation period to distinguish development results from held-out test results.*
