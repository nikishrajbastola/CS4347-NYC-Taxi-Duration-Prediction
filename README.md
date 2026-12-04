# NYC Yellow Taxi Trip Duration Prediction

**CS 4347 · Fall 2026 · Texas State University**

This project predicts NYC yellow taxi trip duration at pickup, using temporal and geographic features from official TLC Yellow Taxi Trip Records (January 2024–December 2025).

**Team:** Nikish Bastola (baselines, evaluation, grouped errors, route-history experiment); Dhiraj Karki (EDA, cleaning, chronological data splits); Nojan Devkota (Random Forest, tuning, full-versus-compact feature comparison).

## Research summary

The study processed **89,892,322 raw trips**, retaining **88,455,411** after cleaning. Evaluation was chronological: development training (January 2024–August 2025), validation (September–October 2025), and a locked final test (November–December 2025). Training used month-balanced samples of 400,000 rows, and final refitting used 440,000; validation and test were evaluated on all eligible rows.

### September–October 2025 validation (8,478,809 trips)

| Model | MAE (min) | RMSE (min) | Within ±5 min |
|---|---:|---:|---:|
| Constant median | 9.795 | 15.292 | 40.64% |
| Tuned Decision Tree | 8.005 | 11.823 | 43.42% |
| Selected Random Forest | **7.715** | **11.497** | **45.52%** |

The Random Forest was selected using validation performance. Its separately locked November–December 2025 test evaluation (8,281,855 trips) achieved **7.953-minute MAE, 11.936-minute RMSE, and 44.40% within five minutes**.

A separate **May–August forward-fold development experiment** added past-only pickup–destination historical medians to a Decision Tree, reducing weighted MAE from **7.403 to 4.641 minutes (37.3%)** across 16,006,278 scored rows. This is *not* a new held-out test result and should not be directly compared to November–December test MAE.

## Key figures

### Model comparison on the validation period

![Bar chart of model validation MAE: median 9.795, Decision Tree 8.005, and Random Forest 7.715 minutes](figures/validation_mae.svg)

*All three models are compared on the same September–October 2025 validation partition (8,478,809 trips); lower is better.*

### Locked held-out test

![Random Forest final held-out test MAE: 7.953 minutes](figures/final_test_mae.svg)

*November–December 2025: 8,281,855 eligible test trips. The selected Random Forest also achieved 11.936-minute RMSE and 44.40% predictions within five minutes.*

### Historical route-duration feature (development experiment)

![Decision Tree MAE improves from 7.403 to 4.641 minutes with a past-only route-history feature](figures/route_history_mae.svg)

*Paired May–August 2025 forward folds (16,006,278 scored rows); MAE improved by 37.3%. This result is development-only and is not an additional held-out test score.*

## Notebooks

Run the eight notebooks in numerical order; all are available in the `notebooks/` directory:

1. `01_Exploratory_Data_Analysis.ipynb` — source inventory and EDA
2. `02_Data_Cleaning.ipynb` — sequential cleaning and audit
3. `03_Chronological_Splits.ipynb` — train/validation/test partitioning
4. `04_Baseline_Models_Nikish.ipynb` — median and Decision Tree baselines
5. `05_Random_Forest_Feature_Selection.ipynb` — RF tuning and ablation
6. `06_Final_Model_And_Test.ipynb` — locked model and test evaluation
7. `07_Grouped_Error_Analysis.ipynb` — error by hour, month, zone, route
8. `08_Route_History_Experiment.ipynb` — historical geographic feature experiment

## Data and setup

The raw TLC dataset is too large for this repository. See [DATASET_ACCESS.md](DATASET_ACCESS.md) for the official source, all 24 month download instructions, and limitations. Install packages from `requirements.txt` in Python 3.12. The notebooks expect the working directory to be the project root (not the `notebooks/` subdirectory) with `data/raw`, `data/reference`, and derived files in `data/cleaned` and `data/splits`.

Saved selected results are under `results/`. The final-test metrics and frozen pre-test model choice are under `results/final_model/`.

**Scope limitations:** The dataset is restricted to cleaned rides lasting (0, 120] minutes; the recorded destination zone is assumed known at pickup; performance may change in seasons outside the final test period.

Data source: [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page). Models: scikit-learn DecisionTreeRegressor and RandomForestRegressor.
