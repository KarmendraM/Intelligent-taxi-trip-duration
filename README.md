# Intelligent Taxi Trip Duration Prediction

**Course:** Predictive Analytics — Units 1–5  
**Problem type:** Supervised regression  
**Target:** `trip_duration` in seconds  
**Dataset:** NYC Taxi Trip Duration (Kaggle competition)

## 1. Objective

Estimate the duration of an NYC taxi journey using information available when the journey begins: pickup time, pickup and destination coordinates, passenger count, vendor and store-and-forward flag. The target is a continuous number of seconds, so this is a regression problem. The project reports MAE, RMSE and R², not classification accuracy or ROC-AUC.

## 2. Dataset

Place the original Kaggle `train.csv` at `data/raw/train.csv`. The raw CSV is approximately 200 MB and is intentionally excluded from Git. It is included in the full project archive supplied separately. The project does not create an unnecessary second copy such as `artifacts/raw.csv`; it saves the reproducible train/test splits required by the Unit 4 checkpoint.

Original schema (11 columns): `id`, `vendor_id`, `pickup_datetime`, `dropoff_datetime`, `passenger_count`, `pickup_longitude`, `pickup_latitude`, `dropoff_longitude`, `dropoff_latitude`, `store_and_fwd_flag`, `trip_duration`.

## 3. Environment setup

The intended reproducible environment is **Conda `taxi-ml`, Python 3.11**. Exact dependency versions are in `environment.yaml` and `requirements.txt`. From Windows PowerShell, at the project root:

```powershell
# Run once only if taxi-ml is not already listed by: conda env list
conda env create -f environment.yaml

# Use the named environment explicitly so system Python is not selected by mistake
conda run -n taxi-ml python --version
conda run -n taxi-ml python -c "import sys; print(sys.executable)"
conda run -n taxi-ml python -m pip install -r requirements.txt
```

Run the environment-creation command only if `taxi-ml` is not already listed by `conda env list`. The examples use `conda run` so the intended interpreter is explicit; do not install into Anaconda `base`. The notebook metadata records the `taxi-ml` kernel as Python 3.11.18. The latest packaged Unit 4–5 run is recorded in `logs/20261202_015010.log` and `artifacts/metrics.json`; it used Python 3.12.10 with NumPy 2.3.5, Pandas 2.2.3 and scikit-learn 1.8.0. These artifacts reload and reproduce the stored test metrics exactly under scikit-learn 1.8.0. The declared Conda environment is Python 3.11 with the same pinned core ML package versions. For a strictly single-interpreter reproduction, run the pipeline using `conda run -n taxi-ml` as shown in `RUN_BEFORE_SUBMISSION.md`; the packaged metrics remain tied to the recorded Python 3.12.10 run. Flask 3.1.3 is included to match the course tool list, but no Flask application is implemented in Units 1–5.

## 4. Project structure

```text
intelligent-taxi-trip-duration/
├── data/raw/train.csv
├── notebooks/01_eda.ipynb
├── src/
│   ├── constants.py
│   ├── logger.py
│   ├── exception.py
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── taxi_feature_engineering.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   └── pipeline/train_pipeline.py
├── tests/
├── artifacts/
├── presentation/
│   ├── Intelligent_Taxi_Trip_Duration_Units1-5.pptx
│   └── Intelligent_Taxi_Trip_Duration_Units1-5.pdf
├── logs/
├── environment.yaml
├── requirements.txt
├── PROJECT_STATUS.md
├── CA_RUBRIC_READINESS.md
├── DEMO_WALKTHROUGH.md
├── RUN_BEFORE_SUBMISSION.md
└── PRESENTATION_VIVA_GUIDE.md
```

## 5. Unit 1 — Introduction and environment setup

- Conda environment definition, exact dependency set, README, requirements file and `.gitignore`.
- Project folders separate raw data, notebooks, source code, tests, logs and generated artifacts.
- Existing Git history and the original Unit 2 merged feature-branch PR are preserved.

## 6. Unit 2 — Logging, exception handling and Git

- `src/logger.py` creates a timestamped file in the project-root `logs/` directory and streams progress to the terminal.
- `src/exception.py` wraps errors with the source file and line number.
- Ingestion uses both logging and `CustomException`.
- The archived Git history includes the `feature/logging-exception` branch and merged PR.
- Persistent tests are in `tests/`.

## 7. Unit 3 — Experiment tracking and pipeline structuring

`notebooks/01_eda.ipynb` has been executed top-to-bottom from a fresh kernel. It includes dataset loading, schema/statistics, missingness, duplicate checks, target distribution, coordinate/passenger/timestamp checks, visualizations, distance/time feature exploration and a Data Story calculated from the data (not typed-in output claims).

The baseline comparison uses the same deterministic 30,000-row sample and split for a mean DummyRegressor, median DummyRegressor and Linear Regression. Preparation-environment baseline results:

| Baseline | MAE (s) | RMSE (s) | R² |
|---|---:|---:|---:|
| Mean Dummy Regressor | 652.65 | 3,679.95 | -0.0003 |
| Median Dummy Regressor | 603.19 | 3,694.86 | -0.0084 |
| Linear Regression | 469.76 | 3,621.88 | 0.0311 |

These results are a notebook baseline; Unit 5 uses a separate 50,000-row sampled dataset and a separate training workflow.

## 8. Unit 4 — Data ingestion and transformation

`DataIngestion` checks required columns, duplicate rows/IDs, timestamp parsing and consistency, positive duration up to 24 hours, broad NYC coordinate bounds and passenger-count plausibility. It creates a deterministic 80/20 split with `random_state=42`, verifies train/test IDs do not overlap and saves the splits and data-quality report.

`TaxiFeatureEngineer` derives Haversine distance, initial bearing, cyclical hour/weekday/month features, weekend and rush-hour indicators. It explicitly excludes `id`, `dropoff_datetime` and `trip_duration` from prediction inputs.

`DataTransformation` applies separate numerical and categorical pipelines, combines them with `ColumnTransformer`, fits only on training data, transforms test data without refitting and saves `preprocessor.pkl`.

The final default run uses a deterministic sample of 50,000 cleaned observations: 40,000 training rows and 10,000 held-out test rows. The full raw CSV remains unchanged.

## 9. Unit 5 — Model training and hyperparameter tuning

The project compares Linear Regression, Random Forest Regressor and HistGradientBoosting Regressor with 5-fold cross-validation. Linear Regression is fitted on the original target scale; the two tree-based candidates use `log1p` target fitting and inverse-transform predictions back to seconds. All candidates are scored on the same folds and evaluated in original seconds. MAE is the primary selection criterion because it expresses a typical absolute error; RMSE remains a secondary metric that penalizes large errors more strongly. Candidate fold variability and training time are recorded.

The latest repaired run selected HistGradientBoosting using mean CV MAE and tuned it with a grid that includes the original 100-iteration/31-leaf baseline configuration. Results are in `artifacts/model_comparison.csv` and `artifacts/grid_search_results.csv`.

### Candidate comparison (preparation environment)

| Candidate | Target transform | CV MAE (s) | MAE SD (s) | CV RMSE (s) | RMSE SD (s) | CV R² | CV wall time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting | log1p | 299.66 | 28.21 | 2,975.48 | 382.32 | 0.0357 | 4.00 |
| Random Forest | log1p | 304.86 | 29.10 | 2,974.31 | 382.50 | 0.0365 | 61.63 |
| Linear Regression | none | 418.39 | 23.08 | 2,980.55 | 377.78 | 0.0320 | 0.07 |

The candidate RMSE means are within about 6 seconds of one another, while fold-to-fold RMSE standard deviations are roughly 378–382 seconds. The meaningful selection distinction is the mean CV MAE and measured runtime; HistGradientBoosting was selected using the lowest mean CV MAE.

### Latest packaged Windows training run (authoritative metrics.json)

| Item | Result |
|---|---:|
| Candidate selected before tuning | HistGradientBoosting |
| Tuned parameters | `max_iter=150`, `max_leaf_nodes=63`, `learning_rate=0.08`, `l2_regularization=0.1` |
| Best CV MAE | 295.34 seconds |
| Best CV RMSE | 2,974.46 seconds |
| Held-out test MAE | 346.68 seconds |
| Held-out test RMSE | 3,696.37 seconds |
| Held-out test R² | 0.02136 |
| Held-out test RMSLE | 0.41211 |
| CV folds | 5 |
| Train/test rows | 40,000 / 10,000 |

**Interpretation:** the final model has a test MAE of about 5.8 minutes, but R² remains low and RMSE is very large because a small number of extreme-duration cases dominate squared error. Unit 3 dummy-baseline results were computed on a separate 30,000-row sample and are not a strict same-split comparison with this Unit 5 test result. The candidate RMSE means are nearly tied relative to their approximately 378–382-second fold-to-fold standard deviations. HistGradientBoosting was therefore selected by the explicitly declared CV-MAE criterion, not because its RMSE advantage was decisive.

GridSearchCV's best configuration reduces HistGradientBoosting CV MAE from 299.66 to 295.34 seconds compared with the included starting configuration (about 4.32 seconds). Its RMSE change is small relative to fold variability; do not describe it as a dramatic improvement.

### Supplementary six-hour tail diagnostic

The primary cleaning rule remains 24 hours. On the untouched held-out test set, 19 trips exceed six hours. These 19 cases account for approximately 99.33% of the test-set sum of squared errors. For diagnosis only, the 9,981 trips at or below six hours have RMSE 303.19 seconds and R² 0.79168. These subset scores are **not** the reported headline test metrics and were not used to select the duration threshold or tune the model. The full 10,000-row test scores above remain primary.

## 10. Generated artifacts

A successful run creates:

```text
artifacts/
├── train.csv
├── test.csv
├── preprocessor.pkl
├── model.pkl
├── model_comparison.csv
├── grid_search_results.csv
├── metrics.json
├── data_quality_report.json
└── test_tail_diagnostics.json
```

`metrics_before_repair.json` and `model_comparison_before_repair.csv` preserve the earlier model results for traceability. The current model and preprocessor are saved using the scikit-learn version listed in `metrics.json`; loading joblib/pickle artifacts with a different scikit-learn version is not guaranteed to be compatible.

## 11. Run and verify

Use the named environment explicitly so the separate system Python is not selected by mistake:

```powershell
conda run -n taxi-ml python -m compileall -q src tests
conda run -n taxi-ml python -m pytest -q
conda run -n taxi-ml jupyter notebook
# Open notebooks/01_eda.ipynb -> Kernel -> Restart Kernel and Run All
conda run -n taxi-ml python -m src.pipeline.train_pipeline
Get-ChildItem artifacts
Get-Content artifacts/metrics.json
```

Or run `./run_unit5_pipeline.ps1`, which performs compilation, tests, training and artifact checks through `taxi-ml`.

## 12. Git workflow

Review `git status` and `git diff` first. Use a feature branch and Pull Request, matching Unit 2:

```powershell
git switch -c feature/complete-units-1-to-5
# If this branch already exists, use: git switch feature/complete-units-1-to-5
git add -A
git status
git diff --cached --stat
git diff --cached --name-only
git commit -m "Complete taxi duration project through Unit 5"
git push -u origin feature/complete-units-1-to-5
```

Review the staged file list before committing. `.gitignore` excludes the raw source CSV, generated logs, caches and virtual environments, while allowing the submission artifacts and presentation. Then open a Pull Request into `main`, review the diff, and merge it. Do not force-push or delete the existing `.git` history.
