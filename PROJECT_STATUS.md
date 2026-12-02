# Project Status — Units 1 to 5

## Overall status

The archived project contained working Unit 1/2 foundations and an executed initial Unit 4/5 training run. This patched copy repairs and extends the project. The archived notebook metadata records the `taxi-ml` kernel as Python 3.11.18. The latest packaged training run (`logs/20261202_015010.log`) and `artifacts/metrics.json` record Python 3.12.10 with NumPy 2.3.5, Pandas 2.2.3 and scikit-learn 1.8.0. The declared Conda environment is Python 3.11. The saved preprocessor/model reload successfully and reproduce `metrics.json` exactly under scikit-learn 1.8.0 in the audit runtime; a final single-interpreter run through `conda run -n taxi-ml` remains the one local reproducibility check.

## Unit-by-unit compliance matrix

| Unit | Requirement | Status in this patched copy | Evidence / remaining local check |
|---|---|---|---|
| 1 | Project structure and separation of data/notebooks/source/artifacts | Complete | Folder structure exists; inspect the extracted archive. |
| 1 | Conda/requirements reproducibility | Implemented; Windows verification pending | `environment.yaml`, pinned `requirements.txt`; recreate `taxi-ml` locally. |
| 1 | README and `.gitignore` | Complete in patched copy | Updated docs and artifact-specific ignore rules. |
| 1 | Git initialization and version history | Original history preserved | Original merge commit `978f5cc` retained; new changes not yet committed. |
| 2 | Logging levels/file logging | Complete | Timestamped project-root `logs/` handler, terminal stream. |
| 2 | Custom exception with location | Complete and tested | `tests/test_exception.py`; manual tests in previous terminal log. |
| 2 | Component uses logging and exception handling | Complete | `data_ingestion.py`, `data_transformation.py`, `model_trainer.py`. |
| 2 | Feature branch merged via PR | Historical checkpoint complete | Existing merge commit `978f5cc`; new branch/PR still required for this repair commit. |
| 3 | Notebook-based experiment and imports | Complete and executed | `notebooks/01_eda.ipynb`, fresh-kernel run, all 15 cells executed. |
| 3 | EDA, missingness, duplicates, target and domain checks | Complete | Computed notebook outputs; no raw missing values or duplicate IDs/rows. |
| 3 | Visualizations and feature exploration | Complete | Duration, pickup hour/weekday, correlations, distance-duration charts. |
| 3 | Data Story with displayed calculations | Complete | Cell 12 computes full-data counts and correlations from a fixed 100k cleaned sample. |
| 3 | Baseline model comparison | Complete | Mean/median DummyRegressor and Linear Regression on same 30k sample/split. |
| 4 | CSV ingestion and schema validation | Complete and executed | `src/components/data_ingestion.py`. |
| 4 | Timestamp consistency and data-quality audit | Complete and executed | 0 timestamp-integrity failures; `artifacts/data_quality_report.json`. |
| 4 | 80/20 train/test split and no ID overlap | Complete and executed | 40,000 / 10,000 rows; explicit overlap assertion. |
| 4 | Feature engineering | Complete and executed | Haversine distance, bearing, cyclical time, weekend/rush-hour. |
| 4 | Numeric/categorical pipelines and ColumnTransformer | Complete and executed | `data_transformation.py`; transformed arrays 40,000 × 20 and 10,000 × 20. |
| 4 | Train fit only; test transform only | Complete and executed | `fit_transform` on train; `transform` on test. |
| 4 | Save transformation object | Complete and reload-tested | `artifacts/preprocessor.pkl`. |
| 5 | Multiple regression candidates | Complete and executed | LinearRegression, RandomForest, HistGradientBoosting. |
| 5 | Five-fold CV, MAE/RMSE/R² and timing | Complete and executed | `artifacts/model_comparison.csv`. |
| 5 | GridSearchCV fair comparison including base config | Complete and executed | `artifacts/grid_search_results.csv`, four HGB settings including initial config. |
| 5 | Best model and held-out evaluation | Complete and executed | HistGradientBoosting, full test metrics in `artifacts/metrics.json`. |
| 5 | Save model | Complete and reload-tested | `artifacts/model.pkl`; predictions produced after reload. |
| 5 | Honest tail analysis | Complete | `artifacts/test_tail_diagnostics.json`; subset metrics explicitly diagnostic only. |

## Verified raw-data profile

- Source rows/columns: 1,458,644 × 11.
- Missing values across raw columns: 0.
- Exact duplicate rows: 0.
- Duplicate IDs: 0.
- Rows with any coordinate outside broad NYC bounds: 38.
- Rows with duration over 24 hours: 4.
- Overlap between coordinate and duration flags: 0.
- Unique rows removed by these domain rules: 42.
- Timestamp parsing/ordering/duration-consistency failures: 0.
- Passenger counts outside 1–6: 65 (set missing, then imputed in the training-fitted numeric pipeline).

## Unit 3 baseline (30,000 sampled rows; 24,000 train / 6,000 test)

| Baseline | MAE (s) | RMSE (s) | R² |
|---|---:|---:|---:|
| Mean Dummy Regressor | 652.65 | 3,679.95 | -0.0003 |
| Median Dummy Regressor | 603.19 | 3,694.86 | -0.0084 |
| Linear Regression | 469.76 | 3,621.88 | 0.0311 |

## Unit 5 repaired result (50,000 sampled rows; 40,000 train / 10,000 test)

| Candidate | CV MAE (s) | MAE SD (s) | CV RMSE (s) | RMSE SD (s) | CV R² | CV wall time (s) |
|---|---:|---:|---:|---:|---:|---:|
| HistGradientBoosting | 299.66 | 28.21 | 2,975.48 | 382.32 | 0.0357 | 4.00 |
| Random Forest | 304.86 | 29.10 | 2,974.31 | 382.50 | 0.0365 | 61.63 |
| Linear Regression | 418.39 | 23.08 | 2,980.55 | 377.78 | 0.0320 | 0.07 |

Primary selection criterion: lowest mean CV MAE. HistGradientBoosting is selected; candidate RMSE values are practically indistinguishable relative to their roughly 382-second fold standard deviation. The tuned configuration is `max_iter=150`, `max_leaf_nodes=63`, `learning_rate=0.08`, `l2_regularization=0.1`. Linear Regression is fitted on original seconds; the tree candidates use `log1p` fitting and inverse-transform predictions to seconds.

Final held-out metrics from the latest packaged run (all 10,000 test rows): MAE 346.68 seconds; RMSE 3,696.37 seconds; R² 0.02136; RMSLE 0.41211. The corresponding software version metadata is recorded in `artifacts/metrics.json`.

Supplementary fixed-threshold diagnostic: 19 test trips exceed six hours and account for 99.33% of squared error. On the 9,981 remaining test trips only, RMSE is 303.19 seconds and R² 0.79168. This is not the headline score and did not influence threshold/model selection. The primary training/evaluation duration rule remains 24 hours.

## Tests and verification performed in this patched copy

- `python -m compileall -q src tests`: passed.
- `pytest -q`: 5 passed (including reloading model/preprocessor and predicting on held-out rows).
- Notebook `Restart and Run All` using a fresh Python kernel: all code cells executed without errors.
- Full Unit 4–5 pipeline: completed and saved all artifacts.
- Saved preprocessor and model reloaded; three held-out predictions were produced.

## Teacher CA rubric coverage

`CA_RUBRIC_READINESS.md` maps all five equally weighted components to actual project evidence. `presentation/` contains the 8-slide deck and PDF export; `PRESENTATION_VIVA_GUIDE.md` supports viva preparation; `DEMO_WALKTHROUGH.md` gives the local demonstration sequence. The project is runnable locally, not publicly deployed (Unit 6 is out of scope).

## Still required on the user's Windows machine

1. Confirm the existing `taxi-ml` environment with `conda env list`; the archive includes its creation plan and notebook kernel metadata at Python 3.11.18.
2. Run `conda run -n taxi-ml python --version` and print `sys.executable`. The packaged final training run currently records Python 3.12.10, so use the named environment for a consistent final re-run.
3. Run dependency installation, compilation and `pytest` through `conda run -n taxi-ml`.
4. Restart and run the notebook with the `taxi-ml` Jupyter kernel; save the notebook.
5. Run the Unit 4–5 pipeline through `conda run -n taxi-ml python -m src.pipeline.train_pipeline`. If the metrics change, update `README.md`, `PROJECT_STATUS.md` and slide 7 to match the newly generated `artifacts/metrics.json`.
6. Review Git changes, create the feature branch, push it, open a PR and merge after review. The new Units 1–5 work in this archive is not yet committed or pushed.
7. Present the deck and demonstrate the local pipeline and saved artifacts. Do not claim Unit 6 deployment.

Unit 6 is intentionally not implemented. There is no deployed public Flask app; the Unit 1–5 live demonstration is the local end-to-end pipeline and its generated artifacts.
