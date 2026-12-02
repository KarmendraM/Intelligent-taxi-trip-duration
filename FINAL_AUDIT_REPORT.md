# Final Archive Audit — Intelligent Taxi Trip Duration Prediction

**Audit date:** 2 December 2026  
**Scope:** University Predictive Analytics Units 1–5 and the five CA presentation rubrics.  
**Source inspected:** the latest `intelligent-taxi-trip-duration(1).rar` supplied for review.

## Executive verdict

The project is **presentation-ready in content and local demonstration evidence**, with one remaining reproducibility check before it can be described as completely clean: the latest packaged Unit 4–5 run was executed with Python 3.12.10, while the declared Conda environment and notebook kernel use Python 3.11 (notebook metadata: 3.11.18). The current saved model and preprocessor reload correctly, and their predictions reproduce `artifacts/metrics.json` exactly using scikit-learn 1.8.0. Run the provided `conda run -n taxi-ml` verification/pipeline command once to make the complete training run use the declared environment.

The new Unit 1–5 work is still uncommitted and unpushed. The original Git history and Unit 2 merged PR are intact; final Git synchronization remains the user's action.

## Verification performed against this archive

- RAR extracted and project tree inspected, including `.git`, source, notebook, tests, artifacts, logs, documentation and both presentation exports.
- `python -m compileall -q src tests`: passed.
- `pytest -q`: **5 passed**.
- Notebook inspected cell by cell: 15 total cells, 13 code cells, saved execution counts 1–13, no saved error outputs. A separate fresh-kernel execution in the audit runtime completed all 13 code cells without errors or warnings.
- Saved `preprocessor.pkl` and `model.pkl` reloaded successfully.
- All 10,000 held-out rows were passed through the reloaded preprocessor/model. Recomputed MAE, RMSE, R² and RMSLE matched `artifacts/metrics.json` exactly (absolute difference 0 for all four metrics).
- Presentation PDF rendered to eight pages and all eight slides were visually inspected. Slide 7 was corrected to match the latest packaged metrics.
- Source data is present in the full archive and excluded from Git by `.gitignore`.

## Current authoritative Unit 5 results

The following values are from `artifacts/metrics.json` and match `logs/20261202_015010.log`:

| Measure | Result |
|---|---:|
| Selected model | HistGradientBoosting |
| Best CV MAE after tuning | 295.34 seconds |
| Best CV RMSE after tuning | 2,974.46 seconds |
| Held-out test MAE | 346.68 seconds |
| Held-out test RMSE | 3,696.37 seconds |
| Held-out test R² | 0.02136 |
| Held-out test RMSLE | 0.41211 |
| Folds | 5 |
| Training/test observations | 40,000 / 10,000 |

Selection criterion: lowest mean cross-validation MAE. RMSE is retained as a secondary, tail-sensitive metric. Do not describe the model as highly accurate; the low R² and large RMSE are important limitations and are explained in the presentation/viva guide.

## Five CA rubric components

| Teacher rubric | Evidence in this project | Readiness |
|---|---|---|
| Completion through Unit 5 | EDA notebook, ingestion/transformation modules, three regression candidates, 5-fold CV, GridSearchCV, saved preprocessor/model and metrics | Ready, subject to single-environment check |
| Live status | Local training command, timestamped final run log, generated artifacts, PowerShell runner | Local demo ready; not a public website |
| Presentation with viva | Eight-slide PPTX/PDF and 22 viva questions | Ready |
| Demonstration/walkthrough | `DEMO_WALKTHROUGH.md`, runnable pipeline and saved artifacts | Ready |
| Innovation | Haversine distance, bearing, cyclical time, weekend and rush-hour feature engineering | Ready; presented as applied domain feature engineering, not a new algorithm |

Unit 6 Flask prediction/deployment is intentionally not implemented because the requested academic scope ends at Unit 5.

## Remaining actions outside this archive audit

1. On Windows, verify the named environment with `conda run -n taxi-ml python --version` and `sys.executable`.
2. Run compilation, tests and the pipeline through `conda run -n taxi-ml`; if metrics change, regenerate the documented results and slide 7 from the new `artifacts/metrics.json`.
3. Review `git status` and staged files, create `feature/complete-units-1-to-5`, commit, push, open a PR and merge. Do not force-push or reset the original history.
4. Capture local screenshots for the notebook, pipeline completion, model comparison, metrics and artifact folder.

This audit does not claim that a GitHub push/PR has happened or that a public web deployment exists.
