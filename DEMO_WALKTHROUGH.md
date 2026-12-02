# Live Demonstration / Project Walkthrough (3–5 minutes)

## Before the presentation

- Open the project folder in VS Code.
- In VS Code, select the `taxi-ml` interpreter from `environment.yaml`; for terminal commands use `conda run -n taxi-ml ...` to ensure the intended interpreter is used.
- Make sure `data/raw/train.csv` exists.
- If the training command has already been run successfully and you do not have time to retrain, use the saved artifacts and `logs/20261202_015010.log` as the evidence; this log matches the current `artifacts/metrics.json`. Do not repeatedly rerun a long training operation just to display the same output.

## Walkthrough sequence

### 1. Problem and dataset (30 seconds)

Show `README.md` and `notebooks/01_eda.ipynb`. Explain that `trip_duration` is a continuous target in seconds, so the project is a regression problem.

### 2. Data understanding (45 seconds)

Show the notebook data-quality output and charts. Mention the skewed target, zero raw missing values, zero duplicate rows/IDs, 38 coordinate-invalid rows, four trips over 24 hours and zero timestamp integrity failures.

### 3. Reusable pipeline (45 seconds)

Show `src/components/data_ingestion.py`, `taxi_feature_engineering.py` and `data_transformation.py`. Explain the 80/20 split, Haversine/time features, separate numerical/categorical processing and the train-only `fit_transform` versus test-only `transform` rule.

### 4. Model training (60 seconds)

Show `src/components/model_trainer.py`, `artifacts/model_comparison.csv` and `artifacts/grid_search_results.csv`. Explain the three regression candidates, five-fold CV, why MAE is the primary selection metric and why the RMSE difference between the two tree models is not decisive.

### 5. Results and artifacts (45 seconds)

Open `artifacts/metrics.json`, `artifacts/preprocessor.pkl`, `artifacts/model.pkl` and `artifacts/test_tail_diagnostics.json`. Quote the full held-out test metrics; describe the six-hour subset only as a supplementary diagnostic.

### 6. Innovation and limitations (30 seconds)

Explain Haversine distance, bearing, cyclical time, weekend and rush-hour features. State that distance is straight-line rather than road-network distance, and that live traffic/weather features are not present.

## Live status note

The Unit 1–5 project runs locally through the complete training workflow. It is not a deployed public web app. The Flask prediction app and deployment are Unit 6, intentionally outside this submission scope.
