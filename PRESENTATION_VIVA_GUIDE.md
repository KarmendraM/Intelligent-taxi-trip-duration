# Presentation and Viva Guide — Intelligent Taxi Trip Duration Prediction

## One-minute project explanation

“My project is Intelligent Taxi Trip Duration Prediction. It is a supervised regression problem using the NYC Taxi Trip Duration dataset, with `trip_duration` in seconds as the target. I explored the raw data in Jupyter, investigated missingness, duplicates, coordinate anomalies and timestamps, and built a baseline comparison. I then created a reusable Scikit-Learn preprocessing workflow with numerical and categorical pipelines combined using ColumnTransformer. I engineered Haversine distance, bearing and temporal features. Finally, I compared Linear Regression, Random Forest and HistGradientBoosting with five-fold cross-validation, tuned the leading candidate using GridSearchCV and evaluated it on a separate held-out test set. The selected model is HistGradientBoosting based on mean cross-validation MAE. I saved the preprocessor and model as reusable artifacts. The primary test MAE is 346.68 seconds; the high RMSE and low R² show that a small number of extreme trips remain challenging.”

## Suggested slide sequence

1. **Title and problem:** project title, objective, taxi-trip use case.
2. **Dataset:** source, 1,458,644 records, 11 columns, target and regression framing.
3. **EDA and data quality:** duration skew, pickup-hour patterns, coordinate and timestamp validation.
4. **Feature engineering:** Haversine distance, bearing, cyclical time, weekend and rush-hour features.
5. **Unit 4 pipeline:** ingestion, 80/20 split, train-only fit, numeric/categorical pipelines, ColumnTransformer.
6. **Unit 5 comparison:** CV metrics for three candidates, declared MAE selection criterion, fair GridSearchCV.
7. **Results and limitations:** full held-out test scores, six-hour tail diagnostic clearly labelled supplementary, limitations.
8. **Demonstration and innovation:** run command, artifacts, engineering contribution and next steps.

## Latest results to quote

### Unit 3 baseline (30,000-row sample)

| Model | MAE (s) | RMSE (s) | R² |
|---|---:|---:|---:|
| Mean Dummy Regressor | 652.65 | 3,679.95 | -0.0003 |
| Median Dummy Regressor | 603.19 | 3,694.86 | -0.0084 |
| Linear Regression | 469.76 | 3,621.88 | 0.0311 |

### Unit 5 (50,000-row sample; five-fold CV)

| Candidate | CV MAE (s) | MAE SD | CV RMSE (s) | RMSE SD |
|---|---:|---:|---:|---:|
| HistGradientBoosting | 299.66 | 28.21 | 2,975.48 | 382.32 |
| Random Forest | 304.86 | 29.10 | 2,974.31 | 382.50 |
| Linear Regression | 418.39 | 23.08 | 2,980.55 | 377.78 |

Linear Regression is fitted on the original seconds target; tree candidates use `log1p` fitting to reduce the influence of the skewed target during fitting. Their predictions are inverse-transformed so every metric is reported in seconds. Selected: HistGradientBoosting, tuned to 150 iterations and 63 leaf nodes (learning rate 0.08, L2 regularization 0.1). Primary held-out test: MAE 346.68 s, RMSE 3,696.37 s, R² 0.02136 and RMSLE 0.41211. These values match the current `artifacts/metrics.json`.

### How to explain the apparent metric conflict

Random Forest has a CV RMSE about 1.14 seconds lower than HistGradientBoosting, but both have approximately 382 seconds of fold-to-fold RMSE standard deviation. That tiny RMSE gap is not a persuasive winner. HistGradientBoosting has the lowest mean CV MAE (299.66 seconds vs 304.86 seconds for Random Forest) and ran much faster in the measured CV workflow. MAE was declared the primary criterion before selecting the model; RMSE is retained as a secondary measure of tail-sensitive error.

### Extreme-trip diagnostic

The primary dataset continues to use the 24-hour maximum. On the held-out test set, 19 trips exceed six hours and account for 99.33% of squared error. The remaining 9,981 test trips have a diagnostic-only RMSE of 303.19 seconds and R² of 0.79168. This is an explanation of the tail's influence, not a replacement test score, not a filtered final evaluation, and not a threshold chosen to optimize the test result.

## Innovation contribution

The project adds domain-specific feature engineering rather than claiming a new algorithm:

- Haversine great-circle distance between pickup and drop-off.
- Initial bearing represented as sine/cosine to avoid the 0°/360° discontinuity.
- Cyclical hour, weekday and month encodings.
- Weekend and weekday rush-hour indicators.
- A training-only preprocessing workflow that can be reused for future observations.

Haversine distance is straight-line distance, not actual road-network distance. The current dataset does not provide live traffic, road route or weather inputs. State this limitation clearly.

## Demonstration checklist

1. Open the project in VS Code.
2. Show `notebooks/01_eda.ipynb` with its executed EDA and baseline results.
3. In terminal, show `conda run -n taxi-ml python -m src.pipeline.train_pipeline` (or use the completed `logs/20261202_015010.log` and current artifacts if time is too short to retrain).
4. Open `artifacts/model_comparison.csv` and `artifacts/metrics.json`.
5. Show `artifacts/preprocessor.pkl`, `artifacts/model.pkl` and `artifacts/data_quality_report.json`.
6. Explain the prediction flow: raw features → feature engineering → preprocessing → model → duration in seconds.

Do not claim a deployed website. Unit 6 is not included; the live demonstration is the locally running pipeline and generated artifacts.

## Unit 1–2 foundational viva questions

**A. Why use a separate Conda environment?**  
It isolates this project's Python interpreter and libraries from other projects, so package changes do not unintentionally break unrelated work. `environment.yaml` describes the Conda environment and `requirements.txt` records the pip dependencies used by the project.

**B. What is the difference between `environment.yaml` and `requirements.txt`?**  
The Conda YAML defines the environment name, Python version, channels and Conda packages (plus pip dependencies). The requirements file lists Python packages and version constraints that pip installs.

**C. Why use logging instead of only `print()`?**  
Logging supports severity levels, timestamps, source information and persistent files. The project writes timestamped logs under `logs/` and also streams progress to the terminal.

**D. What are the logging levels?**  
`DEBUG` is detailed diagnostic information; `INFO` records normal progress; `WARNING` reports an unexpected condition that can be handled; `ERROR` records a failed operation; `CRITICAL` signals a severe failure that may prevent the program from continuing. The project uses `INFO` for pipeline progress and exception logging for failures.

**E. What does `CustomException` add?**  
It wraps the original exception and reports the source filename and line number, making failures easier to trace. It does not make an error disappear; it makes the error more informative.

**F. Why is `.gitignore` important?**  
It prevents generated or machine-specific files—such as the raw CSV, logs, Python caches and environments—from being committed accidentally. Reproducible source, notebook, documentation and selected artifacts can still be versioned.

**G. Why use a feature branch and Pull Request?**  
The branch isolates work-in-progress from `main`. A Pull Request provides a reviewable diff before the work is merged. The original Unit 2 `feature/logging-exception` branch and merged PR remain in the repository history.

**H. Why keep EDA in a notebook and production logic in `src/`?**  
A notebook is useful for interactive exploration and visual feedback. Reusable ingestion, feature engineering, transformation and training logic belongs in modular Python files so it can be tested and run consistently outside the notebook.

## Likely viva questions

**1. Is this classification or regression?**  
Regression, because `trip_duration` is a continuous numerical value measured in seconds.

**2. What is the target variable?**  
`trip_duration`. It is not included in the model input features.

**3. Why exclude `dropoff_datetime`?**  
It is only known after the journey ends. Using it to predict duration at pickup would leak future information.

**4. Why exclude `id`?**  
It is a unique identifier, not a meaningful operational predictor.

**5. What is Haversine distance?**  
A formula that estimates great-circle distance between two latitude/longitude points on a spherical Earth.

**6. Why encode hour and weekday cyclically?**  
Because time is circular: hour 23 is close to hour 0. Sine/cosine features preserve that closeness.

**7. Why separate numerical and categorical features?**  
Numbers can be imputed and scaled; categories need categorical imputation and one-hot encoding.

**8. What does ColumnTransformer do?**  
It applies different transformations to selected columns and combines the results into one feature matrix.

**9. Why fit preprocessing only on training data?**  
To prevent information from the held-out test data influencing imputation, scaling or encoding parameters.

**10. What is cross-validation?**  
The training set is divided into folds. The model is trained and validated across several partitions to estimate performance more robustly than one split.

**11. What is GridSearchCV?**  
A Scikit-Learn tool that evaluates specified hyperparameter combinations with cross-validation and refits the selected configuration.

**12. What is a hyperparameter?**  
A setting chosen before/during training, such as the number of boosting iterations or maximum leaf nodes.

**13. Why use MAE?**  
It gives average absolute prediction error in seconds and is less dominated by extreme residuals than RMSE.

**14. Why also report RMSE?**  
It penalizes large errors more heavily and exposes the influence of the extreme tail.

**15. What does R² mean?**  
It measures improvement over predicting the test-target mean, relative to the test target variance. It can be negative.

**16. Why is test RMSE so high?**  
A small number of very long-duration observations dominate squared error. The separate diagnostic quantifies this without replacing the primary full-test score.

**17. Why choose HistGradientBoosting when Random Forest has slightly lower RMSE?**  
The RMSE difference is about one second, tiny relative to roughly 382 seconds of fold variability. HistGradientBoosting has the lower CV MAE and a much shorter measured CV runtime. MAE was the declared primary selection criterion.

**18. Did GridSearchCV improve the model?**  
It reduced the best CV MAE from 299.66 to 295.34 seconds (about 4.32 seconds), while the RMSE change was marginal relative to fold variability. It is not a dramatic improvement.

**19. Why use a 50,000-row sample?**  
To make five-fold cross-validation and hyperparameter tuning practical on a student laptop. The raw dataset is preserved; the sample uses a fixed random seed.

**20. What is the innovation?**  
The domain-specific spatial and temporal feature engineering and a reusable end-to-end pipeline. It is an applied engineering contribution, not a claim of inventing a new ML algorithm.

**21. Is the project deployed?**  
No. Unit 6 covers the prediction web app and deployment. The current Unit 1–5 deliverable runs locally and produces saved model artifacts.

**22. What would you improve next?**  
Add road-network travel distance, live traffic, weather and pickup-area congestion features; evaluate geographic/time-based splits; investigate the extreme-duration tail and quantify generalization on a later time period.
