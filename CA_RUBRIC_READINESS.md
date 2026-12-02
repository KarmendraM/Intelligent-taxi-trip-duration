# Final CA Rubric Readiness — Units 1 to 5

The teacher's message lists five equally weighted components. This project now includes evidence for each component, with an explicit distinction between the locally executable Unit 1–5 system and a public deployment (Unit 6).

| CA component | Evidence included in the project | What to show during CA |
|---|---|---|
| 1. Completion through Unit 5 | `notebooks/01_eda.ipynb`, `src/`, `tests/`, `artifacts/`, environment and requirements files, Unit 1–5 documentation | Notebook, ingestion/transformation source, model comparison, GridSearchCV results, preprocessor/model and final metrics. |
| 2. Live status of project | Executable `conda run -n taxi-ml python -m src.pipeline.train_pipeline`, `run_unit5_pipeline.ps1`, timestamped `logs/`, successful execution log and generated artifacts | Run the pipeline in VS Code terminal (or show the completed run log if time is constrained), then open `artifacts/metrics.json`. The project is locally runnable; it is not a public web service. |
| 3. Presentation with viva | `presentation/Intelligent_Taxi_Trip_Duration_Units1-5.pptx` and `PRESENTATION_VIVA_GUIDE.md` | Present the 8-slide deck and use the viva question bank to explain decisions, metrics and limitations. |
| 4. Demonstration / walkthrough | `RUN_BEFORE_SUBMISSION.md`, `run_unit5_pipeline.ps1`, source code and artifacts | Show the chain: raw CSV → cleaning and split → features → preprocessing → model comparison → tuning → saved model. |
| 5. Innovation | `src/components/taxi_feature_engineering.py` and Unit 3 Data Story | Explain Haversine distance, bearing, cyclical hour/weekday/month, weekend/rush-hour features and leakage-aware reusable preprocessing. This is applied domain feature engineering, not a claim of inventing a new algorithm. |

## Important boundary

The teacher's phrase “Live status of the project” does not by itself require a publicly deployed website. This is a Unit 1–5 submission. The course places the Flask prediction web app and deployment in Unit 6, which is intentionally not implemented here. Demonstrate the running local pipeline and its saved artifacts instead. Do not claim a live public URL.

## Local verification still required

The current archive has passed source compilation and all five tests. A fresh-kernel notebook execution completed all 13 code cells without errors or warnings. The saved preprocessor and model reload, and recalculated held-out predictions reproduce `artifacts/metrics.json` exactly. The Windows Conda creation output shows `taxi-ml` at `D:\Anaconda\anaconda3\envs\taxi-ml` with Python 3.11.18, and notebook metadata records that kernel. However, the latest packaged full training log records Python 3.12.10. Run the pipeline once through `conda run -n taxi-ml` to make the training artifacts reproducible under the declared environment; see `RUN_BEFORE_SUBMISSION.md`.
