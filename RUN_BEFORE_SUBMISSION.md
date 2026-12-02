# Final verification checklist — Units 1 to 5

This checklist is for final Windows verification. The notebook metadata records the `taxi-ml` kernel as Python 3.11.18, while the latest packaged training log and metrics record Python 3.12.10. Use the named Conda environment explicitly for one consistent final run; do not rely on the unqualified `python` command until `sys.executable` is verified.

## 1. Protect your work

- Keep a backup of your current project folder.
- Extract this patched project into a fresh folder first, or merge its contents into the existing project.
- Preserve your original `.git` directory and `data/raw/train.csv`.
- Do not overwrite the original archive.

## 2. Recreate and verify the environment

```powershell
cd "D:\ML Projects\intelligent-taxi-trip-duration"
conda env list
```

Create the environment only if it is not already listed:

```powershell
conda env create -f environment.yaml
```

Use `conda run` for verification and project commands. This avoids accidentally invoking the separate system Python if PowerShell activation did not switch interpreters:

```powershell
conda run -n taxi-ml python --version
conda run -n taxi-ml python -c "import sys; print(sys.executable)"
conda run -n taxi-ml python -m pip install -r requirements.txt
conda run -n taxi-ml python -c "import numpy,pandas,sklearn,matplotlib,seaborn; print(numpy.__version__,pandas.__version__,sklearn.__version__,matplotlib.__version__,seaborn.__version__)"
```

Expected Python: 3.11.x and interpreter path under `D:\Anaconda\anaconda3\envs\taxi-ml\python.exe` (your exact Anaconda installation path may differ). Do not install project packages into `base`.

## 3. Run code quality and tests

```powershell
conda run -n taxi-ml python -m compileall -q src tests
conda run -n taxi-ml python -m pytest -q
```

Expected: 5 passing tests after the generated artifacts are present.

## 4. Re-run Unit 3 notebook

```powershell
conda run -n taxi-ml jupyter notebook
```

Open `notebooks/01_eda.ipynb`, select **Kernel → Restart Kernel and Run All**, wait for all cells, and save. Confirm the final baseline table contains mean dummy, median dummy and Linear Regression. Confirm the Data Story prints actual counts/correlations.

## 5. Re-run Units 4 and 5 pipeline

```powershell
conda run -n taxi-ml python -m src.pipeline.train_pipeline
```

Wait for `TRAINING FINISHED SUCCESSFULLY`. The default is a deterministic 50,000-row sample, 80/20 split and five-fold CV. Do not rerun repeatedly unless a code or environment issue needs correction.

Confirm these artifacts exist:

```powershell
Get-ChildItem artifacts
Get-Content artifacts/metrics.json
Get-Content artifacts/data_quality_report.json
Get-Content artifacts/test_tail_diagnostics.json
```

Expected files: `train.csv`, `test.csv`, `preprocessor.pkl`, `model.pkl`, `model_comparison.csv`, `grid_search_results.csv`, `metrics.json`, `data_quality_report.json` and `test_tail_diagnostics.json`.

The six-hour analysis is supplementary only. Do not replace the full test metrics with the subset metrics. Keep the primary 24-hour cleaning rule.

## 6. Capture evidence for CA

Capture screenshots of:

1. Notebook dataset shape and schema.
2. Data-quality and timestamp validation outputs.
3. EDA visualizations and Data Story.
4. Baseline comparison table.
5. Terminal showing all three candidate scores, GridSearchCV and successful completion.
6. Artifacts folder and `metrics.json`.
7. GitHub feature branch/PR after you successfully push and merge.

## 7. Git — use the Unit 2 branch workflow

Review the changes before staging:

```powershell
git status
git diff --stat
git diff
```

Create the feature branch (if it already exists from an earlier attempt, use `git switch feature/complete-units-1-to-5`):

```powershell
git switch -c feature/complete-units-1-to-5
```

Stage all non-ignored project changes. `.gitignore` excludes the 200 MB raw CSV, generated logs, caches and virtual environments, while allowing the submission artifacts and presentation:

```powershell
git add -A
git status
git diff --cached --stat
git diff --cached --name-only
```

Review the staged file list before committing. Then:

```powershell
git commit -m "Complete taxi duration prediction through Unit 5"
git push -u origin feature/complete-units-1-to-5
```

Open a Pull Request into `main`, inspect the diff and merge it. Never force-push or discard the old merge history. The original source CSV and logs are excluded from Git by `.gitignore`.

## 8. Presentation and live demonstration

Use `presentation/Intelligent_Taxi_Trip_Duration_Units1-5.pptx` (or its PDF export), `PRESENTATION_VIVA_GUIDE.md`, `DEMO_WALKTHROUGH.md` and `CA_RUBRIC_READINESS.md`. Demonstrate the local training pipeline, the saved preprocessor/model and the metrics. Do not claim a public website or Flask deployment: that is Unit 6 and is out of scope here.
