$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "Project root: $PSScriptRoot"
Write-Host "Using Conda environment: taxi-ml"

conda run -n taxi-ml python --version
if ($LASTEXITCODE -ne 0) { throw "Conda environment 'taxi-ml' is unavailable. Create it with: conda env create -f environment.yaml" }
conda run -n taxi-ml python -c "import sys; print('Interpreter:', sys.executable)"
if ($LASTEXITCODE -ne 0) { throw "Could not inspect the taxi-ml interpreter." }

conda run -n taxi-ml python -m compileall -q src tests
if ($LASTEXITCODE -ne 0) { throw "Source compilation failed." }

conda run -n taxi-ml python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "Automated tests failed." }

conda run -n taxi-ml python -m src.pipeline.train_pipeline
if ($LASTEXITCODE -ne 0) { throw "Unit 4-5 training pipeline failed. Review the latest file in logs/." }

$required = @(
    "artifacts/train.csv",
    "artifacts/test.csv",
    "artifacts/preprocessor.pkl",
    "artifacts/model.pkl",
    "artifacts/model_comparison.csv",
    "artifacts/grid_search_results.csv",
    "artifacts/metrics.json",
    "artifacts/data_quality_report.json",
    "artifacts/test_tail_diagnostics.json"
)
$missing = @($required | Where-Object { -not (Test-Path $_) })
if ($missing.Count -gt 0) { throw "Required outputs missing: $($missing -join ', ')" }

Write-Host "SUCCESS: Unit 4 and Unit 5 checks completed in taxi-ml." -ForegroundColor Green
Get-ChildItem artifacts | Select-Object Name, Length
Get-Content artifacts/metrics.json
