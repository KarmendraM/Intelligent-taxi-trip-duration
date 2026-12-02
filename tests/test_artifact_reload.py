import json
from pathlib import Path
import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


@pytest.mark.integration
def test_saved_preprocessor_and_model_reload_and_predict():
    required = [ARTIFACTS / "preprocessor.pkl", ARTIFACTS / "model.pkl", ARTIFACTS / "metrics.json"]
    if not all(path.exists() for path in required):
        pytest.skip("Run python -m src.pipeline.train_pipeline before the artifact integration test.")

    preprocessor = joblib.load(ARTIFACTS / "preprocessor.pkl")
    model = joblib.load(ARTIFACTS / "model.pkl")
    test_df = pd.read_csv(ARTIFACTS / "test.csv", nrows=2)
    X = test_df.drop(columns=["trip_duration"])
    transformed = preprocessor.transform(X)
    predictions = model.predict(transformed)
    assert len(predictions) == len(test_df)
    assert all(float(value) >= 0 for value in predictions)
    json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
