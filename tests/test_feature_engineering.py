import pandas as pd
from src.components.taxi_feature_engineering import TaxiFeatureEngineer


def test_feature_engineering_creates_prediction_time_features_without_leakage():
    frame = pd.DataFrame({
        "id": ["trip-1"],
        "vendor_id": [1],
        "pickup_datetime": ["2016-01-01 08:30:00"],
        "dropoff_datetime": ["2016-01-01 08:35:00"],
        "passenger_count": [1],
        "pickup_longitude": [-73.98],
        "pickup_latitude": [40.75],
        "dropoff_longitude": [-73.97],
        "dropoff_latitude": [40.76],
        "store_and_fwd_flag": ["N"],
        "trip_duration": [300],
    })
    transformed = TaxiFeatureEngineer().fit_transform(frame)
    assert "trip_distance_km" in transformed.columns
    assert "is_rush_hour" in transformed.columns
    assert "trip_duration" not in transformed.columns
    assert "dropoff_datetime" not in transformed.columns
    assert "id" not in transformed.columns
    assert transformed.loc[0, "trip_distance_km"] > 0
