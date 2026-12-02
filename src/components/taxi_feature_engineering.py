import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class TaxiFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create prediction-time taxi features without using drop-off time or target."""

    NUMERIC_FEATURES = [
        "passenger_count",
        "pickup_longitude", "pickup_latitude",
        "dropoff_longitude", "dropoff_latitude",
        "trip_distance_km", "bearing_sin", "bearing_cos",
        "pickup_hour_sin", "pickup_hour_cos",
        "pickup_weekday_sin", "pickup_weekday_cos",
        "pickup_month_sin", "pickup_month_cos",
        "is_weekend", "is_rush_hour",
    ]
    CATEGORICAL_FEATURES = ["vendor_id", "store_and_fwd_flag"]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TaxiFeatureEngineer expects a pandas DataFrame.")

        data = X.copy()
        required = [
            "vendor_id", "pickup_datetime", "passenger_count",
            "pickup_longitude", "pickup_latitude",
            "dropoff_longitude", "dropoff_latitude", "store_and_fwd_flag",
        ]
        missing = [column for column in required if column not in data.columns]
        if missing:
            raise ValueError(f"Missing required taxi input columns: {missing}")

        pickup = pd.to_datetime(data["pickup_datetime"], errors="coerce")
        hour = pickup.dt.hour.astype("float64")
        weekday = pickup.dt.dayofweek.astype("float64")
        month = pickup.dt.month.astype("float64")

        # Great-circle (Haversine) distance in kilometres.
        lat1 = np.radians(pd.to_numeric(data["pickup_latitude"], errors="coerce"))
        lon1 = np.radians(pd.to_numeric(data["pickup_longitude"], errors="coerce"))
        lat2 = np.radians(pd.to_numeric(data["dropoff_latitude"], errors="coerce"))
        lon2 = np.radians(pd.to_numeric(data["dropoff_longitude"], errors="coerce"))
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
        a = np.clip(a, 0.0, 1.0)
        distance = 6371.0088 * 2.0 * np.arcsin(np.sqrt(a))

        # Initial bearing, represented as sine/cosine to avoid a 0/360 discontinuity.
        y_bearing = np.sin(dlon) * np.cos(lat2)
        x_bearing = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
        bearing = np.arctan2(y_bearing, x_bearing)

        result = pd.DataFrame(index=data.index)
        for column in [
            "passenger_count", "pickup_longitude", "pickup_latitude",
            "dropoff_longitude", "dropoff_latitude",
        ]:
            result[column] = pd.to_numeric(data[column], errors="coerce")

        result["trip_distance_km"] = distance
        result["bearing_sin"] = np.sin(bearing)
        result["bearing_cos"] = np.cos(bearing)
        result["pickup_hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
        result["pickup_hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
        result["pickup_weekday_sin"] = np.sin(2 * np.pi * weekday / 7.0)
        result["pickup_weekday_cos"] = np.cos(2 * np.pi * weekday / 7.0)
        result["pickup_month_sin"] = np.sin(2 * np.pi * (month - 1) / 12.0)
        result["pickup_month_cos"] = np.cos(2 * np.pi * (month - 1) / 12.0)
        result["is_weekend"] = (weekday >= 5).astype("float64")
        result["is_rush_hour"] = (
            (weekday < 5) & (((hour >= 7) & (hour <= 9)) | ((hour >= 16) & (hour <= 19)))
        ).astype("float64")

        result["vendor_id"] = data["vendor_id"].astype("string").fillna("Unknown").astype(str)
        result["store_and_fwd_flag"] = (
            data["store_and_fwd_flag"].astype("string").fillna("Unknown").astype(str)
        )

        # Deliberately exclude id, dropoff_datetime and trip_duration. The latter
        # two are unavailable when a future trip's duration must be predicted.
        return result[self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES]
