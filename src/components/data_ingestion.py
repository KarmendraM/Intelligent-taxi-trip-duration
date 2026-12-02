import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.constants import DATA_PATH, ARTIFACTS_DIR, TARGET_COLUMN, RANDOM_STATE, TEST_SIZE, MAX_ROWS
from src.exception import CustomException
from src.logger import logger

REQUIRED_COLUMNS = [
    "id", "vendor_id", "pickup_datetime", "dropoff_datetime", "passenger_count",
    "pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude",
    "store_and_fwd_flag", "trip_duration",
]


class DataIngestion:
    """Load, audit, clean and split the NYC taxi CSV (Unit 4)."""

    def __init__(self, raw_data_path=None, artifacts_dir=None, max_rows=None):
        self.raw_data_path = Path(raw_data_path or DATA_PATH)
        self.artifacts_dir = Path(artifacts_dir or ARTIFACTS_DIR)
        self.max_rows = MAX_ROWS if max_rows is None else int(max_rows)
        self.train_data_path = self.artifacts_dir / "train.csv"
        self.test_data_path = self.artifacts_dir / "test.csv"
        self.quality_report_path = self.artifacts_dir / "data_quality_report.json"
        self.quality_report = {}

    @staticmethod
    def clean_dataframe(df: pd.DataFrame, return_report: bool = False):
        """Apply documented NYC domain checks and validate timestamp consistency.

        The 24-hour duration threshold is the project's primary cleaning rule.
        It is not selected by looking at test-set performance. Timestamp checks
        require both timestamps to parse, drop-off to follow pickup, and elapsed
        seconds to agree with the recorded target within one second.
        """
        missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing_columns:
            raise ValueError(f"Dataset is missing required columns: {missing_columns}")

        data = df[REQUIRED_COLUMNS].copy()
        rows_before = int(len(data))
        data["__source_index"] = np.arange(rows_before)

        for column in [
            "passenger_count", "pickup_longitude", "pickup_latitude",
            "dropoff_longitude", "dropoff_latitude", TARGET_COLUMN,
        ]:
            data[column] = pd.to_numeric(data[column], errors="coerce")

        data["pickup_datetime"] = pd.to_datetime(data["pickup_datetime"], errors="coerce")
        data["dropoff_datetime"] = pd.to_datetime(data["dropoff_datetime"], errors="coerce")

        exact_duplicate_mask = data.duplicated(subset=REQUIRED_COLUMNS, keep="first")
        exact_duplicate_rows = int(exact_duplicate_mask.sum())
        data = data.loc[~exact_duplicate_mask].copy()

        duplicate_id_mask = data["id"].duplicated(keep="first")
        duplicate_id_rows = int(duplicate_id_mask.sum())
        data = data.loc[~duplicate_id_mask].copy()

        elapsed_seconds = (data["dropoff_datetime"] - data["pickup_datetime"]).dt.total_seconds()
        timestamp_valid = (
            data["pickup_datetime"].notna()
            & data["dropoff_datetime"].notna()
            & (elapsed_seconds > 0)
            & np.isclose(elapsed_seconds.fillna(-1), data[TARGET_COLUMN].fillna(-2), atol=1.0, rtol=0.0)
        )
        invalid_timestamp_mask = ~timestamp_valid

        valid_duration = data[TARGET_COLUMN].between(1, 24 * 60 * 60, inclusive="both")
        invalid_duration_mask = ~valid_duration

        valid_coordinates = (
            data["pickup_longitude"].between(-75.0, -72.0)
            & data["dropoff_longitude"].between(-75.0, -72.0)
            & data["pickup_latitude"].between(40.0, 42.0)
            & data["dropoff_latitude"].between(40.0, 42.0)
        )
        invalid_coordinate_mask = ~valid_coordinates

        duration_coordinate_overlap = int((invalid_duration_mask & invalid_coordinate_mask).sum())
        invalid_union = invalid_timestamp_mask | invalid_duration_mask | invalid_coordinate_mask
        rows_removed_by_domain_rules = int(invalid_union.sum())

        quality_report = {
            "rows_in_source_file": rows_before,
            "exact_duplicate_rows_removed": exact_duplicate_rows,
            "duplicate_id_rows_removed": duplicate_id_rows,
            "unparseable_or_inconsistent_timestamp_rows": int(invalid_timestamp_mask.sum()),
            "invalid_duration_rows_outside_1_second_to_24_hours": int(invalid_duration_mask.sum()),
            "rows_with_any_coordinate_outside_broad_nyc_bounds": int(invalid_coordinate_mask.sum()),
            "overlap_between_invalid_duration_and_coordinate_rows": duration_coordinate_overlap,
            "unique_rows_removed_by_domain_rules": rows_removed_by_domain_rules,
            "rows_after_cleaning": int((~invalid_union).sum()),
            "primary_duration_rule_seconds": {"minimum": 1, "maximum": 86400},
            "coordinate_bounds": {"longitude": [-75.0, -72.0], "latitude": [40.0, 42.0]},
            "timestamp_rule": "pickup and drop-off must parse; drop-off must be later; elapsed seconds must match trip_duration within 1 second",
        }

        data = data.loc[~invalid_union].copy()

        invalid_passengers = ~data["passenger_count"].between(1, 6, inclusive="both")
        quality_report["passenger_counts_outside_1_to_6_set_missing_for_training_imputation"] = int(invalid_passengers.sum())
        data.loc[invalid_passengers, "passenger_count"] = np.nan

        data["vendor_id"] = data["vendor_id"].astype("string").fillna("Unknown").astype(str)
        data["store_and_fwd_flag"] = data["store_and_fwd_flag"].astype("string").fillna("Unknown").astype(str)
        data = data.drop(columns=["__source_index"]).reset_index(drop=True)

        logger.info("Data quality report: %s", quality_report)
        if return_report:
            return data, quality_report
        return data

    def initiate_data_ingestion(self):
        try:
            logger.info("Starting NYC taxi data ingestion from %s", self.raw_data_path)
            if not self.raw_data_path.exists():
                raise FileNotFoundError(
                    f"Dataset not found at {self.raw_data_path}. Put train.csv in data/raw/."
                )

            df = pd.read_csv(self.raw_data_path, low_memory=False)
            logger.info("Raw dataset loaded: %s rows x %s columns", *df.shape)
            df, self.quality_report = self.clean_dataframe(df, return_report=True)

            if self.max_rows > 0 and len(df) > self.max_rows:
                df = df.sample(n=self.max_rows, random_state=RANDOM_STATE).reset_index(drop=True)
                logger.info("Using reproducible modelling sample of %s rows", len(df))
            else:
                logger.info("Using all %s valid rows", len(df))

            train_set, test_set = train_test_split(
                df, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True
            )
            overlapping_ids = set(train_set["id"]).intersection(set(test_set["id"]))
            if overlapping_ids:
                raise RuntimeError(f"Train/test leakage detected: {len(overlapping_ids)} IDs overlap.")
            logger.info("Train/test split ID overlap: %s", len(overlapping_ids))

            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            train_set.to_csv(self.train_data_path, index=False)
            test_set.to_csv(self.test_data_path, index=False)
            with open(self.quality_report_path, "w", encoding="utf-8") as file:
                json.dump(self.quality_report, file, indent=4)

            logger.info(
                "Data ingestion complete. Train=%s, test=%s",
                train_set.shape, test_set.shape,
            )
            return str(self.train_data_path), str(self.test_data_path)
        except Exception as error:
            logger.exception("Data ingestion failed")
            raise CustomException(error, sys) from error


def load_raw_data(path: str) -> pd.DataFrame:
    """Simple Unit 2 helper retained for notebook exploration."""
    try:
        logger.info("Loading raw NYC taxi dataset: %s", path)
        df = pd.read_csv(path, low_memory=False)
        logger.info("Loaded %s rows and %s columns", *df.shape)
        return df
    except Exception as error:
        logger.exception("Could not load raw taxi data")
        raise CustomException(error, sys) from error
