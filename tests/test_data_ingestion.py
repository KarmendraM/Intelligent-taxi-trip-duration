import pandas as pd
from src.components.data_ingestion import DataIngestion, REQUIRED_COLUMNS


def make_row(identifier, pickup, dropoff, duration, pickup_lon=-73.98, pickup_lat=40.75,
             dropoff_lon=-73.97, dropoff_lat=40.76, passenger_count=1):
    return {
        "id": identifier,
        "vendor_id": 1,
        "pickup_datetime": pickup,
        "dropoff_datetime": dropoff,
        "passenger_count": passenger_count,
        "pickup_longitude": pickup_lon,
        "pickup_latitude": pickup_lat,
        "dropoff_longitude": dropoff_lon,
        "dropoff_latitude": dropoff_lat,
        "store_and_fwd_flag": "N",
        "trip_duration": duration,
    }


def test_timestamp_and_domain_checks_are_applied_and_reported():
    rows = [
        make_row("good", "2016-01-01 10:00:00", "2016-01-01 10:05:00", 300),
        make_row("bad_order", "2016-01-01 10:05:00", "2016-01-01 10:00:00", 300),
        make_row("bad_elapsed", "2016-01-01 10:00:00", "2016-01-01 10:05:00", 302),
        make_row("too_long", "2016-01-01 10:00:00", "2016-01-02 11:00:00", 90000),
        make_row("bad_geo", "2016-01-01 10:00:00", "2016-01-01 10:05:00", 300,
                 pickup_lon=-80.0),
        make_row("bad_passenger", "2016-01-01 10:00:00", "2016-01-01 10:05:00", 300,
                 passenger_count=0),
    ]
    frame = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    cleaned, report = DataIngestion.clean_dataframe(frame, return_report=True)

    assert cleaned["id"].tolist() == ["good", "bad_passenger"]
    assert pd.isna(cleaned.loc[cleaned["id"] == "bad_passenger", "passenger_count"]).all()
    assert report["unparseable_or_inconsistent_timestamp_rows"] == 2
    assert report["invalid_duration_rows_outside_1_second_to_24_hours"] == 1
    assert report["rows_with_any_coordinate_outside_broad_nyc_bounds"] == 1
    assert report["passenger_counts_outside_1_to_6_set_missing_for_training_imputation"] == 1


def test_full_data_quality_report_is_available_without_modifying_source():
    frame = pd.DataFrame([make_row("a", "2016-01-01 10:00:00", "2016-01-01 10:05:00", 300)])
    original = frame.copy(deep=True)
    cleaned, report = DataIngestion.clean_dataframe(frame, return_report=True)
    pd.testing.assert_frame_equal(frame, original)
    assert len(cleaned) == 1
    assert report["rows_after_cleaning"] == 1
