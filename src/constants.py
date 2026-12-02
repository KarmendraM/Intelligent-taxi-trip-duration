from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.getenv("TAXI_DATA_PATH", PROJECT_ROOT / "data" / "raw" / "train.csv"))
ARTIFACTS_DIR = Path(os.getenv("TAXI_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
LOGS_DIR = Path(os.getenv("TAXI_LOG_DIR", PROJECT_ROOT / "logs"))
TARGET_COLUMN = "trip_duration"
RANDOM_STATE = 42
TEST_SIZE = 0.20
# A reproducible sample keeps cross-validation practical on a student laptop.
# Set TAXI_MAX_ROWS=0 only when sufficient RAM and time are available.
MAX_ROWS = int(os.getenv("TAXI_MAX_ROWS", "50000"))
CV_FOLDS = int(os.getenv("TAXI_CV_FOLDS", "5"))
