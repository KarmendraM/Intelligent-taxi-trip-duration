import logging
from datetime import datetime
from pathlib import Path

from src.constants import LOGS_DIR

LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE_PATH = LOGS_DIR / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

# A fresh timestamped file is created for every run.
# The stream handler keeps progress visible in VS Code's terminal.
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] line %(lineno)d %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE_PATH, encoding="utf-8"),
        logging.StreamHandler(),
    ],
    force=True,
)

logger = logging.getLogger("taxi_project")
