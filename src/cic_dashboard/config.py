"""Where the app and the offline scripts find the data snapshot."""

import os
from pathlib import Path

# src/cic_dashboard/config.py → the repository root (/app inside the Docker image).
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"


def data_dir() -> Path:
    """data/ at the repository root, or CIC_DATA_DIR when set.

    Tests point it at a fake snapshot. An empty value counts as unset: Path("") would be the
    working directory, where the export would clean up stray parquet files.
    """
    return Path(os.environ.get("CIC_DATA_DIR") or DEFAULT_DATA_DIR)
