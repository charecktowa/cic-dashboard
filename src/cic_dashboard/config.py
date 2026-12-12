"""Server settings read from the environment: the data snapshot, the year, the API key."""

import datetime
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


def chat_db_path() -> Path:
    """The chat's SQLite file (telemetry, reports, budget): var/chat.sqlite at the repository
    root (a named volume in Docker), or CIC_CHAT_DB when set. Tests point it at a temp file."""
    return Path(os.environ.get("CIC_CHAT_DB") or REPO_ROOT / "var" / "chat.sqlite")


def current_year() -> int:
    """The calendar year right now.

    A function, not a module constant: the server process lives for weeks, and a constant
    read at import time would keep the old year after January 1st.
    """
    return datetime.date.today().year


def dashscope_api_key() -> str | None:
    """The DashScope key from the server environment; None when it is not set."""
    return os.environ.get("DASHSCOPE_API_KEY", "").strip() or None
