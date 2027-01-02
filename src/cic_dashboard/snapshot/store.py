"""Reads the snapshot tables in data/, one Parquet file each.

A table is read once and shared by every session. It is read again as soon as its file
changes: copying a new data/ to the server is enough, without restarting the app.
"""

import datetime
import threading
from pathlib import Path

import polars as pl

from cic_dashboard.config import data_dir
from cic_dashboard.snapshot.titles import tidy_titles

# Path -> (file version, table). Only the latest version of each table is kept.
_tables: dict[Path, tuple[int, pl.DataFrame]] = {}
_lock = threading.Lock()


def table_path(name: str) -> Path:
    """Where table `name` lives (CIC_DATA_DIR is read on every call, as tests change it)."""
    return data_dir() / f"{name}.parquet"


def load(name: str) -> pl.DataFrame:
    """A snapshot table, with its titles already presentable (tidy_titles).

    The cached frame is shared, never copied: callers must not modify it in place.
    """
    path = table_path(name)
    version = path.stat().st_mtime_ns
    with _lock:
        cached = _tables.get(path)
    if cached is not None and cached[0] == version:
        return cached[1]
    # Read outside the lock: two sessions may read the same new file once each, but a slow
    # read never blocks the other tables.
    frame = tidy_titles(pl.read_parquet(path))
    with _lock:
        _tables[path] = (version, frame)
    return frame


def load_optional(name: str) -> pl.DataFrame | None:
    """Like load(), but None when the file does not exist (for example, no OpenAlex data)."""
    return load(name) if table_path(name).exists() else None


def snapshot_date() -> datetime.date:
    """The day the catalog was read."""
    return load("meta")["snapshot"][0]


def snapshot_year() -> int:
    """The latest year the catalog can have: the one it was read in, partial in the data.

    Charts by year end here, not in config.current_year(): after January 1st the clock is a
    year ahead of a snapshot read in December, and they would take in a year without data.
    """
    return snapshot_date().year


def last_complete_year() -> int:
    """The latest year the catalog covers from start to end: the one before the snapshot's.

    Comparisons between periods end here. A snapshot read in January has almost nothing of
    its own year, and a window with it would compare three years of titles against four.
    """
    return snapshot_year() - 1


def snapshot_generation() -> str | None:
    """The export that wrote the snapshot; None in a snapshot older than the column."""
    meta = load("meta")
    return meta["generation"][0] if "generation" in meta.columns else None
