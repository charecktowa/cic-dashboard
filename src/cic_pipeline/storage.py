"""How every pipeline step writes to data/: one writer at a time, each file swapped in whole.

The export, the title index, OpenAlex and SNII all publish through publish(), inside
snapshot_lock(). A step that fails halfway leaves the previous files exactly as they were,
and two steps never interleave their writes.
"""

import fcntl
import shutil
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import polars as pl

LOCK_NAME = ".export.lock"
STAGING_PREFIX = ".staging-"


@contextmanager
def snapshot_lock(out: Path) -> Iterator[None]:
    """One pipeline step at a time on `out`, from reading its inputs to publishing.

    If the lock covered only the writing, a step that read the data earlier could publish
    later and undo a more recent one.
    """
    out.mkdir(parents=True, exist_ok=True)
    with (out / LOCK_NAME).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def publish(
    tables: Mapping[str, pl.DataFrame],
    out: Path,
    *,
    prune: Callable[[str], bool] | None = None,
) -> None:
    """Writes each table to `out/<name>.parquet`, replacing the previous files.

    Everything is written first to a hidden folder inside `out` (the same disk, so moving a
    file is an atomic rename) and only then moved into place: a failure while writing
    leaves every previous file intact. Call it inside snapshot_lock().

    `prune(file_name)` says which other visible .parquet files in `out` to delete, for a
    step that replaces the whole snapshot; they go last, once the new files are in place.
    Hidden files (checkpoints) are never pruned.
    """
    out.mkdir(parents=True, exist_ok=True)
    # A step that died abruptly leaves its staging folder; with the lock held, no other
    # step is using it.
    for leftover in out.glob(f"{STAGING_PREFIX}*"):
        shutil.rmtree(leftover)
    with tempfile.TemporaryDirectory(prefix=STAGING_PREFIX, dir=out) as staging:
        staged = [Path(staging) / f"{name}.parquet" for name in tables]
        for path, frame in zip(staged, tables.values(), strict=True):
            frame.write_parquet(path)
        for path in staged:
            path.replace(out / path.name)
    # Only after every new file is in place: a step that dies before this point leaves an
    # extra old table, never a missing one.
    if prune is not None:
        fresh = {path.name for path in staged}
        for old in out.glob("*.parquet"):
            if not old.name.startswith(".") and old.name not in fresh and prune(old.name):
                old.unlink()
