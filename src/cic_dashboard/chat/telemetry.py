"""The chat's SQLite file: one metrics row per turn (no text), reports, and the budget.

- `turns` never holds what a visitor wrote or what the chat answered. Only the arguments a
  tool defines are kept, each only when it is a catalog value (a researcher's name, a metric)
  or a number; any other text may be the visitor's own words, so only its length is kept, and
  an argument name the model made up is only counted. Turns are deleted after
  TURN_DAYS.
- `reports` holds a question and its answer only when the visitor reports that answer, and
  each report is deleted after REPORT_DAYS (checked on every turn, so a report never outlives
  them while the chat is in use).
- `budget` is what the chat spent each month (limits.MonthlyBudget).

One connection per operation: turns are few and short, and sqlite3 connections should not be
shared across Streamlit's threads.
"""

import json
import math
import sqlite3
import threading
import time
from collections.abc import Callable, Container, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPORT_DAYS = 30
# Long enough to compare a semester with the one before.
TURN_DAYS = 400
DAY_SECONDS = 86400

SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    ts REAL NOT NULL,
    session TEXT NOT NULL,
    turn INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    reason TEXT,
    gate TEXT,
    search_first INTEGER,
    tools TEXT,
    rows INTEGER,
    input_tokens INTEGER,
    cached_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd REAL,
    gate_ms INTEGER,
    tools_ms INTEGER,
    answer_ms INTEGER,
    total_ms INTEGER,
    failed_checks TEXT,
    error TEXT,
    feedback INTEGER
);
CREATE INDEX IF NOT EXISTS turns_by_time ON turns (ts);
CREATE INDEX IF NOT EXISTS turns_by_session ON turns (session, turn);
CREATE TABLE IF NOT EXISTS reports (
    ts REAL NOT NULL,
    session TEXT NOT NULL,
    turn INTEGER NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reports_by_time ON reports (ts);
CREATE TABLE IF NOT EXISTS budget (
    month TEXT PRIMARY KEY,
    usd REAL NOT NULL
);
"""


@dataclass
class TurnRecord:
    """What one turn left behind, without its text."""

    session: str
    turn: int
    outcome: str
    reason: str | None = None
    gate: dict[str, float | str] = field(default_factory=dict)
    search_first: bool = False
    tools: list[dict[str, Any]] = field(default_factory=list)
    rows: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    gate_ms: int = 0
    tools_ms: int = 0
    answer_ms: int = 0
    total_ms: int = 0
    failed_checks: list[str] = field(default_factory=list)
    error: str | None = None


def logged_arguments(
    arguments: Mapping[str, Any], catalog: Container[str], keys: Container[str]
) -> dict[str, Any]:
    """A tool call's arguments for the log: of the tool's own `keys`, texts in `catalog` and
    numbers as they are, and any other text (a search idea, a name the catalog lacks) only by
    its length. Other argument names may be anything the model wrote: only their count."""
    logged = {
        name: logged_value(value, catalog) for name, value in arguments.items() if name in keys
    }
    unknown = sum(1 for name in arguments if name not in keys)
    if unknown:
        logged["argumentos_desconocidos"] = unknown
    return logged


def logged_value(value: Any, catalog: Container[str]) -> Any:
    if value is None or isinstance(value, int | float):
        return value
    if isinstance(value, str):
        return value if value in catalog else {"caracteres": len(value)}
    if isinstance(value, list):
        return [logged_value(item, catalog) for item in value]
    return {"omitido": type(value).__name__}


class Telemetry:
    """The chat's SQLite file; created, with its folder, on first use."""

    def __init__(self, path: Path, *, clock: Callable[[], float] = time.time) -> None:
        self.path = path
        self.clock = clock
        self._lock = threading.Lock()
        self._ready = False

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if not self._ready:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, timeout=5)
            try:
                if not self._ready:
                    db.execute("PRAGMA journal_mode=WAL")
                    db.executescript(SCHEMA)
                    ensure_columns(db)
                    self._ready = True
                with db:
                    yield db
            finally:
                db.close()

    def record(self, turn: TurnRecord) -> None:
        row = asdict(turn)
        row["ts"] = self.clock()
        row["gate"] = json.dumps(turn.gate)
        row["tools"] = json.dumps(turn.tools, ensure_ascii=False)
        row["failed_checks"] = json.dumps(turn.failed_checks)
        row["search_first"] = int(turn.search_first)
        columns = ", ".join(row)
        marks = ", ".join(f":{name}" for name in row)
        with self.connection() as db:
            # A repeated turn (a page rerun, two tabs) is a second row: both were paid for.
            # The column names are TurnRecord's fields, never input.
            db.execute(f"INSERT INTO turns ({columns}) VALUES ({marks})", row)  # noqa: S608  # nosec B608
            expire(db, row["ts"])

    def feedback(self, session: str, turn: int, *, useful: bool | None) -> None:
        """👍 or 👎 on an answer already recorded (its latest run, if it ran twice); None when
        the visitor takes the thumb back."""
        with self.connection() as db:
            db.execute(
                "UPDATE turns SET feedback = ? WHERE rowid = "
                "(SELECT max(rowid) FROM turns WHERE session = ? AND turn = ?)",
                (None if useful is None else int(useful), session, turn),
            )

    def report(self, session: str, turn: int, question: str, answer: str) -> None:
        """Keeps the text of an answer the visitor reported, for REPORT_DAYS."""
        now = self.clock()
        with self.connection() as db:
            db.execute(
                "INSERT INTO reports (ts, session, turn, question, answer) VALUES (?, ?, ?, ?, ?)",
                (now, session, turn, question, answer),
            )
            expire(db, now)

    def purge(self) -> int:
        """Deletes expired reports and turns; how many reports went."""
        with self.connection() as db:
            return expire(db, self.clock())

    def spent(self, month: str) -> float:
        with self.connection() as db:
            found = db.execute("SELECT usd FROM budget WHERE month = ?", (month,)).fetchone()
        return float(found[0]) if found else 0.0

    def add_spend(self, month: str, usd: float) -> None:
        with self.connection() as db:
            db.execute(
                "INSERT INTO budget (month, usd) VALUES (?, ?) "
                "ON CONFLICT(month) DO UPDATE SET usd = usd + excluded.usd",
                (month, usd),
            )

    def turns_since(self, since: float) -> list[dict[str, Any]]:
        """Every turn recorded from `since` on, with its JSON columns decoded."""
        with self.connection() as db:
            db.row_factory = sqlite3.Row
            found = db.execute("SELECT * FROM turns WHERE ts >= ? ORDER BY ts", (since,))
            rows = [dict(row) for row in found]
        for row in rows:
            for column in ("gate", "tools", "failed_checks"):
                row[column] = json.loads(row[column] or "null")
        return rows


def ensure_columns(db: sqlite3.Connection) -> None:
    """Adds columns introduced after initial deployment, tolerating a concurrent migration."""
    columns = {row[1] for row in db.execute("PRAGMA table_info(turns)")}
    if "cached_tokens" in columns:
        return
    try:
        db.execute("ALTER TABLE turns ADD COLUMN cached_tokens INTEGER")
    except sqlite3.OperationalError:
        updated = {row[1] for row in db.execute("PRAGMA table_info(turns)")}
        if "cached_tokens" not in updated:
            raise


def expire(db: sqlite3.Connection, now: float) -> int:
    """Deletes reports older than REPORT_DAYS and turns older than TURN_DAYS; how many
    reports went."""
    db.execute("DELETE FROM turns WHERE ts < ?", (now - TURN_DAYS * DAY_SECONDS,))
    return db.execute(
        "DELETE FROM reports WHERE ts < ?", (now - REPORT_DAYS * DAY_SECONDS,)
    ).rowcount


def percentile(values: Sequence[float], share: float) -> float:
    """The nearest-rank percentile; 0 for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(share * len(ordered)) - 1))]
