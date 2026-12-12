"""The chat's SQLite file: one metrics row per turn (no text), reports, and the budget.

- `turns` never holds what a visitor wrote or what the chat answered. A search_works query
  is the visitor's idea, so only its length is kept; other tool arguments are catalog values
  (a researcher's or lab's name, a metric).
- `reports` holds a question and its answer only when the visitor reports that answer, and
  each report is deleted after REPORT_DAYS.
- `budget` is what the chat spent each month (limits.MonthlyBudget).

One connection per operation: turns are few and short, and sqlite3 connections should not be
shared across Streamlit's threads.
"""

import json
import math
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPORT_DAYS = 30
# Tool arguments that are the visitor's own words, logged only by length.
VISITOR_TEXT_ARGUMENTS = frozenset(["query"])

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
    output_tokens INTEGER,
    cost_usd REAL,
    gate_ms INTEGER,
    tools_ms INTEGER,
    answer_ms INTEGER,
    total_ms INTEGER,
    failed_checks TEXT,
    error TEXT,
    feedback INTEGER,
    PRIMARY KEY (session, turn)
);
CREATE TABLE IF NOT EXISTS reports (
    ts REAL NOT NULL,
    session TEXT NOT NULL,
    turn INTEGER NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL
);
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
    output_tokens: int = 0
    cost_usd: float = 0.0
    gate_ms: int = 0
    tools_ms: int = 0
    answer_ms: int = 0
    total_ms: int = 0
    failed_checks: list[str] = field(default_factory=list)
    error: str | None = None


def logged_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """A tool call's arguments for the log: the visitor's own words only by their length."""
    return {
        name: {"caracteres": len(value)}
        if name in VISITOR_TEXT_ARGUMENTS and isinstance(value, str)
        else value
        for name, value in arguments.items()
    }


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
            db.execute(f"INSERT OR REPLACE INTO turns ({columns}) VALUES ({marks})", row)  # noqa: S608 - column names are TurnRecord's fields

    def feedback(self, session: str, turn: int, *, useful: bool) -> None:
        """👍 or 👎 on an answer already recorded."""
        with self.connection() as db:
            db.execute(
                "UPDATE turns SET feedback = ? WHERE session = ? AND turn = ?",
                (int(useful), session, turn),
            )

    def report(self, session: str, turn: int, question: str, answer: str) -> None:
        """Keeps the text of an answer the visitor reported, for REPORT_DAYS."""
        now = self.clock()
        with self.connection() as db:
            db.execute(
                "INSERT INTO reports (ts, session, turn, question, answer) VALUES (?, ?, ?, ?, ?)",
                (now, session, turn, question, answer),
            )
            db.execute("DELETE FROM reports WHERE ts < ?", (now - REPORT_DAYS * 86400,))

    def purge_reports(self) -> int:
        """Deletes reports older than REPORT_DAYS; how many went."""
        with self.connection() as db:
            cursor = db.execute(
                "DELETE FROM reports WHERE ts < ?", (self.clock() - REPORT_DAYS * 86400,)
            )
            return cursor.rowcount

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


def percentile(values: Sequence[float], share: float) -> float:
    """The nearest-rank percentile; 0 for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(share * len(ordered)) - 1))]
