"""Chat telemetry: rows without text, reports that expire, a budget that survives restarts."""

import sqlite3
from pathlib import Path
from typing import Any

from cic_dashboard.chat import stats
from cic_dashboard.chat.telemetry import (
    REPORT_DAYS,
    TURN_DAYS,
    Telemetry,
    TurnRecord,
    logged_arguments,
    percentile,
)
from cic_dashboard.chat.tools import argument_names

IDEA = "quiero estudiar detección temprana de cáncer de mama con visión"


class Clock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now


def test_a_turn_row_keeps_no_visitor_text(tmp_path: Path) -> None:
    telemetry = Telemetry(tmp_path / "var" / "chat.sqlite")
    catalog = {"Grigori Sidorov", "articulos"}
    keys = argument_names()

    def logged(tool: str, arguments: dict[str, object]) -> dict[str, object]:
        return {"name": tool, "arguments": logged_arguments(arguments, catalog, keys[tool])}

    tools = [
        logged("search_works", {"query": IDEA}),
        logged("person_profile", {"name": IDEA}),
        logged("collaborations", {"person": "Grigori Sidorov"}),
        logged("rank_people", {"metric": "articulos", "limit": 5}),
        # An argument name the model made up is the visitor's text too: only counted.
        logged("search_works", {IDEA: 1, "query": "x"}),
    ]
    telemetry.record(
        TurnRecord("s1", 1, "answered", gate={"needs_catalog": 0.9}, tools=tools, rows=7)
    )
    dump = "\n".join(sqlite3.connect(tmp_path / "var" / "chat.sqlite").iterdump())
    assert "cáncer" not in dump
    assert "mama" not in dump
    (row,) = telemetry.turns_since(0)
    assert row["tools"][0]["arguments"] == {"query": {"caracteres": len(IDEA)}}
    assert row["tools"][1]["arguments"] == {"name": {"caracteres": len(IDEA)}}
    assert row["tools"][2]["arguments"] == {"person": "Grigori Sidorov"}
    assert row["tools"][3]["arguments"] == {"metric": "articulos", "limit": 5}
    assert row["tools"][4]["arguments"] == {
        "query": {"caracteres": 1},
        "argumentos_desconocidos": 1,
    }
    assert row["gate"] == {"needs_catalog": 0.9}


def test_feedback_lands_on_its_turn(tmp_path: Path) -> None:
    telemetry = Telemetry(tmp_path / "chat.sqlite")
    telemetry.record(TurnRecord("s1", 1, "answered"))
    telemetry.record(TurnRecord("s1", 2, "answered"))
    telemetry.feedback("s1", 2, useful=False)
    assert [row["feedback"] for row in telemetry.turns_since(0)] == [None, 0]
    # Clicking the chosen thumb again takes the rating back.
    telemetry.feedback("s1", 2, useful=None)
    assert [row["feedback"] for row in telemetry.turns_since(0)] == [None, None]


def test_a_repeated_turn_keeps_both_rows(tmp_path: Path) -> None:
    telemetry = Telemetry(tmp_path / "chat.sqlite")
    telemetry.record(TurnRecord("s1", 1, "limited", cost_usd=0.0))
    telemetry.record(TurnRecord("s1", 1, "answered", cost_usd=0.001))
    telemetry.feedback("s1", 1, useful=True)
    rows = telemetry.turns_since(0)
    assert [(row["outcome"], row["feedback"]) for row in rows] == [
        ("limited", None),
        ("answered", 1),
    ]


def test_reports_expire(tmp_path: Path) -> None:
    clock = Clock()
    telemetry = Telemetry(tmp_path / "chat.sqlite", clock=clock)
    telemetry.report("s1", 1, "pregunta", "respuesta")
    clock.now += REPORT_DAYS * 86400 + 1
    telemetry.report("s2", 1, "otra", "otra respuesta")
    db = sqlite3.connect(tmp_path / "chat.sqlite")
    assert db.execute("SELECT session FROM reports").fetchall() == [("s2",)]
    clock.now += REPORT_DAYS * 86400 + 1
    assert telemetry.purge() == 1


def test_old_reports_and_turns_go_as_turns_are_recorded(tmp_path: Path) -> None:
    clock = Clock()
    telemetry = Telemetry(tmp_path / "chat.sqlite", clock=clock)
    telemetry.report("s1", 1, "pregunta", "respuesta")
    telemetry.record(TurnRecord("s1", 1, "answered"))
    clock.now += TURN_DAYS * 86400 + 1
    telemetry.record(TurnRecord("s2", 1, "answered"))
    db = sqlite3.connect(tmp_path / "chat.sqlite")
    assert db.execute("SELECT count(*) FROM reports").fetchone() == (0,)
    assert [row["session"] for row in telemetry.turns_since(0)] == ["s2"]


def test_the_budget_adds_up_across_restarts(tmp_path: Path) -> None:
    path = tmp_path / "chat.sqlite"
    Telemetry(path).add_spend("2026-12", 0.25)
    Telemetry(path).add_spend("2026-12", 0.5)
    assert Telemetry(path).spent("2026-12") == 0.75
    assert Telemetry(path).spent("2027-01") == 0.0


def test_the_stats_report_counts_outcomes_and_latency(tmp_path: Path) -> None:
    clock = Clock()
    telemetry = Telemetry(tmp_path / "chat.sqlite", clock=clock)
    tools = [{"name": "rank_people", "arguments": {"metric": "articulos"}}]
    telemetry.record(TurnRecord("s1", 1, "answered", tools=tools, total_ms=3000, cost_usd=0.001))
    telemetry.record(TurnRecord("s1", 2, "blocked", reason="traits", cost_usd=0.00002))
    telemetry.record(TurnRecord("s2", 1, "unreliable", failed_checks=["numeros"]))
    telemetry.feedback("s1", 1, useful=False)
    text = stats.report(telemetry, days=1, now=clock.now + 1)
    assert "mensajes 3" in text
    assert "blocked:traits 1" in text
    assert "rank_people 1" in text
    assert "numeros 1" in text
    assert "p50 3.0 s" in text
    assert "👎 1/1" in text


def test_percentile_is_nearest_rank() -> None:
    assert percentile([], 0.5) == 0.0
    assert percentile([5, 1, 3, 2, 4], 0.5) == 3
    assert percentile(list(range(1, 101)), 0.95) == 95


def test_existing_database_is_migrated_with_cached_tokens(tmp_path: Path) -> None:
    db_path = tmp_path / "chat.sqlite"
    with sqlite3.connect(db_path) as db:
        db.execute(
            "CREATE TABLE turns (ts REAL NOT NULL, session TEXT NOT NULL, turn INTEGER NOT NULL, "
            "outcome TEXT NOT NULL, reason TEXT, gate TEXT, search_first INTEGER, tools TEXT, "
            "rows INTEGER, input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, "
            "gate_ms INTEGER, tools_ms INTEGER, answer_ms INTEGER, total_ms INTEGER, "
            "failed_checks TEXT, error TEXT, feedback INTEGER)"
        )
    clock = Clock()
    with sqlite3.connect(db_path) as db:
        # Legacy row written before cached_tokens existed (NULL after migration).
        db.execute(
            "INSERT INTO turns (ts, session, turn, outcome, input_tokens, output_tokens, "
            "cost_usd, total_ms) VALUES (?, 's0', 1, 'answered', 2000, 100, 0.001, 1000)",
            (clock.now,),
        )
    telemetry = Telemetry(db_path, clock=clock)
    telemetry.record(
        TurnRecord("s1", 1, "answered", input_tokens=2000, cached_tokens=1500, total_ms=1000)
    )
    rows = telemetry.turns_since(0)
    assert [row["cached_tokens"] for row in rows] == [None, 1500]
    # The legacy NULL row is excluded from the measured cache percentage denominator.
    text = stats.report(telemetry, days=1, now=clock.now + 1)
    assert "caché de entrada 1,500/2,000 (75%)" in text


def test_concurrent_migration_race_is_tolerated(tmp_path: Path) -> None:
    from cic_dashboard.chat.telemetry import ensure_columns

    db_path = tmp_path / "chat.sqlite"
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE turns (ts REAL NOT NULL)")
        # Simulate another process adding the column between PRAGMA and ALTER TABLE.
        original = db.execute

        class RacedConnection:
            def __init__(self) -> None:
                self.checked = 0

            def execute(self, sql: str) -> Any:
                if sql.startswith("PRAGMA"):
                    self.checked += 1
                    if self.checked == 1:
                        return [(0, "ts")]
                    return [(0, "ts"), (1, "cached_tokens")]
                if sql.startswith("ALTER TABLE"):
                    original("ALTER TABLE turns ADD COLUMN cached_tokens INTEGER")
                    raise sqlite3.OperationalError("duplicate column name: cached_tokens")
                return original(sql)

        ensure_columns(RacedConnection())  # type: ignore[arg-type]
