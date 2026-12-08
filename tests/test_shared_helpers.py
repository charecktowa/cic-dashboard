"""Helpers shared by the pages that do not need a page to run."""

import datetime
import os
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from cic_dashboard import config
from cic_dashboard.snapshot.analytics import unique_duos
from cic_dashboard.ui.markdown import doi_link, md_escape


def test_current_year_follows_the_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    class NewYear(datetime.date):
        @classmethod
        def today(cls) -> "NewYear":
            return cls(2027, 1, 1)

    # The server process outlives a New Year: the year is read on every call.
    monkeypatch.setattr(config.datetime, "date", NewYear)
    assert config.current_year() == 2027


@pytest.mark.parametrize(
    ("raw", "escaped"),
    [
        ("Deep *learning*", r"Deep \*learning\*"),
        ("[click](https://evil.example)", r"\[click\]\(https://evil\.example\)"),
        ("Ana López (2)", r"Ana López \(2\)"),
        ("Cost $5$ per run", r"Cost \$5\$ per run"),
        ("plain", "plain"),
    ],
)
def test_md_escape_neutralizes_markdown(raw: str, escaped: str) -> None:
    assert md_escape(raw) == escaped


@pytest.mark.parametrize(
    ("doi", "link"),
    [
        ("https://doi.org/10.1234/abc", "[DOI](<https://doi.org/10.1234/abc>)"),
        # Real Elsevier DOIs carry parentheses; the angle brackets keep the link whole.
        (
            "https://doi.org/10.1016/0031-3203(95)00098-4",
            "[DOI](<https://doi.org/10.1016/0031-3203(95)00098-4>)",
        ),
        ("javascript:alert(1)", None),
        ("https://evil.example/10.1234", None),
        ("https://doi.org/10.1/a> [x](https://evil.example)", None),
        ("", None),
        (None, None),
    ],
)
def test_doi_link_only_links_doi_org(doi: str | None, link: str | None) -> None:
    assert doi_link(doi) == link


def test_unique_duos_keeps_pairs_found_in_one_direction_only() -> None:
    pairs = pl.DataFrame(
        {
            # (A, B) in both directions; (C, A) survived only in C's top collaborators.
            "person": ["A", "B", "C"],
            "other": ["B", "A", "A"],
            "theses": [3, 3, 9],
        }
    )
    assert unique_duos(pairs).rows() == [("A", "C", 9), ("A", "B", 3)]


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("module", "variable"),
    [("cic_pipeline.export", "OUT"), ("cic_dashboard.config", "data_dir()")],
)
def test_an_empty_data_dir_is_not_the_working_directory(module: str, variable: str) -> None:
    # Path("") is the working directory, where export would delete stray parquet files.
    # PYTHONPATH too: the editable install may be hidden from Python (see README).
    env = {**os.environ, "CIC_DATA_DIR": "", "PYTHONPATH": str(ROOT / "src")}
    script = f"import {module} as m; print(m.{variable}.resolve())"
    printed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert Path(printed) == (ROOT / "data").resolve()
