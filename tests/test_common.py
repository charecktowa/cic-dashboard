"""Helpers in common.py that do not need a page to run."""

import datetime

import pytest

import common


def test_current_year_follows_the_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    class NewYear(datetime.date):
        @classmethod
        def today(cls) -> "NewYear":
            return cls(2027, 1, 1)

    # The server process outlives a New Year: the year is read on every call.
    monkeypatch.setattr(common.datetime, "date", NewYear)
    assert common.current_year() == 2027


@pytest.mark.parametrize(
    ("raw", "escaped"),
    [
        ("Deep *learning*", r"Deep \*learning\*"),
        ("[click](https://evil.example)", r"\[click\]\(https://evil\.example\)"),
        ("Ana López (2)", r"Ana López \(2\)"),
        ("plain", "plain"),
    ],
)
def test_md_escape_neutralizes_markdown(raw: str, escaped: str) -> None:
    assert common.md_escape(raw) == escaped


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
    assert common.doi_link(doi) == link
