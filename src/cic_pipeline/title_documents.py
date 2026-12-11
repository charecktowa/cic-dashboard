"""Prepares public titles and their links for the semantic search."""

import hashlib
import unicodedata
from pathlib import Path

import polars as pl

from cic_dashboard.config import data_dir

# Same override as the app and the other scripts, so tests never touch the real data/.
DATA = data_dir()
TITLE_DOCUMENT_SCHEMA = {
    "title_id": pl.String,
    "title": pl.String,
    "source": pl.String,
    "year": pl.Int32,
    "level": pl.String,
    "person": pl.String,
    "lab": pl.String,
    "role": pl.String,
}


# Every column, so the order is total. unique() does not keep the order, and rows that tie on
# fewer keys (one title_id written two ways, or in two labs) came out differently on each run.
# The index build sorts with it too: prepare_index() keeps each title's first row.
DOCUMENT_ORDER = ["title_id", "source", "year", "level", "person", "role", "title", "lab"]


def normalize_title(title: str) -> str:
    """Normalizes case and whitespace, keeping accents and distinctive punctuation."""
    return " ".join(unicodedata.normalize("NFKC", title).casefold().split())


def title_id(title: str) -> str:
    """A reproducible id derived from the title, without publishing catalog ids."""
    return hashlib.sha256(normalize_title(title).encode("utf-8")).hexdigest()


def thesis_directors(thesis: dict) -> list[tuple[str | None, str | None]]:
    """(role, person) for each director of a thesis; one unlinked entry when it has none.

    A thesis without directors is still indexed, linked to its lab only.
    """
    directors: list[tuple[str | None, str | None]] = [
        (role, thesis.get(column))
        for role, column in (("Director 1", "director_1"), ("Director 2", "director_2"))
        if thesis.get(column)
    ]
    return directors or [(None, None)]


def collect_title_documents(data_dir: Path = DATA) -> pl.DataFrame:
    """One row per public title-person-source link, without student names.

    Theses are linked to their directors only; committees do not count as supervising
    experience. OpenAlex is left for a later phase because `openalex_works` only holds a
    selection of works by citations.
    """
    required = ("thesis_titles", "output_titles", "project_titles", "people")
    tables = {name: pl.read_parquet(data_dir / f"{name}.parquet") for name in required}
    labs = dict(tables["people"].select("person", "lab").iter_rows())
    rows: list[dict] = []

    def add(
        title: str | None,
        source: str,
        *,
        year: int | None = None,
        level: str | None = None,
        person: str | None = None,
        lab: str | None = None,
        role: str | None = None,
    ) -> None:
        if not title or not title.strip():
            return
        rows.append(
            {
                "title_id": title_id(title),
                "title": title.strip(),
                "source": source,
                "year": year,
                "level": level,
                "person": person,
                "lab": lab or labs.get(person),
                "role": role,
            }
        )

    for thesis in tables["thesis_titles"].iter_rows(named=True):
        for role, person in thesis_directors(thesis):
            add(
                thesis.get("title"),
                "Tesis",
                level=thesis.get("level"),
                person=person,
                lab=thesis.get("lab"),
                role=role,
            )

    for output in tables["output_titles"].iter_rows(named=True):
        add(
            output.get("title"),
            output.get("kind") or "Producción CIC",
            year=output.get("year"),
            person=output.get("person"),
            role="Autor",
        )

    for project in tables["project_titles"].iter_rows(named=True):
        years = project.get("years") or []
        add(
            project.get("title"),
            "Proyecto",
            year=max(years) if years else None,
            person=project.get("person"),
            role=project.get("role"),
        )

    return (
        pl.DataFrame(rows, schema=TITLE_DOCUMENT_SCHEMA)
        .unique()
        .sort(DOCUMENT_ORDER, nulls_last=True)
    )
