"""Curated, semantics-safe Polars views over the snapshot Parquet tables.

Raw snapshot tables carry domain conventions that are easy to misread when queried directly:
- `people.parquet` includes external thesis advisors with `lab IS NULL`; CIC staff are the rows
  with a non-null `lab`.
- `people.doctorate` and `people.masters` count every thesis participation (direction + committee),
  not theses directed (`advisor_roles.parquet` filtered to Director 1 / Director 2).
- Missing links in `snii.parquet` or `openalex_authors.parquet` must stay `null`, never `0`.
- `totals.parquet` holds deduplicated CIC-wide counts, whereas summing `lab_stats` double-counts
  shared works across laboratories.

These views centralize those rules once so chat tools (and future chart or SQL layers) read one
consistent, clean representation.
"""

import polars as pl

from cic_dashboard.domain import ROLES
from cic_dashboard.snapshot.store import load, load_optional

DIRECTOR_ROLES = ROLES[:2]
# Canonical display order for SNII levels, highest distinction first.
SNII_LEVEL_ORDER = ("Emérito", "Nivel III", "Nivel II", "Nivel I", "Candidato")


def _directed_theses_by_person() -> pl.DataFrame:
    """Counts theses directed (Director 1 or Director 2) per person, total and by level."""
    directed = load("advisor_roles").filter(pl.col("role").is_in(DIRECTOR_ROLES))
    if directed.is_empty():
        return pl.DataFrame(
            schema={
                "person": pl.String,
                "theses_directed": pl.Int64,
                "theses_directed_masters": pl.Int64,
                "theses_directed_doctorate": pl.Int64,
            }
        )
    return directed.group_by("person").agg(
        theses_directed=pl.col("theses").sum().cast(pl.Int64),
        theses_directed_masters=pl.col("theses")
        .filter(pl.col("level") == "Maestría")
        .sum()
        .cast(pl.Int64),
        theses_directed_doctorate=pl.col("theses")
        .filter(pl.col("level") == "Doctorado")
        .sum()
        .cast(pl.Int64),
    )


def people_view() -> pl.DataFrame:
    """One row per CIC staff member (`lab IS NOT NULL`), joined with directed theses, SNII, and
    OpenAlex totals. Missing SNII or OpenAlex links remain `null`, never zero.
    """
    staff = (
        load("people")
        .filter(pl.col("lab").is_not_null())
        .select(
            "person",
            "lab",
            outputs=pl.col("outputs").cast(pl.Int64),
            articles=pl.col("articles").cast(pl.Int64),
            conferences=pl.col("conferences").cast(pl.Int64),
            projects=pl.col("projects").cast(pl.Int64),
            projects_led=pl.col("projects_led").cast(pl.Int64),
        )
    )
    theses = _directed_theses_by_person()
    view = staff.join(theses, on="person", how="left").with_columns(
        pl.col("theses_directed").fill_null(0),
        pl.col("theses_directed_masters").fill_null(0),
        pl.col("theses_directed_doctorate").fill_null(0),
    )

    snii = load_optional("snii")
    if snii is not None:
        view = view.join(snii.select("person", snii_level="level"), on="person", how="left")
    else:
        view = view.with_columns(snii_level=pl.lit(None, dtype=pl.String))

    openalex = load_optional("openalex_authors")
    if openalex is not None:
        view = view.join(
            openalex.select(
                "person",
                openalex_works=pl.col("works_count").cast(pl.Int64),
                openalex_citations=pl.col("cited_by_count").cast(pl.Int64),
                openalex_h_index=pl.col("h_index").cast(pl.Int64),
            ),
            on="person",
            how="left",
        )
    else:
        view = view.with_columns(
            openalex_works=pl.lit(None, dtype=pl.Int64),
            openalex_citations=pl.lit(None, dtype=pl.Int64),
            openalex_h_index=pl.lit(None, dtype=pl.Int64),
        )

    return view.select(
        "person",
        "lab",
        "snii_level",
        "theses_directed",
        "theses_directed_masters",
        "theses_directed_doctorate",
        "outputs",
        "articles",
        "conferences",
        "projects",
        "projects_led",
        "openalex_works",
        "openalex_citations",
        "openalex_h_index",
    ).sort("person")


def cic_totals_view() -> pl.DataFrame:
    """Deduplicated CIC-wide totals from `totals.parquet` (`metric`, `value`).

    Handles both newer (`metric`, `value`) and older (`metrica`, `valor`) snapshot schemas.
    """
    raw = load("totals")
    metric_col, value_col = raw.columns[0], raw.columns[1]
    return raw.select(metric=pl.col(metric_col), value=pl.col(value_col).cast(pl.Int64))


def lab_signature_view(lab: str) -> pl.DataFrame:
    """Most distinctive title terms for `lab`, sorted by descending signature score."""
    signature = load_optional("signature")
    if signature is None or signature.is_empty():
        return pl.DataFrame(
            schema={
                "term": pl.String,
                "here": pl.Int64,
                "everywhere": pl.Int64,
                "lift": pl.Float64,
                "score": pl.Float64,
            }
        )
    return (
        signature.filter(pl.col("lab") == lab)
        .select(
            "term",
            here=pl.col("here").cast(pl.Int64),
            everywhere=pl.col("everywhere").cast(pl.Int64),
            lift=pl.col("lift").cast(pl.Float64),
            score=pl.col("score").cast(pl.Float64),
        )
        .sort(["score", "term"], descending=[True, False])
    )


def language_summary_view() -> pl.DataFrame:
    """Title language rollup per work source (`source`, `titles`, `english`, `english_pct`)."""
    lang = load_optional("language")
    if lang is None or lang.is_empty():
        return pl.DataFrame(
            schema={
                "source": pl.String,
                "titles": pl.Int64,
                "english": pl.Int64,
                "english_pct": pl.Float64,
            }
        )
    grouped = (
        lang.group_by("source")
        .agg(
            titles=pl.col("titles").sum().cast(pl.Int64),
            english=pl.col("english").sum().cast(pl.Int64),
        )
        .filter(pl.col("titles") > 0)
        .with_columns(
            english_pct=(pl.col("english") / pl.col("titles") * 100.0).round(1),
        )
        .sort("source")
    )
    return grouped


def yearly_outputs_view(*, lab: str | None = None, person: str | None = None) -> pl.DataFrame:
    """Yearly CIC catalog publications (`year`, `articles`, `conferences`, `outputs`).

    Encapsulates the `lab IS NULL` convention: when both `lab` and `person` are `None`, reads
    the deduplicated CIC-wide rows of `outputs_by_year.parquet`.
    """
    empty = pl.DataFrame(
        schema={
            "year": pl.Int64,
            "articles": pl.Int64,
            "conferences": pl.Int64,
            "outputs": pl.Int64,
        }
    )
    if person is not None:
        raw = load("person_year").filter(pl.col("person") == person)
    elif lab is not None:
        raw = load("outputs_by_year").filter(pl.col("lab") == lab)
    else:
        raw = load("outputs_by_year").filter(pl.col("lab").is_null())
    if raw.is_empty():
        return empty
    return (
        raw.group_by("year")
        .agg(
            articles=pl.col("outputs").filter(pl.col("kind") == "Artículo").sum().cast(pl.Int64),
            conferences=pl.col("outputs").filter(pl.col("kind") == "Congreso").sum().cast(pl.Int64),
            outputs=pl.col("outputs").sum().cast(pl.Int64),
        )
        .with_columns(pl.col("year").cast(pl.Int64))
        .sort("year")
    )


def openalex_yearly_view(person: str) -> pl.DataFrame | None:
    """Yearly OpenAlex works and citations for one person (`year`, `works`, `citations`).

    Returns `None` if `openalex_years.parquet` is absent in the snapshot.
    """
    raw = load_optional("openalex_years")
    if raw is None:
        return None
    mine = raw.filter(pl.col("person") == person)
    if mine.is_empty():
        return pl.DataFrame(schema={"year": pl.Int64, "works": pl.Int64, "citations": pl.Int64})
    return (
        mine.group_by("year")
        .agg(
            works=pl.col("works").sum().cast(pl.Int64),
            citations=pl.col("citations").sum().cast(pl.Int64),
        )
        .with_columns(pl.col("year").cast(pl.Int64))
        .sort("year")
    )


def catalog_venues_view(*, lab: str | None = None, person: str | None = None) -> pl.DataFrame:
    """Top CIC catalog venues (`venue`, `articles`, `conferences`, `outputs`, `first`, `last`).

    Uses `lab IS NULL` for deduplicated CIC-wide totals when both `lab` and `person` are `None`.
    """
    empty = pl.DataFrame(
        schema={
            "venue": pl.String,
            "articles": pl.Int64,
            "conferences": pl.Int64,
            "outputs": pl.Int64,
            "first": pl.Int64,
            "last": pl.Int64,
        }
    )
    if person is not None:
        raw = load("person_venues").filter(pl.col("person") == person)
    elif lab is not None:
        raw = load("venues").filter(pl.col("lab") == lab)
    else:
        raw = load("venues").filter(pl.col("lab").is_null())
    if raw.is_empty():
        return empty
    return (
        raw.group_by("venue")
        .agg(
            articles=pl.col("outputs").filter(pl.col("kind") == "Artículo").sum().cast(pl.Int64),
            conferences=pl.col("outputs").filter(pl.col("kind") == "Congreso").sum().cast(pl.Int64),
            outputs=pl.col("outputs").sum().cast(pl.Int64),
            first=pl.col("first").min().cast(pl.Int64),
            last=pl.col("last").max().cast(pl.Int64),
        )
        .sort(["outputs", "venue"], descending=[True, False])
    )


def openalex_venues_view(
    *, lab: str | None = None, person: str | None = None
) -> pl.DataFrame | None:
    """Top OpenAlex venues (`venue`, `works`) for a person, a lab, or all of CIC (`lab IS NULL`).

    Returns `None` if the corresponding OpenAlex venue table is absent in the snapshot.
    """
    if person is not None:
        raw = load_optional("openalex_venues")
        if raw is None:
            return None
        scoped = raw.filter(pl.col("person") == person)
    else:
        raw = load_optional("openalex_cic_venues")
        if raw is None:
            return None
        scoped = raw.filter(pl.col("lab").is_null() if lab is None else pl.col("lab") == lab)
    if scoped.is_empty():
        return pl.DataFrame(schema={"venue": pl.String, "works": pl.Int64})
    return (
        scoped.group_by("venue")
        .agg(works=pl.col("works").sum().cast(pl.Int64))
        .sort(["works", "venue"], descending=[True, False])
    )
