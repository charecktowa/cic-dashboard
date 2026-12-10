"""Titles as terms: each title's language, term counts and what is distinctive."""

import re

import polars as pl
from lingua import Language, LanguageDetectorBuilder

from cic_dashboard.text import is_content, words_expr
from cic_pipeline.export.labels import COMMITTEE

SIGNATURE_TERMS = 15
# Rare terms say little and are the closest thing to a single title's fingerprint.
MIN_TERM_TITLES = 3

# CIC titles are in Spanish or English: with only those two candidates, Lingua does not
# mistake a short title for a similar language.
LANGUAGES = {Language.SPANISH: "es", Language.ENGLISH: "en"}
# A trailing translation in parentheses or brackets, four words or longer, as in
# "Geocodificación de microblogs (Geocoding of microblogs based on ontologies)". The language
# is the original part's; a short or mid-sentence parenthesis, like "(fuzzy controller)",
# belongs to the title.
WORD_IN_BRACKETS = r"[^\s()\[\]]+"
TRANSLATION = re.compile(
    rf"\s*[(\[]\s*{WORD_IN_BRACKETS}(?:\s+{WORD_IN_BRACKETS}){{3,}}\s*[)\]]\s*$"
)


def documents(d: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Each title as a document, with its labs and its people."""
    docs = pl.concat(
        [
            d["theses"].select(
                doc_id=pl.format("thesis-{}", "thesis_id"),
                source=pl.lit("Tesis"),
                title="title",
                year=pl.lit(None, dtype=pl.Int32),
                level="level",
            ),
            d["outputs"].select(
                doc_id=pl.format("output-{}", "product_id"),
                source="kind",
                title="title",
                year=pl.col("year").cast(pl.Int32),
                level=pl.lit(None, dtype=pl.String),
            ),
            d["projects"].select(
                doc_id=pl.format("project-{}", "project_id"),
                source=pl.lit("Proyecto"),
                title="title",
                year=pl.col("year").cast(pl.Int32),
                level=pl.lit(None, dtype=pl.String),
            ),
        ]
    )
    doc_labs = pl.concat(
        [
            d["theses"].select(doc_id=pl.format("thesis-{}", "thesis_id"), lab="lab").drop_nulls(),
            d["output_labs"].select(doc_id=pl.format("output-{}", "product_id"), lab="lab"),
            d["project_labs"].select(doc_id=pl.format("project-{}", "project_id"), lab="lab"),
        ]
    ).unique()
    # A person's topics come from the theses they direct (not the committee ones),
    # their articles and conference papers, and their projects.
    doc_people = pl.concat(
        [
            d["participations"]
            .filter(pl.col("role") != COMMITTEE)
            .select(doc_id=pl.format("thesis-{}", "thesis_id"), person_id="person_id"),
            d["output_authors"].select(
                doc_id=pl.format("output-{}", "product_id"), person_id="person_id"
            ),
            d["project_members"].select(
                doc_id=pl.format("project-{}", "project_id"), person_id="person_id"
            ),
        ]
    ).unique()
    return {"docs": docs, "doc_labs": doc_labs, "doc_people": doc_people}


def original_title(title: str) -> str:
    """The title without the translation it sometimes carries at the end."""
    return TRANSLATION.sub("", title) or title


def title_languages(titles: list[str]) -> list[str | None]:
    """'es' or 'en' for each title; None if there is nothing to decide by, as in '2023'."""
    detector = LanguageDetectorBuilder.from_languages(*LANGUAGES).build()
    found = detector.detect_languages_in_parallel_of([original_title(t) for t in titles])
    return [LANGUAGES.get(language) if language else None for language in found]


def title_language(docs: pl.DataFrame) -> pl.DataFrame:
    """English titles and titles with a language, per source, year and level (theses only)."""
    titled = docs.drop_nulls("title")
    return (
        titled.with_columns(
            language=pl.Series(title_languages(titled["title"].to_list()), dtype=pl.String)
        )
        .drop_nulls("language")
        .group_by("source", "year", "level")
        .agg(english=(pl.col("language") == "en").sum(), titles=pl.len())
    )


def term_tables(
    docs: pl.DataFrame,
    doc_labs: pl.DataFrame,
    doc_people: pl.DataFrame,
    people: pl.DataFrame,
    kept: pl.DataFrame,
) -> dict[str, pl.DataFrame]:
    """Title counts per term, never the titles."""
    tokens = docs.select("doc_id", word=words_expr("title")).explode("word").drop_nulls("word")

    # Words keep their order, so neighbors form pairs.
    content = tokens.filter(pl.col("word").map_elements(is_content, return_dtype=pl.Boolean))
    pairs = (
        content.with_columns(following=pl.col("word").shift(-1).over("doc_id"))
        .drop_nulls("following")
        .select("doc_id", term=pl.col("word") + " " + pl.col("following"))
    )
    doc_terms = pl.concat([content.select("doc_id", term="word"), pairs]).unique()
    term_df = (
        doc_terms.group_by("term").agg(titles=pl.len()).filter(pl.col("titles") >= MIN_TERM_TITLES)
    )
    doc_terms = doc_terms.join(term_df.select("term"), on="term")

    term_year = (
        doc_terms.join(docs.select("doc_id", "source", "year"), on="doc_id")
        .group_by("term", "source", "year")
        .agg(titles=pl.len())
    )
    term_lab = (
        doc_terms.join(docs.select("doc_id", "source"), on="doc_id")
        .join(doc_labs, on="doc_id")
        .group_by("term", "source", "lab")
        .agg(titles=pl.len())
    )
    person_docs = doc_people.join(people.select("person_id", "person"), on="person_id").join(
        kept, on="person"
    )
    term_person = (
        doc_terms.join(person_docs, on="doc_id").group_by("term", "person").agg(titles=pl.len())
    )
    lab_titles = doc_labs.group_by("lab").agg(titles=pl.len())
    person_titles = person_docs.group_by("person").agg(titles=pl.n_unique("doc_id"))

    # Distinctive terms: frequent in one lab and rare elsewhere, scored as
    # titles × log(lift) so an exclusive term does not saturate.
    signature = (
        doc_terms.join(doc_labs, on="doc_id")
        .group_by("lab", "term")
        .agg(here=pl.len())
        .filter(pl.col("here") >= 4)
        .join(term_df.rename({"titles": "everywhere"}), on="term")
        .join(lab_titles.rename({"titles": "lab_titles"}), on="lab")
        .with_columns(
            lift=((pl.col("here") + 1) / (pl.col("lab_titles") + 1))
            / ((pl.col("everywhere") + 1) / (docs.height + 1))
        )
        .with_columns(score=pl.col("here") * pl.col("lift").log())
        .sort(["score", "term"], descending=[True, False])
        .group_by("lab", maintain_order=True)
        .head(SIGNATURE_TERMS)
        .drop("lab_titles")
    )
    return {
        "term_df": term_df,
        "term_year": term_year,
        "term_lab": term_lab,
        "term_person": term_person,
        "lab_titles": lab_titles,
        "person_titles": person_titles,
        "doc_year": docs.group_by("source", "year").agg(titles=pl.len()),
        "language": title_language(docs),
        "signature": signature,
    }
