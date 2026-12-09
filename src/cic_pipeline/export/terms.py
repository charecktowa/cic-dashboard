"""Titles as terms: each title's language, term counts and what is distinctive."""

import re

import polars as pl
from lingua import Language, LanguageDetectorBuilder

from cic_dashboard.text import is_content, words_expr
from cic_pipeline.export.labels import COMMITTEE

SIGNATURE_TERMS = 15
# Los términos raros dicen poco y son lo más parecido a la huella de un solo título.
MIN_TERM_TITLES = 3

# Los títulos del CIC están en español o en inglés: con solo esos dos candidatos, Lingua
# no confunde un título corto con otro idioma parecido.
LANGUAGES = {Language.SPANISH: "es", Language.ENGLISH: "en"}
# Una traducción al final, entre paréntesis o corchetes y de cuatro palabras o más, como en
# "Geocodificación de microblogs (Geocoding of microblogs based on ontologies)". El idioma es
# el de la parte original; un paréntesis corto o a media frase, como "(fuzzy controller)",
# es del título.
WORD_IN_BRACKETS = r"[^\s()\[\]]+"
TRANSLATION = re.compile(
    rf"\s*[(\[]\s*{WORD_IN_BRACKETS}(?:\s+{WORD_IN_BRACKETS}){{3,}}\s*[)\]]\s*$"
)


def documents(d: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Cada título como documento, con sus laboratorios y sus personas."""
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
    # Los temas de una persona salen de las tesis que dirige (no del comité),
    # de sus artículos y congresos, y de sus proyectos.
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
    """El título sin la traducción que a veces lleva al final."""
    return TRANSLATION.sub("", title) or title


def title_languages(titles: list[str]) -> list[str | None]:
    """ "es" o "en" para cada título; None si no tiene con qué decidir, como "2023"."""
    detector = LanguageDetectorBuilder.from_languages(*LANGUAGES).build()
    found = detector.detect_languages_in_parallel_of([original_title(t) for t in titles])
    return [LANGUAGES.get(language) if language else None for language in found]


def title_language(docs: pl.DataFrame) -> pl.DataFrame:
    """Títulos en inglés y títulos con idioma, por fuente, año y nivel (solo las tesis)."""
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
    """Conteos de títulos por término, nunca los títulos."""
    tokens = docs.select("doc_id", word=words_expr("title")).explode("word").drop_nulls("word")

    # Las palabras conservan su orden, así que las vecinas forman pares.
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

    # Términos distintivos: frecuentes en un laboratorio y raros en el resto,
    # puntuados como títulos × log(lift) para que un término exclusivo no sature.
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
