"""Journals and conferences: by lab and by person, with spelling variants merged."""

import polars as pl

from cic_dashboard.text import words_expr


def keyed_venues(outputs: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Productos con revista o congreso, y un nombre por cada forma de escribirlo.

    Las variantes de escritura de una misma revista (con o sin acentos, mayúsculas, "&"
    o "and") comparten `venue_key` y se muestran con su nombre más frecuente.
    """
    scoped = (
        outputs.drop_nulls("venue")
        # "Intelligent & Fuzzy" y "Intelligent and Fuzzy" son la misma revista. Solo el "&"
        # entre palabras: dentro de una sigla, como ROC&C, no es un "and".
        .with_columns(spelled=pl.col("venue").str.replace_all(r"\s&\s", " and "))
        .with_columns(venue_key=words_expr("spelled").list.join(" "))
        .drop("spelled")
    )
    names = scoped.group_by("venue_key").agg(venue=pl.col("venue").mode().first())
    return scoped, names


def count_venues(scoped: pl.DataFrame, names: pl.DataFrame, by: str) -> pl.DataFrame:
    """Productos por revista o congreso, tipo y `by`, con su primer y último año."""
    return (
        scoped.group_by("venue_key", "kind", by)
        .agg(outputs=pl.col("product_id").n_unique(), first=pl.min("year"), last=pl.max("year"))
        .join(names, on="venue_key")
        .drop("venue_key")
    )


def venues(d: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Productos por revista o congreso y tipo, en total (lab nulo) y por laboratorio."""
    scoped, names = keyed_venues(d["outputs"])
    overall = scoped.with_columns(lab=pl.lit(None, dtype=pl.String))
    per_lab = scoped.join(d["output_labs"].select("product_id", "lab"), on="product_id")
    return count_venues(pl.concat([overall, per_lab]), names, "lab")


def person_venues(d: dict[str, pl.DataFrame], kept: pl.DataFrame) -> pl.DataFrame:
    """Productos de cada persona del tablero por revista o congreso y tipo."""
    scoped, names = keyed_venues(d["outputs"])
    authors = (
        d["output_authors"]
        .join(d["people"].select("person_id", "person"), on="person_id")
        .join(kept, on="person")
        .select("product_id", "person")
    )
    return count_venues(scoped.join(authors, on="product_id"), names, "person")
