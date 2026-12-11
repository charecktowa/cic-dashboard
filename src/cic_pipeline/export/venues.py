"""Journals and conferences: by lab and by person, with spelling variants merged."""

import polars as pl

from cic_dashboard.text import words_expr


def keyed_venues(outputs: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Outputs with a journal or conference, and one name per way of spelling it.

    Spelling variants of the same venue (with or without accents, case, "&" or "and")
    share `venue_key` and are shown under their most frequent name.
    """
    scoped = (
        outputs.drop_nulls("venue")
        # "Intelligent & Fuzzy" and "Intelligent and Fuzzy" are the same journal. Only an "&"
        # between words: inside an acronym, as in ROC&C, it is not an "and".
        .with_columns(spelled=pl.col("venue").str.replace_all(r"\s&\s", " and "))
        .with_columns(venue_key=words_expr("spelled").list.join(" "))
        .drop("spelled")
    )
    names = scoped.group_by("venue_key").agg(venue=pl.col("venue").mode().first())
    return scoped, names


def count_venues(scoped: pl.DataFrame, names: pl.DataFrame, by: str) -> pl.DataFrame:
    """Outputs per venue, kind and `by`, with their first and last year."""
    return (
        scoped.group_by("venue_key", "kind", by)
        .agg(outputs=pl.col("product_id").n_unique(), first=pl.min("year"), last=pl.max("year"))
        .join(names, on="venue_key")
        .drop("venue_key")
    )


def venues(d: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Outputs per venue and kind, overall (null lab) and per lab."""
    scoped, names = keyed_venues(d["outputs"])
    overall = scoped.with_columns(lab=pl.lit(None, dtype=pl.String))
    per_lab = scoped.join(d["output_labs"].select("product_id", "lab"), on="product_id")
    return count_venues(pl.concat([overall, per_lab]), names, "lab")


def person_venues(d: dict[str, pl.DataFrame], kept: pl.DataFrame) -> pl.DataFrame:
    """Outputs of each person on the dashboard per venue and kind."""
    scoped, names = keyed_venues(d["outputs"])
    authors = (
        d["output_authors"]
        .join(d["people"].select("person_id", "person"), on="person_id")
        .join(kept, on="person")
        .select("product_id", "person")
    )
    return count_venues(scoped.join(authors, on="product_id"), names, "person")
