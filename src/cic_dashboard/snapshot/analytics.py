"""Queries over the snapshot: term matching, trends and distinctive terms (pure Polars)."""

import polars as pl

from cic_dashboard import text
from cic_dashboard.snapshot.store import last_complete_year, load


def idf() -> pl.DataFrame:
    """How informative each term is: rare terms weigh more than common ones."""
    titles = load("meta")["titles"][0]
    return load("term_df").select("term", "titles", idf=(pl.lit(titles) / pl.col("titles")).log())


def match(idea: str) -> tuple[list[str], pl.DataFrame, pl.DataFrame]:
    """Recognized terms of an idea, and the labs and people closest to it.

    For each term, a lab adds the share of its titles that use it times the
    term's rarity. A person adds log(1 + titles) times the rarity, so having
    many titles is not rewarded on its own.
    """
    weights = idf().filter(pl.col("term").is_in(text.terms(idea)))
    recognized = weights.sort("titles", descending=True)["term"].to_list()

    labs = (
        load("term_lab")
        .group_by("term", "lab")
        .agg(pl.sum("titles"))
        .join(weights.select("term", "idf"), on="term")
        .join(load("lab_titles").rename({"titles": "lab_titles"}), on="lab")
        .group_by("lab")
        .agg(
            score=(pl.col("titles") / pl.col("lab_titles") * pl.col("idf")).sum(),
            matched=pl.col("term").sort_by("titles", descending=True).head(4).str.join(", "),
        )
    )
    people = (
        load("term_person")
        .join(weights.select("term", "idf"), on="term")
        .group_by("person")
        .agg(
            score=(pl.col("titles").log1p() * pl.col("idf")).sum(),
            matched=pl.col("term").sort_by("titles", descending=True).head(4).str.join(", "),
        )
        .join(load("people").select("person", "lab"), on="person")
    )

    def scale(frame: pl.DataFrame) -> pl.DataFrame:
        top = frame["score"].max() or 1
        return frame.with_columns(affinity=(pl.col("score") / top * 100).round()).sort(
            "score", descending=True
        )

    return recognized, scale(labs), scale(people)


def rising_terms(window: int, min_titles: int, *, year: int | None = None) -> pl.DataFrame:
    """Change in the share of titles with each term between two windows ending in `year`.

    By default, the last complete year: a partial one would make the windows uneven.
    """
    if year is None:
        year = last_complete_year()
    period = (
        # Both ends: the catalog has titles after `year`, those of the partial one.
        pl.when(pl.col("year").is_between(year - window + 1, year))
        .then(pl.lit("recent"))
        .when(pl.col("year").is_between(year - 2 * window + 1, year - window))
        .then(pl.lit("before"))
    )
    sizes = dict(
        load("doc_year")
        .with_columns(period=period)
        .drop_nulls("period")
        .group_by("period")
        .agg(pl.sum("titles"))
        .iter_rows()
    )
    return (
        load("term_year")
        .with_columns(period=period)
        .drop_nulls("period")
        .group_by("term")
        .agg(
            recent=pl.col("titles").filter(pl.col("period") == "recent").sum(),
            before=pl.col("titles").filter(pl.col("period") == "before").sum(),
        )
        .filter((pl.col("recent") + pl.col("before")) >= min_titles)
        .with_columns(
            change=(
                pl.col("recent") / sizes.get("recent", 1)
                - pl.col("before") / sizes.get("before", 1)
            )
            * 100
        )
        # Tied terms go by name: group_by() returns them in any order, and the page's buttons
        # changed places from one rerun to the next.
        .sort("change", "term")
    )


def distinctive(counts: pl.DataFrame, n: int) -> pl.DataFrame:
    """The most distinctive terms of a set of (term, titles) counts."""
    total = load("meta")["titles"][0]
    own = max(counts["titles"].sum(), 1)
    return (
        counts.join(load("term_df").rename({"titles": "everywhere"}), on="term")
        .with_columns(lift=(pl.col("titles") / own) / (pl.col("everywhere") / total))
        .filter(pl.col("lift") > 1)
        .with_columns(score=pl.col("titles") * pl.col("lift").log())
        .sort("score", descending=True)
        .head(n)
    )


def unique_duos(pairs: pl.DataFrame) -> pl.DataFrame:
    """One row per unordered pair of people from person_pairs (person, other, theses).

    person_pairs keeps each person's top collaborators, so a pair can survive in only one
    direction: filtering on person < other would drop it. Both names are put in a fixed
    order instead, and repeats removed.
    """
    first = pl.min_horizontal("person", "other")
    second = pl.max_horizontal("person", "other")
    return (
        pairs.select(person=first, other=second, theses="theses")
        .unique(["person", "other"])
        .sort(["theses", "person", "other"], descending=[True, False, False])
    )
