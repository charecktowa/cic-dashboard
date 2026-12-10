"""Presentable titles: the catalog's quotes and footnote marks removed on read."""

import polars as pl

# A pair of quotes wrapping the whole title, sometimes followed by a period:
# «"Robot de dos ruedas".» or «“Robot de dos ruedas”».
WRAPPING_QUOTES = r'^["“”](.*)["“”]\.?$'
# If the first inner quote closes, the outer ones were not a pair: «"A" contra "B"».
CLOSES_FIRST = r'^[^"“”]*(?:”|[^\s"“”]")'
# A trailing footnote marker, as in «Merger *», «CNNs*» or «"Título"*». After a single
# letter it is part of the name (the A* algorithm) and stays.
FOOTNOTE_MARK = r'(?:\s+|([\p{L}\p{N}]{2}|["”]))\*+$'


def tidy_title(column: str = "title") -> pl.Expr:
    """The title without wrapping quotes or a trailing footnote marker.

    Cleaned on read, not in the export: `title_id` hashes the raw title, so changing it in
    the snapshot would force its embeddings to be recomputed. Inner quotes, as in
    «el método "Density Functional Theory"», stay.
    """

    def without_footnote(title: pl.Expr) -> pl.Expr:
        return title.str.replace(FOOTNOTE_MARK, "${1}").str.strip_chars()

    # The marker can sit outside the quotes («"Título" *») or inside them («"Merger *"»).
    title = without_footnote(pl.col(column).str.strip_chars())
    inner = title.str.replace(WRAPPING_QUOTES, "${1}").str.strip_chars()
    paired = title.str.contains(WRAPPING_QUOTES) & ~inner.str.contains(CLOSES_FIRST)
    unwrapped = pl.when(paired & (inner != "")).then(inner).otherwise(title)
    return without_footnote(unwrapped).alias(column)


def tidy_titles(frame: pl.DataFrame) -> pl.DataFrame:
    """The table with its `title` column, if any, passed through tidy_title()."""
    return frame.with_columns(tidy_title()) if "title" in frame.columns else frame
