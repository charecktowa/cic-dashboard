"""The title index with its vectors, validated and prepared once for every search."""

import datetime
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from cic_dashboard.llm.dashscope import DIMENSION, MODEL
from cic_dashboard.search.corpus import Corpus

INDEX_COLUMNS = {"title_id", "title", "embedding", "model", "dimension", "source", "person", "lab"}


def validate_index(index: pl.DataFrame) -> None:
    """Fails before calling the API if the index does not match the current model."""
    missing = INDEX_COLUMNS - set(index.columns)
    if missing:
        raise ValueError(f"The semantic index is missing columns: {', '.join(sorted(missing))}")
    models = set(index["model"].drop_nulls().unique().to_list())
    dimensions = set(index["dimension"].drop_nulls().unique().to_list())
    if models != {MODEL} or dimensions != {DIMENSION}:
        raise ValueError("The semantic index's model or dimension is not compatible")


@dataclass(frozen=True)
class TitleIndex:
    """The index ready to search. Whatever does not depend on the idea is prepared once.

    Each search only multiplies the matrix by the idea's vector and walks the precomputed
    terms: that is how several simultaneous searches fit in a 512 MB container.
    """

    links: pl.DataFrame
    titles: pl.DataFrame
    unit_vectors: np.ndarray
    corpus: Corpus
    # The snapshot it was built from; None in an index older than this column.
    snapshot: datetime.date | None = None
    # The export it was built from (meta.generation); None in an index older than the column.
    generation: str | None = None


def prepare_index(index: pl.DataFrame, *, expected_width: int = DIMENSION) -> TitleIndex:
    """Validates the index and precomputes the unit vectors and the terms of each title.

    `expected_width` is the model's: only tests of the ranking math, with short hand-made
    vectors, pass another.
    """
    validate_index(index)
    unique = index.unique(subset="title_id", keep="first", maintain_order=True)
    embeddings = unique["embedding"]
    widths = embeddings.list.len().unique()
    if unique.height and (widths.len() != 1 or widths[0] is None):
        raise ValueError("The index vectors do not all have the same dimension")
    width = widths[0] if unique.height else 0
    if unique.height and width != expected_width:
        # Caught here, before a search pays for the embedding of an idea that could not be
        # compared with these vectors.
        raise ValueError("The index vectors do not have the model's dimension")
    # Polars to NumPy without Python lists: .to_list() creates one Python float per value,
    # over 250 MB with the real index, and the container is capped at 512 MB.
    matrix = embeddings.list.to_array(width).to_numpy().astype(np.float32).reshape(-1, width)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Embeddings must have a non-zero norm")
    titles = unique.select("title_id", "title")
    return TitleIndex(
        links=index.select(
            "title_id",
            "title",
            "source",
            "person",
            "lab",
            role=pl.col("role") if "role" in index.columns else pl.lit(None, dtype=pl.String),
            year=pl.col("year") if "year" in index.columns else pl.lit(None, dtype=pl.Int32),
        ),
        titles=titles,
        unit_vectors=matrix / norms,
        corpus=Corpus.of(titles["title"].to_list()),
        snapshot=first(index, "snapshot"),
        generation=first(index, "generation"),
    )


def first(index: pl.DataFrame, column: str) -> Any:
    """The column's first value; None when the index is empty or older than the column."""
    return index[column][0] if column in index.columns and index.height else None
