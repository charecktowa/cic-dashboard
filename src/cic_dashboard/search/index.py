"""El índice de títulos con sus vectores, validado y preparado una vez para todas las búsquedas."""

import datetime
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from cic_dashboard.llm.dashscope import DIMENSION, MODEL
from cic_dashboard.search.corpus import Corpus

INDEX_COLUMNS = {"title_id", "title", "embedding", "model", "dimension", "source", "person", "lab"}


def validate_index(index: pl.DataFrame) -> None:
    """Falla antes de llamar a la API si el índice no corresponde al modelo actual."""
    missing = INDEX_COLUMNS - set(index.columns)
    if missing:
        raise ValueError(f"Al índice semántico le faltan columnas: {', '.join(sorted(missing))}")
    models = set(index["model"].drop_nulls().unique().to_list())
    dimensions = set(index["dimension"].drop_nulls().unique().to_list())
    if models != {MODEL} or dimensions != {DIMENSION}:
        raise ValueError("El modelo o la dimensión del índice semántico no son compatibles")


@dataclass(frozen=True)
class TitleIndex:
    """El índice listo para buscar. Lo que no depende de la idea se prepara una vez.

    Cada búsqueda solo multiplica la matriz por el vector de la idea y recorre los términos
    ya calculados: así varias búsquedas simultáneas caben en un contenedor de 512 MB.
    """

    links: pl.DataFrame
    titles: pl.DataFrame
    unit_vectors: np.ndarray
    corpus: Corpus
    # La instantánea con la que se construyó; None en un índice anterior a esta columna.
    snapshot: datetime.date | None = None
    # The export it was built from (meta.generation); None in an index older than the column.
    generation: str | None = None


def prepare_index(index: pl.DataFrame, *, expected_width: int = DIMENSION) -> TitleIndex:
    """Valida el índice y precalcula los vectores unitarios y los términos de cada título.

    `expected_width` is the model's: only tests of the ranking math, with short hand-made
    vectors, pass another.
    """
    validate_index(index)
    unique = index.unique(subset="title_id", keep="first", maintain_order=True)
    embeddings = unique["embedding"]
    widths = embeddings.list.len().unique()
    if unique.height and (widths.len() != 1 or widths[0] is None):
        raise ValueError("Los vectores del índice no tienen todos la misma dimensión")
    width = widths[0] if unique.height else 0
    if unique.height and width != expected_width:
        # Caught here, before a search pays for the embedding of an idea that could not be
        # compared with these vectors.
        raise ValueError("Los vectores del índice no tienen la dimensión del modelo")
    # De Polars a NumPy sin pasar por listas de Python: .to_list() crea un float de Python por
    # valor, más de 250 MB con el índice real, y el contenedor tiene un límite de 512 MB.
    matrix = embeddings.list.to_array(width).to_numpy().astype(np.float32).reshape(-1, width)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Los embeddings deben tener norma distinta de cero")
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
