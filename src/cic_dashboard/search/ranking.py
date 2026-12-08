"""El orden de los títulos: coseno con la idea, fusión con BM25 y el reranker."""

import numpy as np
import polars as pl

from cic_dashboard.search.corpus import bm25_scores
from cic_dashboard.search.index import TitleIndex

RRF_K = 60


def rank_titles(index: TitleIndex, query_vector: list[float]) -> pl.DataFrame:
    """Ordena títulos únicos por similitud coseno con la consulta."""
    if index.titles.is_empty():
        return pl.DataFrame(schema={"title_id": pl.String, "score": pl.Float64, "rank": pl.UInt32})
    query = np.asarray(query_vector, dtype=np.float32)
    if query.ndim != 1 or index.unit_vectors.shape[1] != query.size:
        raise ValueError("La dimensión del vector de consulta no coincide con el índice")
    query_norm = float(np.linalg.norm(query))
    if query_norm == 0:
        raise ValueError("Los embeddings deben tener norma distinta de cero")
    scores = index.unit_vectors @ (query / query_norm)
    order = np.lexsort((np.asarray(index.titles["title_id"]), -scores))
    return index.titles[order.tolist()].with_columns(
        score=pl.Series(scores[order], dtype=pl.Float64),
        rank=pl.Series(range(1, len(order) + 1), dtype=pl.UInt32),
    )


def hybrid_rank_titles(index: TitleIndex, query: str, query_vector: list[float]) -> pl.DataFrame:
    """Fusiona los rankings semántico y BM25 sin mezclar sus escalas de puntuación."""
    semantic = rank_titles(index, query_vector)
    if semantic.is_empty():
        return semantic.with_columns(
            semantic_score=pl.Series([], dtype=pl.Float64),
            bm25_score=pl.Series([], dtype=pl.Float64),
        )

    # BM25 sale en el orden del índice; se reordena al del ranking semántico.
    positions = {title_id: i for i, title_id in enumerate(index.titles["title_id"].to_list())}
    title_ids = semantic["title_id"].to_list()
    lexical_scores = bm25_scores(query, index.corpus)[[positions[t] for t in title_ids]]
    lexical_order = np.lexsort((np.asarray(title_ids), -lexical_scores))
    lexical_ranks = {
        title_ids[index]: rank
        for rank, index in enumerate(lexical_order, start=1)
        if lexical_scores[index] > 0
    }
    semantic_ranks = dict(zip(title_ids, semantic["rank"].to_list(), strict=True))
    fused_scores = [
        1 / (RRF_K + semantic_ranks[title_id])
        + (1 / (RRF_K + lexical_ranks[title_id]) if title_id in lexical_ranks else 0)
        for title_id in title_ids
    ]
    order = np.lexsort((np.asarray(title_ids), -np.asarray(fused_scores)))
    return semantic[order.tolist()].with_columns(
        semantic_score=pl.col("score"),
        bm25_score=pl.Series(lexical_scores[order], dtype=pl.Float64),
        score=pl.Series(np.asarray(fused_scores)[order], dtype=pl.Float64),
        rank=pl.Series(range(1, len(order) + 1), dtype=pl.UInt32),
    )


def apply_rerank(ranked: pl.DataFrame, rerank_results: list[tuple[int, float]]) -> pl.DataFrame:
    """Reordena la ventana de candidatos conservando el ranking híbrido fuera de ella.

    Dentro de la ventana, `score` pasa a ser la relevancia del reranker, para que la afinidad
    siga el nuevo orden; fuera de ella, recommend() no lee nada (EVIDENCE_LIMIT es la ventana).
    """
    if not rerank_results:
        return ranked
    # El orden lo da la relevancia, aunque la API no la devolviera ordenada.
    rerank_results = sorted(rerank_results, key=lambda result: -result[1])
    candidate_count = len(rerank_results)
    if candidate_count > ranked.height:
        raise ValueError("El reranker devolvió más candidatos que el ranking original")
    indices = [index for index, _ in rerank_results]
    if len(set(indices)) != candidate_count or any(
        index < 0 or index >= candidate_count for index in indices
    ):
        raise ValueError("El reranker devolvió índices inválidos")

    order = indices + list(range(candidate_count, ranked.height))
    scores_by_index = dict(rerank_results)
    reranked = ranked[order].with_columns(
        rerank_score=pl.Series([scores_by_index.get(index) for index in order], dtype=pl.Float64),
        rank=pl.Series(range(1, ranked.height + 1), dtype=pl.UInt32),
    )
    return reranked.with_columns(score=pl.coalesce("rerank_score", "score"))
