"""Genera data/title_embeddings.parquet desde la instantánea de títulos públicos.

Ejecutar en la máquina que tiene la llave de DashScope:

    uv run --env-file .env cic-title-index
"""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, wait
from pathlib import Path

import polars as pl

from cic_dashboard.llm.dashscope import DIMENSION, MAX_BATCH_SIZE, MODEL, DashScopeClient
from cic_pipeline.storage import publish, snapshot_lock
from cic_pipeline.title_documents import DATA, collect_title_documents

OUTPUT_NAME = "title_embeddings.parquet"
# Vectors already paid for in a run that did not finish. Hidden: the app never reads it,
# the export never prunes it and deploy/sync.sh never copies it.
CHECKPOINT_NAME = ".title-embeddings-checkpoint.parquet"
CHECKPOINT_EVERY = 25  # batches
MAX_CONCURRENT_REQUESTS = 4
VECTOR_COLUMNS = {"title_id", "embedding", "model", "dimension"}
EmbeddingBatch = Callable[[list[str]], list[list[float]]]


def nothing_to_embed(texts: list[str]) -> list[list[float]]:
    """Stands in for DashScope when every title already has a vector: never called."""
    return [[] for _ in texts]


def stored_vectors(path: Path) -> dict[str, list[float]]:
    """The vectors in `path` made with the current model and dimension, by title_id."""
    if not path.exists():
        return {}
    stored = pl.read_parquet(path)
    if not VECTOR_COLUMNS.issubset(stored.columns):
        return {}
    valid = (
        stored.filter((pl.col("model") == MODEL) & (pl.col("dimension") == DIMENSION))
        .select("title_id", "embedding")
        .unique("title_id")
    )
    return dict(valid.iter_rows())


def vector_table(vectors: dict[str, list[float]]) -> pl.DataFrame:
    """Vectors as a table with the model and dimension they were made with."""
    return pl.DataFrame(
        {
            "title_id": list(vectors),
            "embedding": pl.Series(list(vectors.values()), dtype=pl.List(pl.Float32)),
        },
        schema_overrides={"title_id": pl.String},
    ).with_columns(model=pl.lit(MODEL), dimension=pl.lit(DIMENSION, dtype=pl.Int16))


def save_checkpoint(vectors: dict[str, list[float]], data_dir: Path) -> None:
    """Keeps the vectors paid for so far; the hidden file is replaced whole."""
    if vectors:
        staging = data_dir / f"{CHECKPOINT_NAME}.tmp"
        vector_table(vectors).write_parquet(staging)
        staging.replace(data_dir / CHECKPOINT_NAME)


Batch = list[tuple[str, str]]  # (title_id, title)
BatchResult = tuple[Batch, list[list[float]]]


def missing_batches(documents: pl.DataFrame, vectors: dict[str, list[float]]) -> list[Batch]:
    """The titles without a stored vector, in batches of at most MAX_BATCH_SIZE."""
    unique_titles = documents.select("title_id", "title").unique(
        subset="title_id", keep="first", maintain_order=True
    )
    missing = [
        (title_id, title)
        for title_id, title in unique_titles.iter_rows()
        if title_id not in vectors
    ]
    return [
        missing[start : start + MAX_BATCH_SIZE] for start in range(0, len(missing), MAX_BATCH_SIZE)
    ]


def run_batch(embed: EmbeddingBatch, batch: Batch) -> BatchResult:
    """One paid call for `batch`, checked to return one vector per title."""
    batch_vectors = embed([title for _, title in batch])
    if len(batch_vectors) != len(batch):
        raise ValueError("El proveedor devolvió una cantidad inesperada de vectores")
    return batch, batch_vectors


def record(paid: dict[str, list[float]], future: Future[BatchResult]) -> None:
    """Adds the vectors of a finished batch to `paid`."""
    batch, batch_vectors = future.result()
    paid.update(
        (title_id, vector) for (title_id, _), vector in zip(batch, batch_vectors, strict=True)
    )


def keep_finished(
    futures: list[Future[BatchResult]], paid: dict[str, list[float]], data_dir: Path
) -> None:
    """After a failure: nothing new starts, the batches on their way finish (they are paid
    for), and every one that worked goes to the checkpoint for the next run."""
    for future in futures:
        future.cancel()
    wait(futures)
    for future in futures:
        if not future.cancelled() and future.exception() is None:
            record(paid, future)
    save_checkpoint(paid, data_dir)


def embed_missing(
    batches: list[Batch], embed: EmbeddingBatch, paid: dict[str, list[float]], data_dir: Path
) -> None:
    """Embeds `batches` concurrently into `paid`, checkpointing as it goes."""
    titles = sum(map(len, batches))
    futures: list[Future[BatchResult]] = []
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as pool:
        try:
            # Queued inside the try: an interrupt while queuing still keeps what finished.
            for batch in batches:
                futures.append(pool.submit(run_batch, embed, batch))
            # In the order they finish: a failed batch does not hide later ones that worked.
            for finished, future in enumerate(as_completed(futures), start=1):
                record(paid, future)
                if finished % CHECKPOINT_EVERY == 0 or finished == len(batches):
                    done = min(finished * MAX_BATCH_SIZE, titles)
                    print(f"Títulos vectorizados: {done:,}/{titles:,}")
                if finished % CHECKPOINT_EVERY == 0:
                    save_checkpoint(paid, data_dir)
        except BaseException:
            keep_finished(futures, paid, data_dir)
            raise
    if batches:
        # Before publishing, which can fail too (a full disk): the last batches are kept.
        save_checkpoint(paid, data_dir)


def build_title_index(
    data_dir: Path = DATA,
    *,
    embed_batch: EmbeddingBatch | None = None,
) -> pl.DataFrame:
    """Vectoriza títulos únicos y publica la tabla sin dejar archivos parciales.

    Sin `embed_batch`, DashScope con la llave del entorno, solo si hay títulos sin vector:
    entonces, sin llave, MissingKeyError. Si todos tienen vector, no hace falta la llave.

    Holds snapshot_lock() from reading the titles to publishing: an export cannot replace
    the snapshot in between and leave an index of titles that are gone. Vectors paid for in
    a run that fails are kept in CHECKPOINT_NAME and reused by the next run.
    """
    with snapshot_lock(data_dir):
        return _build(data_dir, embed_batch)


def _build(data_dir: Path, embed_batch: EmbeddingBatch | None) -> pl.DataFrame:
    documents = collect_title_documents(data_dir)
    if documents.is_empty():
        raise ValueError("No hay títulos públicos para indexar")

    checkpoint_path = data_dir / CHECKPOINT_NAME
    vectors = stored_vectors(data_dir / OUTPUT_NAME) | stored_vectors(checkpoint_path)

    batches = missing_batches(documents, vectors)
    # The key is only needed when some title has no stored vector yet.
    embed: EmbeddingBatch = embed_batch or (
        DashScopeClient.from_env().embed_texts if batches else nothing_to_embed
    )
    # Only this run's vectors: the published index already keeps the others.
    paid = stored_vectors(checkpoint_path)
    embed_missing(batches, embed, paid, data_dir)
    vectors |= paid

    meta = pl.read_parquet(data_dir / "meta.parquet")
    embedded = documents.with_columns(
        embedding=pl.Series(
            [vectors[title_id] for title_id in documents["title_id"].to_list()],
            dtype=pl.List(pl.Float32),
        ),
        model=pl.lit(MODEL),
        dimension=pl.lit(DIMENSION, dtype=pl.Int16),
        # La instantánea de la que salieron los vínculos: la app no usa un índice de otra.
        snapshot=pl.lit(meta["snapshot"][0]),
        # And the export itself, which tells apart two exports of the same day.
        generation=pl.lit(
            meta["generation"][0] if "generation" in meta.columns else None, dtype=pl.String
        ),
    ).sort(["title_id", "source", "year", "level", "person", "role"], nulls_last=True)

    publish({OUTPUT_NAME.removesuffix(".parquet"): embedded}, data_dir)
    checkpoint_path.unlink(missing_ok=True)
    return embedded


def main() -> None:
    """Entry point of `cic-title-index`."""
    index = build_title_index()
    print(
        f"Índice listo: {index.height:,} asociaciones, "
        f"{index['title_id'].n_unique():,} títulos únicos, "
        f"{OUTPUT_NAME} ({MODEL}, {DIMENSION} dimensiones)."
    )


if __name__ == "__main__":
    main()
