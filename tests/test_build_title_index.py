"""Building the index reuses vectors and never publishes a partial state."""

import threading
from pathlib import Path

import polars as pl
import pytest

from cic_dashboard.llm.dashscope import DIMENSION, MAX_BATCH_SIZE, MODEL
from cic_pipeline import title_index
from cic_pipeline.title_documents import collect_title_documents
from cic_pipeline.title_index import CHECKPOINT_NAME, OUTPUT_NAME, build_title_index


def test_build_title_index_embeds_unique_titles_and_keeps_relationships(
    tables: dict[str, pl.DataFrame], tmp_path: Path
) -> None:
    data_dir = _copy_tables(tmp_path)
    calls: list[list[str]] = []

    def embed_batch(texts: list[str]) -> list[list[float]]:
        calls.append(texts)
        return [[float(index + 1)] * DIMENSION for index, _ in enumerate(texts)]

    index = build_title_index(data_dir, embed_batch=embed_batch)
    assert sum(map(len, calls)) == index["title_id"].n_unique()
    assert max(map(len, calls)) <= 20
    assert index["embedding"].dtype == pl.List(pl.Float32)
    assert index["model"].unique().to_list() == [MODEL]
    assert index["dimension"].unique().to_list() == [DIMENSION]
    meta = pl.read_parquet(data_dir / "meta.parquet")
    assert index["snapshot"].unique().to_list() == meta["snapshot"].to_list()
    assert (
        index.filter(pl.col("source") == "Tesis")["role"]
        .drop_nulls()
        .is_in(["Director 1", "Director 2"])
        .all()
    )
    assert pl.read_parquet(data_dir / OUTPUT_NAME).equals(index)


def test_build_title_index_reuses_compatible_vectors(
    tables: dict[str, pl.DataFrame], tmp_path: Path
) -> None:
    data_dir = _copy_tables(tmp_path)
    old = build_title_index(data_dir, embed_batch=lambda texts: [[0.5] * DIMENSION for _ in texts])

    def unexpected_call(texts: list[str]) -> list[list[float]]:
        pytest.fail(f"the index embedded {len(texts)} titles again")

    reused = build_title_index(data_dir, embed_batch=unexpected_call)
    assert reused.equals(old)


def test_failed_build_preserves_previous_index(
    tables: dict[str, pl.DataFrame], tmp_path: Path
) -> None:
    data_dir = _copy_tables(tmp_path)
    previous = pl.DataFrame({"marker": ["previous index"]})
    previous.write_parquet(data_dir / OUTPUT_NAME)

    def fail(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("simulated failure")

    with pytest.raises(RuntimeError, match="simulated"):
        build_title_index(data_dir, embed_batch=fail)
    assert pl.read_parquet(data_dir / OUTPUT_NAME).equals(previous)


def vector_for(title: str) -> list[float]:
    """A vector of its own for each title, so a reused vector can be told from a new one."""
    return [float(sum(map(ord, title)) % 997 + 1)] + [0.0] * (DIMENSION - 1)


def embed_each(texts: list[str]) -> list[list[float]]:
    return [vector_for(title) for title in texts]


def test_an_interrupted_build_does_not_pay_twice(
    tables: dict[str, pl.DataFrame], tmp_path: Path
) -> None:
    data_dir = _copy_tables(tmp_path)
    titles = pl.read_parquet(data_dir / "thesis_titles.parquet")["title"]

    def fail_at_the_end(texts: list[str]) -> list[list[float]]:
        if titles[-1] in texts:
            raise RuntimeError("the network dropped")
        return embed_each(texts)

    with pytest.raises(RuntimeError, match="network"):
        build_title_index(data_dir, embed_batch=fail_at_the_end)
    checkpoint = pl.read_parquet(data_dir / CHECKPOINT_NAME)
    assert not checkpoint.is_empty()
    assert not (data_dir / OUTPUT_NAME).exists()

    paid_again: list[str] = []

    def record(texts: list[str]) -> list[list[float]]:
        paid_again.extend(texts)
        return [[-1.0] * DIMENSION for _ in texts]

    index = build_title_index(data_dir, embed_batch=record)
    # Only what the checkpoint lacks is paid again, and the checkpoint is gone.
    assert len(paid_again) == index["title_id"].n_unique() - checkpoint.height
    assert not (data_dir / CHECKPOINT_NAME).exists()
    # The vectors from the checkpoint are the ones that were saved, not new ones.
    saved = dict(checkpoint.select("title_id", "embedding").iter_rows())
    published = index.filter(pl.col("title_id").is_in(list(saved))).unique("title_id")
    for title_id, title, embedding in published.select("title_id", "title", "embedding").rows():
        assert embedding == pytest.approx(saved[title_id])
        assert saved[title_id] == pytest.approx(vector_for(title))


def test_a_failed_batch_does_not_lose_the_ones_that_finished_after_it(
    tables: dict[str, pl.DataFrame], tmp_path: Path
) -> None:
    data_dir = _copy_tables(tmp_path)
    unique = collect_title_documents(data_dir).unique("title_id", maintain_order=True)
    first = unique["title"][0]
    others = -(-unique.height // MAX_BATCH_SIZE) - 1
    assert others > 0, "the fake snapshot needs more than one batch"
    finished: list[int] = []
    all_others_done = threading.Event()
    failed: list[str] = []

    def first_batch_fails_last(texts: list[str]) -> list[list[float]]:
        if first in texts:
            # Fails only once every other batch has finished: results taken in submission
            # order would stop here and lose all of them.
            assert all_others_done.wait(timeout=10)
            failed.extend(texts)
            raise RuntimeError("the network dropped")
        finished.append(1)
        if len(finished) == others:
            all_others_done.set()
        return embed_each(texts)

    with pytest.raises(RuntimeError, match="network"):
        build_title_index(data_dir, embed_batch=first_batch_fails_last)
    kept = set(pl.read_parquet(data_dir / CHECKPOINT_NAME)["title_id"])
    assert kept == set(unique.filter(~pl.col("title").is_in(failed))["title_id"])


def test_a_failed_publish_keeps_every_paid_vector(
    tables: dict[str, pl.DataFrame], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = _copy_tables(tmp_path)

    def full_disk(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(title_index, "publish", full_disk)
    with pytest.raises(OSError, match="disk full"):
        build_title_index(data_dir, embed_batch=embed_each)
    kept = pl.read_parquet(data_dir / CHECKPOINT_NAME)["title_id"]
    assert set(kept) == set(collect_title_documents(data_dir)["title_id"])


def test_the_index_records_the_export_it_came_from(
    tables: dict[str, pl.DataFrame], tmp_path: Path
) -> None:
    data_dir = _copy_tables(tmp_path)
    index = build_title_index(data_dir, embed_batch=lambda texts: [[0.5] * DIMENSION] * len(texts))
    meta = pl.read_parquet(data_dir / "meta.parquet")
    assert index["generation"].unique().to_list() == meta["generation"].to_list()


def _copy_tables(tmp_path: Path) -> Path:
    import os

    source = Path(os.environ["CIC_DATA_DIR"])
    for name in ("thesis_titles", "output_titles", "project_titles", "people", "meta"):
        (tmp_path / f"{name}.parquet").write_bytes((source / f"{name}.parquet").read_bytes())
    return tmp_path
