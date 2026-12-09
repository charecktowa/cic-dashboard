"""La generación del índice reutiliza vectores y no publica estados parciales."""

from pathlib import Path

import polars as pl
import pytest

from cic_dashboard.llm.dashscope import DIMENSION, MODEL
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
        pytest.fail(f"el índice volvió a vectorizar {len(texts)} títulos")

    reused = build_title_index(data_dir, embed_batch=unexpected_call)
    assert reused.equals(old)


def test_failed_build_preserves_previous_index(
    tables: dict[str, pl.DataFrame], tmp_path: Path
) -> None:
    data_dir = _copy_tables(tmp_path)
    previous = pl.DataFrame({"marker": ["índice anterior"]})
    previous.write_parquet(data_dir / OUTPUT_NAME)

    def fail(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("fallo simulado")

    with pytest.raises(RuntimeError, match="simulado"):
        build_title_index(data_dir, embed_batch=fail)
    assert pl.read_parquet(data_dir / OUTPUT_NAME).equals(previous)


def test_an_interrupted_build_does_not_pay_twice(
    tables: dict[str, pl.DataFrame], tmp_path: Path
) -> None:
    data_dir = _copy_tables(tmp_path)
    titles = pl.read_parquet(data_dir / "thesis_titles.parquet")["title"]

    def fail_at_the_end(texts: list[str]) -> list[list[float]]:
        if titles[-1] in texts:
            raise RuntimeError("se cortó la red")
        return [[0.5] * DIMENSION for _ in texts]

    with pytest.raises(RuntimeError, match="red"):
        build_title_index(data_dir, embed_batch=fail_at_the_end)
    checkpoint = pl.read_parquet(data_dir / CHECKPOINT_NAME)
    assert not checkpoint.is_empty()
    assert not (data_dir / OUTPUT_NAME).exists()

    paid_again: list[str] = []

    def record(texts: list[str]) -> list[list[float]]:
        paid_again.extend(texts)
        return [[0.5] * DIMENSION for _ in texts]

    index = build_title_index(data_dir, embed_batch=record)
    # Only what the checkpoint lacks is paid again, and the checkpoint is gone.
    assert len(paid_again) == index["title_id"].n_unique() - checkpoint.height
    assert not (data_dir / CHECKPOINT_NAME).exists()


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
