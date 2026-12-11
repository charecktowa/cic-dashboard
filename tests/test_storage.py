"""storage.publish swaps files in whole and deletes only what the step says it replaces."""

from pathlib import Path

import polars as pl
import pytest

from cic_pipeline.storage import publish


def frame(value: int) -> pl.DataFrame:
    return pl.DataFrame({"v": [value]})


def visible(out: Path) -> set[str]:
    return {path.name for path in out.iterdir() if not path.name.startswith(".")}


def test_publish_without_prune_keeps_other_steps_files(tmp_path: Path) -> None:
    frame(1).write_parquet(tmp_path / "meta.parquet")
    publish({"openalex_authors": frame(2)}, tmp_path)
    assert visible(tmp_path) == {"meta.parquet", "openalex_authors.parquet"}
    assert pl.read_parquet(tmp_path / "openalex_authors.parquet")["v"].to_list() == [2]


def test_prune_never_touches_hidden_files(tmp_path: Path) -> None:
    # A checkpoint of paid vectors is hidden: replacing the snapshot must not delete it.
    checkpoint = tmp_path / ".title-embeddings-checkpoint.parquet"
    frame(1).write_parquet(checkpoint)
    frame(1).write_parquet(tmp_path / "stale.parquet")
    publish({"meta": frame(2)}, tmp_path, prune=lambda name: True)
    assert checkpoint.exists()
    assert visible(tmp_path) == {"meta.parquet"}


def test_stale_tables_go_only_after_the_new_ones_are_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Dying while files are moved into place must not leave the snapshot missing a table.
    frame(1).write_parquet(tmp_path / "stale.parquet")
    frame(1).write_parquet(tmp_path / "meta.parquet")

    def fail_on_replace(self: Path, target: Path) -> Path:
        raise OSError("the machine shut down")

    tables = {"meta": frame(2)}
    monkeypatch.setattr(Path, "replace", fail_on_replace)
    with pytest.raises(OSError, match="shut down"):
        publish(tables, tmp_path, prune=lambda name: True)
    assert visible(tmp_path) == {"meta.parquet", "stale.parquet"}
