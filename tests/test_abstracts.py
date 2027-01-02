"""Lookup and matching of OpenAlex abstracts against catalog works."""

from pathlib import Path

import polars as pl
import pytest

from cic_dashboard.snapshot import abstracts


def _write_abstracts(tmp_path: Path, rows: list[dict]) -> None:
    schema: dict[str, pl.DataType | type[pl.DataType]] = {
        "title": pl.String,
        "year": pl.Int64,
        "type": pl.String,
        "venue": pl.String,
        "doi": pl.String,
        "cited_by_count": pl.Int64,
        "abstract": pl.String,
        "topics": pl.String,
        "people": pl.List(pl.String),
    }
    pl.DataFrame(rows, schema=schema).write_parquet(tmp_path / "openalex_abstracts.parquet")


def test_missing_table_returns_none_and_empty_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CIC_DATA_DIR", str(tmp_path))
    assert abstracts.find_abstract("Deep Learning for Medical Images") is None
    assert abstracts.search_abstracts("Medical Images") == []
    assert abstracts.abstracts_version() is None


def test_find_abstract_matches_loose_titles_labels_and_skips_theses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CIC_DATA_DIR", str(tmp_path))
    _write_abstracts(
        tmp_path,
        [
            {
                "title": "Support-Decisions for Medical Imaging: A Survey",
                "year": 2024,
                "type": "article",
                "venue": "IEEE Access",
                "doi": "https://doi.org/10.1000/abc",
                "cited_by_count": 12,
                "abstract": "This survey reviews convolutional models for radiology segmentation.",
                "topics": "Medical Imaging · Deep Learning",
                "people": ["Ana López"],
            },
            {
                "title": "Editorial",
                "year": 2011,
                "type": "article",
                "venue": "Journal",
                "doi": "",
                "cited_by_count": 0,
                "abstract": "A long enough editorial introduction for the special issue.",
                "topics": "Editorial",
                "people": ["Ana López"],
            },
        ],
    )

    hit = abstracts.find_abstract(
        "Artículo · Support Decisions for Medical Imaging: A Survey (2024)"
    )
    assert hit is not None
    assert hit.doi == "https://doi.org/10.1000/abc"
    assert "radiology segmentation" in hit.abstract

    # Bilingual catalog titles match on either half.
    bilingual = abstracts.find_abstract(
        "Support Decisions for Medical Imaging: A Survey; Revisión en español"
    )
    assert bilingual is not None
    assert bilingual.title == hit.title

    # Generic 1-word titles are never matched.
    assert abstracts.find_abstract("Editorial") is None
    # Theses and CIC projects are never matched to OpenAlex.
    thesis_label = "Tesis · Support Decisions for Medical Imaging: A Survey"
    project_label = "Proyecto · Support Decisions for Medical Imaging: A Survey"
    assert abstracts.find_abstract(thesis_label) is None
    assert abstracts.find_abstract(project_label) is None


def test_find_abstract_prefers_matching_person_and_non_empty_abstract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CIC_DATA_DIR", str(tmp_path))
    _write_abstracts(
        tmp_path,
        [
            {
                "title": "Neural Networks for Traffic Forecasting",
                "year": 2021,
                "type": "conference-paper",
                "venue": "MICAI",
                "doi": "",
                "cited_by_count": 2,
                "abstract": "",
                "topics": "Traffic Forecasting",
                "people": ["Luis Pérez"],
            },
            {
                "title": "Neural Networks for Traffic Forecasting",
                "year": 2023,
                "type": "article",
                "venue": "Sensors",
                "doi": "https://doi.org/10.1000/traffic",
                "cited_by_count": 9,
                "abstract": (
                    "We forecast urban traffic congestion in Mexico City using graph networks."
                ),
                "topics": "Traffic Forecasting",
                "people": ["Ana López"],
            },
        ],
    )

    hit = abstracts.find_abstract("Neural Networks for Traffic Forecasting", person="Ana López")
    assert hit is not None
    assert hit.year == 2023
    assert "Mexico City" in hit.abstract

    # Person filter is strict: never falls back to another researcher's same-title abstract.
    assert (
        abstracts.find_abstract(
            "Neural Networks for Traffic Forecasting", person="Luis Pérez", require_abstract=True
        )
        is None
    )
    topics_only = abstracts.find_abstract(
        "Neural Networks for Traffic Forecasting", person="Luis Pérez", require_abstract=False
    )
    assert topics_only is not None
    assert topics_only.year == 2021
    assert topics_only.abstract == ""
    assert isinstance(abstracts.abstracts_version(), int)


def test_search_abstracts_supports_partial_queries_and_person_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CIC_DATA_DIR", str(tmp_path))
    _write_abstracts(
        tmp_path,
        [
            {
                "title": "Benchmarking Recent YOLO Architectures for Detecting Vehicles",
                "year": 2025,
                "type": "article",
                "venue": "Sensors",
                "doi": "https://doi.org/10.1000/yolo",
                "cited_by_count": 5,
                "abstract": "We benchmark YOLOv8 and YOLOv11 models on real-time traffic video.",
                "topics": "Object Detection",
                "people": ["Ana López"],
            },
            {
                "title": "Quantum Machine Learning for Financial Time Series",
                "year": 2024,
                "type": "article",
                "venue": "IEEE Access",
                "doi": "https://doi.org/10.1000/qml",
                "cited_by_count": 3,
                "abstract": "Variational quantum circuits applied to stock index forecasting.",
                "topics": "Quantum Computing",
                "people": ["Luis Pérez"],
            },
        ],
    )

    found = abstracts.search_abstracts("YOLO architectures detecting vehicles")
    assert len(found) == 1
    assert found[0].doi == "https://doi.org/10.1000/yolo"

    # Weak/ambiguous fragments do not return unrelated papers.
    assert abstracts.search_abstracts("YOLO") == []
    assert abstracts.search_abstracts("YOLO quantum") == []
    assert len(abstracts.search_abstracts("YOLO architectures")) == 1

    assert abstracts.search_abstracts("YOLO architectures", person="Luis Pérez") == []
    assert abstracts.truncate_abstract("one two three four five", 12) == "one two…"
