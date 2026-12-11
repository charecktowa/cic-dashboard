"""No private data, by construction: no snapshot table or chat field can hold it.

The chat's tools read the snapshot, so "it never gives out emails or student numbers" holds
as long as those columns never exist. This checks the fake snapshot in CI and the real one
locally, when there is one.
"""

import re
import unicodedata
from pathlib import Path

import polars as pl
import pytest

from cic_dashboard.chat import dictionary
from cic_dashboard.config import DEFAULT_DATA_DIR, data_dir

# Whole words of a column name (split on "_", spaces and camelCase), so "language" is not "age".
SENSITIVE = {
    "email", "mail", "correo", "boleta", "curp", "rfc", "telefono", "phone", "celular",
    "alumno", "alumna", "estudiante", "student", "matricula",
    "sexo", "sex", "genero", "gender", "nacimiento", "birth", "birthday", "edad", "age",
    "domicilio", "direccion", "address",
}  # fmt: skip


def words(name: str) -> set[str]:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    plain = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", plain).lower()
    return set(re.split(r"[^a-z]+", plain)) - {""}


def sensitive(name: str) -> set[str]:
    return words(name) & SENSITIVE


def snapshot_columns(folder: Path) -> list[tuple[str, str]]:
    return [
        (table.name, column)
        for table in sorted(folder.glob("*.parquet"))
        for column in pl.read_parquet_schema(table)
    ]


@pytest.mark.parametrize(
    ("name", "flagged"),
    [
        ("correo_institucional", True),
        ("Género", True),
        ("student_id", True),
        ("fechaNacimiento", True),
        ("language", False),
        ("percentage", False),
        ("doctorate", False),
    ],
)
def test_the_check_matches_words_not_fragments(name: str, flagged: bool) -> None:
    assert bool(sensitive(name)) is flagged


def test_the_fake_snapshot_has_no_private_columns(tables: dict[str, pl.DataFrame]) -> None:
    columns = snapshot_columns(data_dir())
    assert columns, "the fake snapshot was not written"
    assert [(table, column) for table, column in columns if sensitive(column)] == []


@pytest.mark.skipif(not DEFAULT_DATA_DIR.is_dir(), reason="no real snapshot here (CI)")
def test_the_real_snapshot_has_no_private_columns() -> None:
    columns = snapshot_columns(DEFAULT_DATA_DIR)
    assert [(table, column) for table, column in columns if sensitive(column)] == []


def test_no_chat_field_names_private_data() -> None:
    assert [field for field in dictionary.FIELDS if sensitive(field)] == []
