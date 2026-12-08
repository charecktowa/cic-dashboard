"""snii.py vincula por nombre completo dentro del IPN y nunca adivina."""

from pathlib import Path

import polars as pl
import pytest

from cic_pipeline import snii

IPN = snii.IPN
START, END = "2024-01-01T00:00:00", "2027-12-31T00:00:00"


def roster(
    *rows: tuple[str, str, str, str],
    start: str | None = START,
    end: str | None = END,
    institution: str = IPN,
) -> pl.DataFrame:
    """Un padrón con las columnas que usa snii.py, todas como texto, como en el CSV.

    Cada fila es (nombre, apellido1, apellido2, nivel); el cvu es su posición.
    """
    return pl.DataFrame(
        [
            {
                "cvu": str(number),
                "nombre": first,
                "apellido1": last1,
                "apellido2": last2,
                "nivel": level,
                "inicio_vigencia": start,
                "fin_vigencia": end,
                "institucion_acreditacion_comision": institution,
            }
            for number, (first, last1, last2, level) in enumerate(rows)
        ],
        schema={
            column: pl.String
            for column in (
                "cvu",
                "nombre",
                "apellido1",
                "apellido2",
                "nivel",
                "inicio_vigencia",
                "fin_vigencia",
                "institucion_acreditacion_comision",
            )
        },
    )


def test_match_keeps_one_record_per_person_without_accents() -> None:
    found, review = snii.match(
        ["Héctor Báez Medina", "Grigori Sidorov", "Persona Ausente"],
        # Un solo apellido: el padrón llena el segundo con "Sin Dato".
        roster(("Hector", "Baez", "Medina", "1"), ("Grigori", "Sidorov", "Sin Dato", "3")),
    )
    assert found.rows() == [
        ("Héctor Báez Medina", "Nivel I", 2024, 2027),
        ("Grigori Sidorov", "Nivel III", 2024, 2027),
    ]
    # Quien no aparece no queda en la tabla ni por revisar: no se dice que no está.
    assert review == []


def test_match_looks_only_inside_the_ipn() -> None:
    found, _ = snii.match(
        ["Héctor Báez Medina"], roster(("Hector", "Baez", "Medina", "2"), institution="UNAM")
    )
    assert found.is_empty()


def test_a_shorter_name_does_not_take_a_longer_one() -> None:
    # "Juan Pérez" puede no ser "Juan Carlos Pérez López": se revisa a mano, no se asigna.
    found, review = snii.match(["Juan Pérez"], roster(("Juan Carlos", "Perez", "Lopez", "2")))
    assert found.is_empty()
    assert review == ["Juan Pérez: solo hay nombres más largos en el padrón"]


def test_match_leaves_out_people_with_several_records() -> None:
    found, review = snii.match(
        ["Ana Pérez López"],
        roster(("Ana", "Perez", "Lopez", "1"), ("Ana", "Perez", "Lopez", "2")),
    )
    assert found.is_empty()
    assert review == ["Ana Pérez López: varios registros con el mismo nombre"]


def test_one_record_is_never_given_to_two_people() -> None:
    # Dos formas del mismo nombre en el tablero: el registro no es de ninguna sin revisar.
    found, review = snii.match(
        ["Ana Pérez López", "Ana López Pérez"], roster(("Ana", "Perez", "Lopez", "1"))
    )
    assert found.is_empty()
    assert review == [
        "Ana Pérez López: el mismo registro que otra persona",
        "Ana López Pérez: el mismo registro que otra persona",
    ]


@pytest.mark.parametrize("end", ["2099-12-31T00:00:00", "2121-12-31T00:00:00", "SIN DATO", None])
def test_match_has_no_end_for_records_that_do_not_expire(end: str | None) -> None:
    found, _ = snii.match(
        ["Héctor Báez Medina"],
        roster(("Hector", "Baez", "Medina", "E"), start="2016-01-01T00:00:00", end=end),
    )
    assert found.rows() == [("Héctor Báez Medina", "Emérito", 2016, None)]


def test_a_record_without_start_is_reviewed_not_published() -> None:
    found, review = snii.match(
        ["Héctor Báez Medina"], roster(("Hector", "Baez", "Medina", "1"), start=None)
    )
    assert found.is_empty()
    assert review == ["Héctor Báez Medina: el registro no tiene fecha de inicio"]


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("s191_snii_2s_2025.csv", "2.º semestre de 2025"),
        # El corte del primer semestre de 2026 trae el número con cero a la izquierda.
        ("s191_snii_01s_2026.csv", "1.º semestre de 2026"),
    ],
)
def test_cut_label_comes_from_the_file_name(name: str, label: str) -> None:
    assert snii.cut_label(Path(name)) == label


def test_cut_label_refuses_a_name_without_a_cut() -> None:
    with pytest.raises(SystemExit):
        snii.cut_label(Path("padron.csv"))


def test_an_unknown_level_is_reviewed_instead_of_aborting() -> None:
    found, review = snii.match(
        ["Héctor Báez Medina", "Grigori Sidorov"],
        roster(("Hector", "Baez", "Medina", "4"), ("Grigori", "Sidorov", "Sin Dato", "3")),
    )
    # One record with a new level code does not stop the other people from matching.
    assert found.rows() == [("Grigori Sidorov", "Nivel III", 2024, 2027)]
    assert review == ["Héctor Báez Medina: nivel desconocido en el padrón ('4')"]
