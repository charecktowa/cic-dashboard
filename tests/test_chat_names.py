"""Names as visitors write them: one person, the candidates, or nobody; never a guess."""

import pytest

from cic_dashboard.chat import names
from cic_dashboard.chat.names import LAB_NOISE, PERSON_NOISE, Match, resolve

PEOPLE = [
    "Grigori Sidorov",
    "Adrián Martínez Rivas",
    "Jesús Alberto Martínez Castro",
    "María Elena Acevedo Mosqueda",
    "Maria Elena Aguilar Jáuregui",
    "Juan Pérez",
    "Juan Pérez López",
    "Rosa de la Cruz Ortiz",
]
LABS = [
    "Procesamiento de Lenguaje Natural",
    "Procesamiento Digital de Señales",
    "Robótica y Mecatrónica",
    "Microtecnología y Sistemas Embebidos",
]


@pytest.mark.parametrize(
    ("query", "found"),
    [
        ("Grigori Sidorov", "Grigori Sidorov"),
        ("sidorov", "Grigori Sidorov"),
        ("Dr. Sidorov", "Grigori Sidorov"),
        ("el doctor Sidorov", "Grigori Sidorov"),
        ("dra. maria elena acevedo", "María Elena Acevedo Mosqueda"),
        ("Dra. de la Cruz", "Rosa de la Cruz Ortiz"),
        # The exact name wins over the longer one that contains it.
        ("Juan Pérez", "Juan Pérez"),
    ],
)
def test_one_person_is_found_whatever_the_titles_and_accents(query: str, found: str) -> None:
    assert resolve(query, PEOPLE, PERSON_NOISE) == Match(found)


def test_several_people_come_back_as_candidates_never_one_guess() -> None:
    assert resolve("Dr. Martínez", PEOPLE, PERSON_NOISE) == Match(
        None, ("Adrián Martínez Rivas", "Jesús Alberto Martínez Castro")
    )
    assert resolve("María Elena", PEOPLE, PERSON_NOISE).candidates == (
        "María Elena Acevedo Mosqueda",
        "Maria Elena Aguilar Jáuregui",
    )


def test_two_people_with_the_same_words_are_both_candidates() -> None:
    match = resolve("Juan Pérez", ["Juan Pérez", "Juan Perez"], PERSON_NOISE)
    assert match == Match(None, ("Juan Perez", "Juan Pérez"))


@pytest.mark.parametrize("query", ["Sidorrov", "Fulano de Tal", "Dra.", "", "  "])
def test_nobody_is_found_without_every_word(query: str) -> None:
    # No spelling tolerance: a near miss is not a match.
    assert resolve(query, PEOPLE, PERSON_NOISE) == Match(None)


def test_candidates_are_capped() -> None:
    many = [f"Ana López {i}" for i in range(20)]
    assert len(resolve("López", many, PERSON_NOISE).candidates) == names.MAX_CANDIDATES


@pytest.mark.parametrize(
    ("query", "found"),
    [
        ("robótica", "Robótica y Mecatrónica"),
        ("el laboratorio de lenguaje natural", "Procesamiento de Lenguaje Natural"),
        ("Lab de Microtecnología", "Microtecnología y Sistemas Embebidos"),
    ],
)
def test_labs_are_found_by_part_of_their_name(query: str, found: str) -> None:
    assert resolve(query, LABS, LAB_NOISE) == Match(found)


def test_an_ambiguous_lab_asks_back() -> None:
    assert resolve("procesamiento", LABS, LAB_NOISE).candidates == (
        "Procesamiento de Lenguaje Natural",
        "Procesamiento Digital de Señales",
    )
