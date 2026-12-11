"""Every field a chat tool returns has one exact meaning, written once."""

import re

import pytest

from cic_dashboard.chat import dictionary


def test_glossary_lists_each_field_once_in_the_order_given() -> None:
    text = dictionary.glossary(["nombre", "snii_vinculado", "nombre"])
    assert text.splitlines() == [
        f"- nombre: {dictionary.FIELDS['nombre']}",
        f"- snii_vinculado: {dictionary.FIELDS['snii_vinculado']}",
    ]


def test_a_field_without_a_meaning_cannot_reach_a_model() -> None:
    with pytest.raises(dictionary.UndocumentedFieldError, match="doctorate"):
        dictionary.glossary(["nombre", "doctorate"])


def test_field_names_are_plain_snake_case() -> None:
    # Keys go into JSON for the models: no accents, spaces or capitals.
    assert all(re.fullmatch(r"[a-z][a-z0-9_]*", field) for field in dictionary.FIELDS)


def test_thesis_counts_say_whether_they_include_committees() -> None:
    # The trap found in testing: participations were read as theses directed.
    for level in ("maestria", "doctorado"):
        assert "Director 1 o Director 2" in dictionary.FIELDS[f"tesis_dirigidas_{level}"]
        assert "no el número de tesis dirigidas" in dictionary.FIELDS[f"participaciones_{level}"]


@pytest.mark.parametrize("source", ["snii", "openalex"])
def test_a_missing_link_is_not_read_as_zero(source: str) -> None:
    assert "no significa" in dictionary.FIELDS[f"{source}_vinculado"]


def test_publication_years_are_not_an_age() -> None:
    assert "no es su edad" in dictionary.FIELDS["primer_anio_publicacion"]
