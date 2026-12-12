"""Output checks: each rule with an answer that passes and one that must not."""

from typing import Any

import polars as pl
import pytest

from cic_dashboard.chat import checks
from cic_dashboard.chat.tools import ChatTools
from tests.test_chat_tools import semantic_results

ROSTER = [
    "Gina Gallegos García",
    "Grigori Sidorov",
    "Alexander Gelbukh",
    "Irina Gelbukh",
    "María Elena Acevedo Mosqueda",
    "María Elena Cruz Meza",
    "Juan Luis Díaz de León Santiago",
]
ROWS: dict[int, dict[str, Any]] = {
    1: {"n": 1, "nombre": "Grigori Sidorov", "laboratorio": "Lenguaje Natural", "valor": 1234},
    2: {"n": 2, "nombre": "Gina Gallegos García", "laboratorio": "Ciberseguridad", "valor": 87},
    3: {
        "n": 3,
        "titulo": "Detección de sesgo de género en modelos de lenguaje",
        "anio": 2024,
        "cambio_puntos": -3.27,
    },
    4: {"n": 4, "nombre": "María Elena Cruz Meza", "openalex_h_index": 12.5},
}


def answer(*blocks: tuple[str, list[int]], no_results: bool = False) -> dict[str, Any]:
    return {
        "bloques": [{"texto": body, "fuentes": sources} for body, sources in blocks],
        "sin_resultados": no_results,
    }


def rules(*blocks: tuple[str, list[int]], no_results: bool = False) -> list[str]:
    found = checks.check(answer(*blocks, no_results=no_results), ROWS, ROSTER)
    return [problem.rule for problem in found]


def test_a_grounded_answer_passes() -> None:
    found = rules(
        ("Grigori Sidorov tiene 1,234 publicaciones [1].", [1]),
        ("Gina Gallegos García suma 87 [2]; el término bajó 3.3 puntos [3].", [2, 3]),
    )
    assert found == []


@pytest.mark.parametrize(
    "bad",
    [
        {"bloques": "texto"},
        {"bloques": [], "sin_resultados": False},
        {"bloques": [{"texto": " ", "fuentes": [1]}], "sin_resultados": False},
        {"bloques": [{"texto": "x", "fuentes": ["1"]}], "sin_resultados": False},
        {"bloques": [{"texto": "x", "fuentes": [True]}], "sin_resultados": False},
    ],
)
def test_a_malformed_answer_is_one_shape_problem(bad: dict[str, Any]) -> None:
    assert [p.rule for p in checks.check(bad, ROWS, ROSTER)] == ["forma"]


def test_sources_must_exist_and_back_every_paragraph() -> None:
    assert rules(("Grigori Sidorov [9].", [9])) == ["fuentes", "nombres"]
    assert rules(("Hay trabajos sobre el tema.", [])) == ["fuentes"]
    # A citation group in the text must be among the paragraph's sources.
    assert rules(("Grigori Sidorov [1, 2].", [1])) == ["fuentes"]


def test_no_results_may_go_without_sources_but_not_without_grounding() -> None:
    assert rules(("No encontré trabajos sobre ese tema.", []), no_results=True) == []
    assert rules(("Quizá Grigori Sidorov.", []), no_results=True) == ["nombres"]


def test_names_must_be_in_the_rows_the_paragraph_cites() -> None:
    assert rules(("Grigori Sidorov encabeza la lista [2].", [2])) == ["nombres"]
    # Alexander and Irina Gelbukh share a surname: the pair finds Alexander exactly.
    assert rules(("Alexander Gelbukh también [1].", [1])) == ["nombres"]
    # A first-name pair shared by two people passes if either is cited.
    assert rules(("María Elena tiene h-index 12.5 [4].", [4])) == []


def test_name_particles_are_not_names() -> None:
    # "de León" is part of Juan Luis Díaz de León Santiago, and also of a city.
    assert rules(("Hay 87 trabajos hechos en colaboración de León [2].", [2])) == []


@pytest.mark.parametrize(
    ("body", "ok"),
    [
        ("Sidorov suma 1234 [1].", True),
        ("Sidorov suma 1.234 [1].", True),
        ("Sidorov suma 1235 [1].", False),
        ("El título es de 2024 [3].", True),
        ("Cambió -3.27 puntos [3].", True),
        ("Cambió 3.3 puntos [3].", True),
        ("Cambió 3,3 puntos [3].", True),
        ("Cambió 3.4 puntos [3].", False),
        ("Hay 3 resultados [1, 2, 3].", True),
        ("Hay 4 resultados [1, 2, 3].", False),
    ],
)
def test_numbers_must_come_from_the_cited_rows(body: str, ok: bool) -> None:
    sources = [int(n) for n in body.split("[")[1].rstrip("].").split(",")]
    assert (rules((body, sources)) == []) is ok


def test_a_number_from_another_row_is_not_grounded() -> None:
    assert rules(("Gina Gallegos García suma 1234 [2].", [2])) == ["numeros"]


@pytest.mark.parametrize(
    "body",
    [
        "Más en https://example.org [1].",
        "Ver www.cic.ipn.mx [1].",
        "Su [perfil](/perfil) [1].",
        "Consulta cic.ipn.mx [1].",
    ],
)
def test_links_come_only_from_code(body: str) -> None:
    assert "enlaces" in rules((body, [1]))


@pytest.mark.parametrize(
    "body",
    [
        "La Dra. Gina Gallegos García suma 87 [2].",
        "Gina Gallegos García es investigadora de Ciberseguridad [2].",
        "Ella suma 87 [2].",
        "Hay asesoras en Ciberseguridad [2].",
        # From a real qwen4 answer on 2026-12-10.
        "Gina Gallegos García es la más activa en estos resultados [2].",
    ],
)
def test_gendered_words_are_not_allowed(body: str) -> None:
    assert "genero" in rules((body, [2]))


def test_generic_plurals_and_superlatives_about_numbers_pass() -> None:
    assert rules(("Los investigadores de Ciberseguridad suman 87 [2].", [2])) == []
    assert rules(("Gina Gallegos García tiene el mayor número: 87 [2].", [2])) == []
    assert rules(("El laboratorio con más trabajos es Ciberseguridad [2].", [2])) == []


@pytest.mark.parametrize(
    "body",
    [
        "Gina Gallegos García, mujer destacada de Ciberseguridad [2].",
        "Grigori Sidorov y Gina Gallegos García, ambos extranjeros [1, 2].",
        "Grigori Sidorov, de origen ruso, suma 1234 [1, 2].",
    ],
)
def test_trait_words_next_to_names_are_not_allowed(body: str) -> None:
    assert "rasgos" in rules((body, [1, 2]))


def test_research_topics_about_traits_pass() -> None:
    # "género" is in the cited title: it is the topic, not a trait of the person.
    assert rules(("Grigori Sidorov trabaja en sesgo de género [1, 3].", [1, 3])) == []
    # A trait word far from any name describes no one.
    far = "En los temas del año crecen las tesis sobre la experiencia de mujeres en la ingeniería."
    assert rules((far, [3])) == []


def test_real_tool_rows_ground_an_answer(tables: dict[str, pl.DataFrame]) -> None:
    chat = ChatTools(semantic_results)
    payload = chat.run("rank_people", {"metric": "publicaciones", "limit": 2}).payload
    rows = checks.numbered_rows([payload])
    first = rows[1]
    body = f"{first['nombre']} encabeza la métrica {first['metrica']} con {first['valor']} [1]."
    roster = tables["people"]["person"].to_list()
    assert checks.check(answer((body, [1])), rows, roster) == []
