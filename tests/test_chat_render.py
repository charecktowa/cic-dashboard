"""Unit tests for deterministic candidate disambiguation and Select-then-Render formatting."""

from typing import Any

import pytest

from cic_dashboard.chat import checks, render

ROSTER = [
    "Alexander Gelbukh",
    "Irina Gelbukh",
    "Grigori Sidorov",
    "Hiram Calvo",
    "Carlos Hierro López",
    "María Elena Martínez",
]


def search_payload() -> dict[str, Any]:
    """A realistic numbered semantic search payload with advisors (with/without lab) and labs."""
    return {
        "busqueda": "semántica",
        "terminos_reconocidos": ["lenguaje", "fraude"],
        "asesores_afines": [
            {
                "n": 1,
                "nombre": "Alexander Gelbukh",
                "laboratorio": "Procesamiento de Lenguaje Natural",
                "trabajo_mas_cercano": "Tesis · Detección de fraude en textos clínicos",
                "otros_trabajos": [
                    "Artículo · Sentiment Analysis in Spanish News (2023)",
                    "Trabajo de congreso · Multilingual Topic Modeling (2022)",
                    "Proyecto · Detección de enfermedades.",
                ],
            },
            {
                "n": 2,
                "nombre": "Irina Gelbukh",
                "laboratorio": None,
                "trabajo_mas_cercano": "Tesis de doctorado · Modelos de grafos semánticos",
                "otros_trabajos": [],
            },
            {
                "n": 3,
                "nombre": "Grigori Sidorov",
                "laboratorio": "Procesamiento de Lenguaje Natural",
                "trabajo_mas_cercano": "Congreso · Authorship Attribution with Syntactic N-grams",
                "otros_trabajos": ["Tesis de maestría · Análisis de sesgo de género en corpus"],
            },
        ],
        "laboratorios_afines": [
            {
                "n": 4,
                "laboratorio": "Procesamiento de Lenguaje Natural",
                "trabajo_mas_cercano": {
                    "tipo_y_titulo": "Tesis · Detección de fraude en textos clínicos",
                    "personas_del_trabajo": ["Alexander Gelbukh", "Irina Gelbukh"],
                },
                "otros_trabajos": [
                    {
                        "tipo_y_titulo": "Artículo · Sentiment Analysis in Spanish News (2023)",
                        "personas_del_trabajo": ["Grigori Sidorov"],
                    },
                    {
                        "tipo_y_titulo": "Tesis · Estudio sin persona registrada en el catálogo",
                        "personas_del_trabajo": [],
                    },
                ],
            },
        ],
    }


# --- Spanish conjunctions ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        ([], ""),
        (["A"], "A"),
        (
            ["Alexander Gelbukh [1]", "Grigori Sidorov [2]"],
            "Alexander Gelbukh [1] y Grigori Sidorov [2]",
        ),
        (
            ["Alexander Gelbukh [1]", "Irina Gelbukh [2]"],
            "Alexander Gelbukh [1] e Irina Gelbukh [2]",
        ),
        (["A [1]", "B [2]", "Hiram Calvo [3]"], "A [1], B [2] e Hiram Calvo [3]"),
        (["A [1]", "B [2]", "Íñigo Pérez [3]"], "A [1], B [2] e Íñigo Pérez [3]"),
        (["A [1]", "B [2]", "Hierro López [3]"], "A [1], B [2] y Hierro López [3]"),
        (
            ["A [1]", "B [2]", "Inteligencia Artificial [3]"],
            "A [1], B [2] e Inteligencia Artificial [3]",
        ),
    ],
)
def test_join_spanish_applies_y_and_e_rules(items: list[str], expected: str) -> None:
    assert render.join_spanish(items) == expected


# --- Candidate disambiguation -----------------------------------------------------------------


def test_render_candidates_for_two_people_uses_e_before_irina_and_passes_checks() -> None:
    payloads = [
        {
            "candidatos": [
                {"n": 1, "nombre": "Alexander Gelbukh"},
                {"n": 2, "nombre": "Irina Gelbukh"},
            ]
        }
    ]
    rendered = render.render_candidates(payloads)
    assert rendered == {
        "sin_resultados": False,
        "bloques": [
            {
                "texto": (
                    "Hay varias personas que coinciden con ese nombre: "
                    "Alexander Gelbukh [1] e Irina Gelbukh [2]. ¿A cuál te refieres?"
                ),
                "fuentes": [1, 2],
            }
        ],
    }
    rows = checks.numbered_rows(payloads)
    assert checks.check(rendered, rows, ROSTER) == []


def test_render_candidates_for_three_people_and_optional_lab_passes_checks() -> None:
    payloads = [
        {
            "candidatos": [
                {"n": 1, "nombre": "Alexander Gelbukh", "laboratorio": "PLN"},
                {"n": 2, "nombre": "Grigori Sidorov", "laboratorio": "PLN"},
                {"n": 3, "nombre": "Hiram Calvo", "laboratorio": "PLN"},
            ],
            "nota": "Varias coincidencias",
        }
    ]
    rendered = render.render_candidates(payloads)
    assert rendered is not None
    assert rendered["bloques"] == [
        {
            "texto": (
                "Hay varias personas que coinciden con ese nombre: "
                "Alexander Gelbukh [1], Grigori Sidorov [2] e Hiram Calvo [3]. "
                "¿A cuál te refieres?"
            ),
            "fuentes": [1, 2, 3],
        }
    ]
    assert checks.check(rendered, checks.numbered_rows(payloads), ROSTER) == []


def test_render_candidates_for_single_match_is_gender_neutral() -> None:
    payloads = [{"candidatos": [{"n": 1, "nombre": "Irina Gelbukh"}]}]
    rendered = render.render_candidates(payloads)
    assert rendered == {
        "sin_resultados": False,
        "bloques": [{"texto": "¿Te refieres a Irina Gelbukh [1]?", "fuentes": [1]}],
    }
    assert checks.check(rendered, checks.numbered_rows(payloads), ROSTER) == []


def test_render_candidates_for_labs_passes_checks() -> None:
    payloads = [
        {
            "candidatos": [
                {"n": 1, "laboratorio": "Ciencias de la Información Cuántica"},
                {"n": 2, "laboratorio": "Inteligencia Artificial"},
            ]
        }
    ]
    rendered = render.render_candidates(payloads)
    assert rendered == {
        "sin_resultados": False,
        "bloques": [
            {
                "texto": (
                    "Hay varios laboratorios que coinciden con ese nombre: "
                    "Ciencias de la Información Cuántica [1] e Inteligencia Artificial [2]. "
                    "¿A cuál te refieres?"
                ),
                "fuentes": [1, 2],
            }
        ],
    }
    assert checks.check(rendered, checks.numbered_rows(payloads), ROSTER) == []


def test_render_candidates_handles_multiple_pure_candidate_payloads() -> None:
    payloads = [
        {
            "candidatos": [
                {"n": 1, "nombre": "Alexander Gelbukh"},
                {"n": 2, "nombre": "Irina Gelbukh"},
            ]
        },
        {
            "candidatos": [
                {"n": 3, "nombre": "Grigori Sidorov"},
                {"n": 4, "nombre": "Hiram Calvo"},
            ]
        },
    ]
    rendered = render.render_candidates(payloads)
    assert rendered is not None
    assert len(rendered["bloques"]) == 2
    assert checks.check(rendered, checks.numbered_rows(payloads), ROSTER) == []


@pytest.mark.parametrize(
    "payloads",
    [
        [],
        [{"encontrado": False}],
        [{"candidatos": []}],
        [{"perfil": [{"n": 1, "nombre": "Alexander Gelbukh"}]}],
        [
            {"candidatos": [{"n": 1, "nombre": "Alexander Gelbukh"}]},
            {"perfil": [{"n": 2, "nombre": "Grigori Sidorov"}]},
        ],
        [{"candidatos": [{"n": 1, "nombre": "Alexander Gelbukh"}], "ranking": []}],
        [{"candidatos": [{"nombre": "Alexander Gelbukh"}]}],
        [{"candidatos": [{"n": True, "nombre": "Alexander Gelbukh"}]}],
        [
            {
                "candidatos": [
                    {"n": 1, "nombre": "Alexander Gelbukh"},
                    {"n": 2, "laboratorio": "Ciberseguridad"},
                ]
            }
        ],
    ],
)
def test_render_candidates_returns_none_for_non_candidate_payloads(
    payloads: list[dict[str, Any]],
) -> None:
    assert render.render_candidates(payloads) is None


# --- Semantic search eligibility --------------------------------------------------------------


def test_is_semantic_search_only_matches_single_semantic_search_works() -> None:
    assert render.is_semantic_search({"search_works"}, [{"busqueda": "semántica"}])
    assert not render.is_semantic_search({"search_works"}, [{"busqueda": "por términos"}])
    assert not render.is_semantic_search(
        {"search_works", "person_profile"}, [{"busqueda": "semántica"}]
    )
    assert not render.is_semantic_search(
        {"search_works"}, [{"busqueda": "semántica"}, {"busqueda": "semántica"}]
    )
    assert not render.is_semantic_search({"rank_people"}, [{"busqueda": "semántica"}])


# --- Select-then-Render for semantic search ---------------------------------------------------


def test_render_search_selection_advisors_with_and_without_lab_passes_checks() -> None:
    payload = search_payload()
    rows = checks.numbered_rows([payload])
    selection = {
        "sin_resultados": False,
        "intro": "",
        "seleccion": [
            {"n": 1, "trabajos": [0, 1]},
            {"n": 2, "trabajos": [0]},
            {"n": 3, "trabajos": [0, 1]},
        ],
    }
    rendered = render.render_search_selection(selection, rows)
    assert rendered == {
        "sin_resultados": False,
        "bloques": [
            {
                "texto": (
                    "Alexander Gelbukh, del laboratorio Procesamiento de Lenguaje Natural, "
                    "tiene la tesis «Detección de fraude en textos clínicos» y el artículo "
                    "«Sentiment Analysis in Spanish News» (2023)."
                ),
                "fuentes": [1],
            },
            {
                "texto": (
                    "Irina Gelbukh tiene la tesis de doctorado «Modelos de grafos semánticos»."
                ),
                "fuentes": [2],
            },
            {
                "texto": (
                    "Grigori Sidorov, del laboratorio Procesamiento de Lenguaje Natural, "
                    "tiene el trabajo de congreso «Authorship Attribution with Syntactic "
                    "N-grams» y la tesis de maestría «Análisis de sesgo de género en corpus»."
                ),
                "fuentes": [3],
            },
        ],
    }
    assert checks.check(rendered, rows, ROSTER) == []


def test_render_search_selection_preserves_trailing_period_in_project_title() -> None:
    payload = search_payload()
    rows = checks.numbered_rows([payload])
    rendered = render.render_search_selection(
        {"sin_resultados": False, "intro": "", "seleccion": [{"n": 1, "trabajos": [2, 3]}]},
        rows,
    )
    assert rendered["bloques"] == [
        {
            "texto": (
                "Alexander Gelbukh, del laboratorio Procesamiento de Lenguaje Natural, "
                "tiene el trabajo de congreso «Multilingual Topic Modeling» (2022) "
                "y el proyecto «Detección de enfermedades.»."
            ),
            "fuentes": [1],
        }
    ]
    assert checks.check(rendered, rows, ROSTER) == []


def test_render_search_selection_for_labs_names_only_personas_del_trabajo() -> None:
    payload = search_payload()
    rows = checks.numbered_rows([payload])

    single = render.render_search_selection(
        {"sin_resultados": False, "intro": "", "seleccion": [{"n": 4, "trabajos": [0]}]},
        rows,
    )
    assert single["bloques"] == [
        {
            "texto": (
                "En el laboratorio Procesamiento de Lenguaje Natural figura "
                "la tesis «Detección de fraude en textos clínicos» "
                "(con Alexander Gelbukh e Irina Gelbukh)."
            ),
            "fuentes": [4],
        }
    ]
    assert checks.check(single, rows, ROSTER) == []

    multiple = render.render_search_selection(
        {"sin_resultados": False, "intro": "", "seleccion": [{"n": 4, "trabajos": [1, 2]}]},
        rows,
    )
    assert multiple["bloques"] == [
        {
            "texto": (
                "En el laboratorio Procesamiento de Lenguaje Natural figuran "
                "el artículo «Sentiment Analysis in Spanish News» (2023) (con Grigori Sidorov) "
                "y la tesis «Estudio sin persona registrada en el catálogo»."
            ),
            "fuentes": [4],
        }
    ]
    assert checks.check(multiple, rows, ROSTER) == []


def test_render_search_selection_prepends_intro_to_first_block_and_passes_checks() -> None:
    payload = search_payload()
    rows = checks.numbered_rows([payload])
    rendered = render.render_search_selection(
        {
            "sin_resultados": False,
            "intro": "No tengo la cuenta por tema, así que muestro lo más cercano a la búsqueda",
            "seleccion": [{"n": 1, "trabajos": [0]}, {"n": 2, "trabajos": [0]}],
        },
        rows,
    )
    assert rendered["bloques"][0]["texto"].startswith(
        "No tengo la cuenta por tema, así que muestro lo más cercano a la búsqueda. "
        "Alexander Gelbukh"
    )
    assert rendered["bloques"][0]["fuentes"] == [1]
    assert rendered["bloques"][1]["texto"].startswith("Irina Gelbukh")
    assert checks.check(rendered, rows, ROSTER) == []


@pytest.mark.parametrize(
    "selection",
    [
        {"sin_resultados": True, "intro": "", "seleccion": []},
        {"sin_resultados": True},
        {"sin_resultados": False, "intro": "", "seleccion": []},
        {"seleccion": []},
    ],
)
def test_render_search_selection_no_results_passes_checks(selection: dict[str, Any]) -> None:
    rows = checks.numbered_rows([search_payload()])
    rendered = render.render_search_selection(selection, rows)
    assert rendered == {"sin_resultados": True, "bloques": []}
    assert checks.check(rendered, rows, ROSTER) == []


def test_render_search_selection_accepts_bare_seleccion_list_object() -> None:
    rows = checks.numbered_rows([search_payload()])
    rendered = render.render_search_selection({"seleccion": [{"n": 2, "trabajos": [0]}]}, rows)
    assert rendered["sin_resultados"] is False
    assert rendered["bloques"][0]["fuentes"] == [2]
    assert checks.check(rendered, rows, ROSTER) == []


def test_format_work_handles_unknown_kind_and_unprefixed_title() -> None:
    assert render.format_work("Producción CIC · Red neuronal ligera") == (
        "el trabajo «Red neuronal ligera»"
    )
    assert render.format_work("Tesis de especialidad · Sistema embebido") == (
        "la tesis de especialidad «Sistema embebido»"
    )
    assert render.format_work("Título sin prefijo") == "el trabajo «Título sin prefijo»"
    # Thesis titles keep a trailing year inside the quotes because theses have no appended year.
    assert render.format_work("Tesis · Análisis electoral (2024)", has_year_suffix=True) == (
        "la tesis «Análisis electoral (2024)»"
    )


@pytest.mark.parametrize(
    "bad_selection",
    [
        {},
        {"bloques": [], "sin_resultados": True},
        {"sin_resultados": "no", "seleccion": []},
        {"sin_resultados": False, "seleccion": "bad"},
        {"sin_resultados": False, "intro": 123, "seleccion": [{"n": 1, "trabajos": [0]}]},
        {"sin_resultados": False, "seleccion": ["not-a-dict"]},
        {"sin_resultados": False, "seleccion": [{"n": 99, "trabajos": [0]}]},
        {"sin_resultados": False, "seleccion": [{"n": True, "trabajos": [0]}]},
        {
            "sin_resultados": False,
            "seleccion": [{"n": 1, "trabajos": [0]}, {"n": 1, "trabajos": [1]}],
        },
        {"sin_resultados": False, "seleccion": [{"n": 1, "trabajos": []}]},
        {"sin_resultados": False, "seleccion": [{"n": 1, "trabajos": [0, 0]}]},
        {"sin_resultados": False, "seleccion": [{"n": 1, "trabajos": [-1]}]},
        {"sin_resultados": False, "seleccion": [{"n": 1, "trabajos": [4]}]},
        {"sin_resultados": False, "seleccion": [{"n": 2, "trabajos": [1]}]},
        {"sin_resultados": False, "seleccion": [{"n": 1, "trabajos": [True]}]},
        {"sin_resultados": True, "seleccion": [{"n": 1, "trabajos": [0]}]},
        {
            "sin_resultados": False,
            "intro": " ".join(["palabra"] * 21),
            "seleccion": [{"n": 1, "trabajos": [0]}],
        },
        {
            "sin_resultados": False,
            "intro": "Según OpenAlex muestro lo más cercano.",
            "seleccion": [{"n": 1, "trabajos": [0]}],
        },
        {
            "sin_resultados": False,
            "seleccion": [{"n": 1, "trabajos": [0]}, {"n": 4, "trabajos": [0]}],
        },
    ],
)
def test_render_search_selection_rejects_invalid_inputs(bad_selection: dict[str, Any]) -> None:
    rows = checks.numbered_rows([search_payload()])
    with pytest.raises(render.SelectionError):
        render.render_search_selection(bad_selection, rows)


def test_selection_error_never_echoes_raw_model_text() -> None:
    rows = checks.numbered_rows([search_payload()])
    sentinel = "secret-visitor-idea-text"
    with pytest.raises(render.SelectionError) as exc_info:
        render.render_search_selection(
            {"sin_resultados": False, "seleccion": [{"n": sentinel, "trabajos": [0]}]}, rows
        )
    assert sentinel not in str(exc_info.value)
