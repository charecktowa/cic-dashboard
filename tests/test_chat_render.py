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


# --- Complete people listings (query_catalog vista=personas) ----------------------------------


def test_render_people_list_for_lab_cites_every_member_and_passes_checks() -> None:
    payload = {
        "vista": "personas",
        "alcance": "ese laboratorio",
        "fuente": "catálogo del CIC",
        "laboratorio": "Procesamiento de Lenguaje Natural",
        "total_coincidencias": 3,
        "integrantes": [
            {
                "n": 1,
                "nombre": "Alexander Gelbukh",
                "laboratorio": "Procesamiento de Lenguaje Natural",
            },
            {
                "n": 2,
                "nombre": "Grigori Sidorov",
                "laboratorio": "Procesamiento de Lenguaje Natural",
            },
            {"n": 3, "nombre": "Irina Gelbukh", "laboratorio": "Procesamiento de Lenguaje Natural"},
        ],
    }
    rendered = render.render_people_list({"query_catalog"}, [payload])
    assert rendered is not None
    assert rendered["bloques"] == [
        {
            "texto": (
                "En el laboratorio Procesamiento de Lenguaje Natural hay 3 personas registradas "
                "en el catálogo del CIC: Alexander Gelbukh [1], Grigori Sidorov [2] e "
                "Irina Gelbukh [3]."
            ),
            "fuentes": [1, 2, 3],
        }
    ]
    assert checks.check(rendered, checks.numbered_rows([payload]), ROSTER, max_words=None) == []


def test_render_people_list_groups_large_snii_rosters_without_truncating() -> None:
    members = [
        {
            "n": i,
            "nombre": f"Integrante {i} Apellido {i}",
            "laboratorio": f"Lab {(i % 3) + 1}",
            "snii_nivel": "Nivel III" if i <= 3 else "Nivel I",
        }
        for i in range(1, 21)
    ]
    roster = [str(m["nombre"]) for m in members]
    payload = {
        "vista": "personas",
        "alcance": "todo el CIC",
        "fuente": "padrón del SNII",
        "snii_nivel_filtrado": "cualquiera",
        "snii_corte": "1.º semestre de 2026",
        "total_coincidencias": 20,
        "integrantes": members,
    }
    rendered = render.render_people_list({"query_catalog"}, [payload])
    assert rendered is not None
    assert len(rendered["bloques"]) == 2
    assert "Nivel III:" in rendered["bloques"][0]["texto"]
    assert "Nivel I:" in rendered["bloques"][1]["texto"]
    all_sources = [n for b in rendered["bloques"] for n in b["fuentes"]]
    assert all_sources == list(range(1, 21))
    assert checks.check(rendered, checks.numbered_rows([payload]), roster, max_words=None) == []


def test_render_people_list_includes_openalex_coverage_for_openalex_thresholds() -> None:
    payload = {
        "vista": "personas",
        "alcance": "todo el CIC",
        "fuente": "OpenAlex",
        "filtro_metrica": "openalex_citas",
        "valor_minimo": 500,
        "personas_consideradas": 12,
        "con_dato": 1,
        "sin_dato": 11,
        "total_coincidencias": 1,
        "integrantes": [
            {
                "n": 1,
                "nombre": "Alexander Gelbukh",
                "laboratorio": "Procesamiento de Lenguaje Natural",
                "valor": 900,
            }
        ],
    }
    rendered = render.render_people_list({"query_catalog"}, [payload])
    assert rendered is not None
    text = rendered["bloques"][0]["texto"]
    assert "al menos 500 citas en OpenAlex" in text
    assert "sin perfil vinculado en OpenAlex para 11 personas" in text
    assert "Alexander Gelbukh (900) [1]" in text
    assert checks.check(rendered, checks.numbered_rows([payload]), ROSTER, max_words=None) == []


def test_render_people_list_renders_snii_groups_and_skips_unfiltered_lab_groups() -> None:
    snii_grouped = {
        "vista": "personas",
        "fuente": "padrón del SNII",
        "snii_corte": "1.º semestre de 2026",
        "agrupar_por": "snii_nivel",
        "personas_consideradas": 12,
        "snii_registrados": 7,
        "sin_dato": 5,
        "grupos": [
            {"n": 1, "snii_nivel": "Nivel III", "personas_en_grupo": 2},
            {"n": 2, "snii_nivel": "Nivel I", "personas_en_grupo": 5},
        ],
    }
    rendered = render.render_people_list({"query_catalog"}, [snii_grouped])
    assert rendered is not None
    assert rendered["bloques"] == [
        {
            "texto": (
                "En el padrón del SNII consultado (1.º semestre de 2026), de 12 personas del CIC "
                "hay 7 con nivel registrado y 5 sin dato en el padrón: Nivel III (2) [1] y "
                "Nivel I (5) [2]."
            ),
            "fuentes": [1, 2],
        }
    ]
    assert checks.check(rendered, checks.numbered_rows([snii_grouped]), ROSTER) == []

    unfiltered_lab_groups = {
        "vista": "personas",
        "agrupar_por": "laboratorio",
        "total_coincidencias": 12,
        "grupos": [{"n": 1, "laboratorio": "Ciberseguridad", "personas_en_grupo": 6}],
    }
    assert render.render_people_list({"query_catalog"}, [unfiltered_lab_groups]) is None
    assert render.render_people_list({"query_catalog", "compare_labs"}, [snii_grouped]) is None
    unfiltered = {
        "vista": "personas",
        "total_coincidencias": 1,
        "integrantes": [{"n": 1, "nombre": "Alexander Gelbukh", "laboratorio": "PLN"}],
    }
    assert render.render_people_list({"query_catalog"}, [unfiltered]) is None


def test_render_yearly_series_cites_span_and_peak_and_passes_checks() -> None:
    payload = {
        "vista": "produccion_anual",
        "alcance": "ese laboratorio",
        "fuente": "catálogo del CIC",
        "laboratorio_consultado": "Robótica y Mecatrónica",
        "total_periodo": 57,
        "total_articulos_periodo": 40,
        "total_congresos_periodo": 17,
        "anio_pico": 2024,
        "valor_pico": 34,
        "ultimo_anio_parcial": 2025,
        "serie_anual": [
            {"n": 1, "anio": 2023, "articulos": 10, "congresos": 3, "publicaciones": 13},
            {"n": 2, "anio": 2024, "articulos": 24, "congresos": 10, "publicaciones": 34},
            {"n": 3, "anio": 2025, "articulos": 6, "congresos": 4, "publicaciones": 10},
        ],
    }
    rendered = render.render_people_list({"query_catalog"}, [payload])
    assert rendered is not None
    assert rendered["bloques"][0]["fuentes"] == [1, 2, 3]
    assert "57 publicaciones entre 2023 [1] y 2025 [3]" in rendered["bloques"][0]["texto"]
    assert "máximo de 34 en 2024 [2]" in rendered["bloques"][0]["texto"]
    assert "Los datos de 2025 (10) [3] son parciales." in rendered["bloques"][0]["texto"]
    assert checks.check(rendered, checks.numbered_rows([payload]), ROSTER) == []


def test_render_yearly_series_reports_citation_peak_when_asked() -> None:
    payload = {
        "vista": "produccion_anual",
        "alcance": "esa persona",
        "fuente": "OpenAlex",
        "persona_consultada": "Alexander Gelbukh",
        "total_trabajos_periodo": 11,
        "total_citas_periodo": 101,
        "anio_pico": 2023,
        "valor_pico": 10,
        "serie_anual": [
            {"n": 1, "anio": 2023, "openalex_trabajos": 10, "openalex_citas": 1},
            {"n": 2, "anio": 2024, "openalex_trabajos": 1, "openalex_citas": 100},
        ],
    }
    rendered = render.render_people_list(
        {"query_catalog"},
        [payload],
        message="¿En qué año recibió más citas Alexander Gelbukh en OpenAlex?",
    )
    assert rendered is not None
    assert "máximo de 100 citas en 2024 [2]" in rendered["bloques"][0]["texto"]
    assert checks.check(rendered, checks.numbered_rows([payload]), ROSTER) == []


def test_render_snii_groups_includes_metric_threshold_clause() -> None:
    payload = {
        "vista": "personas",
        "fuente": "OpenAlex",
        "agrupar_por": "snii_nivel",
        "snii_corte": "1.º semestre de 2026",
        "filtro_metrica": "openalex_citas",
        "valor_minimo": 500,
        "personas_consideradas": 5,
        "snii_registrados": 4,
        "sin_dato": 1,
        "grupos": [
            {"n": 1, "snii_nivel": "Nivel III", "personas_en_grupo": 3},
            {"n": 2, "snii_nivel": "Nivel I", "personas_en_grupo": 1},
        ],
    }
    rendered = render.render_people_list({"query_catalog"}, [payload])
    assert rendered is not None
    assert "con al menos 500 citas en OpenAlex" in rendered["bloques"][0]["texto"]
    assert checks.check(rendered, checks.numbered_rows([payload]), ROSTER) == []
