"""The chat's tools on the fake snapshot: right numbers, honest gaps, no guesses."""

import os
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from cic_dashboard.chat import dictionary, tools
from cic_dashboard.chat.tools import ChatTools
from cic_dashboard.search.service import Fallback, Results
from cic_dashboard.snapshot.store import load as load_table
from tests.conftest import YEAR

ROBOTICS = "Robótica y Mecatrónica"


def semantic_results(query: str) -> Results:
    people = pl.DataFrame(
        {
            "person": ["Persona 1", "Persona 2"],
            "score": [2.0, 1.0],
            "affinity": [100.0, 50.0],
            "matched": ["Tesis de maestría · Robots móviles", "Artículo · Control difuso"],
            "evidence_title": ["Robots móviles", "Control difuso"],
            "evidence_source": ["Tesis de maestría", "Artículo"],
            "evidence_count": [3, 1],
            "related": [["Congreso · Navegación autónoma"], []],
            "lab": ["El laboratorio de la tesis", None],
        },
        schema_overrides={"evidence_count": pl.UInt32},
    )
    labs = (
        people.drop("person")
        .head(1)
        .with_columns(
            lab=pl.lit(ROBOTICS),
            evidence_people=pl.Series([["Persona 1"]]),
            related_people=pl.Series([[["Persona 2", "Persona 3"]]]),
        )
    )
    return Results(query, ["robots"], labs, people)


def term_results(query: str) -> Results:
    people = pl.DataFrame(
        {
            "person": ["Persona 3"],
            "score": [1.0],
            "matched": ["robots"],
            "lab": [ROBOTICS],
            "affinity": [100.0],
        }
    )
    labs = pl.DataFrame(
        {"lab": [ROBOTICS], "score": [1.0], "matched": ["robots"], "affinity": [100.0]}
    )
    return Results(query, ["robots"], labs, people, fallback=Fallback.NO_KEY)


@pytest.fixture
def chat(tables: dict[str, pl.DataFrame]) -> ChatTools:
    return ChatTools(semantic_results)


def run(chat: ChatTools, tool: str, /, **arguments: Any) -> dict[str, Any]:
    return chat.run(tool, arguments).payload


def test_the_model_sees_nine_strict_tools() -> None:
    definitions = tools.definitions()
    assert [d["function"]["name"] for d in definitions] == [
        "search_works",
        "person_profile",
        "rank_people",
        "compare_labs",
        "topic_trends",
        "list_works",
        "collaborations",
        "work_abstract",
        "query_catalog",
    ]
    assert all(d["function"]["parameters"]["additionalProperties"] is False for d in definitions)


CALLS = [
    ("search_works", {"query": "robots"}),
    ("person_profile", {"name": "Persona 1"}),
    ("person_profile", {"name": "Persona 9"}),
    ("rank_people", {"metric": "tesis_dirigidas"}),
    ("rank_people", {"metric": "openalex_citas", "lab": "robótica"}),
    ("rank_people", {"metric": "articulos", "since_year": YEAR - 3}),
    ("compare_labs", {}),
    ("topic_trends", {"years": 3}),
    ("collaborations", {"person": "Persona 1"}),
    ("collaborations", {"lab": "ciberseguridad"}),
    ("collaborations", {}),
    ("collaborations", {"between": "laboratorios"}),
    ("list_works", {"kind": "proyectos", "person": "Persona 1", "role": "dirige"}),
    ("list_works", {"kind": "publicaciones", "person": "Persona 1"}),
    ("list_works", {"kind": "congresos", "lab": "robótica", "since_year": YEAR - 3}),
    ("list_works", {"kind": "proyectos"}),
    ("list_works", {"kind": "tesis", "person": "Persona 1"}),
    ("list_works", {"kind": "openalex", "person": "Persona 1"}),
    ("query_catalog", {"vista": "personas", "lab": "robótica"}),
    ("query_catalog", {"vista": "personas", "snii_nivel": "cualquiera"}),
    ("query_catalog", {"vista": "personas", "snii_nivel": "Nivel II"}),
    ("query_catalog", {"vista": "personas", "agrupar_por": "snii_nivel"}),
    ("query_catalog", {"vista": "personas", "agrupar_por": "laboratorio"}),
    (
        "query_catalog",
        {"vista": "personas", "metrica_min": "openalex_citas", "valor_min": 100},
    ),
    ("query_catalog", {"vista": "resumen_cic"}),
    ("query_catalog", {"vista": "resumen_cic", "lab": "robótica"}),
    ("query_catalog", {"vista": "produccion_anual"}),
    ("query_catalog", {"vista": "produccion_anual", "lab": "robótica", "anio_desde": YEAR - 5}),
    ("query_catalog", {"vista": "produccion_anual", "person": "Persona 1", "fuente": "openalex"}),
    ("query_catalog", {"vista": "revistas"}),
    ("query_catalog", {"vista": "revistas", "lab": "robótica"}),
    ("query_catalog", {"vista": "revistas", "person": "Persona 1", "fuente": "openalex"}),
]


@pytest.mark.parametrize(("name", "arguments"), CALLS)
def test_every_field_a_tool_returns_has_a_meaning(
    chat: ChatTools, name: str, arguments: dict[str, Any]
) -> None:
    output = chat.run(name, arguments)
    assert "error" not in output.payload
    # run() already refuses undocumented fields; the glossary lists every one it sent.
    sent = dict.fromkeys(tools.fields(output.payload))
    assert output.glossary == dictionary.glossary(sent)


def test_rows_are_numbered_from_where_the_last_call_ended(chat: ChatTools) -> None:
    first = chat.run("person_profile", {"name": "Persona 1"})
    rows = [first.payload["perfil"][0]["n"], *(w["n"] for w in first.payload["trabajos_recientes"])]
    assert rows == list(range(1, first.next_row))
    second = chat.run("rank_people", {"metric": "publicaciones"}, first_row=first.next_row)
    assert second.payload["ranking"][0]["n"] == first.next_row


def test_a_profile_keeps_directed_and_committee_theses_apart(
    chat: ChatTools, tables: dict[str, pl.DataFrame]
) -> None:
    (profile,) = run(chat, "person_profile", name="Persona 1")["perfil"]
    roles = tables["advisor_roles"].filter(pl.col("person") == "Persona 1")

    def total(level: str, role: list[str]) -> int:
        return int(
            roles.filter((pl.col("level") == level) & pl.col("role").is_in(role))["theses"].sum()
        )

    assert profile["tesis_dirigidas_doctorado"] == total("Doctorado", ["Director 1", "Director 2"])
    assert profile["comite_doctorado"] == total("Doctorado", ["Comité tutorial"])
    assert profile["tesis_dirigidas_maestria"] == total("Maestría", ["Director 1", "Director 2"])
    assert profile["snii_nivel"] == "Nivel II"
    assert profile["snii_vigencia"] == f"{YEAR - 1}–{YEAR + 3}"
    assert profile["openalex_citas"] == 900


def test_a_missing_link_is_not_shown_as_zero(chat: ChatTools) -> None:
    (profile,) = run(chat, "person_profile", name="Persona 9")["perfil"]
    assert profile["snii_vinculado"] is False
    assert profile["openalex_vinculado"] is False
    assert not {"snii_nivel", "openalex_citas", "openalex_h_index"} & set(profile)


def test_an_ended_snii_term_is_never_declared_expired(chat: ChatTools) -> None:
    (ended,) = run(chat, "person_profile", name="Persona 2")["perfil"]
    assert (ended["snii_nivel"], ended["snii_vigencia"]) == ("Nivel I", "por actualizar")
    (emeritus,) = run(chat, "person_profile", name="Persona 4")["perfil"]
    assert emeritus["snii_vigencia"] == f"desde {YEAR - 10}"


def test_the_new_year_drops_no_one_from_the_snii(
    chat: ChatTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    def registered() -> int:
        rows = run(chat, "compare_labs")["laboratorios"]
        return sum(row["snii_registrados"] for row in rows)

    before = registered()
    monkeypatch.setattr(tools, "current_year", lambda: YEAR + 4)
    assert registered() == before
    (profile,) = run(chat, "person_profile", name="Persona 1")["perfil"]
    assert (profile["snii_nivel"], profile["snii_vigencia"]) == ("Nivel II", "por actualizar")


def test_unknown_and_ambiguous_names_never_pick_someone(chat: ChatTools) -> None:
    assert run(chat, "person_profile", name="Fulano de Tal") == {"encontrado": False}
    candidates = run(chat, "person_profile", name="Persona")["candidatos"]
    assert len(candidates) == tools.names.MAX_CANDIDATES
    # Each candidate is a numbered row, so an answer can cite it when it asks which one.
    assert [row["n"] for row in candidates] == list(range(1, tools.names.MAX_CANDIDATES + 1))
    assert run(chat, "compare_labs", labs=["Laboratorio de Cocina"]) == {"encontrado": False}


def test_rankings_go_down_and_share_places_on_ties(chat: ChatTools) -> None:
    ranking = run(chat, "rank_people", metric="publicaciones", limit=10)["ranking"]
    values = [row["valor"] for row in ranking]
    assert values == sorted(values, reverse=True)
    assert min(values) > 0
    for earlier, later in zip(ranking, ranking[1:], strict=False):
        same = earlier["valor"] == later["valor"]
        assert (later["posicion"] == earlier["posicion"]) is same


def test_a_tie_at_the_cut_is_shown_whole(chat: ChatTools, monkeypatch: pytest.MonkeyPatch) -> None:
    # Who is left out must not depend on alphabetical order.
    tied = pl.DataFrame({"person": ["Persona 3", "Persona 1", "Persona 2"], "valor": [5, 5, 3]})
    monkeypatch.setattr(tools, "metric_values", lambda metric, since_year: tied)
    ranking = run(chat, "rank_people", metric="publicaciones", limit=1)["ranking"]
    assert [(row["posicion"], row["nombre"]) for row in ranking] == [
        (1, "Persona 1"),
        (1, "Persona 3"),
    ]


def test_a_tie_longer_than_the_list_says_how_many_are_left_out(
    chat: ChatTools, monkeypatch: pytest.MonkeyPatch, tables: dict[str, pl.DataFrame]
) -> None:
    everyone = tables["people"].select("person").with_columns(valor=pl.lit(2))
    monkeypatch.setattr(tools, "metric_values", lambda metric, since_year: everyone)
    monkeypatch.setattr(tools, "MAX_RANKED", 3)
    payload = run(chat, "rank_people", metric="publicaciones", limit=1)
    assert len(payload["ranking"]) == 3
    assert payload["empatados_sin_mostrar"] == everyone.height - 3


def test_a_linked_openalex_author_with_zero_citations_is_ranked(
    chat: ChatTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    linked = pl.DataFrame({"person": ["Persona 1", "Persona 2"], "valor": [7, 0]})
    monkeypatch.setattr(tools, "metric_values", lambda metric, since_year: linked)
    payload = run(chat, "rank_people", metric="openalex_citas", limit=10)
    assert payload["con_dato"] == 2
    assert [row["valor"] for row in payload["ranking"]] == [7, 0]


def test_openalex_rankings_say_who_is_left_out(
    chat: ChatTools, tables: dict[str, pl.DataFrame]
) -> None:
    payload = run(chat, "rank_people", metric="openalex_citas")
    # Only Persona 1 has a linked profile in the fake snapshot.
    assert (payload["con_dato"], payload["sin_dato"]) == (1, tables["people"].height - 1)
    assert [row["nombre"] for row in payload["ranking"]] == ["Persona 1"]


def test_since_year_only_counts_publications_from_then_on(
    chat: ChatTools, tables: dict[str, pl.DataFrame]
) -> None:
    since = YEAR - 3
    payload = run(chat, "rank_people", metric="articulos", since_year=since, limit=1)
    top = payload["ranking"][0]
    expected = (
        tables["person_year"]
        .filter(
            (pl.col("person") == top["nombre"])
            & (pl.col("kind") == "Artículo")
            & (pl.col("year") >= since)
        )["outputs"]
        .sum()
    )
    assert (payload["desde_anio"], top["valor"]) == (since, expected)
    error = run(chat, "rank_people", metric="proyectos", since_year=since)["error"]
    assert "since_year" in error


def test_a_lab_ranking_only_ranks_that_lab(chat: ChatTools) -> None:
    payload = run(chat, "rank_people", metric="publicaciones", lab="robótica")
    assert payload["laboratorio"] == ROBOTICS
    assert {row["laboratorio"] for row in payload["ranking"]} == {ROBOTICS}


def test_compare_labs_counts_everyone_registered_in_the_snii(
    chat: ChatTools, tables: dict[str, pl.DataFrame]
) -> None:
    rows = run(chat, "compare_labs")["laboratorios"]
    assert len(rows) == tables["lab_stats"].height
    # Persona 2 (Nivel I) counts too, though their term has ended: so does Laboratorios.
    assert sum(row["snii_registrados"] for row in rows) == 3
    levels = {level["snii_nivel"] for row in rows for level in row["snii_por_nivel"]}
    assert levels == {"Nivel I", "Nivel II", "Emérito"}


def test_compare_labs_keeps_the_order_asked(chat: ChatTools) -> None:
    rows = run(chat, "compare_labs", labs=["ciberseguridad", "robótica", "Robótica y Mecatrónica"])
    assert [row["laboratorio"] for row in rows["laboratorios"]] == ["Ciberseguridad", ROBOTICS]


def test_topic_trends_split_rising_and_falling_terms(chat: ChatTools) -> None:
    payload = run(chat, "topic_trends", years=3)
    year = YEAR - 1  # the last complete one
    assert (payload["periodo_reciente"], payload["periodo_anterior"]) == (
        f"{year - 2}–{year}",
        f"{year - 5}–{year - 3}",
    )
    assert all(row["cambio_puntos"] > 0 for row in payload["crecen"])
    assert all(row["cambio_puntos"] < 0 for row in payload["bajan"])
    # "What was studied most?" has its own lists, by titles and not by change.
    for key in ("reciente", "anterior"):
        titles = [row[f"titulos_periodo_{key}"] for row in payload[f"mas_frecuentes_{key}"]]
        assert titles == sorted(titles, reverse=True)
        assert titles[0] >= max(row[f"titulos_periodo_{key}"] for row in payload["crecen"])


@pytest.mark.usefixtures("after_new_year")
def test_the_new_year_moves_no_window_past_the_catalog(chat: ChatTools) -> None:
    payload = run(chat, "topic_trends")
    assert (payload["periodo_reciente"], payload["periodo_anterior"]) == (
        f"{YEAR - 4}–{YEAR - 1}",
        f"{YEAR - 8}–{YEAR - 5}",
    )
    # The counts come from those same years, not only the labels.
    used = load_table("term_year").group_by("term", "year").agg(pl.sum("titles"))
    for key, last in (("reciente", YEAR - 1), ("anterior", YEAR - 5)):
        period = used.filter(pl.col("year").is_between(last - 3, last))
        for row in payload[f"mas_frecuentes_{key}"]:
            titles = period.filter(pl.col("term") == row["termino"])["titles"].sum()
            assert row[f"titulos_periodo_{key}"] == titles
    for definition in tools.definitions():
        since = definition["function"]["parameters"]["properties"].get("since_year")
        assert since is None or since["maximum"] == YEAR


def test_the_tools_are_defined_without_a_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    def unreadable() -> int:
        raise FileNotFoundError("meta.parquet")

    monkeypatch.setattr(tools, "snapshot_year", unreadable)
    assert {d["function"]["name"] for d in tools.definitions()} == tools.TOOL_NAMES


def test_the_most_frequent_terms_need_no_minimum(
    chat: ChatTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A new term with few titles in all can still be the most used of its period.
    terms = pl.DataFrame({"term": ["new", "old"], "recent": [7, 1], "before": [0, 9]})
    counted = terms.with_columns(change=pl.Series([1.0, -1.0]))

    def rising(years: int, least: int, *, year: int) -> pl.DataFrame:
        return counted.filter(pl.col("recent") + pl.col("before") >= least)

    monkeypatch.setattr(tools, "rising_terms", rising)
    payload = run(chat, "topic_trends")
    assert payload["mas_frecuentes_reciente"][0]["termino"] == "new"
    assert payload["crecen"] == []


def test_a_lab_thesis_with_nobody_in_the_catalog_is_listed(
    chat: ChatTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    alone = tools.thesis_works(None).head(1).with_columns(personas=pl.col("personas").list.head(0))
    monkeypatch.setattr(tools, "work_rows", lambda kind, person, lab: alone)
    (work,) = run(chat, "list_works", kind="tesis", lab="robótica")["trabajos"]
    assert "personas" not in work


def test_a_lab_is_not_its_own_collaborator(chat: ChatTools) -> None:
    payload = run(chat, "collaborations", lab="ciberseguridad")
    others = {row["laboratorio"] for row in payload["laboratorios_vinculados"]}
    assert others
    assert "Ciberseguridad" not in others


def test_collaborations_of_a_person_come_from_their_shared_theses(
    chat: ChatTools, tables: dict[str, pl.DataFrame]
) -> None:
    payload = run(chat, "collaborations", person="Persona 1")
    expected = tables["person_pairs"].filter(pl.col("person") == "Persona 1")["theses"].max()
    assert payload["colaboradores"][0]["tesis_compartidas"] == expected
    error = run(chat, "collaborations", person="Persona 1", lab="robótica")["error"]
    assert "no de ambos" in error


def test_search_shows_evidence_or_the_terms_it_matched(tables: dict[str, pl.DataFrame]) -> None:
    semantic = ChatTools(semantic_results).run("search_works", {"query": "robots"}).payload
    assert semantic["busqueda"] == "semántica"
    first = semantic["asesores_afines"][0]
    assert first["trabajo_mas_cercano"] == "Tesis de maestría · Robots móviles"
    # How many works are close is not how many are on the topic, so the models never see it.
    assert 3 not in first.values()
    # The person's own lab, not the closest work's.
    homes = dict(tables["people"].select("person", "lab").iter_rows())
    assert first["laboratorio"] == homes["Persona 1"]
    assert first["otros_trabajos"] == ["Trabajo de congreso · Navegación autónoma"]
    # A lab's works say whose they are.
    lab = semantic["laboratorios_afines"][0]
    assert lab["trabajo_mas_cercano"] == {
        "tipo_y_titulo": "Tesis de maestría · Robots móviles",
        "personas_del_trabajo": ["Persona 1"],
    }
    assert lab["otros_trabajos"] == [
        {
            "tipo_y_titulo": "Trabajo de congreso · Navegación autónoma",
            "personas_del_trabajo": ["Persona 2", "Persona 3"],
        }
    ]
    by_terms = ChatTools(term_results).run("search_works", {"query": "robots"}).payload
    assert by_terms["busqueda"] == "por términos"
    assert by_terms["asesores_afines"][0]["terminos_coincidentes"] == "robots"


@pytest.mark.parametrize(
    ("arguments", "searched"),
    [
        ({"query": "sordera", "english": "Deaf people"}, "sordera, Deaf people"),
        ({"query": "sordera"}, "sordera"),
        # Together they fit exactly; one letter more and the English title is left out.
        ({"query": "x" * 487, "english": "Deaf people"}, "x" * 487 + ", Deaf people"),
        ({"query": "x" * 488, "english": "Deaf people"}, "x" * 488),
    ],
)
def test_a_search_adds_the_english_title_when_it_fits(
    tables: dict[str, pl.DataFrame], arguments: dict[str, Any], searched: str
) -> None:
    asked: list[str] = []

    def search(query: str) -> Results:
        asked.append(query)
        return semantic_results(query)

    assert "error" not in ChatTools(search).run("search_works", arguments).payload
    assert asked == [searched]


@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        ("rank_people", {"metric": "edad"}, "metric debe ser uno de"),
        ("rank_people", {"metric": "articulos", "limit": 50}, "entero entre 1 y 10"),
        ("rank_people", {"metric": "articulos", "limit": True}, "entero"),
        ("rank_people", {}, "Faltan argumentos: metric"),
        ("rank_people", {"metric": None}, "Faltan argumentos: metric"),
        ("person_profile", {"name": "Persona 1", "genero": "x"}, "Argumentos desconocidos: genero"),
        ("person_profile", {"name": "   "}, "texto no vacío"),
        ("search_works", {"query": "x" * 501}, "500 caracteres"),
        ("search_works", {"query": "robots", "english": "x" * 121}, "120 caracteres"),
        ("compare_labs", {"labs": ["a", "b", "c", "d", "e"]}, "lista de 1 a 4"),
        ("run_sql", {"sql": "SELECT 1"}, "No existe la herramienta run_sql"),
    ],
)
def test_bad_arguments_get_a_plain_error_back(
    chat: ChatTools, name: str, arguments: dict[str, Any], error: str
) -> None:
    payload = chat.run(name, arguments).payload
    assert list(payload) == ["error"]
    assert error in payload["error"]


def test_padded_text_is_trimmed_before_it_is_checked(chat: ChatTools) -> None:
    payload = run(chat, "rank_people", metric="  articulos  ")
    assert payload["metrica"] == "articulos"


def test_recent_works_keep_repeats_and_date_projects_by_their_last_year(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = {
        "output_titles": pl.DataFrame(
            {
                "person": ["P"] * 2,
                "title": ["Mismo título"] * 2,
                "kind": ["Artículo"] * 2,
                "year": [YEAR - 3] * 2,
            }
        ),
        "project_titles": pl.DataFrame(
            {"person": ["P"], "title": ["Proyecto largo"], "years": [[YEAR - 6, YEAR - 1]]}
        ),
    }
    monkeypatch.setattr(tools, "load_optional", fake.get)
    works = tools.recent_works("P")
    assert [(w["titulo"], w["anio"]) for w in works] == [
        ("Proyecto largo", YEAR - 1),
        ("Mismo título", YEAR - 3),
        ("Mismo título", YEAR - 3),
    ]


def test_recent_works_without_title_tables_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "load_optional", lambda name: None)
    assert tools.recent_works("P") == []


def test_an_unreadable_snapshot_is_an_error_not_a_crash(
    chat: ChatTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(name: str) -> pl.DataFrame:
        raise FileNotFoundError(name)

    monkeypatch.setattr(tools, "load", missing)
    output = chat.run("rank_people", {"metric": "articulos"})
    assert list(output.payload) == ["error"]


def test_tool_names_list_every_tool() -> None:
    from cic_dashboard.chat import tools

    assert {d["function"]["name"] for d in tools.definitions()} == tools.TOOL_NAMES


def test_a_list_of_theses_puts_the_directed_ones_first_and_counts_them_apart(
    chat: ChatTools,
) -> None:
    listed = run(chat, "list_works", kind="tesis", person="Persona 1", limit=10)
    roles = load_table("advisor_roles").filter(pl.col("person") == "Persona 1")
    directed = int(roles.filter(pl.col("role").is_in(["Director 1", "Director 2"]))["theses"].sum())
    assert listed["total_dirigidas"] == directed
    assert listed["total_dirigidas"] + listed["total_comite"] == listed["total_trabajos"]
    assert listed["trabajos"]
    mine = [
        next(p["rol"] for p in work["personas"] if p["nombre"] == "Persona 1")
        for work in listed["trabajos"]
    ]
    # Directed first: no committee seat before a directed thesis.
    assert mine == sorted(mine, key=lambda role: role == "comité tutorial")
    # Persona 1 directs more than the list holds, so only directed theses are shown.
    assert listed["total_dirigidas"] >= len(mine)
    assert set(mine) <= {"dirección", "codirección"}


def test_a_list_names_each_person_once_and_shows_how_many_there_are(chat: ChatTools) -> None:
    listed = run(chat, "list_works", kind="publicaciones", lab="robótica", limit=3)
    assert len(listed["trabajos"]) == 3 < listed["total_trabajos"]
    members = {p for p, lab in tools.labs_by_person().items() if lab == ROBOTICS}
    for work in listed["trabajos"]:
        names = [p["nombre"] for p in work["personas"]]
        assert len(names) == len(set(names))
        assert members & set(names)


def test_openalex_works_go_by_citations_and_drop_empty_fields(chat: ChatTools) -> None:
    listed = run(chat, "list_works", kind="openalex", person="Persona 1")
    assert len(listed["trabajos"]) > 1
    # Dissertations are hidden, as on the profile page.
    assert all(work["tipo"] != "dissertation" for work in listed["trabajos"])
    citations = [work["citas"] for work in listed["trabajos"]]
    assert citations == sorted(citations, reverse=True)
    assert all(work.get("doi") != "" and work.get("revista") != "" for work in listed["trabajos"])
    recent = run(chat, "list_works", kind="openalex", person="Persona 1", order="recientes")
    dated = ["anio" in work for work in recent["trabajos"]]
    # A work without a year goes after every dated one.
    assert dated == sorted(dated, reverse=True)
    years = [work["anio"] for work in recent["trabajos"] if "anio" in work]
    assert len(years) > 1
    assert years == sorted(years, reverse=True)


@pytest.mark.parametrize(
    "arguments",
    [
        {"kind": "articulos", "order": "citas"},
        {"kind": "tesis", "since_year": YEAR - 3},
        {"kind": "proyectos", "person": "Persona 1", "lab": "robótica"},
        {"kind": "proyectos", "role": "dirige"},
        {"kind": "articulos", "person": "Persona 1", "role": "dirige"},
    ],
)
def test_list_works_refuses_what_the_catalog_cannot_answer(
    chat: ChatTools, arguments: dict[str, Any]
) -> None:
    assert "error" in run(chat, "list_works", **arguments)


def test_an_article_and_its_reprint_are_listed_twice(chat: ChatTools) -> None:
    # Same title, year and kind are two outputs, as on the profile (CodeRabbit on #55).
    titles = load_table("output_titles")
    person = (
        titles.group_by("person", "title", "year", "kind")
        .len()
        .filter(pl.col("len") > 1)["person"][0]
    )
    listed = run(chat, "list_works", kind="publicaciones", person=person, limit=10)
    assert listed["total_trabajos"] == titles.filter(pl.col("person") == person).height


def test_a_thesis_title_keeps_its_inner_quotes(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = pl.DataFrame(
        {
            "title": ['"A" contra "B"'],
            "level": ["Maestría"],
            "lab": ["Lab"],
            "director_1": ["P"],
            "director_2": [None],
            "committee": [[]],
            "others": [0],
        },
        schema_overrides={"director_2": pl.String, "committee": pl.List(pl.String)},
    )
    monkeypatch.setattr(tools, "load", lambda name: fake)
    assert tools.thesis_works(None)["titulo"].to_list() == ['"A" contra "B"']


def test_comparing_labs_says_which_leads_each_measure(chat: ChatTools) -> None:
    payload = run(chat, "compare_labs")
    labs = {row["laboratorio"]: row for row in payload["laboratorios"]}
    assert {row["medida"] for row in payload["valores_mas_altos"]} <= set(
        tools.LAB_MEASURES.values()
    )
    fields = {words: field for field, words in tools.LAB_MEASURES.items()}
    for row in payload["valores_mas_altos"]:
        field = fields[row["medida"]]
        assert row["valor"] == labs[row["laboratorio"]][field]
        assert row["valor"] == max(lab[field] for lab in labs.values())
    assert "valores_mas_altos" not in run(chat, "compare_labs", labs=["robótica"])


def test_every_lab_on_a_tie_leads() -> None:
    row = dict.fromkeys(tools.LAB_MEASURES, 0) | {"proyectos": 4}
    found = tools.leaders([row | {"laboratorio": "A"}, row | {"laboratorio": "B"}])
    # And a measure nobody has leads no one.
    assert [(r["medida"], r["laboratorio"]) for r in found] == [
        ("proyectos", "A"),
        ("proyectos", "B"),
    ]


def test_stored_openalex_works_are_not_called_a_total(chat: ChatTools) -> None:
    listed = run(chat, "list_works", kind="openalex", person="Persona 1", limit=1)
    (profile,) = run(chat, "person_profile", name="Persona 1")["perfil"]
    assert "total_trabajos" not in listed
    assert listed["mas_citados_guardados"] > 1
    assert listed["openalex_trabajos"] == profile["openalex_trabajos"]


@pytest.mark.parametrize("extra", [{"person": "Persona 1"}, {"lab": "robótica"}])
def test_links_between_labs_take_no_person_or_lab(chat: ChatTools, extra: dict[str, str]) -> None:
    assert "error" in run(chat, "collaborations", between="laboratorios", **extra)


def test_projects_someone_leads_are_counted_apart(chat: ChatTools) -> None:
    listed = run(chat, "list_works", kind="proyectos", person="Persona 1", limit=10)
    assert listed["total_responsable"] + listed["total_colaboracion"] == listed["total_trabajos"]
    led = run(chat, "list_works", kind="proyectos", person="Persona 1", role="dirige", limit=10)
    assert len(led["trabajos"]) == led["total_responsable"] == listed["total_responsable"]
    # The total is of the works listed, not of all the person takes part in.
    assert led["total_trabajos"] == led["total_responsable"]
    assert "total_colaboracion" not in led
    for work in led["trabajos"]:
        assert {"nombre": "Persona 1", "rol": "responsabilidad técnica"} in work["personas"]


def test_a_ranking_says_what_it_counts(chat: ChatTools) -> None:
    catalog = run(chat, "rank_people", metric="publicaciones")
    assert catalog["fuente"] == "catálogo del CIC"
    assert catalog["alcance"] == "todo el CIC, todos los temas"
    openalex = run(chat, "rank_people", metric="openalex_h_index", lab="robótica")
    assert openalex["fuente"] == "OpenAlex"
    assert openalex["alcance"] == "ese laboratorio, todos los temas"
    assert openalex["personas_consideradas"] == openalex["con_dato"] + openalex["sin_dato"]


def test_labs_are_ranked_by_what_they_share(chat: ChatTools) -> None:
    rows = run(chat, "collaborations", between="laboratorios")["laboratorios_que_mas_comparten"]
    totals = [row["total_compartidos"] for row in rows]
    assert totals == sorted(totals, reverse=True)
    assert all(row["total_compartidos"] > 0 for row in rows)
    for row in rows:
        kinds = ("publicaciones_compartidas", "proyectos_compartidos", "codirecciones_compartidas")
        assert sum(row[kind] for kind in kinds) == row["total_compartidos"] > 0
        links = run(chat, "collaborations", lab=row["laboratorio"])["laboratorios_vinculados"]
        assert row["laboratorios_distintos"] == len({link["laboratorio"] for link in links})


def test_search_skips_the_closest_work_in_other_works_and_caps_the_list(
    tables: dict[str, pl.DataFrame],
) -> None:
    def repeated_results(query: str) -> Results:
        base = semantic_results(query)
        extra = [
            "Tesis de maestría · Robots móviles (2023)",
            "Congreso · Navegación autónoma (2022)",
            "Artículo · Visión estéreo (2021)",
            "Proyecto · Drones ligeros (2020)",
            "Artículo · Control adaptativo (2019)",
        ]
        people = base.people.with_columns(related=pl.Series([extra, []]))
        labs = base.labs.with_columns(
            related=pl.Series([extra]),
            related_people=pl.Series([[["Persona 1"]] * len(extra)]),
        )
        return Results(query, ["robots"], labs, people)

    payload = ChatTools(repeated_results).run("search_works", {"query": "robots"}).payload
    person_others = payload["asesores_afines"][0]["otros_trabajos"]
    assert person_others == [
        "Trabajo de congreso · Navegación autónoma (2022)",
        "Artículo · Visión estéreo (2021)",
        "Proyecto · Drones ligeros (2020)",
    ]
    lab_others = payload["laboratorios_afines"][0]["otros_trabajos"]
    assert lab_others == [
        {
            "tipo_y_titulo": "Trabajo de congreso · Navegación autónoma (2022)",
            "personas_del_trabajo": ["Persona 1"],
        },
        {
            "tipo_y_titulo": "Artículo · Visión estéreo (2021)",
            "personas_del_trabajo": ["Persona 1"],
        },
        {
            "tipo_y_titulo": "Proyecto · Drones ligeros (2020)",
            "personas_del_trabajo": ["Persona 1"],
        },
    ]


def test_list_works_for_a_person_includes_their_catalog_lab(
    chat: ChatTools, tables: dict[str, pl.DataFrame]
) -> None:
    homes = dict(tables["people"].select("person", "lab").iter_rows())
    listed = run(chat, "list_works", kind="proyectos", person="Persona 1", role="dirige")
    assert listed["persona_consultada"] == "Persona 1"
    assert listed["laboratorio"] == homes["Persona 1"]


def test_same_work_matches_exact_title_or_year_suffix_only() -> None:
    closest = "Artículo · Control difuso"
    assert tools.same_work("Artículo · Control difuso", closest)
    assert tools.same_work("Artículo · Control difuso (2024)", closest)
    assert not tools.same_work("Artículo · Control difuso (revisión) (2024)", closest)
    assert not tools.same_work("Artículo · Control difuso (revisión)", closest)


def _write_fake_abstracts(data_dir: Path, rows: list[dict[str, Any]]) -> None:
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
    pl.DataFrame(rows, schema=schema).write_parquet(data_dir / "openalex_abstracts.parquet")


def test_work_abstract_returns_matching_abstract_and_glossary(
    chat: ChatTools, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = Path(os.environ["CIC_DATA_DIR"])
    for path in source.glob("*.parquet"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    _write_fake_abstracts(
        tmp_path,
        [
            {
                "title": "Deep Learning for Medical Radiology Segmentation",
                "year": 2024,
                "type": "article",
                "venue": "IEEE Access",
                "doi": "https://doi.org/10.1000/med",
                "cited_by_count": 11,
                "abstract": (
                    "We evaluate U-Net architectures on chest CT scans with 94.2% Dice accuracy."
                ),
                "topics": "Medical Imaging · Deep Learning",
                "people": ["Persona 1"],
            },
            {
                "title": "Topics Only Publication Without Abstract",
                "year": 2023,
                "type": "conference-paper",
                "venue": "MICAI",
                "doi": "",
                "cited_by_count": 1,
                "abstract": "",
                "topics": "Natural Language Processing",
                "people": ["Persona 1"],
            },
        ],
    )
    monkeypatch.setenv("CIC_DATA_DIR", str(tmp_path))

    output = chat.run("work_abstract", {"title": "Medical Radiology Segmentation"})
    assert "resumen:" in output.glossary
    assert "temas_openalex:" in output.glossary
    assert output.payload["fuente"] == "OpenAlex"
    (work,) = output.payload["trabajos"]
    assert work["n"] == 1
    assert work["titulo"] == "Deep Learning for Medical Radiology Segmentation"
    assert work["tipo"] == "artículo"
    assert work["doi"] == "https://doi.org/10.1000/med"
    assert "94.2%" in work["resumen"]

    topics_only = run(
        chat, "work_abstract", title="Topics Only Publication Without Abstract", person="Persona 1"
    )
    assert topics_only["trabajos"][0]["resumen"] is None
    assert topics_only["trabajos"][0]["temas_openalex"] == "Natural Language Processing"

    missing = run(chat, "work_abstract", title="Completely Unrelated Work Title")
    assert missing == {"encontrado": False, "fuente": "OpenAlex"}


def test_work_abstract_reports_error_when_table_is_missing(chat: ChatTools) -> None:
    assert "error" in run(chat, "work_abstract", title="Deep Learning for Robots")


def test_search_works_attaches_resumen_cercano_for_matched_article_only(
    tables: dict[str, pl.DataFrame], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = Path(os.environ["CIC_DATA_DIR"])
    for path in source.glob("*.parquet"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    _write_fake_abstracts(
        tmp_path,
        [
            {
                "title": "Robots móviles",
                "year": 2024,
                "type": "article",
                "venue": "Sensors",
                "doi": "https://doi.org/10.1000/rob",
                "cited_by_count": 7,
                "abstract": "Control predictivo para robots móviles autónomos en interiores.",
                "topics": "Robotics",
                "people": ["Persona 1"],
            }
        ],
    )
    monkeypatch.setenv("CIC_DATA_DIR", str(tmp_path))

    def article_and_thesis_results(query: str) -> Results:
        base = semantic_results(query)
        people = base.people.with_columns(
            matched=pl.Series(["Artículo · Robots móviles", "Tesis · Robots móviles"])
        )
        labs = base.labs.with_columns(
            matched=pl.Series(["Artículo · Robots móviles"]),
            evidence_people=pl.Series([["Persona 1"]]),
        )
        return Results(query, ["robots"], labs, people)

    output = ChatTools(article_and_thesis_results).run("search_works", {"query": "robots"})
    assert "resumen_cercano:" in output.glossary
    rows = output.payload["asesores_afines"]
    assert "Control predictivo" in rows[0]["resumen_cercano"]
    # The second hit is a Thesis, so it never gets an OpenAlex abstract attached.
    assert "resumen_cercano" not in rows[1]
    # Lab hits also receive resumen_cercano when a linked author has an abstract.
    lab_rows = output.payload["laboratorios_afines"]
    assert "Control predictivo" in lab_rows[0]["resumen_cercano"]


def test_query_catalog_personas_lists_every_lab_member_without_externals(
    chat: ChatTools, tables: dict[str, pl.DataFrame]
) -> None:
    expected = tables["people"].filter(pl.col("lab") == ROBOTICS).sort("person")["person"].to_list()
    payload = run(chat, "query_catalog", vista="personas", lab="robótica")
    assert payload["laboratorio"] == ROBOTICS
    assert payload["total_coincidencias"] == len(expected)
    assert [row["nombre"] for row in payload["integrantes"]] == expected

    everyone = run(chat, "query_catalog", vista="personas")
    staff = tables["people"].filter(pl.col("lab").is_not_null())["person"].to_list()
    assert everyone["total_coincidencias"] == len(staff)
    assert all(row["laboratorio"] is not None for row in everyone["integrantes"])


def test_query_catalog_personas_filters_and_groups_snii_honestly(
    chat: ChatTools, tables: dict[str, pl.DataFrame]
) -> None:
    all_snii = run(chat, "query_catalog", vista="personas", snii_nivel="cualquiera")
    assert all_snii["fuente"] == "padrón del SNII"
    assert all_snii["snii_corte"] == "2.º semestre de 2025"
    assert [row["nombre"] for row in all_snii["integrantes"]] == [
        "Persona 1",
        "Persona 2",
        "Persona 4",
    ]

    level_two = run(chat, "query_catalog", vista="personas", snii_nivel="Nivel II")
    assert [row["nombre"] for row in level_two["integrantes"]] == ["Persona 1"]

    # Accent-, case-, and numeral-insensitive normalization for SNII levels.
    emeritus = run(chat, "query_catalog", vista="personas", snii_nivel="emerito")
    assert emeritus["snii_nivel_filtrado"] == "Emérito"
    assert [row["nombre"] for row in emeritus["integrantes"]] == ["Persona 4"]
    level_two_arabic = run(chat, "query_catalog", vista="personas", snii_nivel="Nivel 2")
    assert level_two_arabic["snii_nivel_filtrado"] == "Nivel II"
    assert [row["nombre"] for row in level_two_arabic["integrantes"]] == ["Persona 1"]

    grouped = run(chat, "query_catalog", vista="personas", agrupar_por="snii_nivel")
    staff_count = tables["people"].filter(pl.col("lab").is_not_null()).height
    assert grouped["personas_consideradas"] == staff_count
    assert grouped["snii_registrados"] == 3
    assert grouped["sin_dato"] == staff_count - 3
    assert [(g["snii_nivel"], g["personas_en_grupo"]) for g in grouped["grupos"]] == [
        ("Emérito", 1),
        ("Nivel II", 1),
        ("Nivel I", 1),
    ]

    by_lab = run(
        chat, "query_catalog", vista="personas", snii_nivel="cualquiera", agrupar_por="laboratorio"
    )
    assert by_lab["total_coincidencias"] == 3
    assert sum(g["personas_en_grupo"] for g in by_lab["grupos"]) == 3


def test_query_catalog_personas_threshold_tracks_openalex_coverage(
    chat: ChatTools, tables: dict[str, pl.DataFrame]
) -> None:
    staff_count = tables["people"].filter(pl.col("lab").is_not_null()).height
    payload = run(
        chat, "query_catalog", vista="personas", metrica_min="openalex_citas", valor_min=500
    )
    assert payload["fuente"] == "OpenAlex"
    assert (payload["personas_consideradas"], payload["con_dato"], payload["sin_dato"]) == (
        staff_count,
        1,
        staff_count - 1,
    )
    assert [(r["nombre"], r["valor"]) for r in payload["integrantes"]] == [("Persona 1", 900)]


def test_query_catalog_resumen_cic_returns_deduplicated_totals_and_lab_signature(
    chat: ChatTools, tables: dict[str, pl.DataFrame]
) -> None:
    cic = run(chat, "query_catalog", vista="resumen_cic")
    assert cic["snii_registrados"] == 3
    measures = {row["medida"]: row["valor"] for row in cic["totales"]}
    # Never emits the gendered "Personas investigadoras" label from totals.parquet.
    assert "Personas investigadoras" not in measures
    assert measures["personas adscritas al CIC"] == (
        tables["people"].filter(pl.col("lab").is_not_null()).height
    )
    assert measures["laboratorios del CIC"] == tables["lab_stats"].height
    assert cic["idiomas"]

    lab_summary = run(chat, "query_catalog", vista="resumen_cic", lab="robótica")
    assert lab_summary["laboratorio"] == ROBOTICS
    assert lab_summary["resumen_laboratorio"][0]["laboratorio"] == ROBOTICS
    assert isinstance(lab_summary["temas_distintivos"], list)


@pytest.mark.parametrize(
    "bad_args",
    [
        {"vista": "resumen_cic", "snii_nivel": "Nivel I"},
        {"vista": "resumen_cic", "agrupar_por": "laboratorio"},
        {"vista": "personas", "metrica_min": "tesis_dirigidas"},
        {"vista": "personas", "valor_min": 5},
        {"vista": "personas", "lab": "robótica", "agrupar_por": "laboratorio"},
        {"vista": "personas", "snii_nivel": "Nivel I", "agrupar_por": "snii_nivel"},
        {"vista": "personas", "person": "Persona 1"},
        {"vista": "produccion_anual", "lab": "robótica", "person": "Persona 1"},
        {"vista": "produccion_anual", "fuente": "openalex"},
        {"vista": "produccion_anual", "anio_desde": YEAR, "anio_hasta": YEAR - 2},
        {"vista": "revistas", "lab": "robótica", "person": "Persona 1"},
        {"vista": "revistas", "anio_desde": YEAR - 2},
    ],
)
def test_query_catalog_rejects_incompatible_arguments(
    chat: ChatTools, bad_args: dict[str, Any]
) -> None:
    assert "error" in chat.run("query_catalog", bad_args).payload


def test_query_catalog_produccion_anual_uses_deduplicated_cic_and_supports_openalex(
    chat: ChatTools, tables: dict[str, pl.DataFrame]
) -> None:
    cic = run(chat, "query_catalog", vista="produccion_anual")
    expected_total = int(tables["outputs_by_year"].filter(pl.col("lab").is_null())["outputs"].sum())
    assert cic["fuente"] == "catálogo del CIC"
    assert cic["total_periodo"] == expected_total
    assert cic["total_articulos_periodo"] + cic["total_congresos_periodo"] == expected_total
    assert [r["anio"] for r in cic["serie_anual"]] == sorted(r["anio"] for r in cic["serie_anual"])
    assert cic["ultimo_anio_parcial"] == YEAR

    scoped = run(
        chat,
        "query_catalog",
        vista="produccion_anual",
        lab="robótica",
        anio_desde=YEAR - 3,
        anio_hasta=YEAR - 1,
    )
    assert scoped["laboratorio_consultado"] == ROBOTICS
    assert all(YEAR - 3 <= r["anio"] <= YEAR - 1 for r in scoped["serie_anual"])
    assert "ultimo_anio_parcial" not in scoped

    oa = run(chat, "query_catalog", vista="produccion_anual", person="Persona 1", fuente="openalex")
    assert oa["fuente"] == "OpenAlex"
    assert oa["persona_consultada"] == "Persona 1"
    assert oa["total_trabajos_periodo"] == 9
    assert oa["total_citas_periodo"] == 150


def test_query_catalog_revistas_returns_catalog_and_openalex_top_venues(
    chat: ChatTools,
) -> None:
    cic = run(chat, "query_catalog", vista="revistas")
    assert cic["fuente"] == "catálogo del CIC"
    assert cic["total_revistas_distintas"] >= len(cic["revistas"]) > 0
    totals = [r["publicaciones"] for r in cic["revistas"]]
    assert totals == sorted(totals, reverse=True)

    oa = run(chat, "query_catalog", vista="revistas", person="Persona 1", fuente="openalex")
    assert oa["fuente"] == "OpenAlex"
    assert [(r["revista"], r["openalex_trabajos"]) for r in oa["revistas"]] == [
        ("IEEE Access", 9),
        ("arXiv", 4),
    ]


def test_query_catalog_revistas_handles_null_years_and_openalex_200_cap(
    chat: ChatTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cic_dashboard.snapshot import views

    undated = pl.DataFrame(
        {
            "lab": pl.Series([None], dtype=pl.String),
            "venue": ["Undated Journal"],
            "kind": ["Artículo"],
            "outputs": [99],
            "first": pl.Series([None], dtype=pl.Int64),
            "last": pl.Series([None], dtype=pl.Int64),
        }
    )
    orig_load = views.load
    monkeypatch.setattr(
        views,
        "load",
        lambda name: undated if name == "venues" else orig_load(name),
    )
    cic = run(chat, "query_catalog", vista="revistas")
    top = cic["revistas"][0]
    assert top["revista"] == "Undated Journal"
    assert top["primer_anio"] is None
    assert top["ultimo_anio"] is None

    # Even when grouping duplicate display names shrinks a 200-group OpenAlex page below 200 rows,
    # OpenAlex venue counts stay reported as a lower bound rather than an exact total.
    capped_with_dups = pl.DataFrame(
        {
            "lab": pl.Series([None] * 198, dtype=pl.String),
            "venue": [f"Venue {i}" for i in range(197)] + ["Venue 0"],
            "works": [200 - i for i in range(198)],
        }
    )
    orig_load_opt = views.load_optional
    monkeypatch.setattr(
        views,
        "load_optional",
        lambda name: capped_with_dups if name == "openalex_cic_venues" else orig_load_opt(name),
    )
    oa = run(chat, "query_catalog", vista="revistas", fuente="openalex")
    assert oa["total_revistas_distintas_al_menos"] == 197
    assert oa["total_revistas_truncado"] is True
    assert "total_revistas_distintas" not in oa
