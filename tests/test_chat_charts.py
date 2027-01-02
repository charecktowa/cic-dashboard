"""Unit tests for declarative chat chart specs (`chat/charts.py`) and Plotly figure builders."""

from cic_dashboard.chat import charts
from cic_dashboard.chat.charts import ChartKind, ChartSeries, ChartSpec
from cic_dashboard.chat.tools import ChatTools
from cic_dashboard.ui import charts as ui_charts
from tests.test_chat_tools import semantic_results


def test_produccion_anual_gets_automatic_line_chart_even_without_explicit_request(
    tables: dict,
) -> None:
    ct = ChatTools(semantic_results)
    payload = ct.run("query_catalog", {"vista": "produccion_anual"}).payload
    spec = charts.build_chart(
        "¿Cómo ha evolucionado la producción del CIC?", {"query_catalog"}, [payload]
    )
    assert spec is not None
    assert spec.kind is ChartKind.LINE
    assert spec.color_mode == "kind"
    assert spec.title == "Publicaciones por año · CIC"
    assert [s.name for s in spec.series] == ["Artículo", "Congreso"]
    assert spec.caption is None
    fig = ui_charts._chat_line_figure(spec)
    assert len(fig.data) == 2
    assert [trace.name for trace in fig.data] == [s.name for s in spec.series]
    for trace, series in zip(fig.data, spec.series, strict=True):
        assert tuple(trace.x) == spec.categories
        assert tuple(trace.y) == series.values


def test_openalex_yearly_switches_to_citations_when_asked(tables: dict) -> None:
    ct = ChatTools(semantic_results)
    payload = ct.run(
        "query_catalog", {"vista": "produccion_anual", "person": "Persona 1", "fuente": "openalex"}
    ).payload
    works_spec = charts.build_chart(
        "Grafica los trabajos de Persona 1 en OpenAlex por año", {"query_catalog"}, [payload]
    )
    cites_spec = charts.build_chart(
        "Grafica las citas de Persona 1 en OpenAlex por año", {"query_catalog"}, [payload]
    )
    assert works_spec is not None
    assert works_spec.series[0].name == "Trabajos en OpenAlex"
    assert works_spec.series[0].values == tuple(
        int(r["openalex_trabajos"]) for r in payload["serie_anual"]
    )
    assert cites_spec is not None
    assert cites_spec.series[0].name == "Citas en OpenAlex"
    assert cites_spec.series[0].values == tuple(
        int(r["openalex_citas"]) for r in payload["serie_anual"]
    )
    assert cites_spec.series[0].values != works_spec.series[0].values
    assert works_spec.color_mode == "openalex"


def test_produccion_anual_fills_missing_years_with_zero() -> None:
    payload = {
        "vista": "produccion_anual",
        "fuente": "catálogo del CIC",
        "laboratorio_consultado": "Ciberseguridad",
        "serie_anual": [
            {"anio": 2021, "articulos": 2, "congresos": 1, "publicaciones": 3},
            {"anio": 2024, "articulos": 1, "congresos": 3, "publicaciones": 4},
        ],
    }
    spec = charts.build_chart("Producción anual de Ciberseguridad", {"query_catalog"}, [payload])
    assert spec is not None
    assert spec.kind is ChartKind.LINE
    assert spec.categories == (2021, 2022, 2023, 2024)
    assert spec.series[0].values == (2, 0, 0, 1)
    assert spec.series[1].values == (1, 0, 0, 3)


def test_topic_trends_recognizes_decline_synonyms() -> None:
    payload = {
        "periodo_anterior": "2018-2020",
        "periodo_reciente": "2021-2023",
        "crecen": [
            {"termino": "llm", "titulos_periodo_anterior": 1, "titulos_periodo_reciente": 9}
        ],
        "bajan": [
            {"termino": "grid", "titulos_periodo_anterior": 7, "titulos_periodo_reciente": 2}
        ],
    }
    for ask in ("Grafica los temas que disminuyen", "Haz una gráfica de temas que decrecen"):
        spec = charts.build_chart(ask, {"topic_trends"}, [payload])
        assert spec is not None
        assert spec.categories == ("grid",)
        assert "bajan" in spec.title


def test_topic_trends_selects_previous_period_when_requested() -> None:
    payload = {
        "periodo_anterior": "2018-2020",
        "periodo_reciente": "2021-2023",
        "crecen": [],
        "mas_frecuentes_reciente": [
            {"termino": "llm", "titulos_periodo_anterior": 1, "titulos_periodo_reciente": 9}
        ],
        "mas_frecuentes_anterior": [
            {"termino": "svm", "titulos_periodo_anterior": 8, "titulos_periodo_reciente": 2}
        ],
    }
    spec = charts.build_chart(
        "Grafica los temas más frecuentes del periodo anterior", {"topic_trends"}, [payload]
    )
    assert spec is not None
    assert spec.categories == ("svm",)
    assert "periodo anterior" in spec.title


def test_explicit_chart_target_wins_over_automatic_annual_chart(tables: dict) -> None:
    ct = ChatTools(semantic_results)
    annual = ct.run("query_catalog", {"vista": "produccion_anual"}).payload
    ranking = ct.run("rank_people", {"metric": "publicaciones"}).payload
    for ask in (
        "Dame la producción anual y grafica el ranking de publicaciones",
        "Dame la producción anual y grafica el ranking de publicaciones desde el año 2024",
        "Dame la producción anual y grafica el ranking histórico de publicaciones",
    ):
        spec = charts.build_chart(ask, {"query_catalog", "rank_people"}, [annual, ranking])
        assert spec is not None
        assert spec.kind is ChartKind.BAR
        assert spec.title.startswith("Ranking por ")

    annual_spec = charts.build_chart(
        "Grafica la producción anual y dime el ranking de publicaciones",
        {"query_catalog", "rank_people"},
        [annual, ranking],
    )
    assert annual_spec is not None
    assert annual_spec.kind is ChartKind.LINE


def test_single_year_catalog_chart_preserves_both_article_and_conference_series() -> None:
    payload = {
        "vista": "produccion_anual",
        "fuente": "catálogo del CIC",
        "laboratorio_consultado": "Robótica",
        "serie_anual": [{"anio": 2024, "articulos": 24, "congresos": 10, "publicaciones": 34}],
    }
    spec = charts.build_chart("Grafica las publicaciones de 2024", {"query_catalog"}, [payload])
    assert spec is not None
    assert spec.kind is ChartKind.STACKED_BAR
    assert [(s.name, s.values) for s in spec.series] == [("Artículo", (24,)), ("Congreso", (10,))]
    fig = ui_charts._chat_stacked_bar_figure(spec)
    assert len(fig.data) == 2


def test_compare_labs_picks_requested_measure_over_qualifying_noun(tables: dict) -> None:
    ct = ChatTools(semantic_results)
    labs_payload = ct.run("compare_labs", {"labs": ["Ciberseguridad", "robótica"]}).payload
    spec = charts.build_chart(
        "Grafica las citas de las publicaciones de Robótica y Ciberseguridad",
        {"compare_labs"},
        [labs_payload],
    )
    assert spec is not None
    assert spec.kind is ChartKind.BAR
    assert "citas" in spec.title.lower()


def test_collaborations_charts_pairs_and_complete_lab_totals() -> None:
    pairs_payload = {
        "parejas": [
            {"nombre": "Ana", "otra_persona": "Luis", "tesis_compartidas": 5},
            {"nombre": "Eva", "otra_persona": "Omar", "tesis_compartidas": 3},
        ]
    }
    pairs_spec = charts.build_chart(
        "Grafica las parejas con más tesis compartidas", {"collaborations"}, [pairs_payload]
    )
    assert pairs_spec is not None
    assert pairs_spec.categories == ("Ana · Luis", "Eva · Omar")
    assert pairs_spec.series[0].values == (5, 3)

    lab_payload = {
        "laboratorio": "Lab A",
        "laboratorios_vinculados": [
            {
                "laboratorio": "Lab B",
                "tipo_vinculo": "Artículos y congresos",
                "trabajos_compartidos": 100,
            }
        ],
        "totales_por_laboratorio": [{"laboratorio": "Lab B", "trabajos_compartidos": 150}],
    }
    lab_spec = charts.build_chart(
        "Grafica las colaboraciones de Lab A", {"collaborations"}, [lab_payload]
    )
    assert lab_spec is not None
    assert lab_spec.categories == ("Lab B",)
    assert lab_spec.series[0].values == (150,)


def test_explicit_chart_builds_for_ranking_labs_venues_snii_and_trends(tables: dict) -> None:
    ct = ChatTools(semantic_results)

    # Ranking: no chart unless asked; horizontal bar when asked.
    rank_payload = ct.run("rank_people", {"metric": "publicaciones"}).payload
    assert (
        charts.build_chart("¿Quién tiene más publicaciones?", {"rank_people"}, [rank_payload])
        is None
    )
    rank_spec = charts.build_chart(
        "Grafica quién tiene más publicaciones", {"rank_people"}, [rank_payload]
    )
    assert rank_spec is not None
    assert rank_spec.kind is ChartKind.BAR
    assert len(ui_charts._chat_bar_figure(rank_spec).data) >= 1

    # Compare labs (2 labs -> grouped bar; 1 metric named -> horizontal bar).
    labs_payload = ct.run("compare_labs", {"labs": ["Ciberseguridad", "robótica"]}).payload
    grouped_spec = charts.build_chart(
        "Haz una gráfica comparando Ciberseguridad y Robótica", {"compare_labs"}, [labs_payload]
    )
    assert grouped_spec is not None
    assert grouped_spec.kind is ChartKind.GROUPED_BAR
    assert len(ui_charts._chat_grouped_bar_figure(grouped_spec).data) == 2

    metric_spec = charts.build_chart(
        "Grafica las tesis de Ciberseguridad vs Robótica", {"compare_labs"}, [labs_payload]
    )
    assert metric_spec is not None
    assert metric_spec.kind is ChartKind.BAR
    assert metric_spec.color_mode == "lab"

    # Venues (catalog -> stacked bar; OpenAlex -> purple horizontal bar).
    venues_payload = ct.run("query_catalog", {"vista": "revistas"}).payload
    venues_spec = charts.build_chart(
        "Muéstrame una gráfica de las revistas donde más publica el CIC",
        {"query_catalog"},
        [venues_payload],
    )
    assert venues_spec is not None
    assert venues_spec.kind is ChartKind.STACKED_BAR
    assert len(ui_charts._chat_stacked_bar_figure(venues_spec).data) == 2

    # SNII grouped counts -> bar chart.
    snii_payload = ct.run(
        "query_catalog", {"vista": "personas", "agrupar_por": "snii_nivel"}
    ).payload
    snii_spec = charts.build_chart(
        "Grafica cuántas personas hay en cada nivel del SNII", {"query_catalog"}, [snii_payload]
    )
    assert snii_spec is not None
    assert snii_spec.kind is ChartKind.BAR

    # Topic trends -> grouped bar.
    trends_payload = ct.run("topic_trends", {"years": 3}).payload
    trends_spec = charts.build_chart(
        "Haz un gráfico de los temas que más crecen", {"topic_trends"}, [trends_payload]
    )
    assert trends_spec is not None
    assert trends_spec.kind is ChartKind.GROUPED_BAR


def test_semantic_search_never_gets_a_chart(tables: dict) -> None:
    ct = ChatTools(semantic_results)
    payload = ct.run("search_works", {"query": "robots"}).payload
    assert (
        charts.build_chart(
            "Haz una gráfica de qué laboratorio investiga más robots", {"search_works"}, [payload]
        )
        is None
    )


def test_chart_spec_is_immutable_and_lightweight() -> None:
    spec = ChartSpec(
        kind=ChartKind.BAR,
        title="Demo",
        x_label="Valor",
        y_label="",
        categories=("A", "B"),
        series=(ChartSeries("Valor", (3, 1)),),
    )
    assert spec.categories == ("A", "B")
