"""Cada página corre de principio a fin con la instantánea falsa."""

import datetime
import json
import logging
import math
import re
from collections.abc import Callable, Iterator
from pathlib import Path

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "src" / "cic_dashboard" / "app.py"
PAGES = [
    "inicio",
    "encuentra",
    "laboratorios",
    "asesores",
    "perfil",
    "temas",
    "colaboracion",
    "produccion",
    "acerca",
]
# Public URL path (Spanish) → page file (English), as in app.py.
PAGE_FILES = {
    "inicio": "home",
    "encuentra": "finder",
    "laboratorios": "labs",
    "asesores": "advisors",
    "perfil": "profile",
    "temas": "topics",
    "colaboracion": "collaboration",
    "produccion": "production",
    "acerca": "about",
}
PAGES_WITH_LAB_CHARTS = {"laboratorios", "asesores", "produccion"}


def open_page(page: str, **query: str) -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.query_params.update(query)
    app.run()
    if page != "inicio":
        app.switch_page(f"ui/pages/{PAGE_FILES[page]}.py").run()
    return app


def search_finder(app: AppTest, idea: str) -> AppTest:
    app.text_area[0].set_value(idea)
    next(
        button for button in app.form_submit_button if button.label == "Buscar afinidades"
    ).click().run()
    return app


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page: str) -> None:
    app = open_page(page)
    assert not app.exception, app.exception


@pytest.mark.usefixtures("tables")
def test_finder_ranks_the_lab_that_uses_the_terms() -> None:
    app = search_finder(open_page("encuentra"), "análisis de sentimiento con deep learning")
    assert not app.exception, app.exception
    subheaders = [s.value for s in app.subheader]
    assert "Laboratorios afines" in subheaders
    # La barra más larga es la del laboratorio que match() pone primero.
    from cic_dashboard import common

    _, labs, _ = common.match("análisis de sentimiento con deep learning")
    bars = chart_specs(app)[0]["data"][0]
    affinities = numbers(bars["x"])
    assert bars["y"][affinities.index(max(affinities))] == labs["lab"][0]


@pytest.mark.usefixtures("tables")
def test_finder_warns_when_nothing_matches() -> None:
    app = search_finder(open_page("encuentra"), "zzzz qqqq")
    assert not app.exception, app.exception
    assert app.warning


def test_match_puts_the_right_lab_first(tables: dict[str, pl.DataFrame]) -> None:
    from cic_dashboard import common

    recognized, labs, _ = common.match("deep learning y hate speech")
    assert "deep learning" in recognized
    assert labs["lab"][0] == "Procesamiento de Lenguaje Natural"


@pytest.mark.usefixtures("tables")
def test_finder_opens_a_profile_without_leaving_the_page() -> None:
    app = search_finder(open_page("encuentra"), "deep learning")
    opener = next(b for b in app.button if str(b.key).startswith("open-"))
    opener.click().run()
    assert not app.exception, app.exception
    assert "Laboratorios afines" in [s.value for s in app.subheader]


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("person", ["Persona 1", "Persona 2"])
def test_profile_renders_with_and_without_openalex(person: str) -> None:
    script = f"""
import streamlit as st
from cic_dashboard.ui.advisor_profile import render_profile
render_profile({person!r})
"""
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, app.exception
    captions = " ".join(c.value for c in app.caption)
    linked = "no tiene un perfil de OpenAlex" not in captions
    assert linked == (person == "Persona 1")
    # La tesis de OpenAlex del catálogo falso (la más citada) nunca se muestra.
    assert "Mi tesis doctoral" not in " ".join(m.value for m in app.markdown)


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("person", ["Persona 1", "Persona 5", "Externa 0"])
def test_profile_levels_keep_one_order_with_the_legend_above(person: str) -> None:
    from cic_dashboard import common

    script = f"""
from cic_dashboard.ui.advisor_profile import render_profile
render_profile({person!r})
"""
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, app.exception
    levels = sorted(common.load("advisor_roles")["level"].unique())
    chart = next(
        spec
        for spec in chart_specs(app)
        if spec["data"] and set(spec["data"][0].get("x") or []) <= set(levels)
    )
    # El mismo orden para todas las personas, sin importar cuál nivel aparece primero.
    assert chart["layout"]["xaxis"]["categoryarray"] == levels
    # Arriba de la gráfica: abajo se encimaba con el título «Nivel».
    assert chart["layout"]["legend"]["y"] >= 1


# El mismo año que usa conftest.py para los datos falsos.
YEAR = datetime.date.today().year


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize(
    ("person", "badge", "term"),
    [
        ("Persona 1", "SNII · Nivel II", f"Vigente {YEAR - 1}–{YEAR + 3}"),
        # Ya pasó el año en que vencía: no se da por vencida, se dice que falta actualizar.
        ("Persona 2", "SNII · Nivel I", "Vigencia por actualizar"),
        ("Persona 4", "SNII · Emérito", f"Desde {YEAR - 10}"),
        # Quien no aparece en el padrón no muestra nada, ni siquiera que no está.
        ("Persona 3", None, None),
    ],
)
def test_profile_shows_the_snii_level_and_term(
    person: str, badge: str | None, term: str | None
) -> None:
    app = AppTest.from_string(
        f"from cic_dashboard.ui.advisor_profile import render_profile\nrender_profile({person!r})",
        default_timeout=60,
    ).run()
    assert not app.exception, app.exception
    # st.badge llega como markdown: ":primary-badge[:material/workspace_premium: SNII · …]".
    badges = [
        m.value.removeprefix(":primary-badge[:material/workspace_premium: ").removesuffix("]")
        for m in app.markdown
        if "-badge[" in m.value
    ]
    captions = " ".join(c.value for c in app.caption)
    if badge is None:
        assert not any("SNII" in b for b in badges)
        assert "padrón del SNII" not in captions
    else:
        # Igual, no "contiene": "SNII · Nivel I" está dentro de "SNII · Nivel II".
        assert badge in badges
        assert f"{term} · según el padrón del SNII del 2.º semestre de 2025" in captions


def test_missing_optional_table_is_none() -> None:
    from cic_dashboard import common

    assert common.load_optional("no_existe") is None


@pytest.mark.usefixtures("tables")
def test_profile_lists_catalog_titles(catalog: dict[str, pl.DataFrame]) -> None:
    from cic_dashboard.common import MARKDOWN_SPECIAL

    newest = (
        catalog["output_authors"]
        .filter(pl.col("person_id") == 1)
        .join(catalog["outputs"], on="product_id")
        .filter(pl.col("year") <= datetime.date.today().year)
        .sort("year", descending=True)["title"][0]
    )
    script = """
import streamlit as st
from cic_dashboard.ui.advisor_profile import render_profile
render_profile('Persona 1')
"""
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, app.exception
    markdown = " ".join(m.value for m in app.markdown)
    assert "catálogo del CIC" in markdown
    assert newest.translate(MARKDOWN_SPECIAL) in markdown


@pytest.mark.usefixtures("tables")
def test_lab_colors_are_distinct() -> None:
    from cic_dashboard import common

    colors = common.lab_colors()
    assert set(colors) == set(common.load("lab_stats")["lab"])
    assert len(set(colors.values())) == len(colors)


def test_lab_colors_survive_a_new_lab() -> None:
    from cic_dashboard import common

    known = list(common.LAB_COLORS)
    before = common.assign_lab_colors(known[1:])
    after = common.assign_lab_colors([*known[1:], "Laboratorio Nuevo"])
    # Los demás conservan su color y el nuevo toma el que quedó libre.
    assert {lab: after[lab] for lab in before} == before
    assert after["Laboratorio Nuevo"] == common.LAB_COLORS[known[0]]


def test_year_axis_marks_every_year() -> None:
    import plotly.graph_objects as go

    from cic_dashboard import common

    fig = go.Figure(go.Bar(x=[2020, 2021], y=[1, 2]))
    common.year_axis(fig, [2020, 2021])
    assert fig.layout.xaxis.tickmode == "array"
    assert list(fig.layout.xaxis.tickvals) == [2020, 2021]
    assert fig.layout.xaxis.tickangle == -60

    # Nunca más de 20 marcas, el último año siempre marcado y sin dos marcas pegadas.
    for n in range(1, 200):
        years = list(range(1900, 1900 + n))
        fig = go.Figure()
        common.year_axis(fig, years)
        ticks = list(fig.layout.xaxis.tickvals)
        assert len(ticks) <= 20, n
        assert ticks[-1] == years[-1], n
        gaps = [b - a for a, b in zip(ticks, ticks[1:], strict=False)]
        assert n <= 20 or min(gaps) > 1, n

    empty = go.Figure()
    common.year_axis(empty, [])
    assert empty.layout.xaxis.tickmode is None


def numbers(values: list | dict) -> list[float]:
    """Los valores de un eje: Plotly guarda los numéricos como arreglo binario en base64."""
    if isinstance(values, list):
        return values
    import base64

    import numpy as np

    return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"]).tolist()


def chart_specs(app: AppTest) -> list[dict]:
    return [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("split", ["Tipo", "Laboratorio"])
def test_products_per_year_show_a_single_year(split: str) -> None:
    app = open_page("produccion")
    last = app.slider[0].value[1]
    app.slider[0].set_value((last, last))
    app.segmented_control[0].set_value(split).run()
    assert not app.exception, app.exception
    traces = chart_specs(app)[0]["data"]
    assert traces, split

    def visible(trace: dict) -> bool:
        """Una barra o un marcador se ven solos; una línea o un área, con dos puntos o más."""
        return (
            trace["type"] == "bar"
            or "markers" in trace.get("mode", "")
            or len(numbers(trace["x"])) > 1
        )

    assert all(visible(trace) for trace in traces), (split, traces)


@pytest.mark.usefixtures("tables")
def test_ranking_puts_the_leader_on_top() -> None:
    from cic_dashboard import common

    leader = common.load("lab_stats").sort("theses", descending=True)["lab"][0]
    ranking = chart_specs(open_page("laboratorios"))[0]
    # Plotly dibuja categoryarray de abajo hacia arriba; Plotly Express ya lo invierte
    # para que la primera categoría de category_orders quede arriba.
    assert ranking["layout"]["yaxis"]["categoryarray"][-1] == leader


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("page", PAGES)
def test_every_lab_keeps_its_color(page: str) -> None:
    from cic_dashboard import common

    full = common.lab_colors()
    # Una gráfica estrecha nombra a los laboratorios por sus siglas, con el mismo color.
    colors = full | {common.lab_code(lab): color for lab, color in full.items()}
    traces = [trace for spec in chart_specs(open_page(page)) for trace in spec["data"]]
    by_lab = [trace for trace in traces if trace.get("name") in colors]
    # Sin esto, una página que dejara de dibujar sus gráficas por laboratorio pasaría.
    assert bool(by_lab) == (page in PAGES_WITH_LAB_CHARTS), page
    for trace in by_lab:
        drawn = trace.get("marker", {}).get("color") or trace.get("line", {}).get("color")
        assert drawn == colors[trace["name"]], (page, trace["name"])


def test_every_year_fills_the_gaps_with_zero() -> None:
    from cic_dashboard import common

    totals = pl.DataFrame({"year": [2020, 2023, 2021], "outputs": [4, 1, 2]})
    filled = common.every_year(totals, "outputs")
    assert filled["year"].to_list() == [2020, 2021, 2022, 2023]
    assert filled["outputs"].to_list() == [4, 2, 0, 1]
    assert common.every_year(totals.clear(), "outputs").is_empty()


@pytest.mark.usefixtures("tables")
def test_profile_sparkline_has_one_bar_per_year() -> None:
    from cic_dashboard import common

    years = common.load("person_year").filter(pl.col("person") == "Persona 9")["year"]
    first, last = int(common.number(years.min())), int(common.number(years.max()))
    span = last - first + 1
    assert years.n_unique() < span, "el catálogo falso debe tener un año sin productos"
    script = """
import streamlit as st
from cic_dashboard.ui.advisor_profile import render_profile
render_profile('Persona 9')
"""
    app = AppTest.from_string(script, default_timeout=60).run()
    card = next(m for m in app.metric if m.label == "Productos")
    assert len(card.proto.chart_data) == span
    assert f"de {first} a {last}" in card.proto.help


def test_translucent_keeps_the_color() -> None:
    from cic_dashboard import common

    assert common.translucent("#2a9d8f", 0.45) == "rgba(42, 157, 143, 0.45)"


@pytest.mark.usefixtures("tables")
def test_codirection_flow_uses_lab_colors() -> None:
    from cic_dashboard import common

    colors = common.lab_colors()
    sankey = next(
        trace
        for spec in chart_specs(open_page("colaboracion"))
        for trace in spec["data"]
        if trace["type"] == "sankey"
    )
    nodes = sankey["node"]
    assert nodes["customdata"], "el catálogo falso debe tener codirecciones"
    assert nodes["color"] == [colors[lab] for lab in nodes["customdata"]]


def profile_headers(app: AppTest) -> list[str]:
    return [m.value for m in app.markdown if m.value.startswith("### ")]


@pytest.mark.usefixtures("tables")
def test_advisor_search_starts_empty() -> None:
    app = open_page("perfil")
    assert not app.exception, app.exception
    assert app.selectbox(key="persona").value is None
    assert not profile_headers(app)
    # Sin nadie elegido, ofrece las páginas que ayudan a encontrar a alguien.
    assert [link.proto.page for link in app.get("page_link")] == ["asesores", "encuentra"]


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize(("name", "shown"), [("Persona 3", True), ("Nadie", False)])
def test_advisor_profile_opens_from_the_url(name: str, shown: bool) -> None:
    app = open_page("perfil", persona=name)
    assert not app.exception, app.exception
    assert profile_headers(app) == ([f"### {name}"] if shown else [])


@pytest.mark.usefixtures("tables")
def test_publishing_vs_supervising_fits_a_phone() -> None:
    from cic_dashboard import common

    scatter = next(
        spec
        for spec in chart_specs(open_page("asesores"))
        if spec["data"] and spec["data"][0]["type"] == "scatter"
    )
    labs = set(common.load("people").drop_nulls("lab")["lab"])
    # Una serie por laboratorio, con su sigla en la leyenda: dos siglas iguales no se juntan.
    assert {trace["legendgroup"] for trace in scatter["data"]} == labs
    for trace in scatter["data"]:
        assert trace["name"] == common.lab_code(trace["legendgroup"])
    assert scatter["layout"]["legend"]["orientation"] == "h"


def render_profile_app(person: str) -> AppTest:
    script = f"""
import streamlit as st
from cic_dashboard.ui.advisor_profile import render_profile
render_profile({person!r})
"""
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, app.exception
    return app


@pytest.mark.usefixtures("tables")
def test_standing_places_and_highlights_the_person() -> None:
    from cic_dashboard import common

    researchers = common.load("people").drop_nulls("lab")
    me = researchers.filter(pl.col("person") == "Persona 1").row(0, named=True)
    place = researchers.filter(pl.col("director_1") > me["director_1"]).height + 1
    app = render_profile_app("Persona 1")
    card = next(m for m in app.metric if m.label == "Tesis como Director 1" and "#" in m.value)
    assert card.value == f"#{place} de {researchers.height}"
    stars = [
        trace
        for spec in chart_specs(app)
        for trace in spec["data"]
        if trace.get("marker", {}).get("symbol") == "star"
    ]
    assert [trace["name"] for trace in stars] == ["Persona 1"]


@pytest.mark.usefixtures("tables")
def test_standing_explains_why_externals_are_not_ranked() -> None:
    from cic_dashboard import common

    external = common.load("people").filter(pl.col("lab").is_null())["person"]
    assert not external.is_empty(), "el catálogo falso debe tener una persona externa"
    app = render_profile_app(external[0])
    assert any("participa como externa" in c.value for c in app.caption)
    # Solo las tarjetas de siempre: ni lugares en el CIC ni la gráfica de publicar vs. dirigir.
    assert len(app.metric) == 5
    assert not [spec for spec in chart_specs(app) if spec["data"][0]["type"] == "scatter"]


def profile_links(app: AppTest) -> list[str]:
    from urllib.parse import parse_qs

    queries = [parse_qs(link.proto.query_string) for link in app.get("page_link")]
    return [q["persona"][0] for q in queries if "persona" in q]


@pytest.mark.usefixtures("tables")
def test_lab_members_link_to_their_profile() -> None:
    from cic_dashboard import common

    app = open_page("laboratorios")
    lab = app.selectbox[0].value
    members = common.load("people").filter(pl.col("lab") == lab)["person"]
    assert sorted(profile_links(app)) == sorted(members)


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize(
    ("lab", "summary"),
    [
        ("Procesamiento de Lenguaje Natural", "2 de 3 personas · Nivel II (1), Nivel I (1)"),
        ("Robótica y Mecatrónica", "1 de 3 personas · Emérito (1)"),
        # Nadie del laboratorio coincide con el padrón: no se dice nada.
        ("Ciberseguridad", None),
    ],
)
def test_lab_people_count_who_is_in_the_snii(lab: str, summary: str | None) -> None:
    app = open_page("laboratorios")
    app.selectbox[0].set_value(lab).run()
    assert not app.exception, app.exception
    shown = [m.value for m in app.markdown if m.value.startswith("**En el SNII:**")]
    if summary is None:
        assert shown == []
    else:
        assert shown == [
            f"**En el SNII:** {summary} · según el padrón del 2.º semestre de 2025 (SECIHTI)."
        ]
    # Nunca se nombra a nadie en esa línea.
    assert not any("Persona" in line for line in shown)


@pytest.mark.usefixtures("tables")
def test_finder_dialog_links_to_the_profile_page() -> None:
    app = search_finder(open_page("encuentra"), "deep learning")
    opener = next(b for b in app.button if str(b.key).startswith("open-"))
    opener.click().run()
    assert profile_links(app) == [str(opener.key).removeprefix("open-")]


@pytest.mark.usefixtures("tables")
def test_profile_lists_where_the_person_publishes() -> None:
    from cic_dashboard import common

    outputs = common.load("people").filter(pl.col("person") == "Persona 1")["outputs"][0]
    venues = set(common.load("venues")["venue"])
    bars = [
        trace
        for spec in chart_specs(render_profile_app("Persona 1"))
        for trace in spec["data"]
        if trace["type"] == "bar" and set(trace["y"]) <= venues
    ]
    assert bars, "el perfil debe dibujar dónde publica"
    # Pocas revistas en el catálogo falso: caben todas, así que suman todos sus productos.
    assert sum(sum(numbers(trace["x"])) for trace in bars) == outputs
    # Una revista con artículos y congresos muestra los dos tipos, no solo el mayoritario.
    by_kind = (
        common.load("person_venues")
        .filter(pl.col("person") == "Persona 1")
        .group_by("kind")
        .agg(pl.sum("outputs"))
    )
    assert {trace["name"]: sum(numbers(trace["x"])) for trace in bars} == dict(by_kind.iter_rows())


def test_long_axis_labels_fit_in_two_lines() -> None:
    from cic_dashboard import common

    short = "Computación y Sistemas"
    assert common.wrap(short) == short
    long = "4th Workshop on Speech, Vision, and Language Technologies for Dravidian Languages"
    lines = common.wrap(long).split("<br>")
    assert len(lines) == 2
    assert all(len(line) <= common.WRAP_AT for line in lines)
    assert lines[-1].endswith("…")


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("person", ["Persona 1", "Persona 2"])
def test_profile_shows_openalex_venues_when_linked(person: str) -> None:
    from cic_dashboard import common

    expected = common.load("openalex_venues").filter(pl.col("person") == person)
    charts = [
        trace
        for spec in chart_specs(render_profile_app(person))
        for trace in spec["data"]
        if trace.get("hovertemplate", "").startswith("Trabajos en OpenAlex")
    ]
    if expected.is_empty():
        assert not charts
    else:
        (bars,) = charts
        assert dict(zip(bars["y"], numbers(bars["x"]), strict=True)) == dict(
            expected.select("venue", "works").iter_rows()
        )


def test_year_span_joins_consecutive_years() -> None:
    from cic_dashboard.ui.advisor_profile import year_span

    assert year_span([]) == "sin año"
    assert year_span([2024]) == "2024"
    assert year_span([2019, 2021, 2022, 2023]) == "2019, 2021–2023"


@pytest.mark.usefixtures("tables")
def test_profile_lists_every_project() -> None:
    from cic_dashboard import common
    from cic_dashboard.common import MARKDOWN_SPECIAL

    titles = common.load("project_titles").filter(pl.col("person") == "Persona 1")["title"]
    assert not titles.is_empty(), "el catálogo falso debe darle proyectos a Persona 1"
    markdown = " ".join(m.value for m in render_profile_app("Persona 1").markdown)
    for title in titles:
        assert f"**{title.translate(MARKDOWN_SPECIAL)}**" in markdown


def test_project_lines_escape_markdown() -> None:
    from cic_dashboard.ui.advisor_profile import project_lines

    projects = pl.DataFrame(
        {
            "title": ["Un *título*"],
            "years": [[2024]],
            "role": ["[Responsable](https://ejemplo.test)"],
        }
    )
    (line,) = project_lines(projects)
    # Ni el título ni el rol pueden volverse formato o un enlace.
    assert "](" not in line
    assert line == r"- **Un \*título\*** · 2024 · \[Responsable\]\(https://ejemplo\.test\)"


def test_thesis_lines_name_advisors_and_count_the_rest() -> None:
    from cic_dashboard.ui.advisor_profile import thesis_lines

    theses = pl.DataFrame(
        {
            "title": ["Un *título*"],
            "level": ["Doctorado"],
            "director_1": ["Ana López"],
            "director_2": [None],
            "committee": [["Luis Pérez", "Eva [Ruiz]"]],
            "others": [1],
        }
    )
    (line,) = thesis_lines(theses)
    assert line == (
        r"- **Un \*título\*** · Doctorado · Dirige: Ana López · "
        r"Comité: Luis Pérez, Eva \[Ruiz\] · y 1 persona más"
    )


@pytest.mark.usefixtures("tables")
def test_profile_lists_theses_by_role() -> None:
    from cic_dashboard import common
    from cic_dashboard.common import MARKDOWN_SPECIAL

    theses = common.load("thesis_titles")
    directed = theses.filter(pl.col("director_1") == "Persona 1")
    committee = theses.filter(pl.col("committee").list.contains("Persona 1"))
    assert not directed.is_empty() and not committee.is_empty()
    app = render_profile_app("Persona 1")
    labels = [e.label for e in app.expander]
    assert f"Como Director 1 ({directed.height})" in labels
    assert f"En comité tutorial ({committee.height})" in labels
    markdown = " ".join(m.value for m in app.markdown)
    for title in directed["title"]:
        assert f"**{title.translate(MARKDOWN_SPECIAL)}**" in markdown


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ('"Robot de dos ruedas"', "Robot de dos ruedas"),
        ("“Robot de dos ruedas”", "Robot de dos ruedas"),
        ('"Robot de dos ruedas".', "Robot de dos ruedas"),
        (' "Robot de dos ruedas" ', "Robot de dos ruedas"),
        ('"El método "DFT" en proteínas"', 'El método "DFT" en proteínas'),
        ('"A" contra "B"', '"A" contra "B"'),
        ("“A” y “B”", "“A” y “B”"),
        ('""', '""'),
        ("Binary Neutron Star Merger *", "Binary Neutron Star Merger"),
        ("Upsample CNNs*", "Upsample CNNs"),
        ('"Robot de dos ruedas" *', "Robot de dos ruedas"),
        ("“Robot de dos ruedas”*", "Robot de dos ruedas"),
        ('"Neutron Star Merger *"', "Neutron Star Merger"),
        ("Planeación de rutas con A*", "Planeación de rutas con A*"),
        ("Sin cambios", "Sin cambios"),
    ],
)
def test_tidy_title_drops_wrapping_quotes_and_footnote_marks(raw: str, shown: str) -> None:
    from cic_dashboard import common

    assert pl.DataFrame({"title": [raw]}).select(common.tidy_title())["title"][0] == shown


@pytest.mark.usefixtures("tables")
def test_load_tidies_titles_without_touching_the_snapshot() -> None:
    from cic_dashboard import common

    on_disk = pl.read_parquet(common.DATA / "thesis_titles.parquet")["title"]
    assert on_disk.str.contains(r'^["“]').any(), "la instantánea falsa debe traer comillas"
    assert not common.load("thesis_titles")["title"].str.contains(r'^["“”]|["“”]$').any()


@pytest.mark.usefixtures("tables")
def test_quoted_theses_sort_with_the_rest() -> None:
    app = render_profile_app("Persona 1")
    directed = next(e for e in app.expander if e.label.startswith("Como Director 1"))
    # Cada renglón es «- **título** · nivel · …», con el Markdown escapado.
    rows = [
        re.sub(r"\\(.)", r"\1", line[2:]).split(" · ")[:2]
        for line in directed.markdown[0].value.splitlines()
    ]
    titles = [title.strip("*") for title, _ in rows]
    assert not any(title.startswith(('"', "“")) for title in titles), titles
    levels_then_titles = [(level, title.strip("*")) for title, level in rows]
    assert levels_then_titles == sorted(levels_then_titles)


@pytest.mark.usefixtures("tables")
def test_most_cited_work_drops_its_footnote_mark() -> None:
    from cic_dashboard import common

    works = pl.read_parquet(common.DATA / "openalex_works.parquet")
    title = works.sort("cited_by_count", descending=True)["title"][0]
    assert title.endswith(" *"), "el trabajo más citado de la instantánea falsa lleva nota"
    markdown = " ".join(m.value for m in open_page("inicio").markdown)
    assert f"«{title.removesuffix(' *')}»" in markdown


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("page", [*PAGES, "perfil de Persona 1"])
def test_product_kinds_keep_one_legend_order(page: str) -> None:
    from cic_dashboard import common

    app = render_profile_app("Persona 1") if page.startswith("perfil de") else open_page(page)
    kinds = [
        [trace["name"] for trace in spec["data"] if trace.get("name") in common.KIND_COLORS]
        for spec in chart_specs(app)
    ]
    charts = [names for names in kinds if names]
    # Sin esto, una página que dejara de dibujar sus gráficas por tipo pasaría.
    if page in {"laboratorios", "produccion", "perfil de Persona 1"}:
        assert charts, page
    for names in charts:
        assert list(dict.fromkeys(names)) == list(common.KIND_COLORS), (page, names)


def assert_venue_chart(app: AppTest, venues: pl.DataFrame) -> None:
    """La gráfica de revistas de la página dibuja `venues` revista por revista, apilada."""
    from cic_dashboard import common

    (chart,) = [
        spec
        for spec in chart_specs(app)
        if spec["data"]
        and all(
            trace["type"] == "bar" and set(trace["y"]) <= set(venues["venue"])
            for trace in spec["data"]
        )
    ]
    # Apiladas: con barras lado a lado, una revista con los dos tipos se vería partida.
    assert chart["layout"]["barmode"] in {"stack", "relative"}
    drawn = {
        (venue, trace["name"]): value
        for trace in chart["data"]
        for venue, value in zip(trace["y"], numbers(trace["x"]), strict=True)
    }
    expected = {
        (venue, kind): outputs
        for venue, kind, outputs in venues.select("venue", "kind", "outputs").iter_rows()
    }
    assert {kind for _, kind in expected} == set(common.KIND_COLORS), (
        "el catálogo falso debe tener artículos y congresos"
    )
    # Pocas revistas en el catálogo falso: caben todas, así que se compara revista por
    # revista y tipo por tipo.
    assert drawn == expected


@pytest.mark.usefixtures("tables")
def test_lab_venues_stack_both_kinds() -> None:
    from cic_dashboard import common

    app = open_page("laboratorios")
    lab = app.selectbox[0].value
    assert_venue_chart(app, common.load("venues").filter(pl.col("lab") == lab))


@pytest.mark.usefixtures("tables")
def test_cic_venues_stack_both_kinds() -> None:
    from cic_dashboard import common

    # Por omisión, todos los laboratorios: las filas con laboratorio nulo.
    venues = common.load("venues").filter(pl.col("lab").is_null())
    assert_venue_chart(open_page("produccion"), venues)


def test_load_rereads_a_table_when_its_file_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from cic_dashboard import common

    monkeypatch.setattr(common, "DATA", tmp_path)
    table = tmp_path / "prueba.parquet"
    pl.DataFrame({"v": [1]}).write_parquet(table)
    assert common.load("prueba")["v"].to_list() == [1]
    # Un data/ nuevo copiado encima: otro contenido y otra fecha de modificación.
    pl.DataFrame({"v": [2]}).write_parquet(table)
    stat = table.stat()
    os.utime(table, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert common.load("prueba")["v"].to_list() == [2]


def expected_terms(where: str, app: AppTest) -> pl.DataFrame:
    """Los términos que la gráfica debe dibujar, con su lift."""
    from cic_dashboard import common

    if where == "perfil":
        counts = common.load("term_person").filter(pl.col("person") == PERSON_WITH_TERMS)
        return common.distinctive(counts.select("term", "titles"), 12)
    return common.load("signature").filter(pl.col("lab") == app.selectbox[0].value)


# En el catálogo falso, solo una persona externa usa términos más que el promedio.
PERSON_WITH_TERMS = "Externa 1"


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("where", ["laboratorios", "perfil"])
def test_distinctive_terms_label_their_lift_on_a_fixed_scale(where: str) -> None:
    from cic_dashboard import common

    app = render_profile_app(PERSON_WITH_TERMS) if where == "perfil" else open_page(where)
    bars = [
        (spec, trace)
        for spec in chart_specs(app)
        for trace in spec["data"]
        if trace.get("texttemplate") == "×%{text:.1f}"
    ]
    assert len(bars) == 1, where
    spec, trace = bars[0]
    lifts = dict(expected_terms(where, app).select("term", "lift").iter_rows())
    assert sorted(trace["y"]) == sorted(lifts)
    # Cada barra dice su lift, y su color es el logaritmo del lift entre ×1 y ×LIFT_MAX.
    expected = [lifts[term] for term in trace["y"]]
    assert numbers(trace["text"]) == pytest.approx(expected)
    shades = [math.log10(min(max(lift, 1), common.LIFT_MAX)) for lift in expected]
    assert numbers(trace["marker"]["color"]) == pytest.approx(shades)
    axis = spec["layout"]["coloraxis"]
    assert (axis["cmin"], axis["cmax"]) == (0, math.log10(common.LIFT_MAX))
    assert axis["showscale"] is False
    # El eje deja espacio a la derecha de la barra más larga: si no, su "×N" se corta.
    assert spec["layout"]["xaxis"]["range"][1] >= 1.1 * max(numbers(trace["x"]))


@pytest.mark.usefixtures("tables")
def test_lab_members_keep_one_color_in_both_charts() -> None:
    from cic_dashboard import common

    app = open_page("laboratorios")
    lab = app.selectbox[0].value
    members = common.load("people").filter(pl.col("lab") == lab)["person"].to_list()
    traces = [
        trace for spec in chart_specs(app) for trace in spec["data"] if trace.get("name") in members
    ]
    colors: dict[str, set[str]] = {}
    for trace in traces:
        colors.setdefault(trace["name"], set()).add(trace["marker"]["color"])
    # Cada persona: una barra de tesis y una de productos, del mismo color.
    assert sorted(colors) == sorted(members)
    assert all(len(drawn) == 1 for drawn in colors.values())
    # Los colores siguen el orden de las filas: las trazas van en ese orden.
    rows = list(dict.fromkeys(trace["name"] for trace in traces))
    assert {person: drawn.pop() for person, drawn in colors.items()} == common.person_colors(rows)


def test_person_colors_follow_the_order_and_repeat_after_the_palette() -> None:
    from cic_dashboard import common

    people = [f"Persona {i}" for i in range(12)]
    palette = common.PERSON_COLORS
    assert common.person_colors(people) == dict(zip(people, palette + palette[:4], strict=True))


@pytest.mark.usefixtures("tables")
def test_about_links_to_the_repository_and_its_issues() -> None:
    from cic_dashboard import common

    app = open_page("acerca")
    text = " ".join(m.value for m in app.markdown)
    assert f"]({common.REPO_URL})" in text
    assert f"]({common.REPO_URL}/issues)" in text


@pytest.mark.usefixtures("tables")
def test_theses_by_language_add_up_to_every_thesis() -> None:
    from cic_dashboard import common

    theses = common.load("language").filter(pl.col("source") == "Tesis")
    traces = [
        trace
        for spec in chart_specs(open_page("temas"))
        for trace in spec["data"]
        if trace.get("name") in common.LANGUAGE_COLORS
    ]
    assert sorted(trace["name"] for trace in traces) == ["Español", "Inglés"]
    total = 0.0
    for trace in traces:
        assert trace["marker"]["color"] == common.LANGUAGE_COLORS[trace["name"]]
        # La barra "Todas" junta todas las tesis con idioma, con o sin nivel.
        bars = dict(zip(trace["y"], numbers(trace["x"]), strict=True))
        total += bars["Todas"]
    assert total == theses["titles"].sum()


@pytest.mark.usefixtures("tables")
def test_cic_venues_explain_how_many_products_they_cover() -> None:
    from cic_dashboard import common

    with_venue = common.load("venues").filter(pl.col("lab").is_null())["outputs"].sum()
    total = dict(common.load("totals").iter_rows())["Artículos y congresos"]
    text = " ".join(m.value for m in open_page("produccion").markdown)
    assert f"{with_venue:,} de {total:,} productos" in text


def openalex_venue_page(lab: str | None = None) -> AppTest:
    """Producción con la fuente OpenAlex y, si se da, un laboratorio."""
    app = open_page("produccion")
    if lab is not None:
        app.selectbox(key="venue_lab").set_value(lab).run()
    app.segmented_control(key="venue_source").set_value("OpenAlex").run()
    assert not app.exception, app.exception
    return app


@pytest.mark.usefixtures("tables")
def test_cic_venues_can_come_from_openalex() -> None:
    from cic_dashboard import common

    bars = [
        trace
        for spec in chart_specs(openalex_venue_page())
        for trace in spec["data"]
        if trace.get("marker", {}).get("color") == common.PURPLE
    ]
    assert len(bars) == 1
    assert bars[0]["y"] == ["IEEE Access"]
    assert numbers(bars[0]["x"]) == [9]


@pytest.mark.usefixtures("tables")
def test_a_lab_without_openalex_profiles_says_so() -> None:
    from cic_dashboard import common

    linked = common.load("openalex_cic_venues")["lab"].drop_nulls().to_list()
    unlinked = next(lab for lab in common.load("lab_stats")["lab"] if lab not in linked)
    app = openalex_venue_page(unlinked)
    assert any("No hay trabajos de OpenAlex" in info.value for info in app.info)


@pytest.fixture
def semantic_finder(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Encuentra tu lab con llave e índice, y una API falsa que anota cada llamada."""
    from cic_dashboard import common
    from cic_dashboard.llm import dashscope
    from cic_pipeline import title_documents

    documents = title_documents.collect_title_documents(common.DATA)
    width = 4
    index = documents.with_columns(
        embedding=pl.Series([[1.0, 0.0, 0.0, 0.0]] * documents.height, dtype=pl.List(pl.Float32)),
        model=pl.lit(dashscope.MODEL),
        dimension=pl.lit(dashscope.DIMENSION, dtype=pl.Int16),
        snapshot=pl.lit(common.snapshot()),
    )
    path = common.DATA / "title_embeddings.parquet"
    index.write_parquet(path)
    calls: list[str] = []

    def embed(query: str) -> list[float]:
        calls.append(f"embedding: {query}")
        return [1.0] + [0.0] * (width - 1)

    def rerank(query: str, titles: tuple[str, ...]) -> list[tuple[int, float]]:
        calls.append(f"rerank: {query}")
        return [(i, 1.0 - i / 1000) for i in range(len(titles))]

    monkeypatch.setenv("DASHSCOPE_API_KEY", "llave-de-prueba")
    monkeypatch.setattr(dashscope, "embed_query", embed)
    monkeypatch.setattr(dashscope, "rerank_titles", rerank)
    yield calls
    path.unlink()


@pytest.mark.usefixtures("tables")
def test_finder_uses_semantic_search_within_the_limits(semantic_finder: list[str]) -> None:
    app = search_finder(open_page("encuentra"), "visión por computadora con redes neuronales")
    assert not app.exception, app.exception
    assert any("(Qwen, en Alibaba Cloud)" in c.value for c in app.caption)
    assert semantic_finder


@pytest.mark.usefixtures("tables")
def test_finder_colors_each_person_by_the_lab_on_their_card(semantic_finder: list[str]) -> None:
    import streamlit as st

    from cic_dashboard import common

    st.cache_data.clear()
    app = search_finder(open_page("encuentra"), "visión por computadora con redes neuronales")
    assert not app.exception, app.exception
    keys = [str(b.key) for b in app.button]
    cards = [key.removeprefix("open-") for key in keys if key.startswith("open-")]
    # La gráfica con alguna barra de las tarjetas, sin depender de su posición en la página;
    # basta una, para que la aserción de abajo note si se pierde otra.
    people_chart = next(
        spec
        for spec in chart_specs(app)
        if any(isinstance(t.get("y"), list) and set(t["y"]) & set(cards) for t in spec["data"])
    )
    # Cada traza es un color de la leyenda; su nombre, el laboratorio de esas barras.
    bars = {person: trace["name"] for trace in people_chart["data"] for person in trace["y"]}
    # Ninguna barra se pierde, ni la de alguien sin laboratorio en el CIC.
    assert sorted(bars) == sorted(cards)
    # El de su tarjeta (su laboratorio de adscripción), no el de la obra más afín.
    home = dict(common.load("people").select("person", "lab").iter_rows())
    assert bars == {person: home[person] or "Sin laboratorio en el CIC" for person in cards}


@pytest.mark.usefixtures("tables")
def test_each_search_leaves_one_log_line_without_the_idea(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import streamlit as st

    from cic_dashboard.search.limits import SearchLimiter

    st.cache_data.clear()
    idea = "visión por computadora con redes neuronales"
    with caplog.at_level(logging.INFO, logger="cic"):
        search_finder(open_page("encuentra"), idea)
        monkeypatch.setattr(SearchLimiter, "allow", lambda self, client: "hora")
        # A cached idea is free and never hits the limit: clear it to force a paid search.
        st.cache_data.clear()
        search_finder(open_page("encuentra"), idea)
    lines = [r.getMessage() for r in caplog.records if r.name == "cic.encuentra"]
    # La línea completa, con su duración: nada más se cuela al final.
    assert len(lines) == 2
    assert re.fullmatch(r"búsqueda semántica en \d+\.\d s", lines[0])
    assert re.fullmatch(r"búsqueda por términos: tope \(hora\) en \d+\.\d s", lines[1])
    # Ninguna palabra de la idea llega al log, ni siquiera un fragmento.
    for word in ("visión", "computadora", "redes", "neuronales"):
        assert word not in caplog.text


@pytest.mark.usefixtures("tables")
def test_a_search_that_breaks_still_leaves_its_line(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import streamlit as st

    from cic_dashboard.search import semantic

    def broken(*args: object) -> None:
        raise OSError("no se pudo leer el índice")

    st.cache_data.clear()
    st.cache_resource.clear()
    # Un índice que no se puede preparar: un error que run_search() no espera.
    monkeypatch.setattr(semantic, "prepare_index", broken)
    with caplog.at_level(logging.INFO, logger="cic"):
        app = search_finder(open_page("encuentra"), "visión por computadora")
    assert app.exception
    assert [m.split(" en ")[0] for m in caplog.messages if m.startswith("búsqueda")] == [
        "búsqueda falló"
    ]


@pytest.mark.usefixtures("tables")
def test_finder_falls_back_to_terms_past_the_limit(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cic_dashboard.search.limits import SearchLimiter

    monkeypatch.setattr(SearchLimiter, "allow", lambda self, client: "hora")
    app = search_finder(open_page("encuentra"), "visión por computadora con redes neuronales")
    assert not app.exception, app.exception
    assert any("límite de búsquedas por hora" in i.value for i in app.info)
    assert "Laboratorios afines" in [s.value for s in app.subheader]
    # Pasado el tope no sale ninguna llamada cobrada.
    assert semantic_finder == []


@pytest.mark.usefixtures("tables")
def test_opening_a_profile_does_not_repeat_the_search(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cic_dashboard.search import semantic

    rankings: list[str] = []
    original = semantic.hybrid_rank_titles

    def counted(index: semantic.TitleIndex, query: str, vector: list[float]) -> pl.DataFrame:
        rankings.append(query)
        return original(index, query, vector)

    monkeypatch.setattr(semantic, "hybrid_rank_titles", counted)
    app = search_finder(open_page("encuentra"), "robots móviles que aprenden a caminar")
    opener = next(b for b in app.button if str(b.key).startswith("open-"))
    opener.click().run()
    assert not app.exception, app.exception
    assert rankings == ["robots móviles que aprenden a caminar"]


@pytest.mark.parametrize(
    ("n", "label"), [(0, "0 títulos"), (1, "1 título"), (1500, "1,500 títulos")]
)
def test_count_label_agrees_with_the_number(n: int, label: str) -> None:
    from cic_dashboard import common

    assert common.count_label(n, "título") == label


@pytest.mark.usefixtures("tables")
def test_finder_warns_about_the_provider_before_any_search(semantic_finder: list[str]) -> None:
    app = open_page("encuentra")
    # Antes de buscar, el aviso dice a qué proveedor va la idea.
    assert any("(Qwen, en Alibaba Cloud)" in c.value for c in app.caption)
    # Abrir la página no manda nada.
    assert semantic_finder == []


@pytest.mark.usefixtures("tables")
def test_reruns_never_call_the_provider_again(semantic_finder: list[str]) -> None:
    import streamlit as st

    app = search_finder(open_page("encuentra"), "robots móviles que aprenden a caminar")
    sent = list(semantic_finder)
    # Aunque la caché expire, abrir un perfil reutiliza los resultados de la sesión.
    st.cache_data.clear()
    opener = next(b for b in app.button if str(b.key).startswith("open-"))
    opener.click().run()
    assert not app.exception, app.exception
    assert semantic_finder == sent


@pytest.mark.usefixtures("tables")
def test_an_index_from_another_snapshot_falls_back_to_terms(semantic_finder: list[str]) -> None:
    import datetime

    from cic_dashboard import common

    path = common.DATA / "title_embeddings.parquet"
    stale = pl.read_parquet(path).with_columns(snapshot=pl.lit(datetime.date(2000, 1, 1)))
    stale.write_parquet(path)
    app = search_finder(open_page("encuentra"), "visión por computadora con redes neuronales")
    assert not app.exception, app.exception
    assert any("otra instantánea" in i.value for i in app.info)
    assert "Laboratorios afines" in [s.value for s in app.subheader]
    assert semantic_finder == []


@pytest.mark.usefixtures("tables")
def test_a_broken_index_falls_back_to_terms(semantic_finder: list[str]) -> None:
    from cic_dashboard import common

    path = common.DATA / "title_embeddings.parquet"
    pl.read_parquet(path).drop("title").write_parquet(path)
    app = search_finder(open_page("encuentra"), "visión por computadora con redes neuronales")
    assert not app.exception, app.exception
    assert any("No se pudo completar la búsqueda semántica" in w.value for w in app.warning)
    assert semantic_finder == []


@pytest.mark.usefixtures("tables")
def test_finder_says_when_no_title_mentions_a_word(semantic_finder: list[str]) -> None:
    app = search_finder(open_page("encuentra"), "visión por computadora para odontología")
    assert not app.exception, app.exception
    notices = [i.value for i in app.info if "Ningún título del catálogo menciona" in i.value]
    # Con su acento, como la escribió el visitante.
    assert notices and "«odontología»" in notices[0]


@pytest.mark.usefixtures("tables")
def test_finder_lists_up_to_five_related_works(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cic_dashboard.search import semantic

    # Lo que recommend() le entrega a la página, para compararlo con lo que se muestra.
    advisors: list[pl.DataFrame] = []
    original = semantic.recommend

    def recorded(*args: object, **kwargs: object) -> pl.DataFrame:
        result = original(*args, **kwargs)  # type: ignore[arg-type]
        if kwargs.get("group_by") == "person":
            advisors.append(result)
        return result

    monkeypatch.setattr(semantic, "recommend", recorded)
    app = search_finder(open_page("encuentra"), "robots móviles que aprenden a caminar")
    assert not app.exception, app.exception
    shown = [e for e in app.expander if e.label.startswith("Obras afines")]
    (people,) = advisors
    cards = people.head(len(shown))
    assert shown and len(shown) == min(5, people.height)
    for expander, row in zip(shown, cards.iter_rows(named=True), strict=True):
        # Cada tarjeta, en orden, muestra las obras afines de su asesor, de la mejor a la peor.
        assert expander.label == f"Obras afines ({row['evidence_count']})"
        lines = expander.text[0].value.splitlines()
        assert lines == [f"• {work}" for work in row["related"]]
        assert 1 <= len(lines) <= 5


@pytest.fixture
def neighbor_chat(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Un chat falso que propone un área con trabajos en el catálogo falso y otra sin ellos."""
    from cic_dashboard.llm import assistant

    asked: list[str] = []

    def chat_json(instructions: str, prompt: str) -> dict:
        asked.append(prompt)
        return {
            "sugerencias": [
                {"tema": "Redes neuronales", "busqueda": "deep learning y redes neuronales"},
                {"tema": "Sin trabajos", "busqueda": "prótesis para odontología pediátrica"},
            ]
        }

    monkeypatch.setattr(assistant, "chat_json", chat_json)
    return asked


@pytest.mark.usefixtures("tables")
def test_neighbor_areas_are_opt_in_and_launch_a_search(
    semantic_finder: list[str], neighbor_chat: list[str]
) -> None:
    import streamlit as st

    st.cache_data.clear()
    app = search_finder(open_page("encuentra"), "redes neuronales para odontología")
    assert not app.exception, app.exception
    # El chat no se llama hasta que el visitante lo pide.
    assert neighbor_chat == []
    ask = next(b for b in app.button if "Sugerir áreas cercanas" in b.label)
    ask.click().run()
    assert len(neighbor_chat) == 1 and "odontología" in neighbor_chat[0]
    # Solo la sugerencia con trabajos en el catálogo se ofrece.
    offered = [b for b in app.button if str(b.key).startswith("neighbor-")]
    assert [b.label for b in offered] == ["Redes neuronales"]
    sent = len(semantic_finder)
    offered[0].click().run()
    assert not app.exception, app.exception
    # La caja de la idea muestra la sugerencia: es una caja nueva con ese texto.
    assert app.text_area[0].value == "deep learning y redes neuronales"
    # Y la búsqueda nueva es la de la sugerencia, no la idea anterior.
    assert "embedding: deep learning y redes neuronales" in semantic_finder[sent:]


@pytest.mark.usefixtures("tables")
def test_no_neighbor_button_when_every_word_is_covered(
    semantic_finder: list[str], neighbor_chat: list[str]
) -> None:
    app = search_finder(open_page("encuentra"), "deep learning y redes neuronales")
    assert not [b for b in app.button if "Sugerir áreas cercanas" in b.label]


@pytest.mark.usefixtures("tables")
def test_neighbor_areas_count_toward_the_limits(
    semantic_finder: list[str], neighbor_chat: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cic_dashboard.search.limits import SearchLimiter

    app = search_finder(open_page("encuentra"), "redes neuronales para odontología")
    # La búsqueda pasó; para cuando pide sugerencias, el sitio ya llegó a su tope.
    with monkeypatch.context() as limited:
        limited.setattr(SearchLimiter, "allow", lambda self, client: "hora")
        next(b for b in app.button if "Sugerir áreas cercanas" in b.label).click().run()
    assert not app.exception, app.exception
    assert neighbor_chat == []
    assert any("límite de búsquedas por hora" in i.value for i in app.info)
    # El tope no queda como respuesta: pasada la hora, el visitante puede reintentar.
    next(b for b in app.button if b.label == "Reintentar").click().run()
    assert len(neighbor_chat) == 1
    assert [b.label for b in app.button if str(b.key).startswith("neighbor-")]


@pytest.mark.usefixtures("tables")
def test_a_failed_neighbor_request_can_be_retried(
    semantic_finder: list[str],
    neighbor_chat: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import streamlit as st

    from cic_dashboard.llm import assistant
    from cic_dashboard.llm.dashscope import ChatError

    st.cache_data.clear()
    app = search_finder(open_page("encuentra"), "redes neuronales para odontología")
    working = assistant.chat_json

    def down(instructions: str, prompt: str) -> dict:
        raise ChatError("sin red")

    monkeypatch.setattr(assistant, "chat_json", down)
    with caplog.at_level(logging.INFO, logger="cic"):
        next(b for b in app.button if "Sugerir áreas cercanas" in b.label).click().run()
    assert not app.exception, app.exception
    assert any("El modelo no respondió" in i.value for i in app.info)
    assert "áreas cercanas: falla del chat" in caplog.messages
    monkeypatch.setattr(assistant, "chat_json", working)
    next(b for b in app.button if b.label == "Reintentar").click().run()
    assert [b.label for b in app.button if str(b.key).startswith("neighbor-")]


@pytest.fixture
def summary_chat(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Un chat falso que resume y elige la primera obra de la lista que recibe."""
    from cic_dashboard.llm import assistant

    asked: list[str] = []

    def chat_json(instructions: str, prompt: str) -> dict:
        asked.append(prompt)
        return {"resumen": "Trabaja temas cercanos a tu idea [1].", "obra": 1}

    monkeypatch.setattr(assistant, "chat_json", chat_json)
    return asked


def open_first_profile(app: AppTest, *, fit: bool = True) -> AppTest:
    """Abre el primer perfil; con `fit`, también el desplegable del resumen con IA.

    AppTest no sabe abrir un desplegable: se marca abierto en la sesión, por su clave.
    """
    opener = next(b for b in app.button if str(b.key).startswith("open-"))
    if fit:
        app.session_state[f"fit-{str(opener.key).removeprefix('open-')}"] = True
    opener.click().run()
    assert not app.exception, app.exception
    return app


@pytest.mark.usefixtures("tables")
def test_profile_from_the_finder_explains_the_fit(
    semantic_finder: list[str], summary_chat: list[str]
) -> None:
    import streamlit as st

    st.cache_data.clear()
    app = search_finder(open_page("encuentra"), "robots móviles que aprenden a caminar")
    assert summary_chat == []
    open_first_profile(app)
    assert any("Por qué podría encajar" in e.label for e in app.expander)
    shown = [t.value for t in app.text]
    assert "Trabaja temas cercanos a tu idea [1]." in shown
    # La obra seleccionada y la lista citada usan los mismos números que recibió el chat.
    ((prompt),) = summary_chat
    first = next(line for line in prompt.splitlines() if line.startswith("[1] "))
    assert first in shown
    cited = next(text for text in shown if text.startswith("[1] ") and "\n" in text)
    assert all(line in prompt for line in cited.splitlines())
    assert any("generado por IA" in c.value for c in app.caption)
    # Volver a abrirlo no llama otra vez al chat: lo evita la sesión, no el caché.
    st.cache_data.clear()
    open_first_profile(app)
    assert len(summary_chat) == 1


@pytest.mark.usefixtures("tables")
def test_a_failed_summary_can_be_retried(
    semantic_finder: list[str],
    summary_chat: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import streamlit as st

    from cic_dashboard.llm import assistant
    from cic_dashboard.llm.dashscope import ChatError

    st.cache_data.clear()
    app = search_finder(open_page("encuentra"), "robots móviles que aprenden a caminar")
    working = assistant.chat_json

    def down(instructions: str, prompt: str) -> dict:
        raise ChatError("sin red")

    monkeypatch.setattr(assistant, "chat_json", down)
    with caplog.at_level(logging.INFO, logger="cic"):
        open_first_profile(app)
    assert any("El modelo no respondió" in c.value for c in app.caption)
    assert "resumen con IA: falla del chat" in caplog.messages
    monkeypatch.setattr(assistant, "chat_json", working)
    next(b for b in app.button if b.label == "Reintentar el resumen").click().run()
    assert not app.exception, app.exception
    # En el navegador el diálogo sigue abierto; AppTest corre la página entera y lo cierra.
    open_first_profile(app)
    assert len(summary_chat) == 1
    assert "Trabaja temas cercanos a tu idea [1]." in [t.value for t in app.text]


def touch_index() -> None:
    """Simula un índice reconstruido: misma ruta, otra fecha de modificación."""
    import os

    from cic_dashboard import common

    path = common.DATA / "title_embeddings.parquet"
    later = path.stat().st_mtime_ns + 1_000_000_000
    os.utime(path, ns=(later, later))


@pytest.mark.usefixtures("tables")
def test_a_new_index_asks_the_ai_helpers_again(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import streamlit as st

    from cic_dashboard.llm import assistant

    asked: list[str] = []

    def chat_json(instructions: str, prompt: str) -> dict[str, object]:
        asked.append(prompt)
        if "Persona:" in prompt:
            return {"resumen": "Trabaja temas cercanos [1].", "obra": 1}
        busqueda = "deep learning y redes neuronales"
        return {"sugerencias": [{"tema": "Redes neuronales", "busqueda": busqueda}]}

    monkeypatch.setattr(assistant, "chat_json", chat_json)
    st.cache_data.clear()
    app = search_finder(open_page("encuentra"), "redes neuronales para odontología")
    next(b for b in app.button if "Sugerir áreas cercanas" in b.label).click().run()
    open_first_profile(app)
    assert len(asked) == 2
    # Con otro índice, lo guardado en la sesión ya no vale: las sugerencias y el resumen se
    # piden otra vez (sin el caché, que guarda la respuesta de cada idea).
    touch_index()
    st.cache_data.clear()
    app.run()
    next(b for b in app.button if "Sugerir áreas cercanas" in b.label).click().run()
    open_first_profile(app)
    assert len(asked) == 4


@pytest.mark.usefixtures("tables")
def test_profile_from_the_term_search_has_no_ai_summary(summary_chat: list[str]) -> None:
    app = open_first_profile(search_finder(open_page("encuentra"), "deep learning"))
    assert not any("Por qué podría encajar" in e.label for e in app.expander)
    assert summary_chat == []


@pytest.mark.usefixtures("tables")
def test_the_fit_summary_waits_closed_until_asked(
    semantic_finder: list[str], summary_chat: list[str]
) -> None:
    import streamlit as st

    st.cache_data.clear()
    app = search_finder(open_page("encuentra"), "robots móviles que aprenden a caminar")
    open_first_profile(app, fit=False)
    # El desplegable está, cerrado, y sin abrirlo no se llama al chat ni se gasta cupo.
    assert any("Por qué podría encajar" in e.label for e in app.expander)
    assert summary_chat == []
    assert "Trabaja temas cercanos a tu idea [1]." not in [t.value for t in app.text]


@pytest.mark.usefixtures("tables")
def test_an_example_fills_the_idea_box() -> None:
    app = open_page("encuentra")
    app.text_area[0].set_value("algo que escribí").run()
    app.pills(key="example").set_value("Robots").run()
    assert not app.exception, app.exception
    # Una caja nueva con el texto del ejemplo: el navegador sí la muestra.
    assert app.text_area[0].value == "robots móviles, control y navegación autónoma"


@pytest.mark.usefixtures("tables")
def test_ai_helpers_do_not_take_search_slots(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import streamlit as st

    from cic_dashboard.llm import assistant

    asked: list[str] = []

    def chat_json(instructions: str, prompt: str) -> dict[str, object]:
        asked.append(prompt)
        if "Persona:" in prompt:
            return {"resumen": "Trabaja temas cercanos [1].", "obra": 1}
        busqueda = "deep learning y redes neuronales"
        return {"sugerencias": [{"tema": "Redes neuronales", "busqueda": busqueda}]}

    taken: list[str] = []

    class CountingSlots(threading.BoundedSemaphore):
        def acquire(self, blocking: bool = True, timeout: float | None = None) -> bool:
            taken.append("turno")
            return super().acquire(blocking, timeout)

        # Semaphore define __enter__ = acquire: hay que volver a enlazarlo con la nueva.
        __enter__ = acquire

    monkeypatch.setattr(assistant, "chat_json", chat_json)
    # El semáforo se crea de nuevo, ya contando, en la próxima búsqueda.
    st.cache_resource.clear()
    st.cache_data.clear()
    monkeypatch.setattr(threading, "BoundedSemaphore", CountingSlots)
    app = search_finder(open_page("encuentra"), "redes neuronales para odontología")
    assert taken == ["turno"]
    # Pedir áreas cercanas y abrir un perfil llaman al chat sin ocupar turnos de búsqueda.
    next(b for b in app.button if "Sugerir áreas cercanas" in b.label).click().run()
    open_first_profile(app)
    assert len(asked) == 2
    assert taken == ["turno"]


@pytest.fixture
def hidden_table(tables: dict[str, pl.DataFrame]) -> Iterator[Callable[[str], None]]:
    """Moves snapshot tables out of the fake data/ for one test, then puts them back."""
    from cic_dashboard import common

    moved: list[Path] = []

    def hide(name: str) -> None:
        path = common.DATA / f"{name}.parquet"
        path.rename(path.with_suffix(".hidden"))
        moved.append(path)

    yield hide
    for path in moved:
        path.with_suffix(".hidden").rename(path)


def test_home_runs_without_openalex(hidden_table: Callable[[str], None]) -> None:
    # OpenAlex is optional: without its files the home page still renders, minus that fact.
    hidden_table("openalex_works")
    app = open_page("inicio")
    assert not app.exception, app.exception
    assert not any("OpenAlex" in m.value for m in app.markdown if "citas" in m.value)


def test_home_skips_facts_without_data(tables: dict[str, pl.DataFrame]) -> None:
    from cic_dashboard import common

    path = common.DATA / "person_pairs.parquet"
    original = pl.read_parquet(path)
    original.clear().write_parquet(path)
    try:
        app = open_page("inicio")
    finally:
        original.write_parquet(path)
    assert not app.exception, app.exception
    assert not any("ninguna otra dupla" in m.value for m in app.markdown)


@pytest.mark.usefixtures("tables")
def test_a_stale_index_costs_no_quota(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cic_dashboard import common
    from cic_dashboard.search.limits import SearchLimiter

    charged: list[str] = []
    monkeypatch.setattr(SearchLimiter, "allow", lambda self, client: charged.append(client))
    path = common.DATA / "title_embeddings.parquet"
    stale = pl.read_parquet(path).with_columns(snapshot=pl.lit(datetime.date(2000, 1, 1)))
    stale.write_parquet(path)
    app = search_finder(open_page("encuentra"), "visión por computadora con redes neuronales")
    assert not app.exception, app.exception
    assert charged == []


@pytest.mark.usefixtures("tables")
def test_a_ranking_bug_is_logged_not_blamed_on_dashscope(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import streamlit as st

    from cic_dashboard.search import semantic

    def broken(*args: object, **kwargs: object) -> None:
        raise ValueError("a bug in grouping")

    st.cache_data.clear()
    monkeypatch.setattr(semantic, "recommend", broken)
    with caplog.at_level(logging.INFO, logger="cic"):
        app = search_finder(open_page("encuentra"), "visión por computadora")
    # The visitor still gets the term search...
    assert not app.exception, app.exception
    assert any("No se pudo completar la búsqueda semántica" in w.value for w in app.warning)
    # ...and the log keeps the traceback and the real reason.
    failure = next(r for r in caplog.records if r.getMessage() == "semantic search failed")
    assert failure.exc_info is not None
    assert any(m.startswith("búsqueda por términos: error interno") for m in caplog.messages)


@pytest.mark.usefixtures("tables")
def test_a_repeated_idea_is_charged_once(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import streamlit as st

    from cic_dashboard.search.limits import SearchLimiter

    charged: list[str] = []

    def allow(self: SearchLimiter, client: str) -> None:
        charged.append(client)

    st.cache_data.clear()
    monkeypatch.setattr(SearchLimiter, "allow", allow)
    idea = "visión por computadora con redes neuronales"
    # Two visitors, the same idea: the second is served from the cache, at no cost.
    for _ in range(2):
        app = search_finder(open_page("encuentra"), idea)
        assert not app.exception, app.exception
    # One paid search (embedding + rerank) counts once, and only the first one paid.
    assert len(charged) == 1
    assert len([call for call in semantic_finder if call.startswith("embedding")]) == 1


@pytest.mark.usefixtures("tables")
def test_a_too_long_idea_costs_no_quota(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cic_dashboard.llm.dashscope import MAX_QUERY_CHARS
    from cic_dashboard.search.limits import SearchLimiter

    charged: list[str] = []
    monkeypatch.setattr(SearchLimiter, "allow", lambda self, client: charged.append(client))
    # The text box limits ideas in the browser only; the server checks again.
    app = open_page("encuentra")
    app.session_state["pending_search"] = "redes neuronales " * (MAX_QUERY_CHARS // 10)
    app.run()
    assert not app.exception, app.exception
    assert any("caracteres" in i.value for i in app.info)
    assert charged == []
    assert semantic_finder == []
