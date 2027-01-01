"""Every page runs from start to finish on the fake snapshot."""

import datetime
import json
import logging
import math
import re
import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import Feedback

from cic_dashboard.chat import responses
from cic_dashboard.chat.agent import ChatService, Outcome, Source, Stage, Turn
from cic_dashboard.chat.checks import Paragraph
from cic_dashboard.chat.limits import ChatLimit
from cic_dashboard.chat.telemetry import Telemetry, TurnRecord
from cic_dashboard.config import chat_db_path, data_dir
from cic_dashboard.snapshot import analytics, store, titles
from cic_dashboard.ui import charts, theme, widgets
from cic_dashboard.ui import format as format_
from cic_dashboard.ui.markdown import md_escape

# The fake snapshot that conftest.py writes (CIC_DATA_DIR).
DATA = data_dir()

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
    "pregunta",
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
    "pregunta": "chat",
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
    # The longest bar belongs to the lab match() ranks first.

    _, labs, _ = analytics.match("análisis de sentimiento con deep learning")
    bars = chart_specs(app)[0]["data"][0]
    affinities = numbers(bars["x"])
    assert bars["y"][affinities.index(max(affinities))] == labs["lab"][0]


@pytest.mark.usefixtures("tables")
def test_finder_warns_when_nothing_matches() -> None:
    app = search_finder(open_page("encuentra"), "zzzz qqqq")
    assert not app.exception, app.exception
    assert app.warning


def test_match_puts_the_right_lab_first(tables: dict[str, pl.DataFrame]) -> None:

    recognized, labs, _ = analytics.match("deep learning y hate speech")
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
from cic_dashboard.ui.profile import render_profile
render_profile({person!r})
"""
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, app.exception
    captions = " ".join(c.value for c in app.caption)
    linked = "no tiene un perfil de OpenAlex" not in captions
    assert linked == (person == "Persona 1")
    # The fake catalog's OpenAlex thesis (the most cited) is never shown.
    assert "Mi tesis doctoral" not in " ".join(m.value for m in app.markdown)


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("person", ["Persona 1", "Persona 5", "Externa 0"])
def test_profile_levels_keep_one_order_with_the_legend_above(person: str) -> None:

    script = f"""
from cic_dashboard.ui.profile import render_profile
render_profile({person!r})
"""
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, app.exception
    levels = sorted(store.load("advisor_roles")["level"].unique())
    chart = next(
        spec
        for spec in chart_specs(app)
        if spec["data"] and set(spec["data"][0].get("x") or []) <= set(levels)
    )
    # The same order for everyone, whichever level comes first.
    assert chart["layout"]["xaxis"]["categoryarray"] == levels
    # Above the chart: below it overlapped the «Nivel» title.
    assert chart["layout"]["legend"]["y"] >= 1


# The same year conftest.py uses for the fake data.
YEAR = datetime.date.today().year


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize(
    ("person", "badge", "term"),
    [
        ("Persona 1", "SNII · Nivel II", f"Vigente {YEAR - 1}–{YEAR + 3}"),
        # The year it ended has passed: it is not called expired, it says it needs updating.
        ("Persona 2", "SNII · Nivel I", "Vigencia por actualizar"),
        ("Persona 4", "SNII · Emérito", f"Desde {YEAR - 10}"),
        # Someone absent from the roster shows nothing, not even that they are absent.
        ("Persona 3", None, None),
    ],
)
def test_profile_shows_the_snii_level_and_term(
    person: str, badge: str | None, term: str | None
) -> None:
    app = AppTest.from_string(
        f"from cic_dashboard.ui.profile import render_profile\nrender_profile({person!r})",
        default_timeout=60,
    ).run()
    assert not app.exception, app.exception
    # st.badge arrives as markdown: ":primary-badge[:material/workspace_premium: SNII · …]".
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
        # Equal, not "contains": "SNII · Nivel I" is inside "SNII · Nivel II".
        assert badge in badges
        assert f"{term} · según el padrón del SNII del 2.º semestre de 2025" in captions


def test_missing_optional_table_is_none() -> None:

    assert store.load_optional("no_existe") is None


@pytest.mark.usefixtures("tables")
def test_profile_lists_catalog_titles(catalog: dict[str, pl.DataFrame]) -> None:
    from cic_dashboard.ui.markdown import MARKDOWN_SPECIAL

    newest = (
        catalog["output_authors"]
        .filter(pl.col("person_id") == 1)
        .join(catalog["outputs"], on="product_id")
        .filter(pl.col("year") <= datetime.date.today().year)
        .sort("year", descending=True)["title"][0]
    )
    script = """
import streamlit as st
from cic_dashboard.ui.profile import render_profile
render_profile('Persona 1')
"""
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, app.exception
    markdown = " ".join(m.value for m in app.markdown)
    assert "catálogo del CIC" in markdown
    assert newest.translate(MARKDOWN_SPECIAL) in markdown


@pytest.mark.usefixtures("tables")
def test_lab_colors_are_distinct() -> None:

    colors = theme.lab_colors()
    assert set(colors) == set(store.load("lab_stats")["lab"])
    assert len(set(colors.values())) == len(colors)


def test_lab_colors_survive_a_new_lab() -> None:

    known = list(theme.LAB_COLORS)
    before = theme.assign_lab_colors(known[1:])
    after = theme.assign_lab_colors([*known[1:], "Laboratorio Nuevo"])
    # The others keep their color and the new one takes the one left free.
    assert {lab: after[lab] for lab in before} == before
    assert after["Laboratorio Nuevo"] == theme.LAB_COLORS[known[0]]


def test_year_axis_marks_every_year() -> None:
    import plotly.graph_objects as go

    fig = go.Figure(go.Bar(x=[2020, 2021], y=[1, 2]))
    charts.year_axis(fig, [2020, 2021])
    assert fig.layout.xaxis.tickmode == "array"
    assert list(fig.layout.xaxis.tickvals) == [2020, 2021]
    assert fig.layout.xaxis.tickangle == -60

    # Never more than 20 ticks, the last year always ticked and no two ticks touching.
    for n in range(1, 200):
        years = list(range(1900, 1900 + n))
        fig = go.Figure()
        charts.year_axis(fig, years)
        ticks = list(fig.layout.xaxis.tickvals)
        assert len(ticks) <= 20, n
        assert ticks[-1] == years[-1], n
        gaps = [b - a for a, b in zip(ticks, ticks[1:], strict=False)]
        assert n <= 20 or min(gaps) > 1, n

    empty = go.Figure()
    charts.year_axis(empty, [])
    assert empty.layout.xaxis.tickmode is None


def numbers(values: list | dict) -> list[float]:
    """An axis's values: Plotly stores numeric ones as a base64 binary array."""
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
        """A bar or a marker shows on its own; a line or an area needs two points or more."""
        return (
            trace["type"] == "bar"
            or "markers" in trace.get("mode", "")
            or len(numbers(trace["x"])) > 1
        )

    assert all(visible(trace) for trace in traces), (split, traces)


@pytest.mark.usefixtures("tables")
def test_ranking_puts_the_leader_on_top() -> None:

    leader = store.load("lab_stats").sort("theses", descending=True)["lab"][0]
    ranking = chart_specs(open_page("laboratorios"))[0]
    # Plotly draws categoryarray bottom to top; Plotly Express already reverses it
    # so the first category in category_orders ends up on top.
    assert ranking["layout"]["yaxis"]["categoryarray"][-1] == leader


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("page", PAGES)
def test_every_lab_keeps_its_color(page: str) -> None:

    full = theme.lab_colors()
    # A narrow chart names labs by their acronyms, with the same color.
    colors = full | {theme.lab_code(lab): color for lab, color in full.items()}
    traces = [trace for spec in chart_specs(open_page(page)) for trace in spec["data"]]
    by_lab = [trace for trace in traces if trace.get("name") in colors]
    # Without this, a page that stopped drawing its per-lab charts would pass.
    assert bool(by_lab) == (page in PAGES_WITH_LAB_CHARTS), page
    for trace in by_lab:
        drawn = trace.get("marker", {}).get("color") or trace.get("line", {}).get("color")
        assert drawn == colors[trace["name"]], (page, trace["name"])


def test_every_year_fills_the_gaps_with_zero() -> None:

    totals = pl.DataFrame({"year": [2020, 2023, 2021], "outputs": [4, 1, 2]})
    filled = charts.every_year(totals, "outputs")
    assert filled["year"].to_list() == [2020, 2021, 2022, 2023]
    assert filled["outputs"].to_list() == [4, 2, 0, 1]
    assert charts.every_year(totals.clear(), "outputs").is_empty()


@pytest.mark.usefixtures("tables")
def test_profile_sparkline_has_one_bar_per_year() -> None:

    years = store.load("person_year").filter(pl.col("person") == "Persona 9")["year"]
    first, last = int(format_.number(years.min())), int(format_.number(years.max()))
    span = last - first + 1
    assert years.n_unique() < span, "the fake catalog must have a year without outputs"
    script = """
import streamlit as st
from cic_dashboard.ui.profile import render_profile
render_profile('Persona 9')
"""
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, app.exception
    card = next(m for m in app.metric if m.label == "Productos")
    assert card.proto.delta == f"{first}–{last}"
    assert f"({first}–{last})" in card.proto.help
    # The card's chart names its years: one bar per year on the x axis, gaps included,
    # and the tooltip says which year each value belongs to.
    import base64
    import json

    import numpy as np

    trace = json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
    # Plotly sends numeric arrays base64-encoded, as {"dtype": ..., "bdata": ...}.
    x = trace["x"]
    if "bdata" in x:
        x = np.frombuffer(base64.b64decode(x["bdata"]), dtype=x["dtype"]).tolist()
    assert [int(year) for year in x] == list(range(first, last + 1))
    assert "%{x}" in trace["hovertemplate"]


def test_translucent_keeps_the_color() -> None:

    assert theme.translucent("#2a9d8f", 0.45) == "rgba(42, 157, 143, 0.45)"


@pytest.mark.usefixtures("tables")
def test_codirection_flow_uses_lab_colors() -> None:

    colors = theme.lab_colors()
    sankey = next(
        trace
        for spec in chart_specs(open_page("colaboracion"))
        for trace in spec["data"]
        if trace["type"] == "sankey"
    )
    nodes = sankey["node"]
    assert nodes["customdata"], "the fake catalog must have co-directed theses"
    assert nodes["color"] == [colors[lab] for lab in nodes["customdata"]]


def profile_headers(app: AppTest) -> list[str]:
    return [m.value for m in app.markdown if m.value.startswith("### ")]


@pytest.mark.usefixtures("tables")
def test_advisor_search_starts_empty() -> None:
    app = open_page("perfil")
    assert not app.exception, app.exception
    assert app.selectbox(key="persona").value is None
    assert not profile_headers(app)
    # With nobody selected, it offers the pages that help find someone.
    assert [link.proto.page for link in app.get("page_link")] == ["asesores", "encuentra"]


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize(("name", "shown"), [("Persona 3", True), ("Nadie", False)])
def test_advisor_profile_opens_from_the_url(name: str, shown: bool) -> None:
    app = open_page("perfil", persona=name)
    assert not app.exception, app.exception
    assert profile_headers(app) == ([f"### {name}"] if shown else [])


@pytest.mark.usefixtures("tables")
def test_publishing_vs_supervising_fits_a_phone() -> None:

    scatter = next(
        spec
        for spec in chart_specs(open_page("asesores"))
        if spec["data"] and spec["data"][0]["type"] == "scatter"
    )
    labs = set(store.load("people").drop_nulls("lab")["lab"])
    # One series per lab, with its acronym in the legend: two equal acronyms do not merge.
    assert {trace["legendgroup"] for trace in scatter["data"]} == labs
    for trace in scatter["data"]:
        assert trace["name"] == theme.lab_code(trace["legendgroup"])
    assert scatter["layout"]["legend"]["orientation"] == "h"


def render_profile_app(person: str) -> AppTest:
    script = f"""
import streamlit as st
from cic_dashboard.ui.profile import render_profile
render_profile({person!r})
"""
    app = AppTest.from_string(script, default_timeout=60).run()
    assert not app.exception, app.exception
    return app


@pytest.mark.usefixtures("tables")
def test_standing_places_and_highlights_the_person() -> None:

    researchers = store.load("people").drop_nulls("lab")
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

    external = store.load("people").filter(pl.col("lab").is_null())["person"]
    assert not external.is_empty(), "the fake catalog must have an external person"
    app = render_profile_app(external[0])
    assert any("participa como externa" in c.value for c in app.caption)
    # Only the usual cards: no CIC standing and no publishing-vs-supervising chart.
    assert len(app.metric) == 5
    assert not [spec for spec in chart_specs(app) if spec["data"][0]["type"] == "scatter"]


def profile_links(app: AppTest) -> list[str]:
    from urllib.parse import parse_qs

    queries = [parse_qs(link.proto.query_string) for link in app.get("page_link")]
    return [q["persona"][0] for q in queries if "persona" in q]


@pytest.mark.usefixtures("tables")
def test_lab_members_link_to_their_profile() -> None:

    app = open_page("laboratorios")
    lab = app.selectbox[0].value
    members = store.load("people").filter(pl.col("lab") == lab)["person"]
    assert sorted(profile_links(app)) == sorted(members)


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize(
    ("lab", "summary"),
    [
        ("Procesamiento de Lenguaje Natural", "2 de 3 personas · Nivel II (1), Nivel I (1)"),
        ("Robótica y Mecatrónica", "1 de 3 personas · Emérito (1)"),
        # Nobody in the lab matches the roster: nothing is said.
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
    # Nobody is ever named on that line.
    assert not any("Persona" in line for line in shown)


@pytest.mark.usefixtures("tables")
def test_finder_dialog_links_to_the_profile_page() -> None:
    app = search_finder(open_page("encuentra"), "deep learning")
    opener = next(b for b in app.button if str(b.key).startswith("open-"))
    opener.click().run()
    assert profile_links(app) == [str(opener.key).removeprefix("open-")]


@pytest.mark.usefixtures("tables")
def test_profile_lists_where_the_person_publishes() -> None:

    outputs = store.load("people").filter(pl.col("person") == "Persona 1")["outputs"][0]
    venues = set(store.load("venues")["venue"])
    bars = [
        trace
        for spec in chart_specs(render_profile_app("Persona 1"))
        for trace in spec["data"]
        if trace["type"] == "bar" and set(trace["y"]) <= venues
    ]
    assert bars, "the profile must draw where they publish"
    # Few venues in the fake catalog: they all fit, so they add up to all its outputs.
    assert sum(sum(numbers(trace["x"])) for trace in bars) == outputs
    # A venue with articles and conference papers shows both kinds, not just the larger one.
    by_kind = (
        store.load("person_venues")
        .filter(pl.col("person") == "Persona 1")
        .group_by("kind")
        .agg(pl.sum("outputs"))
    )
    assert {trace["name"]: sum(numbers(trace["x"])) for trace in bars} == dict(by_kind.iter_rows())


def test_long_axis_labels_fit_in_two_lines() -> None:

    short = "Computación y Sistemas"
    assert charts.wrap(short) == short
    long = "4th Workshop on Speech, Vision, and Language Technologies for Dravidian Languages"
    lines = charts.wrap(long).split("<br>")
    assert len(lines) == 2
    assert all(len(line) <= charts.WRAP_AT for line in lines)
    assert lines[-1].endswith("…")


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("person", ["Persona 1", "Persona 2"])
def test_profile_shows_openalex_venues_when_linked(person: str) -> None:

    expected = store.load("openalex_venues").filter(pl.col("person") == person)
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
    from cic_dashboard.ui.profile.lines import year_span

    assert year_span([]) == "sin año"
    assert year_span([2024]) == "2024"
    assert year_span([2019, 2021, 2022, 2023]) == "2019, 2021–2023"


@pytest.mark.usefixtures("tables")
def test_profile_lists_every_project() -> None:
    from cic_dashboard.ui.markdown import MARKDOWN_SPECIAL

    titles = store.load("project_titles").filter(pl.col("person") == "Persona 1")["title"]
    assert not titles.is_empty(), "the fake catalog must give Persona 1 projects"
    markdown = " ".join(m.value for m in render_profile_app("Persona 1").markdown)
    for title in titles:
        assert f"**{title.translate(MARKDOWN_SPECIAL)}**" in markdown


def test_project_lines_escape_markdown() -> None:
    from cic_dashboard.ui.profile.lines import project_lines

    projects = pl.DataFrame(
        {
            "title": ["Un *título*"],
            "years": [[2024]],
            "role": ["[Responsable](https://ejemplo.test)"],
        }
    )
    (line,) = project_lines(projects)
    # Neither the title nor the role can turn into formatting or a link.
    assert "](" not in line
    assert line == r"- **Un \*título\*** · 2024 · \[Responsable\]\(https://ejemplo\.test\)"


def test_thesis_lines_name_advisors_and_count_the_rest() -> None:
    from cic_dashboard.ui.profile.lines import thesis_lines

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
    from cic_dashboard.ui.markdown import MARKDOWN_SPECIAL

    theses = store.load("thesis_titles")
    directed = theses.filter(pl.col("director_1") == "Persona 1")
    committee = theses.filter(pl.col("committee").list.contains("Persona 1"))
    assert not directed.is_empty()
    assert not committee.is_empty()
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

    assert pl.DataFrame({"title": [raw]}).select(titles.tidy_title())["title"][0] == shown


@pytest.mark.usefixtures("tables")
def test_load_tidies_titles_without_touching_the_snapshot() -> None:

    on_disk = pl.read_parquet(DATA / "thesis_titles.parquet")["title"]
    assert on_disk.str.contains(r'^["“]').any(), "the fake snapshot must have quotes"
    assert not store.load("thesis_titles")["title"].str.contains(r'^["“”]|["“”]$').any()


@pytest.mark.usefixtures("tables")
def test_quoted_theses_sort_with_the_rest() -> None:
    app = render_profile_app("Persona 1")
    directed = next(e for e in app.expander if e.label.startswith("Como Director 1"))
    # Each line is «- **título** · nivel · …», with the Markdown escaped.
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

    works = pl.read_parquet(DATA / "openalex_works.parquet")
    title = works.sort("cited_by_count", descending=True)["title"][0]
    assert title.endswith(" *"), "the fake snapshot's most cited work has a footnote marker"
    markdown = " ".join(m.value for m in open_page("inicio").markdown)
    assert f"«{title.removesuffix(' *')}»" in markdown


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("page", [*PAGES, "perfil de Persona 1"])
def test_product_kinds_keep_one_legend_order(page: str) -> None:

    app = render_profile_app("Persona 1") if page.startswith("perfil de") else open_page(page)
    kinds = [
        [trace["name"] for trace in spec["data"] if trace.get("name") in theme.KIND_COLORS]
        for spec in chart_specs(app)
    ]
    charts = [names for names in kinds if names]
    # Without this, a page that stopped drawing its per-kind charts would pass.
    if page in {"laboratorios", "produccion", "perfil de Persona 1"}:
        assert charts, page
    for names in charts:
        assert list(dict.fromkeys(names)) == list(theme.KIND_COLORS), (page, names)


def assert_venue_chart(app: AppTest, venues: pl.DataFrame) -> None:
    """The page's venue chart draws `venues` venue by venue, stacked."""

    (chart,) = [
        spec
        for spec in chart_specs(app)
        if spec["data"]
        and all(
            trace["type"] == "bar" and set(trace["y"]) <= set(venues["venue"])
            for trace in spec["data"]
        )
    ]
    # Stacked: with side-by-side bars, a venue with both kinds would look split.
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
    assert {kind for _, kind in expected} == set(theme.KIND_COLORS), (
        "el catálogo falso debe tener artículos y congresos"
    )
    # Few venues in the fake catalog: they all fit, so the comparison goes venue by
    # venue and kind by kind.
    assert drawn == expected


@pytest.mark.usefixtures("tables")
def test_lab_venues_stack_both_kinds() -> None:

    app = open_page("laboratorios")
    lab = app.selectbox[0].value
    assert_venue_chart(app, store.load("venues").filter(pl.col("lab") == lab))


@pytest.mark.usefixtures("tables")
def test_cic_venues_stack_both_kinds() -> None:

    # By default, all labs: the rows with a null lab.
    venues = store.load("venues").filter(pl.col("lab").is_null())
    assert_venue_chart(open_page("produccion"), venues)


def test_load_rereads_a_table_when_its_file_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    monkeypatch.setenv("CIC_DATA_DIR", str(tmp_path))
    table = tmp_path / "prueba.parquet"
    pl.DataFrame({"v": [1]}).write_parquet(table)
    assert store.load("prueba")["v"].to_list() == [1]
    # A new data/ copied over: other content and another modification time.
    pl.DataFrame({"v": [2]}).write_parquet(table)
    stat = table.stat()
    os.utime(table, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert store.load("prueba")["v"].to_list() == [2]


def expected_terms(where: str, app: AppTest) -> pl.DataFrame:
    """The terms the chart must draw, with their lift."""

    if where == "perfil":
        counts = store.load("term_person").filter(pl.col("person") == PERSON_WITH_TERMS)
        return analytics.distinctive(counts.select("term", "titles"), 12)
    return store.load("signature").filter(pl.col("lab") == app.selectbox[0].value)


# In the fake catalog, only an external person uses terms more than average.
PERSON_WITH_TERMS = "Externa 1"


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("where", ["laboratorios", "perfil"])
def test_distinctive_terms_label_their_lift_on_a_fixed_scale(where: str) -> None:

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
    # Each bar states its lift, and its color is the lift's logarithm between ×1 and ×LIFT_MAX.
    expected = [lifts[term] for term in trace["y"]]
    assert numbers(trace["text"]) == pytest.approx(expected)
    shades = [math.log10(min(max(lift, 1), theme.LIFT_MAX)) for lift in expected]
    assert numbers(trace["marker"]["color"]) == pytest.approx(shades)
    axis = spec["layout"]["coloraxis"]
    assert (axis["cmin"], axis["cmax"]) == (0, math.log10(theme.LIFT_MAX))
    assert axis["showscale"] is False
    # The axis leaves room right of the longest bar: otherwise its "×N" is cut off.
    assert spec["layout"]["xaxis"]["range"][1] >= 1.1 * max(numbers(trace["x"]))


@pytest.mark.usefixtures("tables")
def test_lab_members_keep_one_color_in_both_charts() -> None:

    app = open_page("laboratorios")
    lab = app.selectbox[0].value
    members = store.load("people").filter(pl.col("lab") == lab)["person"].to_list()
    traces = [
        trace for spec in chart_specs(app) for trace in spec["data"] if trace.get("name") in members
    ]
    colors: dict[str, set[str]] = {}
    for trace in traces:
        colors.setdefault(trace["name"], set()).add(trace["marker"]["color"])
    # Each person: one bar of theses and one of outputs, in the same color.
    assert sorted(colors) == sorted(members)
    assert all(len(drawn) == 1 for drawn in colors.values())
    # Colors follow the row order: the traces come in that order.
    rows = list(dict.fromkeys(trace["name"] for trace in traces))
    assert {person: drawn.pop() for person, drawn in colors.items()} == theme.person_colors(rows)


def test_person_colors_follow_the_order_and_repeat_after_the_palette() -> None:

    people = [f"Persona {i}" for i in range(12)]
    palette = theme.PERSON_COLORS
    assert theme.person_colors(people) == dict(zip(people, palette + palette[:4], strict=True))


@pytest.mark.usefixtures("tables")
def test_about_links_to_the_repository_and_its_issues() -> None:

    app = open_page("acerca")
    text = " ".join(m.value for m in app.markdown)
    assert f"]({widgets.REPO_URL})" in text
    assert f"]({widgets.REPO_URL}/issues)" in text


@pytest.mark.usefixtures("tables")
def test_no_two_compared_terms_share_a_color() -> None:
    limit = len(theme.CHART_COLORS)
    assert len(set(theme.CHART_COLORS)) == limit
    dated = store.load("term_year").drop_nulls("year")
    terms = dated["term"].unique(maintain_order=True).to_list()[: limit + 1]
    assert len(terms) == limit + 1
    app = open_page("temas")
    app.text_input(key="terms").set_value(", ".join(terms)).run()
    assert not app.exception, app.exception
    # The rest is left out, and the page says so.
    assert any(f"primeros {limit} términos" in c.value for c in app.caption)
    by_year, by_lab = (spec["data"] for spec in chart_specs(app)[:2])
    colors = dict(zip(terms[:limit], theme.CHART_COLORS, strict=True))
    assert {trace["name"]: trace["line"]["color"] for trace in by_year} == colors
    # The same color for the same term in "Por laboratorio", which has no legend of its own.
    assert by_lab
    for trace in by_lab:
        assert trace["marker"]["color"] == colors[trace["name"]]


@pytest.mark.usefixtures("tables")
def test_theses_by_language_add_up_to_every_thesis() -> None:

    theses = store.load("language").filter(pl.col("source") == "Tesis")
    traces = [
        trace
        for spec in chart_specs(open_page("temas"))
        for trace in spec["data"]
        if trace.get("name") in theme.LANGUAGE_COLORS
    ]
    assert sorted(trace["name"] for trace in traces) == ["Español", "Inglés"]
    total = 0.0
    for trace in traces:
        assert trace["marker"]["color"] == theme.LANGUAGE_COLORS[trace["name"]]
        # The "Todas" bar gathers every thesis with a language, with or without a level.
        bars = dict(zip(trace["y"], numbers(trace["x"]), strict=True))
        total += bars["Todas"]
    assert total == theses["titles"].sum()


@pytest.mark.usefixtures("tables")
def test_cic_venues_explain_how_many_products_they_cover() -> None:

    with_venue = store.load("venues").filter(pl.col("lab").is_null())["outputs"].sum()
    total = dict(store.load("totals").iter_rows())["Artículos y congresos"]
    text = " ".join(m.value for m in open_page("produccion").markdown)
    assert f"{with_venue:,} de {total:,} productos" in text


def openalex_venue_page(lab: str | None = None) -> AppTest:
    """Producción with the OpenAlex source and, if given, a lab."""
    app = open_page("produccion")
    if lab is not None:
        app.selectbox(key="venue_lab").set_value(lab).run()
    app.segmented_control(key="venue_source").set_value("OpenAlex").run()
    assert not app.exception, app.exception
    return app


@pytest.mark.usefixtures("tables")
def test_cic_venues_can_come_from_openalex() -> None:

    bars = [
        trace
        for spec in chart_specs(openalex_venue_page())
        for trace in spec["data"]
        if trace.get("marker", {}).get("color") == theme.PURPLE
    ]
    assert len(bars) == 1
    assert bars[0]["y"] == ["IEEE Access"]
    assert numbers(bars[0]["x"]) == [9]


@pytest.mark.usefixtures("tables")
def test_a_lab_without_openalex_profiles_says_so() -> None:

    linked = store.load("openalex_cic_venues")["lab"].drop_nulls().to_list()
    unlinked = next(lab for lab in store.load("lab_stats")["lab"] if lab not in linked)
    app = openalex_venue_page(unlinked)
    assert any("No hay trabajos de OpenAlex" in info.value for info in app.info)


@pytest.fixture
def semantic_finder(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Encuentra tu lab with a key and an index, and a fake API that records each call."""
    from cic_dashboard.llm import dashscope, prices
    from cic_pipeline import title_documents

    documents = title_documents.collect_title_documents(DATA)
    width = dashscope.DIMENSION
    unit = [1.0] + [0.0] * (width - 1)
    index = documents.with_columns(
        embedding=pl.Series([unit] * documents.height, dtype=pl.List(pl.Float32)),
        model=pl.lit(dashscope.MODEL),
        dimension=pl.lit(dashscope.DIMENSION, dtype=pl.Int16),
        snapshot=pl.lit(store.snapshot_date()),
    )
    path = DATA / "title_embeddings.parquet"
    index.write_parquet(path)
    calls: list[str] = []

    def embed(query: str) -> tuple[list[float], prices.Usage]:
        calls.append(f"embedding: {query}")
        return unit, prices.Usage(dashscope.MODEL, 15)

    def rerank(query: str, titles: tuple[str, ...]) -> tuple[list[tuple[int, float]], prices.Usage]:
        calls.append(f"rerank: {query}")
        return [(i, 1.0 - i / 1000) for i in range(len(titles))], prices.Usage(
            dashscope.RERANK_MODEL, len(titles) * 20
        )

    monkeypatch.setenv("DASHSCOPE_API_KEY", "llave-de-prueba")
    monkeypatch.setattr(dashscope.DashScopeClient, "embed_query_with_usage", staticmethod(embed))
    monkeypatch.setattr(dashscope.DashScopeClient, "rerank_titles_with_usage", staticmethod(rerank))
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

    st.cache_data.clear()
    app = search_finder(open_page("encuentra"), "visión por computadora con redes neuronales")
    assert not app.exception, app.exception
    keys = [str(b.key) for b in app.button]
    cards = [key.removeprefix("open-") for key in keys if key.startswith("open-")]
    # The chart with some bar from the cards, without depending on its position on the page;
    # one is enough, so the assertion below notices if another goes missing.
    people_chart = next(
        spec
        for spec in chart_specs(app)
        if any(isinstance(t.get("y"), list) and set(t["y"]) & set(cards) for t in spec["data"])
    )
    # Each trace is a legend color; its name, the lab of those bars.
    bars = {person: trace["name"] for trace in people_chart["data"] for person in trace["y"]}
    # No bar goes missing, not even someone's without a CIC lab.
    assert sorted(bars) == sorted(cards)
    # Their card's lab (their home lab), not the closest work's.
    home = dict(store.load("people").select("person", "lab").iter_rows())
    assert bars == {person: home[person] or "Sin laboratorio en el CIC" for person in cards}


@pytest.mark.usefixtures("tables")
def test_each_search_leaves_one_log_line_without_the_idea(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import streamlit as st

    from cic_dashboard.search.limits import LimitReason, SearchLimiter

    st.cache_data.clear()
    idea = "visión por computadora con redes neuronales"
    with caplog.at_level(logging.INFO, logger="cic"):
        search_finder(open_page("encuentra"), idea)
        monkeypatch.setattr(SearchLimiter, "allow", lambda self, client: LimitReason.HOUR)
        # A cached idea is free and never hits the limit: clear it to force a paid search.
        st.cache_data.clear()
        search_finder(open_page("encuentra"), idea)
    lines = [r.getMessage() for r in caplog.records if r.name == "cic.finder"]
    # The whole line, with its duration: nothing else slips in at the end.
    assert len(lines) == 2
    assert re.fullmatch(r"search: semantic in \d+\.\d s", lines[0])
    assert re.fullmatch(r"search: by terms: limit \(hour\) in \d+\.\d s", lines[1])
    # No word of the idea reaches the log, not even a fragment.
    for word in ("visión", "computadora", "redes", "neuronales"):
        assert word not in caplog.text


@pytest.mark.usefixtures("tables")
def test_a_search_that_breaks_still_leaves_its_line(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import streamlit as st

    from cic_dashboard.search import index

    def broken(*args: object) -> None:
        raise OSError("could not read the index")

    st.cache_data.clear()
    st.cache_resource.clear()
    # An index that cannot be prepared: an error SearchService.run() does not expect.
    monkeypatch.setattr(index, "prepare_index", broken)
    with caplog.at_level(logging.INFO, logger="cic"):
        app = search_finder(open_page("encuentra"), "visión por computadora")
    assert app.exception
    assert [m.split(" in ")[0] for m in caplog.messages if m.startswith("search:")] == [
        "search: failed"
    ]


@pytest.mark.usefixtures("tables")
def test_finder_falls_back_to_terms_past_the_limit(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cic_dashboard.search.limits import LimitReason, SearchLimiter

    monkeypatch.setattr(SearchLimiter, "allow", lambda self, client: LimitReason.HOUR)
    app = search_finder(open_page("encuentra"), "visión por computadora con redes neuronales")
    assert not app.exception, app.exception
    assert any("límite de búsquedas por hora" in i.value for i in app.info)
    assert "Laboratorios afines" in [s.value for s in app.subheader]
    # Past the limit no billed call goes out.
    assert semantic_finder == []


@pytest.mark.usefixtures("tables")
def test_opening_a_profile_does_not_repeat_the_search(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cic_dashboard.search import ranking
    from cic_dashboard.search.index import TitleIndex

    rankings: list[str] = []
    original = ranking.hybrid_rank_titles

    def counted(index: TitleIndex, query: str, vector: list[float]) -> pl.DataFrame:
        rankings.append(query)
        return original(index, query, vector)

    monkeypatch.setattr(ranking, "hybrid_rank_titles", counted)
    app = search_finder(open_page("encuentra"), "robots móviles que aprenden a caminar")
    opener = next(b for b in app.button if str(b.key).startswith("open-"))
    opener.click().run()
    assert not app.exception, app.exception
    assert rankings == ["robots móviles que aprenden a caminar"]


@pytest.mark.parametrize(
    ("n", "label"), [(0, "0 títulos"), (1, "1 título"), (1500, "1,500 títulos")]
)
def test_count_label_agrees_with_the_number(n: int, label: str) -> None:

    assert format_.count_label(n, "título") == label


@pytest.mark.usefixtures("tables")
def test_finder_warns_about_the_provider_before_any_search(semantic_finder: list[str]) -> None:
    app = open_page("encuentra")
    # Before searching, the notice says which provider the idea goes to.
    assert any("(Qwen, en Alibaba Cloud)" in c.value for c in app.caption)
    # Opening the page sends nothing.
    assert semantic_finder == []


@pytest.mark.usefixtures("tables")
def test_reruns_never_call_the_provider_again(semantic_finder: list[str]) -> None:
    import streamlit as st

    app = search_finder(open_page("encuentra"), "robots móviles que aprenden a caminar")
    sent = list(semantic_finder)
    # Even if the cache expires, opening a profile reuses the session's results.
    st.cache_data.clear()
    opener = next(b for b in app.button if str(b.key).startswith("open-"))
    opener.click().run()
    assert not app.exception, app.exception
    assert semantic_finder == sent


@pytest.mark.usefixtures("tables")
def test_an_index_from_another_snapshot_falls_back_to_terms(semantic_finder: list[str]) -> None:
    import datetime

    path = DATA / "title_embeddings.parquet"
    stale = pl.read_parquet(path).with_columns(snapshot=pl.lit(datetime.date(2000, 1, 1)))
    stale.write_parquet(path)
    app = search_finder(open_page("encuentra"), "visión por computadora con redes neuronales")
    assert not app.exception, app.exception
    assert any("está actualizando sus datos" in i.value for i in app.info)
    assert "Laboratorios afines" in [s.value for s in app.subheader]
    assert semantic_finder == []


@pytest.mark.usefixtures("tables")
def test_a_broken_index_falls_back_to_terms(semantic_finder: list[str]) -> None:

    path = DATA / "title_embeddings.parquet"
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
    # With its accent, as the visitor wrote it.
    assert notices
    assert "«odontología»" in notices[0]


@pytest.mark.usefixtures("tables")
def test_finder_lists_up_to_five_related_works(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from cic_dashboard.search import recommend

    # What recommend() hands the page, to compare it with what is shown.
    advisors: list[pl.DataFrame] = []
    original = recommend.recommend

    def recorded(*args: object, **kwargs: object) -> pl.DataFrame:
        result = original(*args, **kwargs)  # type: ignore[arg-type]
        if kwargs.get("group_by") == "person":
            advisors.append(result)
        return result

    monkeypatch.setattr(recommend, "recommend", recorded)
    app = search_finder(open_page("encuentra"), "robots móviles que aprenden a caminar")
    assert not app.exception, app.exception
    shown = [e for e in app.expander if e.label.startswith("Obras afines")]
    (people,) = advisors
    cards = people.head(len(shown))
    assert shown
    assert len(shown) == min(5, people.height)
    for expander, row in zip(shown, cards.iter_rows(named=True), strict=True):
        # Each card, in order, shows its advisor's related works, best to worst.
        assert expander.label == f"Obras afines ({row['evidence_count']})"
        lines = expander.text[0].value.splitlines()
        assert lines == [f"• {work}" for work in row["related"]]
        assert 1 <= len(lines) <= 5


@pytest.mark.usefixtures("tables", "semantic_finder")
def test_finder_shows_the_works_behind_each_lab(monkeypatch: pytest.MonkeyPatch) -> None:
    from cic_dashboard.search import recommend

    # What recommend() hands the page, to compare it with what is shown.
    found: list[pl.DataFrame] = []
    original = recommend.recommend

    def recorded(*args: object, **kwargs: object) -> pl.DataFrame:
        result = original(*args, **kwargs)  # type: ignore[arg-type]
        if kwargs.get("group_by") == "lab":
            found.append(result)
        return result

    monkeypatch.setattr(recommend, "recommend", recorded)
    app = search_finder(open_page("encuentra"), "robots que clasifican imágenes de hospitales")
    assert not app.exception, app.exception
    (labs,) = found
    rows = labs.head(5).rows(named=True)
    assert rows
    expected = {f"{row['lab']} ({row['evidence_count']})": row["related"] for row in rows}
    # In the order of the results, each lab with its own works.
    shown = [e for e in app.expander if e.label in expected]
    assert [e.label for e in shown] == list(expected)
    for expander in shown:
        assert expander.text[0].value.splitlines() == [
            f"• {work}" for work in expected[expander.label]
        ]


@pytest.mark.usefixtures("tables")
def test_the_term_search_shows_no_works_by_lab() -> None:
    app = search_finder(open_page("encuentra"), "deep learning")
    assert not app.exception, app.exception
    assert "Obras de cada laboratorio" not in [s.value for s in app.subheader]
    # Nor the list without its heading. "Robótica y Mecatrónica (3)" is how a lab's would read.
    labs = store.load("lab_stats")["lab"].to_list()
    assert not [e.label for e in app.expander if e.label.startswith(tuple(f"{x} (" for x in labs))]


@pytest.fixture
def neighbor_chat(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A fake chat that proposes one area with works in the fake catalog and one without."""
    from cic_dashboard.llm.dashscope import DashScopeClient

    asked: list[str] = []

    def chat_json(instructions: str, prompt: str) -> dict:
        asked.append(prompt)
        return {
            "sugerencias": [
                {"tema": "Redes neuronales", "busqueda": "deep learning y redes neuronales"},
                {"tema": "Sin trabajos", "busqueda": "prótesis para odontología pediátrica"},
            ]
        }

    monkeypatch.setattr(DashScopeClient, "chat_json", staticmethod(chat_json))
    return asked


@pytest.mark.usefixtures("tables")
def test_neighbor_areas_are_opt_in_and_launch_a_search(
    semantic_finder: list[str], neighbor_chat: list[str]
) -> None:
    import streamlit as st

    st.cache_data.clear()
    app = search_finder(open_page("encuentra"), "redes neuronales para odontología")
    assert not app.exception, app.exception
    # The chat is not called until the visitor asks.
    assert neighbor_chat == []
    ask = next(b for b in app.button if "Sugerir áreas cercanas" in b.label)
    ask.click().run()
    assert len(neighbor_chat) == 1
    assert "odontología" in neighbor_chat[0]
    # Only the suggestion with works in the catalog is offered.
    offered = [b for b in app.button if str(b.key).startswith("neighbor-")]
    assert [b.label for b in offered] == ["Redes neuronales"]
    sent = len(semantic_finder)
    offered[0].click().run()
    assert not app.exception, app.exception
    # The idea box shows the suggestion: it is a new box with that text.
    assert app.text_area[0].value == "deep learning y redes neuronales"
    # And the new search is the suggestion's, not the previous idea.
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
    from cic_dashboard.search.limits import LimitReason, SearchLimiter

    app = search_finder(open_page("encuentra"), "redes neuronales para odontología")
    # The search went through; by the time it asks for suggestions, the site hit its limit.
    with monkeypatch.context() as limited:
        limited.setattr(SearchLimiter, "allow", lambda self, client: LimitReason.HOUR)
        next(b for b in app.button if "Sugerir áreas cercanas" in b.label).click().run()
    assert not app.exception, app.exception
    assert neighbor_chat == []
    assert any("límite de búsquedas por hora" in i.value for i in app.info)
    # The limit is not stored as the answer: after the hour, the visitor can retry.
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

    from cic_dashboard.llm.dashscope import ChatError, DashScopeClient

    st.cache_data.clear()
    app = search_finder(open_page("encuentra"), "redes neuronales para odontología")
    working = vars(DashScopeClient)["chat_json"]

    def down(instructions: str, prompt: str) -> dict:
        raise ChatError("sin red")

    monkeypatch.setattr(DashScopeClient, "chat_json", staticmethod(down))
    with caplog.at_level(logging.INFO, logger="cic"):
        next(b for b in app.button if "Sugerir áreas cercanas" in b.label).click().run()
    assert not app.exception, app.exception
    assert any("No pudimos completar esta ayuda" in i.value for i in app.info)
    assert "nearby areas: chat failure" in caplog.messages
    monkeypatch.setattr(DashScopeClient, "chat_json", working)
    next(b for b in app.button if b.label == "Reintentar").click().run()
    assert [b.label for b in app.button if str(b.key).startswith("neighbor-")]


@pytest.fixture
def summary_chat(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A fake chat that summarizes and picks the first work on the list it gets."""
    from cic_dashboard.llm.dashscope import DashScopeClient

    asked: list[str] = []

    def chat_json(instructions: str, prompt: str) -> dict:
        asked.append(prompt)
        return {"resumen": "Trabaja temas cercanos a tu idea [1].", "obra": 1}

    monkeypatch.setattr(DashScopeClient, "chat_json", staticmethod(chat_json))
    return asked


def open_first_profile(app: AppTest, *, fit: bool = True) -> AppTest:
    """Opens the first profile; with `fit`, also the AI summary's expander.

    AppTest cannot open an expander: it is marked open in the session, by its key.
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
    # The selected work and the cited list use the same numbers the chat received.
    ((prompt),) = summary_chat
    first = next(line for line in prompt.splitlines() if line.startswith("[1] "))
    assert first in shown
    cited = next(text for text in shown if text.startswith("[1] ") and "\n" in text)
    assert all(line in prompt for line in cited.splitlines())
    assert any("generado por IA" in c.value for c in app.caption)
    # Opening it again does not call the chat again: the session prevents it, not the cache.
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

    from cic_dashboard.llm.dashscope import ChatError, DashScopeClient

    st.cache_data.clear()
    app = search_finder(open_page("encuentra"), "robots móviles que aprenden a caminar")
    working = vars(DashScopeClient)["chat_json"]

    def down(instructions: str, prompt: str) -> dict:
        raise ChatError("sin red")

    monkeypatch.setattr(DashScopeClient, "chat_json", staticmethod(down))
    with caplog.at_level(logging.INFO, logger="cic"):
        open_first_profile(app)
    assert any("No pudimos completar esta ayuda" in c.value for c in app.caption)
    assert "AI summary: chat failure" in caplog.messages
    monkeypatch.setattr(DashScopeClient, "chat_json", working)
    next(b for b in app.button if b.label == "Reintentar el resumen").click().run()
    assert not app.exception, app.exception
    # In the browser the dialog stays open; AppTest reruns the whole page and closes it.
    open_first_profile(app)
    assert len(summary_chat) == 1
    assert "Trabaja temas cercanos a tu idea [1]." in [t.value for t in app.text]


def touch_index() -> None:
    """Simulates a rebuilt index: same path, another modification time."""
    import os

    path = DATA / "title_embeddings.parquet"
    later = path.stat().st_mtime_ns + 1_000_000_000
    os.utime(path, ns=(later, later))


@pytest.mark.usefixtures("tables")
def test_a_new_index_asks_the_ai_helpers_again(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import streamlit as st

    from cic_dashboard.llm.dashscope import DashScopeClient

    asked: list[str] = []

    def chat_json(instructions: str, prompt: str) -> dict[str, object]:
        asked.append(prompt)
        if "Persona:" in prompt:
            return {"resumen": "Trabaja temas cercanos [1].", "obra": 1}
        busqueda = "deep learning y redes neuronales"
        return {"sugerencias": [{"tema": "Redes neuronales", "busqueda": busqueda}]}

    monkeypatch.setattr(DashScopeClient, "chat_json", staticmethod(chat_json))
    st.cache_data.clear()
    app = search_finder(open_page("encuentra"), "redes neuronales para odontología")
    next(b for b in app.button if "Sugerir áreas cercanas" in b.label).click().run()
    open_first_profile(app)
    assert len(asked) == 2
    # With another index, what the session stored no longer counts: suggestions and the
    # summary are asked again (without the cache, which keeps each idea's answer).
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
    # The expander is there, closed, and unopened it neither calls the chat nor uses quota.
    assert any("Por qué podría encajar" in e.label for e in app.expander)
    assert summary_chat == []
    assert "Trabaja temas cercanos a tu idea [1]." not in [t.value for t in app.text]


@pytest.mark.usefixtures("tables")
def test_an_example_fills_the_idea_box() -> None:
    app = open_page("encuentra")
    app.text_area[0].set_value("algo que escribí").run()
    app.pills(key="example").set_value("Robots").run()
    assert not app.exception, app.exception
    # A new box with the example's text: the browser does show it.
    assert app.text_area[0].value == "robots móviles, control y navegación autónoma"
    # Picking it is the request: the example is searched without pressing Buscar.
    assert app.session_state["results"].query == "robots móviles, control y navegación autónoma"


@pytest.mark.usefixtures("tables")
def test_a_sent_idea_is_not_replaced_by_a_pending_example() -> None:
    app = open_page("encuentra")
    # Both arrive in the same run: what the visitor sent wins, for good.
    app.session_state["pending_search"] = "robots móviles"
    app = search_finder(app, "visión por computadora")
    assert app.session_state["results"].query == "visión por computadora"
    app.run()
    assert not app.exception, app.exception
    assert app.session_state["results"].query == "visión por computadora"


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("example", [None, "Robots"])
def test_the_idea_box_keeps_the_last_search_after_leaving_the_page(example: str | None) -> None:
    # Streamlit forgets a widget's state when its page is not shown. The box came back with
    # the last example (or empty) while the results were for what the visitor typed, and
    # Buscar then searched that, or with an empty box hid the results.
    app = open_page("encuentra")
    if example:
        app.pills(key="example").set_value(example).run()
    search_finder(app, "redes neuronales")
    app.switch_page("ui/pages/labs.py").run()
    app.switch_page("ui/pages/finder.py").run()
    assert not app.exception, app.exception
    assert app.text_area[0].value == "redes neuronales"
    assert "Laboratorios afines" in [s.value for s in app.subheader]
    # Searching again from here searches the same idea, not an old one. The first results are
    # still in the session, so check that this click made new ones and that they show.
    before = app.session_state["results"]
    next(b for b in app.form_submit_button if b.label == "Buscar afinidades").click().run()
    assert app.session_state["results"] is not before
    assert app.session_state["results"].query == "redes neuronales"
    assert "Laboratorios afines" in [s.value for s in app.subheader]


@pytest.mark.usefixtures("tables")
def test_ai_helpers_do_not_take_search_slots(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import streamlit as st

    from cic_dashboard.llm.dashscope import DashScopeClient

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

        # Semaphore defines __enter__ = acquire: it must be rebound to the new one.
        __enter__ = acquire

    monkeypatch.setattr(DashScopeClient, "chat_json", staticmethod(chat_json))
    # The semaphore is created again, already counting, on the next search.
    st.cache_resource.clear()
    st.cache_data.clear()
    monkeypatch.setattr(threading, "BoundedSemaphore", CountingSlots)
    app = search_finder(open_page("encuentra"), "redes neuronales para odontología")
    assert taken == ["turno"]
    # Asking for nearby areas and opening a profile call the chat without taking search turns.
    next(b for b in app.button if "Sugerir áreas cercanas" in b.label).click().run()
    open_first_profile(app)
    assert len(asked) == 2
    assert taken == ["turno"]


@pytest.fixture
def hidden_table(tables: dict[str, pl.DataFrame]) -> Iterator[Callable[[str], None]]:
    """Moves snapshot tables out of the fake data/ for one test, then puts them back."""

    moved: list[Path] = []

    def hide(name: str) -> None:
        path = DATA / f"{name}.parquet"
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

    path = DATA / "person_pairs.parquet"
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
    from cic_dashboard.search.limits import SearchLimiter

    charged: list[str] = []
    monkeypatch.setattr(SearchLimiter, "allow", lambda self, client: charged.append(client))
    path = DATA / "title_embeddings.parquet"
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

    from cic_dashboard.search import recommend

    def broken(*args: object, **kwargs: object) -> None:
        raise ValueError("a bug in grouping")

    st.cache_data.clear()
    monkeypatch.setattr(recommend, "recommend", broken)
    with caplog.at_level(logging.INFO, logger="cic"):
        app = search_finder(open_page("encuentra"), "visión por computadora")
    # The visitor still gets the term search...
    assert not app.exception, app.exception
    assert any("No se pudo completar la búsqueda semántica" in w.value for w in app.warning)
    # ...and the log keeps the traceback and the real reason.
    failure = next(r for r in caplog.records if r.getMessage() == "semantic search failed")
    assert failure.exc_info is not None
    assert any(m.startswith("search: by terms: internal error") for m in caplog.messages)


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


# --- Pregúntale al CIC (/pregunta) ------------------------------------------------------------


def chat_answer(*paragraphs: str) -> Turn:
    return Turn(
        Outcome.ANSWERED,
        paragraphs=tuple(Paragraph(text, (1,)) for text in paragraphs),
        sources=(Source(1, "Persona 1", "Persona 1"), Source(2, "Robótica (y más)")),
        notes=("Una nota sobre el ranking.",),
    )


@dataclass
class ChatTurns:
    """What the page asked ChatService.turn, and the turns it will get back, in order."""

    # (session, visitor, history, message, number)
    calls: list[tuple[str, str, list[dict[str, str]], str, int | None]] = field(
        default_factory=list
    )
    answers: list[Turn] = field(default_factory=list)
    tabs: list[str | None] = field(default_factory=list)
    emit_stages: list[str] = field(default_factory=list)
    received_on_stage: list[bool] = field(default_factory=list)


@pytest.fixture
def chat_turns(monkeypatch: pytest.MonkeyPatch) -> ChatTurns:
    """The chat page with a key, and ChatService.turn replaced by a recorder."""
    recorder = ChatTurns()

    def turn(
        self: ChatService,
        session: str,
        visitor: str,
        history: Any,
        message: str,
        *,
        number: int | None = None,
        tab: str | None = None,
        on_stage: Callable[[str], None] | None = None,
    ) -> Turn:
        recorder.tabs.append(tab)
        recorder.calls.append((session, visitor, list(history), message, number))
        recorder.received_on_stage.append(on_stage is not None)
        if on_stage is not None:
            for label in recorder.emit_stages:
                on_stage(label)
        if recorder.answers:
            return recorder.answers.pop(0)
        return chat_answer(f"Respuesta a {message}")

    monkeypatch.setenv("DASHSCOPE_API_KEY", "llave-de-prueba")
    monkeypatch.setattr(ChatService, "turn", turn)
    return recorder


def ask_chat(app: AppTest, question: str) -> AppTest:
    app.chat_input[0].set_value(question).run()
    return app


def markdown_text(app: AppTest) -> str:
    return "\n".join(m.value for m in app.markdown)


@pytest.mark.usefixtures("tables")
def test_the_chat_is_offered_on_home_and_the_finder() -> None:
    home = open_page("inicio")
    assert "Pregúntale al CIC" in [button.label for button in home.button]
    finder = open_page("encuentra")
    assert "pregunta" in [link.proto.page for link in finder.get("page_link")]


@pytest.mark.usefixtures("tables")
def test_the_chat_page_offers_examples_and_the_notice() -> None:
    app = open_page("pregunta")
    assert not app.exception, app.exception
    assert "Alibaba Cloud" in " ".join(c.value for c in app.caption)
    assert sum(1 for b in app.button if str(b.key).startswith("example-")) == 4


@pytest.mark.usefixtures("tables")
def test_the_chat_answers_with_escaped_text_and_linked_sources(
    chat_turns: ChatTurns,
) -> None:
    chat_turns.answers.append(
        chat_answer("*Persona 1* [dirigió](https://ejemplo.com) 3 tesis [1].")
    )
    app = ask_chat(open_page("pregunta"), "¿Quién dirige tesis de robots?")
    assert not app.exception, app.exception
    (session, visitor, history, message, _) = chat_turns.calls[0]
    assert message == "¿Quién dirige tesis de robots?"
    assert history == []
    assert visitor  # the IP key; AppTest has none, so client_key's fallback
    text = markdown_text(app)
    # The model's Markdown is shown as text: no emphasis, no link.
    assert "\\*Persona 1\\* \\[dirigió\\]\\(https://ejemplo\\.com\\)" in text
    # A paragraph that already cites [1] inline gets no second marker.
    assert text.count("\\[1\\]") == 1
    captions = " ".join(c.value for c in app.caption)
    assert "[Persona 1](<perfil?persona=Persona%201>)" in captions
    assert "Robótica \\(y más\\)" in captions
    assert "Una nota sobre el ranking." in captions
    # The visitor's own words are plain text, never Markdown.
    assert "¿Quién dirige tesis de robots?" in [t.value for t in app.text]


@pytest.mark.usefixtures("tables")
def test_each_paragraph_ends_with_the_rows_it_cites(chat_turns: ChatTurns) -> None:
    chat_turns.answers.append(chat_answer("Persona 1 dirigió 3 tesis."))
    app = ask_chat(open_page("pregunta"), "¿Quién dirige tesis?")
    assert not app.exception, app.exception
    assert "Persona 1 dirigió 3 tesis\\. \\[1\\]" in markdown_text(app)


@pytest.mark.usefixtures("tables")
def test_the_next_question_carries_the_conversation(chat_turns: ChatTurns) -> None:
    app = ask_chat(open_page("pregunta"), "primera")
    app = ask_chat(app, "segunda")
    assert not app.exception, app.exception
    first, second = chat_turns.calls
    assert first[0] == second[0]  # one conversation id
    assert second[2] == [
        {"role": "user", "content": "primera"},
        {"role": "assistant", "content": "Respuesta a primera"},
    ]
    # A new conversation gets a new id and no history.
    next(b for b in app.button if b.label == "Nueva conversación").click().run()
    app = ask_chat(app, "tercera")
    assert chat_turns.calls[2][0] != first[0]
    assert chat_turns.calls[2][2] == []
    # The tab's limit counts across its conversations; another tab has its own.
    ask_chat(open_page("pregunta"), "otra pestaña")
    *same_tab, other_tab = chat_turns.tabs
    assert len(set(same_tab)) == 1
    assert other_tab not in {None, *same_tab}


@pytest.mark.usefixtures("tables")
def test_an_example_question_is_asked(chat_turns: ChatTurns) -> None:
    app = open_page("pregunta")
    next(b for b in app.button if b.key == "example-1").click().run()
    assert not app.exception, app.exception
    assert chat_turns.calls[0][3] == "¿Qué laboratorios tienen trabajos sobre salud?"


@pytest.mark.usefixtures("tables")
def test_a_report_keeps_the_question_and_the_answer_as_shown(chat_turns: ChatTurns) -> None:
    app = ask_chat(open_page("pregunta"), "¿Quién trabaja en robots?")
    session = chat_turns.calls[0][0]
    next(b for b in app.button if str(b.key) == f"report-{session}-1").click().run()
    assert not app.exception, app.exception
    with sqlite3.connect(chat_db_path()) as db:
        rows = db.execute(
            "SELECT question, answer FROM reports WHERE session = ?", (session,)
        ).fetchall()
    # With the citations and sources the page added: the reviewer sees what the visitor saw.
    shown = (
        "Respuesta a ¿Quién trabaja en robots? [1]\n\n"
        "Fuentes: [1] Persona 1 · [2] Robótica (y más)\n\n"
        "Una nota sobre el ranking."
    )
    assert rows == [("¿Quién trabaja en robots?", shown)]
    assert not any(str(b.key).startswith("report-") for b in app.button)


@pytest.mark.usefixtures("tables")
def test_fixed_texts_are_rated_but_not_reported(chat_turns: ChatTurns) -> None:

    chat_turns.answers.extend(
        [
            Turn(Outcome.BLOCKED, fixed=responses.TASK, reason="task"),
            Turn(Outcome.LIMITED, fixed=responses.BUSY, reason=ChatLimit.BUSY),
        ]
    )
    app = ask_chat(open_page("pregunta"), "hazme la tarea")
    app = ask_chat(app, "otra")
    assert not app.exception, app.exception
    assert responses.TASK in markdown_text(app)
    assert responses.BUSY in markdown_text(app)
    assert not any(str(b.key).startswith("report-") for b in app.button)
    # Only the blocked answer is rated; a limit is not an answer.
    session = chat_turns.calls[0][0]
    rated = {str(w.key) for w in app.get("feedback")}
    assert rated == {f"rate-{session}-1"}


@pytest.mark.usefixtures("tables")
def test_without_a_key_the_chat_says_it_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    app = ask_chat(open_page("pregunta"), "¿Quién trabaja en robots?")
    assert not app.exception, app.exception
    assert responses.UNAVAILABLE in markdown_text(app)
    # No telemetry row was written, so there is nothing a rating could land on.
    assert not app.get("feedback")


@pytest.mark.usefixtures("tables")
def test_the_chat_searches_through_the_finder_limits(
    semantic_finder: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """search_works runs the finder's own search: paid, cached and counted the same way."""
    import streamlit as st

    from cic_dashboard.chat.limits import ChatLimiter
    from cic_dashboard.llm.dashscope import DashScopeClient, ToolCall, ToolStep
    from cic_dashboard.llm.prices import Usage
    from cic_dashboard.search.limits import SearchLimiter
    from cic_dashboard.ui.search import search_limiter
    from tests.test_chat_policy import decision

    idea = "visión por computadora con redes neuronales"
    step = ToolStep(
        calls=(ToolCall("c0", "search_works", {"query": idea}),),
        text="",
        usage=Usage("qwen3.7-flash", 400, 30),
    )
    monkeypatch.setattr(DashScopeClient, "decide", lambda self, state, questions: decision())
    monkeypatch.setattr(DashScopeClient, "chat_tools", lambda self, *args, **kwargs: step)
    monkeypatch.setattr(
        DashScopeClient,
        "chat_structured",
        lambda self, *args, **options: (
            {"sin_resultados": True, "intro": "", "seleccion": []},
            Usage("qwen3.8-flash", 1500, 10),
        ),
    )
    charged: list[tuple[SearchLimiter, str]] = []
    monkeypatch.setattr(SearchLimiter, "allow", lambda self, client: charged.append((self, client)))
    chat_visitors: list[str] = []
    allow_chat = ChatLimiter.allow

    def counted(self: ChatLimiter, visitor: str, **kwargs: Any) -> Any:
        chat_visitors.append(visitor)
        return allow_chat(self, visitor, **kwargs)

    monkeypatch.setattr(ChatLimiter, "allow", counted)
    # Cache miss billed both embedding (15 tokens) and rerank tokens into telemetry; a second
    # identical search hits @st.cache_data and records zero search tokens.
    from cic_dashboard.llm import dashscope, prices

    reported: list[Usage] = []
    real_report = prices.report_usage

    def capture_usage(usage: Usage | None) -> None:
        if usage is not None:
            reported.append(usage)
        real_report(usage)

    monkeypatch.setattr(prices, "report_usage", capture_usage)
    st.cache_data.clear()
    app = ask_chat(open_page("pregunta"), "¿Quién trabaja en visión por computadora?")
    assert not app.exception, app.exception
    assert responses.NOTHING_RELEVANT in markdown_text(app)
    assert any(call == f"embedding: {idea}" for call in semantic_finder)
    # One charge, on the finder's own limiter, under the key the chat's limiter counted.
    [(counter, client)] = charged
    assert counter is search_limiter()
    assert chat_visitors == [client]
    embed_usages = [u for u in reported if u.model == dashscope.MODEL]
    rerank_usages = [u for u in reported if u.model == dashscope.RERANK_MODEL]
    assert embed_usages == [Usage(dashscope.MODEL, 15)]
    assert len(rerank_usages) == 1
    assert rerank_usages[0].input_tokens > 0
    first_row = Telemetry(chat_db_path()).turns_since(0)[-1]

    reported.clear()
    app = ask_chat(app, "¿Quién trabaja en visión por computadora?")
    assert not app.exception, app.exception
    assert reported == []
    second_row = Telemetry(chat_db_path()).turns_since(0)[-1]
    assert first_row["input_tokens"] - second_row["input_tokens"] == (
        embed_usages[0].input_tokens + rerank_usages[0].input_tokens
    )
    assert first_row["cost_usd"] - second_row["cost_usd"] == pytest.approx(
        prices.cost(embed_usages[0]) + prices.cost(rerank_usages[0])
    )


@pytest.mark.usefixtures("tables")
def test_chat_page_updates_status_widget_with_turn_stages(
    chat_turns: ChatTurns, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

    import streamlit as st

    opened: list[tuple[str, str]] = []
    updates: list[dict[str, Any]] = []

    class FakeStatus:
        def update(self, **kwargs: Any) -> None:
            updates.append(kwargs)

    @contextmanager
    def fake_status(label: str, *, state: str = "running", **_kwargs: Any) -> Iterator[FakeStatus]:
        opened.append((label, state))
        yield FakeStatus()

    monkeypatch.setattr(st, "status", fake_status)
    chat_turns.emit_stages = [str(Stage.CHECKING), str(Stage.TOOLS), str(Stage.ANSWERING)]
    app = ask_chat(open_page("pregunta"), "¿Quién trabaja en robots?")
    assert not app.exception, app.exception
    assert chat_turns.received_on_stage == [True]
    assert opened == [(str(Stage.CHECKING), "running")]
    assert updates == [
        {"label": str(Stage.CHECKING)},
        {"label": str(Stage.TOOLS)},
        {"label": str(Stage.ANSWERING)},
        {"label": "Listo", "state": "complete", "expanded": False},
    ]


@pytest.mark.usefixtures("tables")
def test_a_thumbs_down_is_recorded_on_its_turn(chat_turns: ChatTurns) -> None:
    app = ask_chat(open_page("pregunta"), "¿Quién trabaja en robots?")
    session = chat_turns.calls[0][0]
    # The real turn records its row; the recorder does not, so it is written here.
    Telemetry(chat_db_path()).record(TurnRecord(session, 1, Outcome.ANSWERED))
    thumbs = next(w for w in app.get("feedback") if w.key == f"rate-{session}-1")
    assert isinstance(thumbs, Feedback)
    thumbs.set_value(0).run()
    assert not app.exception, app.exception
    with sqlite3.connect(chat_db_path()) as db:
        found = db.execute("SELECT feedback FROM turns WHERE session = ?", (session,)).fetchall()
    assert found == [(0,)]
    # Clicking it again clears the widget, and the stored rating with it.
    thumbs = next(w for w in app.get("feedback") if w.key == f"rate-{session}-1")
    assert isinstance(thumbs, Feedback)
    thumbs.set_value(None).run()
    assert not app.exception, app.exception
    with sqlite3.connect(chat_db_path()) as db:
        found = db.execute("SELECT feedback FROM turns WHERE session = ?", (session,)).fetchall()
    assert found == [(None,)]


@pytest.mark.usefixtures("tables")
def test_exchanges_with_a_fixed_text_never_reach_the_models(chat_turns: ChatTurns) -> None:
    # The fixed text as the model's answer gets copied; the question alone looks pending and
    # is answered again inside every later answer. Neither reaches the models.
    chat_turns.answers.append(Turn(Outcome.UNRELIABLE, fixed=responses.UNRELIABLE))
    app = ask_chat(open_page("pregunta"), "¿Cómo elijo a quien me asesore?")
    app = ask_chat(app, "¿Quién trabaja en robots?")
    app = ask_chat(app, "¿Y en visión?")
    assert not app.exception, app.exception
    assert chat_turns.calls[1][2] == []
    assert chat_turns.calls[2][2] == [
        {"role": "user", "content": "¿Quién trabaja en robots?"},
        {"role": "assistant", "content": "Respuesta a ¿Quién trabaja en robots?"},
    ]
    # ...but they still count: the third question is turn 3, in telemetry and for the limit.
    assert [call[4] for call in chat_turns.calls] == [1, 2, 3]


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("written", ["[1, 2]", "[1,2]", "[1] [2]", "[ 1 ] [2 ]", "[ 1, 2 ]"])
def test_grouped_citations_are_not_repeated(chat_turns: ChatTurns, written: str) -> None:
    chat_turns.answers.append(
        Turn(
            Outcome.ANSWERED,
            paragraphs=(
                Paragraph(f"Persona 1 y Persona 2 publican sobre robots {written}.", (1, 2)),
            ),
            sources=(Source(1, "Persona 1"), Source(2, "Persona 2")),
        )
    )
    app = ask_chat(open_page("pregunta"), "¿Quién publica sobre robots?")
    assert not app.exception, app.exception
    # Nothing appended: the paragraph is exactly what the model wrote.
    body = f"Persona 1 y Persona 2 publican sobre robots {written}."
    assert md_escape(body) in [m.value for m in app.markdown]


@pytest.mark.usefixtures("tables")
def test_a_note_before_the_answer_is_drawn_first_and_reported(chat_turns: ChatTurns) -> None:
    from dataclasses import replace

    chat_turns.answers.append(replace(chat_answer("Persona 1 trabaja en IA."), preface="Nota."))
    app = ask_chat(open_page("pregunta"), "¿Qué profesoras trabajan en IA?")
    assert not app.exception, app.exception
    shown = [m.value for m in app.markdown]
    assert shown.index("Nota.") < shown.index(md_escape("Persona 1 trabaja en IA. [1]"))
    session = chat_turns.calls[0][0]
    next(b for b in app.button if str(b.key) == f"report-{session}-1").click().run()
    with sqlite3.connect(chat_db_path()) as db:
        (answer,) = db.execute(
            "SELECT answer FROM reports WHERE session = ?", (session,)
        ).fetchone()
    assert answer.startswith("Nota.\n\nPersona 1 trabaja en IA. [1]")


@pytest.mark.usefixtures("tables")
def test_a_note_before_a_fixed_text_is_drawn_first(chat_turns: ChatTurns) -> None:
    no_results = Turn(Outcome.NO_RESULTS, fixed=responses.NO_RESULTS, preface=responses.BY_SEX)
    chat_turns.answers.append(no_results)
    app = ask_chat(open_page("pregunta"), "¿Qué investigadoras trabajan en robots?")
    assert not app.exception, app.exception
    shown = [m.value for m in app.markdown]
    assert shown.index(responses.BY_SEX) < shown.index(responses.NO_RESULTS)


@pytest.mark.usefixtures("tables")
def test_a_follow_up_sees_a_question_by_sex_as_the_models_answered_it(
    chat_turns: ChatTurns,
) -> None:
    from dataclasses import replace

    by_sex = replace(chat_answer("Persona 1 trabaja en IA."), preface=responses.BY_SEX)
    chat_turns.answers += [by_sex, chat_answer("Persona 1 publica.")]
    app = ask_chat(open_page("pregunta"), "¿Qué profesoras trabajan en IA?")
    ask_chat(app, "¿Y cuál publica más?")
    assert not app.exception, app.exception
    history = chat_turns.calls[1][2]
    assert history[0] == {"role": "user", "content": "¿Qué personas docentes trabajan en IA?"}


@pytest.mark.usefixtures("tables")
def test_a_source_links_its_doi_and_nothing_else(chat_turns: ChatTurns) -> None:
    chat_turns.answers.append(
        Turn(
            Outcome.ANSWERED,
            paragraphs=(Paragraph("Persona 1 publicó DialogueGCN.", (1, 2)),),
            sources=(
                Source(1, "DialogueGCN", None, "https://doi.org/10.18653/v1/d19-1015"),
                # Only https://doi.org/ is linked (doi_link): any other address is dropped.
                Source(2, "Otro trabajo", None, "https://ejemplo.com/x"),
            ),
        )
    )
    app = ask_chat(open_page("pregunta"), "¿Qué publicó Persona 1?")
    assert not app.exception, app.exception
    captions = " ".join(c.value for c in app.caption)
    assert "DialogueGCN [DOI](<https://doi.org/10.18653/v1/d19-1015>)" in captions
    assert "ejemplo.com" not in captions


@pytest.mark.usefixtures("tables")
def test_a_fixed_reply_can_be_rated_but_not_reported(chat_turns: ChatTurns) -> None:
    chat_turns.answers.append(
        Turn(Outcome.REPLIED, fixed=responses.CHOOSING_ADVISOR, reason="choosing_advisor")
    )
    app = ask_chat(open_page("pregunta"), "¿Cómo elijo asesor?")
    assert not app.exception, app.exception
    session = chat_turns.calls[0][0]
    assert not [b for b in app.button if str(b.key) == f"report-{session}-1"]


@pytest.mark.usefixtures("tables")
def test_chat_offers_new_conversation_at_top_and_bottom(chat_turns: ChatTurns) -> None:
    app = ask_chat(open_page("pregunta"), "primera")
    assert not app.exception, app.exception
    assert "Respuesta a primera" in markdown_text(app)
    keys = {str(b.key) for b in app.button}
    assert {"new-chat-top", "new-chat-bottom"} <= keys
    next(b for b in app.button if str(b.key) == "new-chat-top").click().run()
    assert not app.exception, app.exception
    assert not [b for b in app.button if str(b.key).startswith("new-chat-")]
    # The conversation is gone, not only its buttons: the page offers the examples again.
    assert "Respuesta a primera" not in markdown_text(app)
    assert not app.chat_message
    assert [b for b in app.button if str(b.key).startswith("example-")]


@pytest.mark.usefixtures("tables")
def test_topics_quick_trend_button_loads_term() -> None:
    app = open_page("temas")
    trend_buttons = [b for b in app.button if str(b.key).startswith("trend-term-")]
    assert trend_buttons
    picked = trend_buttons[0].label
    # A chosen idea is deselected: the box no longer holds its terms.
    app.button_group(key="suggestion").set_value("Lenguaje").run()
    next(b for b in app.button if str(b.key) == "trend-term-0").click().run()
    assert not app.exception, app.exception
    assert app.text_input(key="terms").value == picked
    assert not app.button_group(key="suggestion").value


@pytest.mark.usefixtures("tables")
@pytest.mark.parametrize("source", ["Proyecto", "Tesis"])
def test_topics_quick_trend_buttons_have_a_curve_in_the_picked_sources(source: str) -> None:
    app = open_page("temas")
    app.multiselect[0].set_value([source]).run()
    assert not app.exception, app.exception
    offered = {b.label for b in app.button if str(b.key).startswith("trend-term-")}
    dated = store.load("term_year").filter(pl.col("source") == source).drop_nulls("year")
    # Theses have no year, so no term has a curve with that source alone.
    assert offered <= set(dated["term"])
    if source == "Tesis":
        assert not offered


@pytest.mark.usefixtures("tables")
def test_finder_can_show_more_advisors_and_resets_on_new_search() -> None:
    _, _, people = analytics.match("deep learning")
    assert people.height > 5, "the fake catalog must match more than 5 advisors for deep learning"
    app = search_finder(open_page("encuentra"), "deep learning")
    assert not app.exception, app.exception
    cards_before = [b for b in app.button if str(b.key).startswith("open-")]
    assert len(cards_before) == 5
    more = next(b for b in app.button if str(b.key) == "show-more-advisors")
    more.click().run()
    assert not app.exception, app.exception
    cards_after = [b for b in app.button if str(b.key).startswith("open-")]
    assert len(cards_after) == min(10, people.height)
    # A new search resets the visible advisor count back to 5.
    app = search_finder(app, "deep learning")
    assert len([b for b in app.button if str(b.key).startswith("open-")]) == 5


@pytest.mark.usefixtures("tables")
def test_semantic_search_can_show_more_advisors(semantic_finder: list[str]) -> None:
    app = search_finder(open_page("encuentra"), "visión por computadora con redes neuronales")
    assert not app.exception, app.exception
    first = [str(b.key) for b in app.button if str(b.key).startswith("open-")]
    assert len(first) == 5
    sent = list(semantic_finder)
    next(b for b in app.button if str(b.key) == "show-more-advisors").click().run()
    assert not app.exception, app.exception
    shown = [str(b.key) for b in app.button if str(b.key).startswith("open-")]
    # The first five stay where they were, and showing the rest pays for no search.
    assert shown[:5] == first
    assert 5 < len(shown) <= 10
    assert semantic_finder == sent


@pytest.mark.usefixtures("tables")
def test_profile_names_each_section_of_a_joined_tab() -> None:
    body = markdown_text(open_page("perfil", persona="Persona 1")).splitlines()
    for section in (
        "Su lugar en el CIC",
        "Producción por año",
        "Dónde publica",
        "Proyectos",
        "Temas y colaboración",
    ):
        assert f"#### {section}" in body


@pytest.mark.usefixtures("tables")
def test_about_clarifies_literal_vs_semantic_search() -> None:
    app = open_page("acerca")
    body = " ".join(m.value for m in app.markdown)
    assert "En **Temas**" in body
    assert "**Encuentra tu lab**" in body


@pytest.mark.usefixtures("tables")
def test_tied_trend_terms_keep_their_order() -> None:
    # With no years to compare against, many terms change by the same amount.
    rising = analytics.rising_terms(4, 1)
    assert rising["change"].n_unique() < rising.height, "the fake catalog must have ties"
    assert rising.equals(rising.sort("change", "term"))


@pytest.mark.usefixtures("after_new_year")
def test_the_new_year_moves_no_window_past_the_catalog() -> None:
    assert analytics.rising_terms(4, 1).equals(analytics.rising_terms(4, 1, year=YEAR - 1))

    topics = open_page("temas")
    assert not topics.exception, topics.exception
    assert any(
        f"**{YEAR - 4}–{YEAR - 1}**" in m.value and f"**{YEAR - 8}–{YEAR - 5}**" in m.value
        for m in topics.markdown
    )

    production = open_page("produccion")
    assert not production.exception, production.exception
    years = production.slider[0]
    assert (years.max, years.value[1]) == (YEAR, YEAR)
    race = next(spec for spec in chart_specs(production) if spec.get("frames"))
    assert race["frames"][-1]["name"] == str(YEAR)

    # Inicio leaves out the year the catalog was read in: its data is partial.
    home = open_page("inicio")
    assert not home.exception, home.exception
    card = next(m for m in home.metric if m.label == "Artículos y congresos")
    assert f"–{YEAR - 1})" in card.help
    assert f"No se incluye {YEAR} " in card.help
    # "The last 5 years" are five, the snapshot's included.
    recent = store.load("language").filter(
        pl.col("year").is_between(YEAR - 4, YEAR) & pl.col("source").is_in(["Artículo", "Congreso"])
    )
    share = format_.ratio(recent["english"].sum(), recent["titles"].sum())
    assert any(f"El **{share:.0%}** de los artículos" in m.value for m in home.markdown)


@pytest.mark.usefixtures("tables")
def test_a_snapshot_read_in_january_compares_complete_years(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    december = analytics.rising_terms(4, 1)
    monkeypatch.setattr(store, "snapshot_date", lambda: datetime.date(YEAR + 1, 1, 2))
    # The new export's own year, almost empty, stays out; the one that just ended comes in.
    january = analytics.rising_terms(4, 1)
    assert january.equals(analytics.rising_terms(4, 1, year=YEAR))
    assert not january.equals(december)


@pytest.mark.usefixtures("after_new_year")
def test_the_year_of_the_snapshot_stays_partial_after_the_new_year() -> None:
    assert "son parciales" in (charts.sparkline_help(pl.DataFrame({"year": [YEAR]})) or "")
    assert "son parciales" not in (charts.sparkline_help(pl.DataFrame({"year": [YEAR - 1]})) or "")


def test_acquire_slot_times_out_instead_of_hanging() -> None:
    import threading

    from cic_dashboard.llm.dashscope import DashScopeError
    from cic_dashboard.ui.search import acquire_slot

    busy = threading.BoundedSemaphore(1)
    with (
        acquire_slot(busy, timeout=0.05),
        pytest.raises(DashScopeError, match="busy"),
        acquire_slot(busy, timeout=0.01),
    ):
        pass
    # Slot was released cleanly after the context exited.
    with acquire_slot(busy, timeout=0.05):
        pass


def test_busy_closes_spinner_when_slot_acquisition_times_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import contextmanager

    from cic_dashboard.llm.dashscope import DashScopeError
    from cic_dashboard.ui import search as ui_search

    events: list[str] = []

    @contextmanager
    def fake_spinner(_label: str) -> Iterator[None]:
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    @contextmanager
    def timed_out_slot(*_args: object, **_kwargs: object) -> Iterator[None]:
        raise DashScopeError("Semantic search slots are busy")
        yield  # pragma: no cover

    monkeypatch.setattr(ui_search.st, "spinner", fake_spinner)
    monkeypatch.setattr(ui_search, "acquire_slot", timed_out_slot)
    with pytest.raises(DashScopeError, match="busy"), ui_search.StreamlitBackend().busy():
        pass
    assert events == ["enter", "exit"]
