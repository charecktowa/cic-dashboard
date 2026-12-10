"""The catalog tabs of a profile: overview, theses, output per year, projects and topics."""

import plotly.express as px
import polars as pl
import streamlit as st

from cic_dashboard.domain import ROLES
from cic_dashboard.snapshot.analytics import distinctive
from cic_dashboard.snapshot.store import load, load_optional
from cic_dashboard.ui.charts import show, show_terms, year_axis
from cic_dashboard.ui.profile.lines import catalog_lines, project_lines, thesis_lines
from cic_dashboard.ui.theme import (
    BLUE,
    CORAL,
    KIND_COLORS,
    LABELS,
    ORANGE,
    PURPLE,
    ROLE_COLORS,
    TEAL,
)
from cic_dashboard.ui.widgets import year_range

WORK_COLORS = {
    "Artículos": BLUE,
    "Congresos": CORAL,
    "Tesis dirigidas": TEAL,
    "Comités tutoriales": ORANGE,
    "Proyectos": PURPLE,
}
# Projects visible in the "Proyectos" tab; the rest go in an expander.
PROJECTS_SHOWN = 10


def render_overview(person: str, profile: dict) -> None:
    """What their work is about, their theses by level and role, and their CIC publications."""
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**¿A qué dedica su trabajo?**")
        work = pl.DataFrame(
            {
                "what": list(WORK_COLORS),
                "n": [
                    profile["articles"],
                    profile["conferences"],
                    profile["director_1"] + profile["director_2"],
                    profile["committee"],
                    profile["projects"],
                ],
            }
        )
        fig = px.bar(
            work,
            x="n",
            y="what",
            orientation="h",
            color="what",
            color_discrete_map=WORK_COLORS,
            category_orders={"what": list(WORK_COLORS)},
            labels={"n": "Cantidad", "what": ""},
        )
        fig.update_layout(height=300, showlegend=False)
        show(fig)
    with right:
        st.markdown("**Tesis por nivel y rol**")
        mix = load("advisor_roles").filter(pl.col("person") == person)
        if mix.is_empty():
            st.caption("Sin tesis en el catálogo.")
        else:
            # Levels in the same order for everyone, as in Asesores; otherwise the first
            # would be the first row's. The legend goes on top: at the bottom it
            # overlapped the «Nivel» title.
            levels = sorted(load("advisor_roles")["level"].unique())
            fig = px.bar(
                mix,
                x="level",
                y="theses",
                color="role",
                color_discrete_map=ROLE_COLORS,
                category_orders={"role": ROLES, "level": levels},
                labels=LABELS,
            )
            fig.update_layout(
                height=300, legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"}
            )
            show(fig)
    render_catalog_titles(person)


def render_by_year(person: str, per_year: pl.DataFrame) -> None:
    """Articles and conference papers per year, with the year slider."""
    if per_year.is_empty():
        st.caption("Sin artículos ni congresos con año en el catálogo.")
    else:
        first, last = year_range(per_year["year"], key=f"years-{person}")
        scoped = per_year.filter(pl.col("year").is_between(first, last))
        fig = px.bar(
            scoped.sort("year"),
            x="year",
            y="outputs",
            color="kind",
            color_discrete_map=KIND_COLORS,
            category_orders={"kind": list(KIND_COLORS)},
            labels=LABELS,
        )
        fig.update_layout(height=320, legend={"orientation": "h", "y": 1.1})
        year_axis(fig, scoped["year"].unique().sort().to_list())
        show(fig)
    st.caption(
        "Las tesis no tienen año en el catálogo del CIC, así que no pueden ir en esta línea "
        "de tiempo; sus totales están en **Panorama**."
    )


def render_theses(person: str) -> None:
    """The theses they take part in, by role, with their directors and committee."""
    theses = load_optional("thesis_titles")
    if theses is None:
        st.caption("Esta instantánea de datos todavía no incluye los títulos de tesis.")
        return
    by_role = {
        "Como Director 1": theses.filter(pl.col("director_1") == person),
        "Como Director 2": theses.filter(pl.col("director_2") == person),
        "En comité tutorial": theses.filter(pl.col("committee").list.contains(person)),
    }
    shown = {label: rows for label, rows in by_role.items() if not rows.is_empty()}
    if not shown:
        st.caption("Sin tesis en el catálogo del CIC.")
        return
    for i, (label, rows) in enumerate(shown.items()):
        with st.expander(f"{label} ({rows.height})", expanded=i == 0):
            ordered = rows.sort(["level", "title"], descending=[False, False])
            st.markdown("\n".join(thesis_lines(ordered)))
    st.caption(
        "Títulos del sitio del CIC, sin el nombre del alumno. Solo se nombra a quien aparece "
        'en este tablero; "personas más" son quienes también participaron, como '
        "profesores que ya no están en el CIC."
    )


def render_projects(person: str) -> None:
    """A person's research projects, most recent first."""
    projects = load_optional("project_titles")
    if projects is None:
        st.caption("Esta instantánea de datos todavía no incluye los títulos de proyectos.")
        return
    mine = projects.filter(pl.col("person") == person)
    if mine.is_empty():
        st.caption("Sin proyectos registrados en el catálogo del CIC.")
        return
    st.markdown("\n".join(project_lines(mine.head(PROJECTS_SHOWN))))
    if mine.height > PROJECTS_SHOWN:
        with st.expander(f"Ver los {mine.height} proyectos"):
            st.markdown("\n".join(project_lines(mine.slice(PROJECTS_SHOWN))))
    st.caption(
        "Proyectos registrados en el sitio del CIC. Un proyecto registrado en varios años "
        "aparece una vez, con todos sus años."
    )


def render_topics(person: str) -> None:
    """Their distinctive topics and who they share theses with."""
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Temas característicos**")
        counts = load("term_person").filter(pl.col("person") == person).select("term", "titles")
        terms = distinctive(counts, 12).sort("score")
        if terms.is_empty():
            st.caption("Sin títulos suficientes para calcular temas.")
        else:
            show_terms(terms, "titles", height=340)
    with right:
        st.markdown("**Con quién coincide en tesis**")
        pairs = load("person_pairs").filter(pl.col("person") == person).sort("theses")
        if pairs.is_empty():
            st.caption("Sin colaboraciones registradas.")
        else:
            fig = px.bar(
                pairs,
                x="theses",
                y="other",
                orientation="h",
                color_discrete_sequence=[ORANGE],
                labels=LABELS,
            )
            fig.update_layout(height=340)
            show(fig)


def render_catalog_titles(person: str) -> None:
    """The 5 most recent publications in the CIC catalog and, in an expander, up to 30."""
    titles = load_optional("output_titles")
    works = (
        titles.filter(pl.col("person") == person).sort("year", descending=True, nulls_last=True)
        if titles is not None
        else None
    )
    if works is None or works.is_empty():
        return
    st.markdown("**Publicaciones en el catálogo del CIC**")
    st.markdown("\n".join(catalog_lines(works.head(5))))
    if works.height <= 5:
        return
    with st.expander(f"Ver las {works.height} publicaciones del catálogo"):
        st.markdown("\n".join(catalog_lines(works.head(30))))
        if works.height > 30:
            st.caption(f"Se muestran las 30 más recientes de {works.height}.")
