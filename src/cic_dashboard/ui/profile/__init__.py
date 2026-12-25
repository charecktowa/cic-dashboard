"""A person's advisor profile. Perfiles, Asesores, Laboratorios and the finder use it.

render_profile() draws the header and the tabs; a tab can join several sections.
"""

from collections.abc import Callable

import polars as pl
import streamlit as st

from cic_dashboard.snapshot.store import load
from cic_dashboard.ui.markdown import md_escape
from cic_dashboard.ui.profile.header import render_cards, render_snii
from cic_dashboard.ui.profile.openalex import render_openalex
from cic_dashboard.ui.profile.standing import render_publishing_vs_supervising, render_standing
from cic_dashboard.ui.profile.tabs import (
    render_by_year,
    render_overview,
    render_projects,
    render_theses,
    render_topics,
)
from cic_dashboard.ui.profile.venues import render_venues
from cic_dashboard.ui.widgets import explain

__all__ = ["profile_dialog", "profile_link", "render_profile", "render_publishing_vs_supervising"]


def render_profile(person: str) -> None:
    """A person's figures, kinds of work, output per year, topics and collaboration."""
    profile = load("people").filter(pl.col("person") == person).row(0, named=True)
    per_year = load("person_year").filter(pl.col("person") == person)

    st.caption(profile["lab"] or "Sin laboratorio en el CIC (participa como persona externa)")
    render_snii(person)
    render_cards(profile, per_year)
    overview, theses, production, projects_and_topics, publications = st.tabs(
        [
            "Panorama",
            "Tesis",
            "Producción y revistas",
            "Proyectos y temas",
            "Publicaciones (OpenAlex)",
        ]
    )
    with overview:
        render_overview(person, profile)
        st.divider()
        st.markdown("#### Su lugar en el CIC")
        render_standing(person, profile)
    with theses:
        render_theses(person)
    with production:
        st.markdown("#### Producción por año")
        render_by_year(person, per_year)
        st.divider()
        st.markdown("#### Dónde publica")
        render_venues(person)
    with projects_and_topics:
        st.markdown("#### Proyectos")
        render_projects(person)
        st.divider()
        st.markdown("#### Temas y colaboración")
        render_topics(person)
    with publications:
        render_openalex(person)
    explain(
        """
- **¿A qué dedica su trabajo?** compara artículos en revista, trabajos en congreso, tesis que
  dirige (como Director 1 o 2), comités tutoriales y proyectos.
- **Dónde publica**: revistas y congresos de sus artículos en el catálogo del CIC (las
  variantes de escritura de un mismo nombre se cuentan juntas) y de todos sus trabajos en
  OpenAlex, sin tesis.
- **Tesis**: las tesis en que participa, por rol, con su nivel, quién las dirige y su
  comité. Nunca se muestra al alumno.
- **Proyectos**: los proyectos de investigación registrados en el sitio del CIC en que
  participa, con sus años y su rol (responsable técnico o colaborador).
- **Temas característicos**: términos de los títulos de sus tesis dirigidas, artículos,
  congresos y proyectos que esta persona usa más que el promedio del CIC. La etiqueta "×N"
  dice cuántas veces más, y el color es más intenso cuanto mayor es.
- **Con quién coincide**: personas que participaron en las mismas tesis, como directores o
  en el comité. Útil para pensar en un posible codirector.
- **Su lugar en el CIC**: su posición entre el personal investigador con laboratorio en el
  CIC; los empates comparten lugar.
- **SNII**: su nivel y vigencia según el padrón del Sistema Nacional de Investigadoras e
  Investigadores que publica SECIHTI. Si ya pasó el año en que vencía, dice *por actualizar*:
  el padrón tarda en reflejar las renovaciones. Si no aparece, puede ser que su nombre no
  coincida con el del padrón.
"""
    )


@st.dialog("Perfil", width="large")
def profile_dialog(person: str, intro: Callable[[], None] | None = None) -> None:
    """The profile in a dialog; `intro`, if given, draws something specific to the caller."""
    st.markdown(f"### {md_escape(person)}")
    profile_link(person, "Abrir en Perfiles")
    if intro is not None:
        intro()
    render_profile(person)


def profile_link(person: str, label: str | None = None) -> None:
    """Link to the Perfiles page with this person already selected."""
    st.page_link(
        "ui/pages/profile.py",
        label=label or person,
        icon=":material/person_search:",
        query_params={"persona": person},
    )
