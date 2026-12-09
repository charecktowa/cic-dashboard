"""The "Dónde publica" tab: venues in the CIC catalog and in OpenAlex."""

import polars as pl
import streamlit as st

from cic_dashboard.snapshot.store import load_optional
from cic_dashboard.ui.charts import show_openalex_venues, show_venues
from cic_dashboard.ui.widgets import OPENALEX_URL

# Revistas y congresos que se listan en "Dónde publica".
VENUES_SHOWN = 15


def render_venues(person: str) -> None:
    """Dónde publica, según el catálogo del CIC y según OpenAlex."""
    st.markdown("**Según el catálogo del CIC**")
    render_catalog_venues(person)
    st.markdown("**Según OpenAlex**")
    render_openalex_venues(person)


def render_catalog_venues(person: str) -> None:
    """Las revistas y congresos donde más publica, según el catálogo del CIC."""
    venues = load_optional("person_venues")
    if venues is None:
        st.caption("Esta instantánea de datos todavía no incluye las revistas de cada persona.")
        return
    shown = show_venues(venues.filter(pl.col("person") == person), VENUES_SHOWN)
    if not shown:
        st.caption("Sin artículos ni congresos con revista registrada en el catálogo del CIC.")
        return
    st.caption(
        f"Sus {shown} revistas y congresos con más productos en el catálogo del CIC. "
        "Pasa el cursor sobre una barra para ver su primer y último año."
    )


def render_openalex_venues(person: str) -> None:
    """Las revistas y congresos con más de sus trabajos en OpenAlex."""
    venues = load_optional("openalex_venues")
    shown = (
        show_openalex_venues(venues.filter(pl.col("person") == person), VENUES_SHOWN)
        if venues is not None
        else 0
    )
    if not shown:
        st.caption(
            "Sin revistas de OpenAlex: esta persona no tiene un perfil vinculado, o la "
            "instantánea de datos todavía no las incluye."
        )
        return
    st.caption(
        f"Sus {shown} revistas y congresos con más trabajos en "
        f"[OpenAlex]({OPENALEX_URL}) (CC0): revistas, congresos y series de libros, sin "
        "tesis ni repositorios como arXiv o SSRN. OpenAlex indexa más de lo que registra el "
        "sitio del CIC, así que puede diferir del catálogo."
    )
