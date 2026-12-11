"""The "Publicaciones (OpenAlex)" tab: metrics, citations per year and most cited works."""

import plotly.express as px
import polars as pl
import streamlit as st

from cic_dashboard.domain import HIDDEN_WORK_TYPES
from cic_dashboard.snapshot.store import load_optional
from cic_dashboard.ui.charts import show, year_axis
from cic_dashboard.ui.profile.lines import openalex_lines
from cic_dashboard.ui.theme import BLUE
from cic_dashboard.ui.widgets import OPENALEX_URL


def render_openalex(person: str) -> None:
    """Metrics, citations per year and most-cited works according to OpenAlex."""
    authors = load_optional("openalex_authors")
    found = authors.filter(pl.col("person") == person) if authors is not None else None
    if found is None or found.is_empty():
        st.caption("Esta persona no tiene un perfil de OpenAlex vinculado.")
        return
    author = found.row(0, named=True)

    with st.container(horizontal=True, gap="small"):
        st.metric("Trabajos en OpenAlex", f"{author['works_count']:,}", border=True)
        st.metric("Citas", f"{author['cited_by_count']:,}", border=True)
        st.metric(
            "Índice h",
            author["h_index"],
            border=True,
            help="h trabajos con al menos h citas cada uno.",
        )
        st.metric(
            "Índice i10",
            author["i10_index"],
            border=True,
            help="Trabajos con al menos 10 citas.",
        )
    if author["topics"]:
        st.caption(f"Temas según OpenAlex: {author['topics']}")
    ids = [i for i in author["openalex_ids"].split("|") if i]
    if ids:
        st.link_button(
            "Ver perfil en OpenAlex",
            f"{OPENALEX_URL}/{ids[0]}",
            icon=":material/open_in_new:",
        )

    years = load_optional("openalex_years")
    if years is not None:
        cited = years.filter((pl.col("person") == person) & (pl.col("citations") > 0)).sort("year")
        if not cited.is_empty():
            fig = px.bar(
                cited,
                x="year",
                y="citations",
                color_discrete_sequence=[BLUE],
                labels={"year": "Año", "citations": "Citas recibidas"},
                title="Citas recibidas por año",
            )
            fig.update_layout(height=280)
            year_axis(fig, cited["year"].unique().sort().to_list())
            show(fig)

    works = load_optional("openalex_works")
    # A snapshot older than the pipeline's filter can still carry theses.
    top = (
        works.filter((pl.col("person") == person) & ~pl.col("type").is_in(HIDDEN_WORK_TYPES)).sort(
            "cited_by_count", descending=True
        )
        if works is not None
        else None
    )
    if top is not None and not top.is_empty():
        st.markdown("**Trabajos más citados**")
        st.markdown("\n".join(openalex_lines(top.head(10))))
        if top.height > 10:
            with st.expander(f"Ver los {top.height} trabajos guardados"):
                st.markdown("\n".join(openalex_lines(top.slice(10))))
    st.caption(
        f"Fuente: [OpenAlex]({OPENALEX_URL}), datos de dominio público (CC0). OpenAlex cuenta "
        "todo lo que tiene indexado, no solo lo registrado en el sitio del CIC, así que sus "
        "cifras pueden diferir de las demás pestañas. Un perfil mal vinculado se puede reportar "
        "como dice **Acerca de**."
    )
