"""The "Su lugar en el CIC" section, and the publishing-vs-supervising chart Asesores shows too."""

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from cic_dashboard.snapshot.store import load
from cic_dashboard.ui.charts import show
from cic_dashboard.ui.theme import LABELS, lab_code, lab_colors
from cic_dashboard.ui.widgets import lab_codes

# How a person compares with the rest of the research staff.
STANDING = {
    "theses": "Tesis en que participa",
    "director_1": "Tesis como Director 1",
    "outputs": "Productos",
    "projects_led": "Proyectos que lidera",
}


def render_standing(person: str, profile: dict) -> None:
    """Their place among CIC research staff and their point on publishing vs. supervising."""
    if profile["lab"] is None:
        st.caption(
            "Esta comparación es entre el personal con laboratorio en el CIC, y esta persona "
            "participa como externa."
        )
        return
    researchers = load("people").drop_nulls("lab")
    with st.container(horizontal=True, gap="small"):
        for column, label in STANDING.items():
            place = researchers.filter(pl.col(column) > profile[column]).height + 1
            st.metric(label, f"#{place} de {researchers.height}", border=True)
    st.markdown("**Publicar vs. dirigir**")
    render_publishing_vs_supervising(highlight=person)


def render_publishing_vs_supervising(highlight: str | None = None) -> None:
    """Every researcher by outputs and theses directed; `highlight` marks one of them.

    The legend uses acronyms and sits below: with full names on the side, a phone would have
    no width left for the points. The tooltip shows the full name.
    """
    researchers = load("people").drop_nulls("lab")
    colors = lab_colors()
    # Each series is a lab, and only its legend name is shortened: two identical acronyms
    # would not merge two labs into one color.
    fig = px.scatter(
        researchers,
        x="outputs",
        y="director_1",
        size="projects_led",
        size_max=35,
        color="lab",
        color_discrete_map=colors,
        category_orders={"lab": sorted(colors, key=lab_code)},
        hover_name="person",
        hover_data={"lab": True, "outputs": True, "director_1": True, "projects_led": True},
        labels={**LABELS, "outputs": "Productos (artículos y congresos)"},
    )
    fig.for_each_trace(lambda trace: trace.update(name=lab_code(trace.name)))
    fig.update_traces(marker={"line": {"width": 0.5, "color": "white"}, "sizemin": 4})
    me = researchers.filter(pl.col("person") == highlight) if highlight else researchers.clear()
    if not me.is_empty():
        fig.update_traces(opacity=0.35)
        fig.add_trace(
            go.Scatter(
                x=me["outputs"],
                y=me["director_1"],
                mode="markers+text",
                text=me["person"],
                textposition="top center",
                marker={
                    "symbol": "star",
                    "size": 24,
                    "color": colors[me["lab"][0]],
                    "line": {"width": 1.5, "color": "white"},
                },
                name=highlight,
                showlegend=False,
                hovertemplate="<b>%{text}</b><br>Productos: %{x}<br>"
                "Tesis como Director 1: %{y}<extra></extra>",
            )
        )
    fig.update_layout(height=560, legend={"orientation": "h", "y": -0.15, "yanchor": "top"})
    show(fig)
    lab_codes(researchers["lab"].unique().to_list())
