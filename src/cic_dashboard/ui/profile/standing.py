"""The "Su lugar en el CIC" tab, and the publishing-vs-supervising chart Asesores shows too."""

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from cic_dashboard.snapshot.store import load
from cic_dashboard.ui.charts import show
from cic_dashboard.ui.theme import LABELS, lab_code, lab_colors
from cic_dashboard.ui.widgets import lab_codes

# Cómo se compara una persona con el resto del personal investigador.
STANDING = {
    "theses": "Tesis en que participa",
    "director_1": "Tesis como Director 1",
    "outputs": "Productos",
    "projects_led": "Proyectos que lidera",
}


def render_standing(person: str, profile: dict) -> None:
    """Su lugar entre el personal investigador del CIC y su punto en publicar vs. dirigir."""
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
    """Cada persona investigadora por productos y tesis que dirige; `highlight` resalta a una.

    La leyenda lleva siglas y va debajo: con los nombres completos a un lado, en un celular no
    quedaría ancho para los puntos. El tooltip muestra el nombre completo.
    """
    researchers = load("people").drop_nulls("lab")
    colors = lab_colors()
    # Cada serie es un laboratorio y solo su nombre en la leyenda se acorta: dos siglas
    # iguales no juntarían a dos laboratorios en un mismo color.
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
