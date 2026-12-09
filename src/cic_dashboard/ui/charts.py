"""Plotly charts with the dashboard's common style."""

import math
import textwrap

import plotly.express as px
import polars as pl
import streamlit as st

from cic_dashboard.ui.format import number
from cic_dashboard.ui.theme import (
    KIND_COLORS,
    LABELS,
    LIFT_MAX,
    LIFT_SCALE,
    PLOT_CONFIG,
    PURPLE,
    UNTITLED_AXES,
)

# Marcas en un eje de años y años visibles por omisión: caben en un celular.
YEAR_TICKS = 20
# Un nombre más largo se parte en dos líneas para no robarle ancho a las barras.
WRAP_AT = 26
# Alto mínimo por barra cuando hay etiquetas de dos líneas, para que no se encimen.
WRAPPED_ROW = 42


def wrap(label: str) -> str:
    """Un nombre largo en dos líneas como máximo: WRAPPED_ROW solo deja alto para dos."""
    if len(label) <= WRAP_AT:
        return label
    return "<br>".join(textwrap.wrap(label, WRAP_AT, max_lines=2, placeholder=" …"))


def show(fig, **kwargs):
    """Dibuja una figura de Plotly con el estilo común del tablero."""
    fig.update_layout(
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        legend_title_text="",
        hoverlabel={"align": "left"},
        # Sin arrastre, deslizar el dedo sobre una gráfica mueve la página en vez de
        # hacer zoom; los botones + y − de la barra siguen acercando.
        dragmode=False,
    )
    for axis in [fig.layout.xaxis, fig.layout.yaxis]:
        if axis.title.text in UNTITLED_AXES:
            axis.title.text = None
    # En barras horizontales, los nombres largos van en dos líneas; el tooltip
    # sigue mostrando el nombre completo.
    categories = {
        label
        for trace in fig.data
        if trace.type == "bar" and trace.orientation == "h" and trace.y is not None
        for label in trace.y
        if isinstance(label, str)
    }
    if any(len(label) > WRAP_AT for label in categories):
        fig.update_yaxes(tickvals=list(categories), ticktext=[wrap(c) for c in categories])
        fig.update_layout(height=max(fig.layout.height or 0, WRAPPED_ROW * len(categories) + 100))
    return st.plotly_chart(fig, config=PLOT_CONFIG, width="stretch", **kwargs)


def show_venues(rows: pl.DataFrame, n: int) -> int:
    """Las `n` revistas o congresos con más productos, cada barra apilada por tipo.

    `rows` trae venue, kind, outputs, first y last. Una misma serie, como Lecture Notes in
    Computer Science, publica artículos y trabajos de congreso, así que se elige por el
    total y se dibuja por tipo. Devuelve cuántas revistas dibujó: 0 si no hay ninguna.
    """
    top = (
        rows.group_by("venue")
        .agg(pl.sum("outputs"))
        .sort("outputs", "venue", descending=[True, False])
        .head(n)
        .select("venue")
    )
    if top.is_empty():
        return 0
    fig = px.bar(
        rows.join(top, on="venue"),
        x="outputs",
        y="venue",
        color="kind",
        orientation="h",
        color_discrete_map=KIND_COLORS,
        category_orders={"kind": list(KIND_COLORS)},
        hover_data={"first": True, "last": True},
        labels=LABELS,
    )
    fig.update_yaxes(categoryorder="total ascending")
    fig.update_layout(
        height=24 * top.height + 120,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"},
    )
    show(fig)
    return top.height


def show_openalex_venues(rows: pl.DataFrame, n: int) -> int:
    """Las `n` revistas o congresos con más trabajos en OpenAlex.

    `rows` trae venue y works. Devuelve cuántas revistas dibujó: 0 si no hay ninguna.
    """
    top = (
        rows.group_by("venue")
        .agg(pl.sum("works"))
        .sort("works", "venue", descending=[True, False])
        .head(n)
    )
    if top.is_empty():
        return 0
    fig = px.bar(
        top,
        x="works",
        y="venue",
        orientation="h",
        color_discrete_sequence=[PURPLE],
        labels={**LABELS, "works": "Trabajos en OpenAlex"},
    )
    fig.update_yaxes(categoryorder="total ascending")
    fig.update_layout(height=24 * top.height + 100)
    show(fig)
    return top.height


def show_terms(terms: pl.DataFrame, x: str, height: int) -> None:
    """Términos distintivos como barras de `x`, de color más intenso cuanto mayor su lift.

    `terms` trae term, everywhere, lift y score, como los de signature o distinctive().
    Cada barra lleva su "×N" escrito: el color ayuda a comparar, la etiqueta da el valor.
    """
    fig = px.bar(
        terms.with_columns(intensity=pl.col("lift").clip(1, LIFT_MAX).log10()),
        x=x,
        y="term",
        orientation="h",
        color="intensity",
        color_continuous_scale=LIFT_SCALE,
        range_color=(0, math.log10(LIFT_MAX)),
        text="lift",
        hover_data={"everywhere": True, "lift": ":.1f", "intensity": False, "score": False},
        labels=LABELS,
    )
    fig.update_traces(texttemplate="×%{text:.1f}", textposition="outside", cliponaxis=False)
    # Un 15 % más de eje: la etiqueta de la barra más larga cabe aun en una columna angosta.
    fig.update_xaxes(range=[0, terms.select(pl.col(x).max() * 1.15).item()])
    fig.update_layout(height=height, coloraxis_showscale=False)
    show(fig)


def year_axis(fig, years: list[int]) -> None:
    """Una marca legible por año, sin encimarlas en un celular.

    Con hasta YEAR_TICKS años se etiqueta cada barra; con más, se salta años de forma
    uniforme sin pasar de YEAR_TICKS marcas, y el último año siempre lleva la suya.
    """
    if not years:
        return
    # Los saltos cubren de la primera a la penúltima marca; la última es el año final.
    step = 1 if len(years) <= YEAR_TICKS else math.ceil((len(years) - 1) / (YEAR_TICKS - 1))
    ticks = years[::step]
    if ticks[-1] != years[-1]:
        # A medio salto o menos de la anterior, las dos etiquetas se encimarían.
        if len(years) - 1 - years.index(ticks[-1]) <= step / 2:
            ticks.pop()
        ticks.append(years[-1])
    fig.update_xaxes(
        tickmode="array",
        tickvals=ticks,
        tickangle=-60,
        tickfont_size=9,
        automargin=True,
    )


def every_year(totals: pl.DataFrame, column: str) -> pl.DataFrame:
    """Los totales de `column` por año, con los años sin nada en cero.

    Una gráfica sin eje, como la miniatura de una tarjeta, pegaría dos años separados por
    un hueco y parecerían seguidos.
    """
    if totals.is_empty():
        return totals
    first, last = int(number(totals["year"].min())), int(number(totals["year"].max()))
    years = pl.DataFrame({"year": range(first, last + 1)}, schema={"year": totals.schema["year"]})
    return (
        years.join(totals.select("year", column), on="year", how="left")
        .with_columns(pl.col(column).fill_null(0))
        .sort("year")
    )


def sparkline_help(per_year: pl.DataFrame) -> str | None:
    """Qué años cubre la miniatura de una tarjeta, que no tiene eje."""
    if per_year.is_empty():
        return None
    first, last = int(number(per_year["year"].min())), int(number(per_year["year"].max()))
    return f"Un valor por año, de {first} a {last}. Los años sin productos cuentan como cero."
