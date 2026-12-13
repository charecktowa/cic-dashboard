"""Plotly charts with the dashboard's common style."""

import math
import textwrap

import plotly.express as px
import polars as pl
import streamlit as st

from cic_dashboard.ui.format import number
from cic_dashboard.ui.theme import (
    CHART_COLORS,
    KIND_COLORS,
    LABELS,
    LIFT_MAX,
    LIFT_SCALE,
    PLOT_CONFIG,
    PURPLE,
    UNTITLED_AXES,
)

# Ticks on a year axis, and years visible by default: they fit on a phone.
YEAR_TICKS = 20
# A longer name is split over two lines so it does not take width from the bars.
WRAP_AT = 26
# Minimum height per bar when labels take two lines, so they do not overlap.
WRAPPED_ROW = 42

# Plotly Express chooses series colors while constructing each figure, so set its shared
# default here. Explicit maps (especially the stable per-lab colors) still take precedence.
px.defaults.color_discrete_sequence = CHART_COLORS


def wrap(label: str) -> str:
    """A long name on two lines at most: WRAPPED_ROW only leaves height for two."""
    if len(label) <= WRAP_AT:
        return label
    return "<br>".join(textwrap.wrap(label, WRAP_AT, max_lines=2, placeholder=" …"))


def show(fig, **kwargs):
    """Draws a Plotly figure with the dashboard's shared style."""
    fig.update_layout(
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        legend_title_text="",
        hoverlabel={"align": "left"},
        # Without drag, swiping over a chart scrolls the page instead of zooming;
        # the toolbar's + and − buttons still zoom.
        dragmode=False,
    )
    for axis in [fig.layout.xaxis, fig.layout.yaxis]:
        if axis.title.text in UNTITLED_AXES:
            axis.title.text = None
    # In horizontal bars, long names go on two lines; the tooltip still shows the
    # full name.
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
    """The `n` journals or conferences with the most outputs, each bar stacked by kind.

    `rows` has venue, kind, outputs, first and last. One series, such as Lecture Notes in
    Computer Science, publishes both articles and conference papers, so it is picked by its
    total and drawn by kind. Returns how many venues it drew: 0 if there are none.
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
    """The `n` journals or conferences with the most works in OpenAlex.

    `rows` has venue and works. Returns how many venues it drew: 0 if there are none.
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
    """Distinctive terms as bars of `x`, colored more intensely the higher their lift.

    `terms` has term, everywhere, lift and score, like signature or distinctive().
    Each bar carries its "×N": the color helps compare, the label gives the value.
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
    # 15% more axis: the longest bar's label fits even in a narrow column.
    fig.update_xaxes(range=[0, terms.select(pl.col(x).max() * 1.15).item()])
    fig.update_layout(height=height, coloraxis_showscale=False)
    show(fig)


def year_axis(fig, years: list[int]) -> None:
    """One readable tick per year, without overlapping them on a phone.

    With up to YEAR_TICKS years every bar is labeled; with more, years are skipped evenly
    without exceeding YEAR_TICKS ticks, and the last year always gets one.
    """
    if not years:
        return
    # The steps cover the first to the second-to-last tick; the last is the final year.
    step = 1 if len(years) <= YEAR_TICKS else math.ceil((len(years) - 1) / (YEAR_TICKS - 1))
    ticks = years[::step]
    if ticks[-1] != years[-1]:
        # Half a step or less from the previous one, the two labels would overlap.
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
    """The totals of `column` per year, with empty years at zero.

    A chart without an axis, like a card's thumbnail, would join two years separated by a
    gap and they would look consecutive.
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
    """Which years a card's thumbnail covers, since it has no axis."""
    if per_year.is_empty():
        return None
    first, last = int(number(per_year["year"].min())), int(number(per_year["year"].max()))
    return f"Un valor por año, de {first} a {last}. Los años sin productos cuentan como cero."
