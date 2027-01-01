"""Plotly charts with the dashboard's common style."""

import math
import textwrap
from typing import Literal

import plotly.express as px
import polars as pl
import streamlit as st

from cic_dashboard.chat.charts import ChartKind, ChartSpec
from cic_dashboard.snapshot.store import snapshot_year
from cic_dashboard.ui.format import number
from cic_dashboard.ui.markdown import md_escape
from cic_dashboard.ui.theme import (
    CHART_COLORS,
    KIND_COLORS,
    LABELS,
    LIFT_MAX,
    LIFT_SCALE,
    PLOT_CONFIG,
    PURPLE,
    RED,
    UNTITLED_AXES,
    lab_colors,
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


def year_card(
    label: str,
    value: str | int,
    per_year: pl.DataFrame,
    column: str,
    *,
    unit: str,
    key: str,
    delta: str | None = None,
    help: str | None = None,
    kind: Literal["area", "bar"] = "area",
) -> None:
    """A bordered metric card with a small per-year chart that names its years.

    Streamlit's own metric sparkline has no axis and its tooltip shows only the value, so
    a visitor could not tell which year a peak was. This one has the years along the
    bottom, and hovering or tapping a point reads "2019: 222 productos". `key` must be
    unique on the page, profile dialog included; styles.py uses it to keep the card wider
    than the narrowest chart Plotly draws, or the latest years would be cut off.
    """
    with st.container(border=True, gap="small", key=f"cic-year-card-{key}"):
        st.metric(label, value, delta, delta_color="off", delta_arrow="off", help=help)
        if per_year.is_empty():
            return
        draw = px.bar if kind == "bar" else px.area
        fig = draw(per_year, x="year", y=column, color_discrete_sequence=[RED])
        fig.update_traces(hovertemplate=f"<b>%{{x}}</b>: %{{y:,}} {unit}<extra></extra>")
        fig.update_layout(
            height=88,
            margin={"l": 0, "r": 0, "t": 4, "b": 0},
            showlegend=False,
            dragmode=False,
            hovermode="x",
            bargap=0.15,
            xaxis={
                "title": None,
                "tickformat": "d",
                "nticks": 5,
                "showgrid": False,
                "fixedrange": True,
                "tickfont_size": 11,
            },
            yaxis={"visible": False, "fixedrange": True},
        )
        # No toolbar: a card's thumbnail has nothing to zoom; the full charts keep theirs.
        st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch")


def year_span(per_year: pl.DataFrame) -> str | None:
    """The years a card's thumbnail covers, as "2011–2025", or None without data.

    A metric's sparkline has no axis: the cards show this next to it, so the line can be
    read as "these exact years" rather than guessed.
    """
    if per_year.is_empty():
        return None
    first, last = int(number(per_year["year"].min())), int(number(per_year["year"].max()))
    return str(first) if first == last else f"{first}–{last}"


def sparkline_help(per_year: pl.DataFrame) -> str | None:
    """Which years a card's thumbnail covers, since it has no axis."""
    span = year_span(per_year)
    if span is None:
        return None
    partial = (
        " Los datos del último año son parciales, por eso suele verse más bajo."
        if int(number(per_year["year"].max())) >= snapshot_year()
        else ""
    )
    return (
        f"Un valor por año ({span}): pasa el cursor o toca la gráfica para ver el de cada "
        f"año. Los años sin productos cuentan como cero.{partial}"
    )


def show_chat_chart(spec: ChartSpec, *, key: str) -> None:
    """Renders a declarative `ChartSpec` inside a chat turn using the dashboard's Plotly theme.

    The title is rendered in Streamlit above the figure (matching the rest of the dashboard) so
    it wraps cleanly on narrow screens and never collides with Plotly's top legend.
    """
    if not spec.categories or not spec.series:
        return
    if spec.kind is ChartKind.LINE:
        fig = _chat_line_figure(spec)
    elif spec.kind is ChartKind.BAR:
        fig = _chat_bar_figure(spec)
    elif spec.kind is ChartKind.STACKED_BAR:
        fig = _chat_stacked_bar_figure(spec)
    else:
        fig = _chat_grouped_bar_figure(spec)
    st.markdown(f"**{md_escape(spec.title)}**")
    show(fig, key=key)
    if spec.caption:
        st.caption(spec.caption)


def _chat_line_figure(spec: ChartSpec):
    rows = [
        {"x": cat, "value": val, "series": s.name}
        for s in spec.series
        for cat, val in zip(spec.categories, s.values, strict=True)
    ]
    frame = pl.DataFrame(rows)
    fig = px.line(
        frame,
        x="x",
        y="value",
        color="series",
        markers=True,
        color_discrete_map=KIND_COLORS if spec.color_mode == "kind" else None,
        color_discrete_sequence=[PURPLE] if spec.color_mode == "openalex" else None,
        category_orders={"series": list(KIND_COLORS)} if spec.color_mode == "kind" else None,
        labels={"x": spec.x_label, "value": spec.y_label, "series": ""},
    )
    if all(type(c) is int for c in spec.categories):
        years = [int(c) for c in spec.categories]
        if len(years) <= 12:
            fig.update_xaxes(tickmode="array", tickvals=years, tickangle=0, tickfont_size=11)
        else:
            year_axis(fig, years)
    fig.update_layout(
        height=310,
        showlegend=len(spec.series) > 1,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "xanchor": "left"},
    )
    return fig


def _chat_bar_figure(spec: ChartSpec):
    only = spec.series[0]
    labels = [str(c) for c in spec.categories]
    frame = pl.DataFrame({"category": labels, "value": list(only.values)})
    order = list(reversed(labels))
    fig = px.bar(
        frame,
        x="value",
        y="category",
        orientation="h",
        color="category" if spec.color_mode == "lab" else None,
        color_discrete_map=lab_colors() if spec.color_mode == "lab" else None,
        color_discrete_sequence=[PURPLE] if spec.color_mode == "openalex" else None,
        category_orders={"category": order},
        labels={"value": spec.x_label, "category": spec.y_label},
    )
    peak = max((v for v in only.values if isinstance(v, int | float)), default=0)
    if peak > 0:
        fig.update_xaxes(range=[0, peak * 1.1])
    fig.update_layout(
        showlegend=False,
        height=max(240, 28 * len(labels) + 100),
    )
    return fig


def _chat_stacked_bar_figure(spec: ChartSpec):
    labels = [str(c) for c in spec.categories]
    rows = [
        {"category": cat, "value": val, "series": s.name}
        for s in spec.series
        for cat, val in zip(labels, s.values, strict=True)
    ]
    frame = pl.DataFrame(rows)
    order = list(reversed(labels))
    cat_orders = (
        {"category": order, "series": list(KIND_COLORS)}
        if spec.color_mode == "kind"
        else {"category": order}
    )
    fig = px.bar(
        frame,
        x="value",
        y="category",
        color="series",
        orientation="h",
        barmode="stack",
        color_discrete_map=KIND_COLORS if spec.color_mode == "kind" else None,
        category_orders=cat_orders,
        labels={"value": spec.x_label, "category": spec.y_label, "series": ""},
    )
    totals = [sum(s.values[i] for s in spec.series) for i in range(len(labels))]
    peak = max(totals, default=0)
    if peak > 0:
        fig.update_xaxes(range=[0, peak * 1.08])
    fig.update_layout(
        height=max(260, 28 * len(labels) + 120),
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "xanchor": "left"},
    )
    return fig


def _chat_grouped_bar_figure(spec: ChartSpec):
    labels = [str(c) for c in spec.categories]
    rows = [
        {"category": cat, "value": val, "series": s.name}
        for s in spec.series
        for cat, val in zip(labels, s.values, strict=True)
    ]
    frame = pl.DataFrame(rows)
    fig = px.bar(
        frame,
        x="category",
        y="value",
        color="series",
        barmode="group",
        color_discrete_map=lab_colors() if spec.color_mode == "lab" else None,
        category_orders={"category": labels},
        labels={"category": spec.x_label, "value": spec.y_label, "series": ""},
    )
    fig.update_layout(
        height=320,
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "xanchor": "left"},
    )
    return fig
