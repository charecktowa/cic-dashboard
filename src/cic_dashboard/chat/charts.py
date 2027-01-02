"""Declarative chart specifications built strictly from verified tool payloads.

This module never imports Plotly or Streamlit (enforced by import-linter) and never lets the LLM
author code or copy numbers into chart data: every value comes directly from the snapshot rows
returned by `chat/tools.py`, and `ui/charts.py` renders the resulting `ChartSpec`.
"""

import re
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from cic_dashboard import text
from cic_dashboard.chat.tools import LAB_MEASURES, METRIC_LABELS, OPENALEX_METRICS

CHART_REQUEST = re.compile(
    r"\b(?:gr[aá]fic[ao]s?|graficar|graf[ií]came|graficame|diagramas?|charts?|plots?|"
    r"visualiza(?:r|ci[oó]n)?|dibuja(?:r|me)?|barras|l[ií]neas)\b",
    re.IGNORECASE,
)

OPENALEX_WORKS_LABEL = "Trabajos en OpenAlex"
PUBLICATIONS_LABEL = "Publicaciones"
SHARED_WORKS_LABEL = "Trabajos compartidos"
SHARED_THESES_LABEL = "Tesis compartidas"
ANNUAL_VIEW = "produccion_anual"
DECLINE_HINTS = (
    "bajan",
    "baja",
    "caen",
    "cae",
    "caida",
    "caidas",
    "dejado",
    "menos",
    "disminuy",
    "decrec",
    "descend",
    "reduj",
    "reduc",
)
ANNUAL_TARGET_HINTS = (
    "produccion anual",
    "anual",
    "por ano",
    "por anio",
    "cada ano",
    "cada anio",
    "evolucion",
    "a lo largo del tiempo",
    "serie anual",
)
PAYLOAD_TARGET_HINTS: dict[str, tuple[str, ...]] = {
    ANNUAL_VIEW: ANNUAL_TARGET_HINTS,
    "ranking": ("ranking", "top", "quien tiene mas", "quienes tienen mas"),
    "revistas": ("revista", "revistas", "congreso", "congresos"),
    "compare_labs": ("compara", "comparacion", "laboratorios", "vs"),
    "personas": ("snii", "nivel", "niveles", "integrantes"),
    "topic_trends": ("temas", "tendencias", "crecen", "bajan", "frecuentes"),
    "collaborations": ("colabora", "colaboracion", "colaboraciones", "parejas", "vinculos"),
}
PREVIOUS_PERIOD_HINTS = ("anterior", "antes", "previo", "previa", "pasado", "pasada")
MAX_GAP_FILL_SPAN = 100

# Keywords mapping a visitor's question to one specific metric in `compare_labs`.
LAB_METRIC_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "tesis_doctorado",
        ("tesis de doctorado", "tesis doctorado", "tesis doctorales", "doctorado", "doctorales"),
    ),
    ("tesis", ("tesis",)),
    ("publicaciones_recientes", ("publicaciones recientes", "recientes", "ultimos cinco")),
    ("publicaciones_por_persona", ("publicaciones por persona", "por persona", "promedio")),
    ("publicaciones", ("publicaciones", "productos", "articulos")),
    ("proyectos", ("proyectos",)),
    ("snii_registrados", ("snii",)),
    ("openalex_citas_suma", ("citas", "openalex")),
    ("investigadores", ("personas", "investigadores", "tamano", "grande", "integrantes")),
)


class ChartKind(StrEnum):
    BAR = "bar"
    STACKED_BAR = "stacked_bar"
    GROUPED_BAR = "grouped_bar"
    LINE = "line"


@dataclass(frozen=True)
class ChartSeries:
    """One plotted data series, aligned positionally with `ChartSpec.categories`."""

    name: str
    values: tuple[int | float, ...]


@dataclass(frozen=True)
class ChartSpec:
    """Immutable, UI-ready specification rendered by `ui/charts.py` with Plotly."""

    kind: ChartKind
    title: str
    x_label: str
    y_label: str
    categories: tuple[str | int, ...]
    series: tuple[ChartSeries, ...]
    color_mode: str = "default"  # "default" | "kind" | "lab" | "openalex"
    caption: str | None = None


def wants_chart(message: str) -> bool:
    """Whether the visitor explicitly asked for a visual chart or plot."""
    return bool(CHART_REQUEST.search(message))


def _chart_clause(message: str) -> str:
    """Normalized text starting at the explicit chart request verb, or empty string."""
    match = CHART_REQUEST.search(message)
    if match is None:
        return ""
    return " ".join(text.words(message[match.start() :]))


def _first_annual_chart(
    payloads: Sequence[Mapping[str, Any]], message: str, *, explicit: bool
) -> ChartSpec | None:
    for payload in payloads:
        if payload.get("vista") == ANNUAL_VIEW:
            spec = _chart_produccion_anual(payload, message, explicit=explicit)
            if spec is not None:
                return spec
    return None


def _payload_kind(payload: Mapping[str, Any]) -> str | None:
    vista = payload.get("vista")
    if vista in {ANNUAL_VIEW, "revistas", "personas", "resumen_cic"}:
        return str(vista)
    if "ranking" in payload:
        return "ranking"
    if "laboratorios" in payload:
        return "compare_labs"
    if "crecen" in payload:
        return "topic_trends"
    if any(
        key in payload
        for key in (
            "colaboradores",
            "parejas",
            "totales_por_laboratorio",
            "laboratorios_vinculados",
            "laboratorios_que_mas_comparten",
        )
    ):
        return "collaborations"
    return None


def _target_priority(payload: Mapping[str, Any], clause: str, index: int) -> tuple[int, int, int]:
    """Ranks payloads by earliest explicit mention in the chart clause, then non-annual first."""
    kind = _payload_kind(payload)
    hints = PAYLOAD_TARGET_HINTS.get(kind or "", ())
    positions = [pos for hint in hints if (pos := clause.find(hint)) >= 0]
    if positions:
        return (0, min(positions), index)
    return (2 if kind == ANNUAL_VIEW else 1, 0, index)


def build_chart(
    message: str, used: Set[str], payloads: Sequence[Mapping[str, Any]]
) -> ChartSpec | None:
    """Builds a declarative `ChartSpec` from verified tool payloads, or `None`.

    - Yearly time series (`query_catalog` with `vista='produccion_anual'` and >= 2 years)
      always get a chart because multi-year trends read far better visually.
    - Rankings, lab comparisons, venues, grouped counts, trends, and collaborations get a chart
      whenever the visitor explicitly asks for one (`wants_chart(message)`).
    - Semantic topic searches (`search_works`) never get a chart because affinity is not a count.
    """
    if not payloads:
        return None
    clause = _chart_clause(message)
    if not clause:
        return _first_annual_chart(payloads, message, explicit=False)
    if used == {"search_works"}:
        return None
    ordered = sorted(
        enumerate(payloads), key=lambda pair: _target_priority(pair[1], clause, pair[0])
    )
    for _index, payload in ordered:
        spec = (
            _chart_produccion_anual(payload, message, explicit=True)
            if payload.get("vista") == ANNUAL_VIEW
            else _chart_from_payload(payload, message)
        )
        if spec is not None:
            return spec
    return None


def _chart_from_payload(payload: Mapping[str, Any], message: str) -> ChartSpec | None:
    """Dispatches one verified tool payload to its corresponding chart builder."""
    vista = payload.get("vista")
    if vista == "revistas":
        return _chart_revistas(payload)
    if vista == "personas":
        return _chart_personas(payload)
    if vista == "resumen_cic":
        return _chart_resumen_cic(payload)
    if "ranking" in payload:
        return _chart_ranking(payload)
    if "laboratorios" in payload:
        return _chart_compare_labs(payload, message)
    if "crecen" in payload:
        return _chart_topic_trends(payload, message)
    if any(
        key in payload
        for key in (
            "colaboradores",
            "parejas",
            "totales_por_laboratorio",
            "laboratorios_vinculados",
            "laboratorios_que_mas_comparten",
        )
    ):
        return _chart_collaborations(payload)
    return None


def _scope_title(payload: Mapping[str, Any]) -> str:
    """Human-readable scope suffix for chart titles (person, lab, or CIC)."""
    if isinstance(payload.get("persona_consultada"), str):
        return str(payload["persona_consultada"])
    if isinstance(payload.get("laboratorio_consultado"), str):
        return str(payload["laboratorio_consultado"])
    if isinstance(payload.get("laboratorio"), str):
        return str(payload["laboratorio"])
    return "CIC"


def _filled_years(rows: Sequence[Mapping[str, Any]]) -> tuple[int, ...]:
    """Returns sorted years, filling missing intermediate years when plotting a trend line."""
    present = sorted({int(r["anio"]) for r in rows})
    if len(present) >= 2 and present[-1] - present[0] <= MAX_GAP_FILL_SPAN:
        return tuple(range(present[0], present[-1] + 1))
    return tuple(present)


def _chart_openalex_yearly(
    by_year: Mapping[int, Mapping[str, Any]],
    years: tuple[int, ...],
    scope: str,
    message: str,
) -> ChartSpec:
    is_series = len(years) >= 2
    by_citations = bool(set(text.words(message)) & {"cita", "citas", "citado", "citados"})
    field = "openalex_citas" if by_citations else "openalex_trabajos"
    label = "Citas en OpenAlex" if by_citations else OPENALEX_WORKS_LABEL
    values = tuple(int(by_year[y][field]) if y in by_year else 0 for y in years)
    return ChartSpec(
        kind=ChartKind.LINE if is_series else ChartKind.BAR,
        title=f"{label} por año · {scope}",
        x_label="Año" if is_series else label,
        y_label=label if is_series else "Año",
        categories=years,
        series=(ChartSeries(label, values),),
        color_mode="openalex",
    )


def _chart_produccion_anual(
    payload: Mapping[str, Any], message: str, *, explicit: bool
) -> ChartSpec | None:
    rows = payload.get("serie_anual")
    if not isinstance(rows, list) or not rows:
        return None
    if not explicit and len(rows) < 2:
        return None

    by_year = {int(r["anio"]): r for r in rows}
    years = _filled_years(rows)
    scope = _scope_title(payload)
    if payload.get("fuente") == "OpenAlex":
        return _chart_openalex_yearly(by_year, years, scope, message)

    is_series = len(years) >= 2
    articles = tuple(int(by_year[y]["articulos"]) if y in by_year else 0 for y in years)
    conferences = tuple(int(by_year[y]["congresos"]) if y in by_year else 0 for y in years)
    return ChartSpec(
        kind=ChartKind.LINE if is_series else ChartKind.STACKED_BAR,
        title=f"Publicaciones por año · {scope}",
        x_label="Año" if is_series else PUBLICATIONS_LABEL,
        y_label=PUBLICATIONS_LABEL if is_series else "",
        categories=years,
        series=(ChartSeries("Artículo", articles), ChartSeries("Congreso", conferences)),
        color_mode="kind",
    )


def _chart_revistas(payload: Mapping[str, Any]) -> ChartSpec | None:
    rows = payload.get("revistas")
    if not isinstance(rows, list) or not rows:
        return None
    venues = tuple(str(r["revista"]) for r in rows)
    scope = _scope_title(payload)
    if payload.get("fuente") == "OpenAlex":
        return ChartSpec(
            kind=ChartKind.BAR,
            title=f"Principales revistas y congresos en OpenAlex · {scope}",
            x_label=OPENALEX_WORKS_LABEL,
            y_label="",
            categories=venues,
            series=(
                ChartSeries(OPENALEX_WORKS_LABEL, tuple(int(r["openalex_trabajos"]) for r in rows)),
            ),
            color_mode="openalex",
        )
    return ChartSpec(
        kind=ChartKind.STACKED_BAR,
        title=f"Principales revistas y congresos · {scope}",
        x_label=PUBLICATIONS_LABEL,
        y_label="",
        categories=venues,
        series=(
            ChartSeries("Artículo", tuple(int(r["articulos"]) for r in rows)),
            ChartSeries("Congreso", tuple(int(r["congresos"]) for r in rows)),
        ),
        color_mode="kind",
    )


def _chart_personas(payload: Mapping[str, Any]) -> ChartSpec | None:
    groups = payload.get("grupos")
    axis = payload.get("agrupar_por")
    if isinstance(groups, list) and groups and axis in {"snii_nivel", "laboratorio"}:
        categories = tuple(str(r[axis]) for r in groups)
        values = tuple(int(r["personas_en_grupo"]) for r in groups)
        if axis == "snii_nivel":
            lab = payload.get("laboratorio")
            title = (
                f"Personas por nivel del SNII · {lab}"
                if isinstance(lab, str) and lab.strip()
                else "Personas del CIC por nivel del SNII"
            )
            return ChartSpec(
                kind=ChartKind.BAR,
                title=title,
                x_label="Personas",
                y_label="",
                categories=categories,
                series=(ChartSeries("Personas", values),),
            )
        return ChartSpec(
            kind=ChartKind.BAR,
            title="Personas del CIC por laboratorio",
            x_label="Personas",
            y_label="",
            categories=categories,
            series=(ChartSeries("Personas", values),),
            color_mode="lab",
        )

    members = payload.get("integrantes")
    metric = payload.get("filtro_metrica")
    if isinstance(members, list) and members and isinstance(metric, str):
        label = METRIC_LABELS.get(metric, metric)
        return ChartSpec(
            kind=ChartKind.BAR,
            title=f"Personas con al menos {payload.get('valor_minimo')} {label}",
            x_label=label.capitalize(),
            y_label="",
            categories=tuple(str(r["nombre"]) for r in members),
            series=(ChartSeries(label.capitalize(), tuple(int(r["valor"]) for r in members)),),
            color_mode="openalex" if metric in OPENALEX_METRICS else "default",
        )
    return None


def _chart_resumen_cic(payload: Mapping[str, Any]) -> ChartSpec | None:
    terms = payload.get("temas_distintivos")
    if isinstance(terms, list) and terms:
        return ChartSpec(
            kind=ChartKind.BAR,
            title=f"Temas distintivos · {_scope_title(payload)}",
            x_label="Títulos en el laboratorio",
            y_label="",
            categories=tuple(str(r["termino"]) for r in terms),
            series=(ChartSeries("Títulos", tuple(int(r["titulos_en_lab"]) for r in terms)),),
        )
    languages = payload.get("idiomas")
    if isinstance(languages, list) and languages:
        return ChartSpec(
            kind=ChartKind.BAR,
            title="Porcentaje de títulos en inglés por tipo de trabajo",
            x_label="Títulos en inglés (%)",
            y_label="",
            categories=tuple(str(r["tipo"]) for r in languages),
            series=(
                ChartSeries(
                    "En inglés (%)", tuple(float(r["porcentaje_ingles"]) for r in languages)
                ),
            ),
        )
    return None


def _chart_ranking(payload: Mapping[str, Any]) -> ChartSpec | None:
    ranking = payload.get("ranking")
    metric = payload.get("metrica")
    if not isinstance(ranking, list) or not ranking or not isinstance(metric, str):
        return None
    label = METRIC_LABELS.get(metric, metric)
    scope = f" · {payload['laboratorio']}" if isinstance(payload.get("laboratorio"), str) else ""
    since = (
        f" (desde {payload['desde_anio']})" if isinstance(payload.get("desde_anio"), int) else ""
    )
    return ChartSpec(
        kind=ChartKind.BAR,
        title=f"Ranking por {label}{scope}{since}",
        x_label=label.capitalize(),
        y_label="",
        categories=tuple(str(r["nombre"]) for r in ranking),
        series=(ChartSeries(label.capitalize(), tuple(int(r["valor"]) for r in ranking)),),
        color_mode="openalex" if metric in OPENALEX_METRICS else "default",
    )


def _match_lab_metric(haystack: str) -> str | None:
    best: tuple[int, int, str] | None = None
    for key, hints in LAB_METRIC_HINTS:
        for hint in hints:
            pos = haystack.find(hint)
            if pos < 0:
                continue
            candidate = (pos, -len(hint), key)
            if best is None or candidate < best:
                best = candidate
    return best[2] if best is not None else None


def _requested_lab_metric(message: str) -> str | None:
    clause = _chart_clause(message)
    if clause and (found := _match_lab_metric(clause)) is not None:
        return found
    return _match_lab_metric(" ".join(text.words(message)))


def _chart_compare_labs(payload: Mapping[str, Any], message: str) -> ChartSpec | None:
    labs = payload.get("laboratorios")
    if not isinstance(labs, list) or not labs:
        return None
    metric = _requested_lab_metric(message)
    if metric is not None or len(labs) > 4:
        picked = metric or "tesis"
        label = LAB_MEASURES.get(picked, picked).capitalize()
        ordered = sorted(labs, key=lambda r: (-(r.get(picked) or 0), str(r["laboratorio"])))
        return ChartSpec(
            kind=ChartKind.BAR,
            title=f"Laboratorios del CIC · {label}",
            x_label=label,
            y_label="",
            categories=tuple(str(r["laboratorio"]) for r in ordered),
            series=(ChartSeries(label, tuple(r.get(picked) or 0 for r in ordered)),),
            color_mode="lab",
        )
    metrics = (
        ("tesis", "Tesis"),
        ("publicaciones", PUBLICATIONS_LABEL),
        ("proyectos", "Proyectos"),
    )
    return ChartSpec(
        kind=ChartKind.GROUPED_BAR,
        title="Comparación de laboratorios",
        x_label="",
        y_label="Cantidad",
        categories=tuple(label for _key, label in metrics),
        series=tuple(
            ChartSeries(str(row["laboratorio"]), tuple(int(row[key]) for key, _ in metrics))
            for row in labs
        ),
        color_mode="lab",
    )


def _chart_topic_trends(payload: Mapping[str, Any], message: str) -> ChartSpec | None:
    plain = " ".join(text.words(message))
    if any(w in plain for w in DECLINE_HINTS):
        rows, heading = payload.get("bajan"), "Temas que más bajan"
    elif any(w in plain for w in ("frecuentes", "repiten", "comunes")):
        if any(w in plain for w in PREVIOUS_PERIOD_HINTS) and payload.get(
            "mas_frecuentes_anterior"
        ):
            rows = payload.get("mas_frecuentes_anterior")
            heading = "Temas más frecuentes (periodo anterior)"
        else:
            rows = payload.get("mas_frecuentes_reciente")
            heading = "Temas más frecuentes"
    else:
        rows, heading = payload.get("crecen"), "Temas que más crecen"
    if not isinstance(rows, list) or not rows:
        return None
    before_label = str(payload.get("periodo_anterior", "Periodo anterior"))
    recent_label = str(payload.get("periodo_reciente", "Periodo reciente"))
    return ChartSpec(
        kind=ChartKind.GROUPED_BAR,
        title=f"{heading} ({before_label} vs {recent_label})",
        x_label="Término",
        y_label="Títulos",
        categories=tuple(str(r["termino"]) for r in rows),
        series=(
            ChartSeries(before_label, tuple(int(r["titulos_periodo_anterior"]) for r in rows)),
            ChartSeries(recent_label, tuple(int(r["titulos_periodo_reciente"]) for r in rows)),
        ),
    )


def _chart_lab_collaborations(payload: Mapping[str, Any]) -> ChartSpec | None:
    totals = payload.get("totales_por_laboratorio")
    if isinstance(totals, list) and totals:
        return ChartSpec(
            kind=ChartKind.BAR,
            title=f"Colaboraciones con otros laboratorios · {payload.get('laboratorio', '')}",
            x_label=SHARED_WORKS_LABEL,
            y_label="",
            categories=tuple(str(r["laboratorio"]) for r in totals),
            series=(
                ChartSeries(
                    SHARED_WORKS_LABEL, tuple(int(r["trabajos_compartidos"]) for r in totals)
                ),
            ),
            color_mode="lab",
        )
    links = payload.get("laboratorios_vinculados")
    if isinstance(links, list) and links:
        labels = tuple(f"{r['laboratorio']} ({r['tipo_vinculo']})" for r in links)
        return ChartSpec(
            kind=ChartKind.BAR,
            title=f"Principales vínculos con otros laboratorios · {payload.get('laboratorio', '')}",
            x_label=SHARED_WORKS_LABEL,
            y_label="",
            categories=labels,
            series=(
                ChartSeries(
                    SHARED_WORKS_LABEL, tuple(int(r["trabajos_compartidos"]) for r in links)
                ),
            ),
        )
    return None


def _chart_collaborations(payload: Mapping[str, Any]) -> ChartSpec | None:
    if isinstance(payload.get("colaboradores"), list) and payload["colaboradores"]:
        rows = payload["colaboradores"]
        return ChartSpec(
            kind=ChartKind.BAR,
            title=f"Colaboraciones en tesis · {payload.get('nombre', '')}",
            x_label=SHARED_THESES_LABEL,
            y_label="",
            categories=tuple(str(r["otra_persona"]) for r in rows),
            series=(
                ChartSeries(SHARED_THESES_LABEL, tuple(int(r["tesis_compartidas"]) for r in rows)),
            ),
        )
    if isinstance(payload.get("parejas"), list) and payload["parejas"]:
        rows = payload["parejas"]
        return ChartSpec(
            kind=ChartKind.BAR,
            title="Parejas con más tesis compartidas",
            x_label=SHARED_THESES_LABEL,
            y_label="",
            categories=tuple(f"{r['nombre']} · {r['otra_persona']}" for r in rows),
            series=(
                ChartSeries(SHARED_THESES_LABEL, tuple(int(r["tesis_compartidas"]) for r in rows)),
            ),
        )
    if (lab_spec := _chart_lab_collaborations(payload)) is not None:
        return lab_spec
    if (
        isinstance(payload.get("laboratorios_que_mas_comparten"), list)
        and payload["laboratorios_que_mas_comparten"]
    ):
        rows = payload["laboratorios_que_mas_comparten"]
        return ChartSpec(
            kind=ChartKind.BAR,
            title="Laboratorios que más colaboran con otros",
            x_label=SHARED_WORKS_LABEL,
            y_label="",
            categories=tuple(str(r["laboratorio"]) for r in rows),
            series=(
                ChartSeries(SHARED_WORKS_LABEL, tuple(int(r["total_compartidos"]) for r in rows)),
            ),
            color_mode="lab",
        )
    return None
