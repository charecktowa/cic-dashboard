"""Las obras mejor ordenadas, agrupadas como evidencia por persona o por laboratorio."""

from typing import cast

import polars as pl

from cic_dashboard import text
from cic_dashboard.search.index import TitleIndex

EVIDENCE_LIMIT = 100
# La profundidad de un asesor suma la relevancia de sus DEPTH obras más afines, la mejor
# completa, la segunda a la mitad y la tercera a un cuarto: premia a quien trabaja el tema de
# fondo, sin que gane por tener cientos de títulos ni que dos obras flojas superen a una muy
# afín (0.50 + 0.49 / 2 < 0.95).
DEPTH = 3
DEPTH_DECAY = 0.5
# Cuántas obras afines se muestran por asesor o laboratorio.
RELATED_SHOWN = 5
# Quién representa una obra con varios integrantes: el papel más directo primero.
ROLE_ORDER = {
    "Director 1": 0,
    "Responsable técnico": 0,
    "Autor": 1,
    "Director 2": 1,
    "Colaborador": 2,
}


def recommend(
    index: TitleIndex,
    ranked: pl.DataFrame,
    *,
    group_by: str,
    limit: int = 5,
) -> pl.DataFrame:
    """Agrupa los títulos más relevantes por persona o laboratorio.

    Primero se eligen candidatos: se recorren las obras de la mejor posicionada (el menor
    `rank`) hacia abajo, y cada obra respalda a un solo grupo nuevo, el de papel más directo
    (ROLE_ORDER). Así una obra con varios integrantes no llena la lista y los demás pueden
    entrar por otra obra suya; si sobran lugares, se llenan reutilizando obras. Luego los
    candidatos se ordenan por profundidad: la relevancia de sus DEPTH obras más afines, con
    descuento (DEPTH_DECAY) para cada obra después de la mejor, para que quien trabaja el
    tema de fondo quede arriba de quien tiene una sola obra parecida. La obra que lo hizo
    candidato queda como evidencia, y sus RELATED_SHOWN obras más afines, en `related`.
    """
    if group_by not in {"person", "lab"}:
        raise ValueError("group_by debe ser 'person' o 'lab'")
    if limit < 1:
        raise ValueError("limit debe ser positivo")
    schema: dict[str, pl.DataType | type[pl.DataType]] = {
        group_by: pl.String,
        "score": pl.Float64,
        "affinity": pl.Float64,
        "matched": pl.String,
        "evidence_title": pl.String,
        "evidence_source": pl.String,
        "evidence_count": pl.UInt32,
        "related": pl.List(pl.String),
    }
    if group_by == "person":
        schema["lab"] = pl.String
    if ranked.is_empty() or index.links.is_empty():
        return pl.DataFrame(schema=schema)

    # Se ordena por papel antes de quitar repetidos: si dos integrantes de un laboratorio
    # firman la misma obra, ese laboratorio la representa con el papel más directo.
    links = (
        index.links.join(ranked.head(EVIDENCE_LIMIT), on="title_id", how="inner")
        .filter(pl.col(group_by).is_not_null())
        .with_columns(role_order=pl.col("role").replace_strict(ROLE_ORDER, default=len(ROLE_ORDER)))
        .sort("rank", "role_order", group_by)
        .unique(subset=["title_id", "source", group_by], keep="first", maintain_order=True)
    )
    if links.is_empty():
        return pl.DataFrame(schema=schema)

    # El doble de candidatos de los que se muestran: la profundidad decide quiénes quedan.
    pool = 2 * limit
    chosen: dict[str, dict] = {}
    for _, work in links.group_by("title_id", maintain_order=True):
        newcomer = next((r for r in work.iter_rows(named=True) if r[group_by] not in chosen), None)
        if newcomer is not None:
            chosen[newcomer[group_by]] = newcomer
        if len(chosen) == pool:
            break
    # Lugares libres: quienes solo aparecen en obras ya usadas, en el orden de esas obras.
    for row in links.iter_rows(named=True):
        if len(chosen) == pool:
            break
        chosen.setdefault(row[group_by], row)
    order = {key: position for position, key in enumerate(chosen)}

    extra = {"lab": pl.col("lab").drop_nulls().first()} if group_by == "person" else {}
    # Una obra cuenta una vez aunque el catálogo la tenga dos veces con otras mayúsculas,
    # acentos, puntuación o guiones (52 obras lo están): si no, sumaría doble en la
    # profundidad. "Support-Decisions" y "Support Decisions" son la misma.
    by_relevance = (
        links.with_columns(work=text.words_expr("title").list.join(" ").str.replace_all("-", " "))
        .sort(["score", "rank"], descending=[True, False])
        .unique(subset=["work", group_by], keep="first", maintain_order=True)
    )
    position = pl.int_range(pl.len()).over(group_by)
    stats = (
        by_relevance.with_columns(
            weight=pl.when(position < DEPTH).then(DEPTH_DECAY**position).otherwise(0.0)
        )
        .group_by(group_by)
        .agg(
            depth=(pl.col("score") * pl.col("weight")).sum(),
            evidence_count=pl.col("work").n_unique().cast(pl.UInt32),
            # "Artículo · título (2024)": el año, cuando el catálogo lo tiene (las tesis no),
            # deja ver si la persona sigue trabajando el tema.
            related=(
                pl.col("source")
                + pl.lit(" · ")
                + pl.col("title")
                + pl.when(pl.col("year").is_not_null())
                .then(pl.lit(" (") + pl.col("year").cast(pl.String) + pl.lit(")"))
                .otherwise(pl.lit(""))
            ).head(RELATED_SHOWN),
            **extra,
        )
    )
    evidence = pl.DataFrame(
        [(key, row["title"], row["source"]) for key, row in chosen.items()],
        schema={group_by: pl.String, "evidence_title": pl.String, "evidence_source": pl.String},
        orient="row",
    )
    grouped = (
        evidence.join(stats, on=group_by, how="left")
        .with_columns(order=pl.col(group_by).replace_strict(order, return_dtype=pl.UInt32))
        .sort(["depth", "order"], descending=[True, False])
        .head(limit)
        .drop("order")
        .rename({"depth": "score"})
        .with_columns(matched=pl.col("evidence_source") + pl.lit(" · ") + pl.col("evidence_title"))
    )
    top = cast(float, grouped["score"].max() or 0.0)
    return grouped.with_columns(
        affinity=(pl.col("score").clip(0, top) / top * 100).round(0) if top > 0 else 0.0
    )
