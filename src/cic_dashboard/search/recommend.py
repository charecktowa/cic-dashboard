"""The best-ranked works, grouped as evidence by person or by lab."""

from typing import cast

import polars as pl

from cic_dashboard import text
from cic_dashboard.search.index import TitleIndex

EVIDENCE_LIMIT = 100
# An advisor's depth adds the relevance of their DEPTH closest works: the best in full, the
# second at half and the third at a quarter. It rewards working the topic in depth, without
# winning by having hundreds of titles.
DEPTH = 3
DEPTH_DECAY = 0.5
# The reranker gives 0.75 to works that only touch the idea and 0.88 to one about it: added as
# they are, three of the first beat the second. Raised to this power, the closer work weighs
# more (0.60 against 0.32). On 45 topics with known works (2026-12-24), the people shown who do
# work on the topic went from 77% to 81% of those who could be.
SHARPNESS = 4
# How many related works are shown per advisor or lab.
RELATED_SHOWN = 5
# Who represents a work with several members: the most direct role first.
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
    pool: int | None = None,
) -> pl.DataFrame:
    """Groups the most relevant titles by person or by lab.

    Candidates are picked first: works are walked from the best-ranked (lowest `rank`) down,
    and each work backs a single new group, the one with the most direct role (ROLE_ORDER).
    That way a work with several members does not fill the list, and the others can come in
    through another of their works; spare places are filled by reusing works. Candidates
    are then sorted by depth: the relevance of their DEPTH closest works, sharpened (SHARPNESS)
    and discounted (DEPTH_DECAY) for each work after the best, so someone who works the topic
    in depth ranks above someone with a single similar work. The work that made them a
    candidate stays as evidence, and their RELATED_SHOWN closest works go in `related`. A lab's
    works also say who took part, from any lab and the most direct role first:
    `evidence_people` and, for each work in `related`, `related_people`.

    `pool` is how many candidates compete, twice `limit` unless given. It decides who comes
    first, so a longer list is asked for with the same pool: raising `limit` alone would also
    change its first rows.
    """
    if group_by not in {"person", "lab"}:
        raise ValueError("group_by must be 'person' or 'lab'")
    if limit < 1:
        raise ValueError("limit must be positive")
    if pool is None:
        # Twice as many candidates as are shown: depth decides who stays.
        pool = 2 * limit
    if ranked.is_empty() or index.links.is_empty():
        return empty_result(group_by)

    # Sorted by role before dropping repeats: if two members of a lab sign the same work,
    # the lab represents it with the most direct role.
    links = (
        index.links.join(ranked.head(EVIDENCE_LIMIT), on="title_id", how="inner")
        .with_columns(role_order=pl.col("role").replace_strict(ROLE_ORDER, default=len(ROLE_ORDER)))
        .sort("rank", "role_order", group_by, "person")
    )
    work = ["title_id", "source"]
    # Of every lab: naming only this lab's made the others' own work look like not theirs.
    people = links.group_by(work).agg(
        people=pl.col("person").drop_nulls().unique(maintain_order=True)
    )
    links = (
        links.filter(pl.col(group_by).is_not_null())
        .unique(subset=[*work, group_by], keep="first", maintain_order=True)
        .join(people, on=work, how="left", maintain_order="left")
    )
    if links.is_empty():
        return empty_result(group_by)

    chosen = pick_candidates(links, group_by, pool=pool)
    order = {key: position for position, key in enumerate(chosen)}
    stats = depth_stats(links, group_by)
    evidence = pl.DataFrame(
        [(key, row["title"], row["source"], row["people"]) for key, row in chosen.items()],
        schema={
            group_by: pl.String,
            "evidence_title": pl.String,
            "evidence_source": pl.String,
            "evidence_people": pl.List(pl.String),
        },
        orient="row",
    )
    if group_by == "person":
        evidence = evidence.drop("evidence_people")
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


def empty_result(group_by: str) -> pl.DataFrame:
    """No recommendation: recommend()'s columns, without rows."""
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
    else:
        schema["evidence_people"] = pl.List(pl.String)
        schema["related_people"] = pl.List(pl.List(pl.String))
    return pl.DataFrame(schema=schema)


def pick_candidates(links: pl.DataFrame, group_by: str, *, pool: int) -> dict[str, dict]:
    """Up to `pool` groups, each with the work that made it a candidate, in rank order.

    Each work backs a single new group (its first row not chosen yet: `links` comes sorted by
    rank and role). Spare places go to those who only appear in works already used, in those
    works' order.
    """
    chosen: dict[str, dict] = {}
    for _, work in links.group_by("title_id", maintain_order=True):
        newcomer = next((r for r in work.iter_rows(named=True) if r[group_by] not in chosen), None)
        if newcomer is not None:
            chosen[newcomer[group_by]] = newcomer
        if len(chosen) == pool:
            return chosen
    for row in links.iter_rows(named=True):
        if len(chosen) == pool:
            break
        chosen.setdefault(row[group_by], row)
    return chosen


def depth_stats(links: pl.DataFrame, group_by: str) -> pl.DataFrame:
    """Per group: depth (discounted relevance of its DEPTH closest works), distinct works and
    the RELATED_SHOWN closest ones; for people, also their lab, and for labs, who took part in
    each of those works."""
    if group_by == "person":
        extra = {"lab": pl.col("lab").drop_nulls().first()}
    else:
        extra = {"related_people": pl.col("people").head(RELATED_SHOWN)}
    # A work counts once even if the catalog has it twice with different case, accents,
    # punctuation or hyphens (52 works do): otherwise it would count twice toward depth.
    # "Support-Decisions" and "Support Decisions" are the same.
    by_relevance = (
        links.with_columns(work=text.words_expr("title").list.join(" ").str.replace_all("-", " "))
        .sort(["score", "rank"], descending=[True, False])
        .unique(subset=["work", group_by], keep="first", maintain_order=True)
    )
    position = pl.int_range(pl.len()).over(group_by)
    return (
        by_relevance.with_columns(
            weight=pl.when(position < DEPTH).then(DEPTH_DECAY**position).otherwise(0.0)
        )
        .group_by(group_by)
        .agg(
            # Clipped: a cosine below 0 would come out positive from an even power.
            depth=(pl.col("score").clip(lower_bound=0) ** SHARPNESS * pl.col("weight")).sum(),
            evidence_count=pl.col("work").n_unique().cast(pl.UInt32),
            # "Artículo · título (2024)": the year, when the catalog has it (theses do not),
            # shows whether the person still works on the topic.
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
