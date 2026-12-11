"""Totals and per-lab statistics: theses, outputs, projects and lab pairs."""

import polars as pl

from cic_dashboard.config import current_year


def totals(d: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """The headline figures of Inicio and Acerca de: (metric, value), labels for visitors."""
    return pl.DataFrame(
        {
            "metric": [
                "Personas investigadoras",
                "Laboratorios",
                "Tesis",
                "Proyectos",
                "Artículos y congresos",
            ],
            "value": [
                d["people"].drop_nulls("lab").height,
                d["labs"].height,
                d["theses"].height,
                d["projects"].height,
                d["outputs"].height,
            ],
        }
    )


def outputs_by_year(d: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Outputs per year and kind, once overall (null lab) and once per lab."""
    dated = d["outputs"].drop_nulls("year")
    overall = dated.group_by("year", "kind").agg(outputs=pl.len())
    per_lab = (
        dated.join(d["output_labs"], on="product_id")
        .group_by("year", "kind", "lab")
        .agg(outputs=pl.len())
    )
    return pl.concat([overall, per_lab], how="diagonal_relaxed").sort("year")


def lab_stats(d: dict[str, pl.DataFrame]) -> pl.DataFrame:
    return (
        d["labs"]
        .select("lab")
        .join(
            d["people"].drop_nulls("lab").group_by("lab").agg(researchers=pl.len()),
            on="lab",
            how="left",
        )
        .join(
            d["theses"]
            .drop_nulls("lab")
            .group_by("lab")
            .agg(theses=pl.len(), doctorate=(pl.col("level") == "Doctorado").sum()),
            on="lab",
            how="left",
        )
        .join(
            d["output_labs"]
            .join(d["outputs"], on="product_id")
            .group_by("lab")
            .agg(
                outputs=pl.len(),
                recent_outputs=(pl.col("year") > current_year() - 5).sum(),
            ),
            on="lab",
            how="left",
        )
        .join(d["project_labs"].group_by("lab").agg(projects=pl.len()), on="lab", how="left")
        .fill_null(0)
        .with_columns(
            outputs_per_researcher=pl.when(pl.col("researchers") > 0).then(
                (pl.col("outputs") / pl.col("researchers")).round(1)
            ),
            doctorate_share=pl.when(pl.col("theses") > 0).then(
                pl.col("doctorate") / pl.col("theses")
            ),
        )
    )


def lab_pairs(d: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Items shared by each pair of labs, per kind of link."""

    def shared(item_labs: pl.DataFrame, key: str) -> pl.DataFrame:
        return (
            item_labs.select(key, lab_a="lab")
            .join(item_labs.select(key, lab_b="lab"), on=key)
            .filter(pl.col("lab_a") != pl.col("lab_b"))
            .group_by("lab_a", "lab_b")
            .agg(items=pl.col(key).n_unique())
        )

    advisor_pairs = (
        d["participations"]
        .filter(pl.col("role") == "Director 2")
        .join(d["people"].select("person_id", lab_b="lab"), on="person_id")
        .join(d["theses"].select("thesis_id", lab_a="lab"), on="thesis_id")
        .drop_nulls(["lab_a", "lab_b"])
        .group_by("lab_a", "lab_b")
        .agg(items=pl.col("thesis_id").n_unique())
    )
    return pl.concat(
        [
            shared(d["output_labs"], "product_id").with_columns(
                link=pl.lit("Artículos y congresos")
            ),
            shared(d["project_labs"], "project_id").with_columns(link=pl.lit("Proyectos")),
            advisor_pairs.with_columns(link=pl.lit("Codirección de tesis")),
        ]
    )


def project_stats(d: dict[str, pl.DataFrame]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Projects per lab, year and scope, and per lab, year and team size.

    `lab` is null in the all-labs rows, so a project of two labs counts only once
    there.
    """
    lab_count = d["project_labs"].group_by("project_id").agg(labs=pl.len())
    team = d["project_members"].group_by("project_id").agg(members=pl.len())
    items = (
        d["projects"]
        .select("project_id", "year")
        .join(lab_count, on="project_id", how="left")
        .join(team, on="project_id", how="left")
        .with_columns(
            scope=pl.when(pl.col("labs") > 1)
            .then(pl.lit("Varios laboratorios"))
            .otherwise(pl.lit("Un laboratorio")),
            members=pl.col("members").fill_null(0),
        )
    )
    with_lab = pl.concat(
        [
            items.with_columns(lab=pl.lit(None, dtype=pl.String)),
            items.join(d["project_labs"].select("project_id", "lab"), on="project_id"),
        ]
    )
    by_scope = with_lab.group_by("lab", "year", "scope").agg(projects=pl.len())
    by_team = with_lab.group_by("lab", "year", "members").agg(projects=pl.len())
    return by_scope, by_team
