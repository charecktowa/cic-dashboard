"""The only titles the snapshot publishes: staff outputs, projects and theses (no students)."""

import polars as pl

from cic_pipeline.export.labels import COMMITTEE, KINDS


def output_titles(d: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Titles of the research staff's articles and conference papers.

    Only staff publications, which are already public and carry their name on the CIC
    site; projects and theses go separately (project_titles, thesis_titles). Someone
    without a lab (an external advisor) does not appear, even if they sign an output.
    """
    staff = d["people"].drop_nulls("lab").select("person_id", "person")
    return (
        d["output_authors"]
        .join(d["outputs"].select("product_id", "title", "year", "kind"), on="product_id")
        .join(staff, on="person_id")
        .filter(
            pl.col("kind").is_in(list(KINDS.values()))
            & pl.col("title").is_not_null()
            & (pl.col("title").str.len_chars() > 0)
        )
        # Two outputs with the same title, year and kind are still two: the profile
        # counts them separately and the list must match that count.
        .unique(["person_id", "product_id"])
        .sort(["person", "year", "title"], descending=[False, True, False], nulls_last=True)
        .select("person", "title", "year", "kind")
    )


def project_titles(d: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Titles of the research staff's projects, with their years and each person's role.

    A project recorded over several years (the same title, ignoring case) appears once
    with all its years, and with the title and role of its latest record: someone can go
    from collaborator to technical lead. As in output_titles, someone without a CIC lab
    does not appear.
    """
    staff = d["people"].drop_nulls("lab").select("person_id", "person")
    title = pl.col("title").str.strip_chars()
    return (
        d["project_members"]
        .join(d["projects"].select("project_id", "title", "year"), on="project_id")
        .join(staff, on="person_id")
        .filter(title.str.len_chars() > 0)
        .with_columns(key=title.str.to_lowercase(), role=pl.col("role").fill_null("Indefinido"))
        .group_by("person", "key")
        # Title and role of the latest record; the value itself breaks ties so the pick
        # does not change between exports.
        .agg(
            title=title.sort_by(["year", title], descending=[True, False], nulls_last=True).first(),
            role=pl.col("role")
            .sort_by(["year", "role"], descending=[True, False], nulls_last=True)
            .first(),
            years=pl.col("year").drop_nulls().unique().sort(),
        )
        .with_columns(last=pl.col("years").list.max())
        .sort(["person", "last", "title"], descending=[False, True, False], nulls_last=True)
        .select("person", "title", "years", "role")
    )


def thesis_titles(d: dict[str, pl.DataFrame], kept: pl.DataFrame) -> pl.DataFrame:
    """Thesis titles with their level, lab, directors and committee; never the student.

    The catalog does not store the student, so there is no way for it to leak. Only people
    already on the dashboard (`kept`) are named; the other participants, such as faculty
    no longer at the CIC, are only counted in `others`. Each person counts once per thesis,
    with their strongest role.
    """
    named = d["people"].select("person_id", "person").join(kept, on="person")
    person = pl.col("person")
    roles = (
        d["participations"]
        .join(named, on="person_id", how="left")
        .group_by("thesis_id")
        .agg(
            director_1=person.filter(pl.col("role") == "Director 1").first(),
            director_2=person.filter(pl.col("role") == "Director 2").first(),
            committee=person.filter(pl.col("role") == COMMITTEE).drop_nulls().sort(),
            others=person.is_null().sum(),
        )
    )
    return (
        d["theses"]
        .select("thesis_id", "title", "level", "lab")
        .filter(pl.col("title").str.strip_chars().str.len_chars() > 0)
        .join(roles, on="thesis_id", how="left")
        .with_columns(pl.col("others").fill_null(0))
        .sort("title")
        .drop("thesis_id")
    )
