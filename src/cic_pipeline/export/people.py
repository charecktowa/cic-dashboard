"""Who appears in the snapshot, under which name, and each person's profile."""

from collections import Counter

import polars as pl

from cic_pipeline.export.labels import COMMITTEE

# Someone without a CIC lab is included if they took part in at least this many theses.
MIN_EXTERNAL_THESES = 3
TOP_COLLABORATORS = 10


def label_homonyms(people: pl.DataFrame) -> pl.DataFrame:
    """A distinct name per person: namesakes get a " (n)" suffix.

    The name is each person's key in the snapshot, which publishes no ids. The suffix
    follows `person_id` order, so the same person keeps their number across exports, and
    it skips names that already exist: someone could literally be called "Ana López (2)".
    """
    people = people.sort("person_id")
    names = people["person"].to_list()
    counts = Counter(names)
    taken = {name for name, n in counts.items() if n == 1}
    labels = []
    for name in names:
        if name is None or counts[name] == 1:
            labels.append(name)
            continue
        n = 1
        while f"{name} ({n})" in taken:
            n += 1
        taken.add(f"{name} ({n})")
        labels.append(f"{name} ({n})")
    return people.with_columns(person=pl.Series(labels, dtype=pl.String))


def active_people(people: pl.DataFrame, *links: pl.DataFrame) -> pl.DataFrame:
    """Whoever has a lab or appears in some thesis, output or project.

    A profile with none of that is not shown on the dashboard, but it would still take a
    namesake's plain name: the CIC site once published two pages for the same person, and
    without this filter the real advisor became "Nombre (3)".
    """
    linked = pl.concat([link.select("person_id") for link in links]).unique()
    return people.filter(
        pl.col("lab").is_not_null() | pl.col("person_id").is_in(linked["person_id"].implode())
    )


def people_profiles(d: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Aggregated profile of each researcher or frequent advisor."""
    roles = d["participations"].join(d["theses"].select("thesis_id", "level"), on="thesis_id")
    by_role = roles.group_by("person_id").agg(
        director_1=(pl.col("role") == "Director 1").sum(),
        director_2=(pl.col("role") == "Director 2").sum(),
        committee=(pl.col("role") == COMMITTEE).sum(),
        masters=(pl.col("level") == "Maestría").sum(),
        doctorate=(pl.col("level") == "Doctorado").sum(),
        theses=pl.len(),
    )
    authored = (
        d["output_authors"]
        .join(d["outputs"].select("product_id", "year", "kind"), on="product_id")
        .group_by("person_id")
        .agg(
            outputs=pl.len(),
            articles=(pl.col("kind") == "Artículo").sum(),
            conferences=(pl.col("kind") == "Congreso").sum(),
            first_year=pl.min("year"),
            last_year=pl.max("year"),
        )
    )
    led = (
        d["project_members"]
        .group_by("person_id")
        .agg(projects=pl.len(), projects_led=(pl.col("role") == "Responsable técnico").sum())
    )
    profiles = (
        d["people"]
        .select("person_id", "person", "lab")
        .join(by_role, on="person_id", how="left")
        .join(authored, on="person_id", how="left")
        .join(led, on="person_id", how="left")
        .with_columns(
            pl.exclude("person_id", "person", "lab", "first_year", "last_year").fill_null(0)
        )
        .filter(pl.col("lab").is_not_null() | (pl.col("theses") >= MIN_EXTERNAL_THESES))
    )
    kept = profiles.select("person_id", "person")

    person_year = (
        d["output_authors"]
        .join(kept, on="person_id")
        .join(d["outputs"].select("product_id", "year", "kind"), on="product_id")
        .drop_nulls("year")
        .group_by("person", "year", "kind")
        .agg(outputs=pl.len())
    )
    advisor_roles = (
        roles.join(kept, on="person_id")
        .drop_nulls("level")
        .group_by("person", "level", "role")
        .agg(theses=pl.len())
    )

    # Who shares theses with whom (as director or on the committee).
    pairs = (
        d["participations"]
        .join(kept, on="person_id")
        .select("thesis_id", "person")
        .join(
            d["participations"].join(kept, on="person_id").select("thesis_id", other="person"),
            on="thesis_id",
        )
        .filter(pl.col("person") != pl.col("other"))
        .group_by("person", "other")
        .agg(theses=pl.len())
        # The name breaks ties: without it, each person's top list would change between exports.
        .sort(["theses", "other"], descending=[True, False])
        .group_by("person", maintain_order=True)
        .head(TOP_COLLABORATORS)
    )
    return {
        "people": profiles.drop("person_id"),
        "person_year": person_year,
        "advisor_roles": advisor_roles,
        "person_pairs": pairs,
    }
