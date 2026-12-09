"""Who appears in the snapshot, under which name, and each person's profile."""

from collections import Counter

import polars as pl

from cic_pipeline.export.labels import COMMITTEE

# Quien no tiene laboratorio en el CIC entra si participó en al menos estas tesis.
MIN_EXTERNAL_THESES = 3
TOP_COLLABORATORS = 10


def label_homonyms(people: pl.DataFrame) -> pl.DataFrame:
    """Un nombre distinto por persona: los homónimos llevan un sufijo " (n)".

    El nombre es la llave de cada persona en la instantánea, que no publica ids. El
    sufijo sigue el orden de `person_id`, así que la misma persona conserva su número
    entre exportaciones, y salta los nombres que ya existen: otra persona podría
    llamarse literalmente "Ana López (2)".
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
    """Quien tiene laboratorio o aparece en alguna tesis, producto o proyecto.

    Un perfil sin nada de eso no sale en el tablero, pero sí le quitaría su nombre a un
    homónimo: el sitio del CIC llegó a publicar dos páginas con la misma persona, y sin
    este filtro el asesor real pasaba a llamarse "Nombre (3)".
    """
    linked = pl.concat([link.select("person_id") for link in links]).unique()
    return people.filter(
        pl.col("lab").is_not_null() | pl.col("person_id").is_in(linked["person_id"].implode())
    )


def people_profiles(d: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Perfil agregado de cada persona investigadora o asesora frecuente."""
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

    # Quién coincide con quién en las mismas tesis (como director o en el comité).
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
        # El nombre desempata: sin él, el top de cada persona cambiaría entre exportaciones.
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
