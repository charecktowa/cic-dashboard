"""The only titles the snapshot publishes: staff outputs, projects and theses (no students)."""

import polars as pl

from cic_pipeline.export.labels import COMMITTEE, KINDS


def output_titles(d: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Títulos de artículos y congresos del personal investigador.

    Solo publicaciones del personal investigador, que ya son públicas y llevan su nombre en
    el sitio del CIC; los proyectos y las tesis van aparte (project_titles, thesis_titles).
    Quien no tiene laboratorio (un asesor externo) no aparece, aunque firme un producto.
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
        # Dos productos con el mismo título, año y tipo siguen siendo dos: el perfil
        # los cuenta por separado y la lista debe coincidir con ese conteo.
        .unique(["person_id", "product_id"])
        .sort(["person", "year", "title"], descending=[False, True, False], nulls_last=True)
        .select("person", "title", "year", "kind")
    )


def project_titles(d: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Títulos de los proyectos del personal investigador, con sus años y el rol de cada uno.

    Un proyecto registrado en varios años (el mismo título, sin importar mayúsculas)
    aparece una vez con todos sus años, y con el título y el rol de su registro más
    reciente: alguien puede pasar de colaborador a responsable técnico. Como en
    output_titles, quien no tiene laboratorio en el CIC no aparece.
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
        # Título y rol del registro más reciente; el propio valor desempata para que el
        # elegido no cambie entre exportaciones.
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
    """Títulos de tesis con su nivel, laboratorio, directores y comité; nunca el alumno.

    El catálogo no guarda al alumno, así que no hay forma de que salga. Solo se nombra a
    quien ya aparece en el tablero (`kept`); el resto de quienes participaron, como
    profesores que ya no están en el CIC, solo se cuenta en `others`. Cada persona cuenta
    una vez por tesis, con su rol más fuerte.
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
