"""Construye la instantánea del tablero: archivos Parquet del catálogo CIC.

Todo lo que escribe este script está agregado: conteos por año, laboratorio,
rol, revista o término. Las únicas excepciones son los títulos de artículos,
congresos y proyectos del personal investigador, y los de tesis con sus
directores y comité. No sale ningún id ni nombre de estudiante (el catálogo no
guarda al alumno), así que la carpeta data/ se puede copiar a un servidor
público.

Se ejecuta donde la base de datos es accesible:

    uv run --env-file .env --group export cic-export
"""

import datetime
import uuid
from pathlib import Path

import polars as pl

from cic_dashboard.config import DEFAULT_DATA_DIR, current_year, data_dir
from cic_pipeline.export import venues as venue_tables
from cic_pipeline.export.db import PG, load
from cic_pipeline.export.people import active_people, label_homonyms, people_profiles
from cic_pipeline.export.stats import lab_pairs, lab_stats, outputs_by_year, project_stats, totals
from cic_pipeline.export.terms import documents, term_tables
from cic_pipeline.export.titles import output_titles, project_titles, thesis_titles
from cic_pipeline.storage import publish, snapshot_lock

# Same override as the app and the other scripts.
OUT = data_dir()
# Tablas de data/ que escriben otros scripts después de exportar: openalex.py,
# title_index.py y snii.py. Una exportación nueva no las borra; el índice de títulos,
# además, guarda los vectores que title_index.py reutiliza para no volver a pagarlos, y
# snii.parquet sale de un padrón que se descarga a mano.
OTHER_WRITERS = ("openalex_", "title_embeddings", "snii")


def build(d: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Todas las tablas agregadas a partir de las tablas a nivel de registro."""
    # Un año futuro es un error de captura: no debe mover totales ni tendencias. Sus
    # laboratorios, autores y equipos también se van, o seguirían contando en pares y temas.
    known = pl.col("year").is_null() | (pl.col("year") <= current_year())
    outputs = d["outputs"].filter(known)
    projects = d["projects"].filter(known)
    kept, kept_projects = outputs.select("product_id"), projects.select("project_id")
    output_authors = d["output_authors"].join(kept, on="product_id", how="semi")
    project_members = d["project_members"].join(kept_projects, on="project_id", how="semi")
    # Los homónimos se numeran ya sin lo futuro y sin perfiles vacíos (ver active_people).
    people = label_homonyms(
        active_people(d["people"], d["participations"], output_authors, project_members)
    )
    d = {
        **d,
        "people": people,
        "outputs": outputs,
        "output_labs": d["output_labs"].join(kept, on="product_id", how="semi"),
        "output_authors": output_authors,
        "projects": projects,
        "project_labs": d["project_labs"].join(kept_projects, on="project_id", how="semi"),
        "project_members": project_members,
    }
    profiles = people_profiles(d)
    docs = documents(d)
    by_scope, by_team = project_stats(d)
    tables = {
        "meta": pl.DataFrame(
            {
                "snapshot": [datetime.date.today()],
                "titles": [docs["docs"].height],
                # Tells two exports of the same day apart; a random token, not a catalog id.
                # The title index records it, and the app does not use an index built from
                # another export.
                "generation": [uuid.uuid4().hex],
            }
        ),
        "totals": totals(d),
        "outputs_by_year": outputs_by_year(d),
        "lab_stats": lab_stats(d),
        **profiles,
        "lab_pairs": lab_pairs(d),
        "projects_by_scope": by_scope,
        "projects_by_team": by_team,
        "venues": venue_tables.venues(d),
        "person_venues": venue_tables.person_venues(d, profiles["people"].select("person")),
        "output_titles": output_titles(d),
        "project_titles": project_titles(d),
        "thesis_titles": thesis_titles(d, profiles["people"].select("person")),
        **term_tables(
            docs["docs"],
            docs["doc_labs"],
            docs["doc_people"],
            d["people"],
            profiles["people"].select("person"),
        ),
    }
    return tables


def write(tables: dict[str, pl.DataFrame], out: Path) -> None:
    """Replaces the snapshot in `out` with these tables. Call it inside snapshot_lock().

    A failure halfway leaves the previous snapshot intact (see storage.publish). Files from
    OTHER_WRITERS come from other steps and do not depend on this export: only what the new
    snapshot no longer has is deleted.
    """
    publish(tables, out, prune=lambda name: not name.startswith(OTHER_WRITERS))


def main() -> None:
    if not PG["password"]:
        raise SystemExit(
            "Falta POSTGRES_PASSWORD. Copia .env.example a .env, escribe ahí la contraseña de "
            f"tu base {PG['dbname']} y corre con `uv run --env-file .env --group export "
            "cic-export` (ver README)."
        )
    with snapshot_lock(OUT):
        tables = build(load())
        write(tables, OUT)
    for name, frame in tables.items():
        print(f"{name:>18}: {frame.height:>7,} filas")
    print(f"Instantánea escrita en {OUT} ({datetime.date.today()})")
    if OUT.resolve() != DEFAULT_DATA_DIR.resolve():
        # deploy/sync.sh publishes data/ only: say so before someone syncs the old snapshot.
        print(f"Aviso: CIC_DATA_DIR apunta a {OUT}; deploy/sync.sh publica data/, no esta carpeta.")


if __name__ == "__main__":
    main()
