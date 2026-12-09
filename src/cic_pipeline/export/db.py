"""Reads the CIC catalog in one read-only transaction (needs the database: --group export)."""

import os
from typing import Any

import polars as pl
import psycopg

from cic_pipeline.export.labels import COMMITTEE, KINDS, LEVELS

PG: dict[str, Any] = {
    "host": os.environ.get("POSTGRES_HOST", "localhost"),
    "port": int(os.environ.get("POSTGRES_PORT", "5432")),
    "user": os.environ.get("POSTGRES_USER", "theiss"),
    # Sin valor por defecto: la contraseña vive en .env, nunca en el código.
    "password": os.environ.get("POSTGRES_PASSWORD"),
    "dbname": os.environ.get("POSTGRES_DB", "cic_scrape"),
}


def connect() -> psycopg.Connection:
    """A read-only connection whose queries all see the same moment of the database.

    REPEATABLE READ fixes one snapshot of the database for the whole transaction: if the
    catalog is reloaded while the export reads it, every table still comes from the same
    state, instead of mixing the old and the new.
    """
    conn = psycopg.connect(**PG, options="-c statement_timeout=20000")
    conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    conn.read_only = True
    return conn


def query(conn: psycopg.Connection, sql: str) -> pl.DataFrame:
    """One query inside the export's transaction, as a Polars DataFrame."""
    cursor = conn.execute(sql)
    columns = [column.name for column in cursor.description or []]
    return pl.DataFrame(cursor.fetchall(), schema=columns, orient="row")


def load() -> dict[str, pl.DataFrame]:
    """Every record-level table, read in one transaction. They stay in memory, never written."""
    with connect() as conn, conn.transaction():
        return read_catalog(conn)


def read_catalog(conn: psycopg.Connection) -> dict[str, pl.DataFrame]:
    """Tablas a nivel de registro, leídas con `conn`."""
    # Algunos nombres repiten el prefijo ("Laboratorio Laboratorio de ...").
    short_lab = pl.col("lab").str.replace(r"^(Laboratorio\s+)+(de\s+|del\s+)?", "")
    labs = query(conn, "SELECT id AS lab_id, name AS lab FROM catalog.laboratory").with_columns(
        lab=short_lab
    )
    lab_name = labs.select("lab_id", "lab")

    # Sin numerar a los homónimos: build() lo hace con las personas que sí aparecen.
    people = query(
        conn,
        """
        SELECT p.id AS person_id, p.display_name AS person,
               (array_agg(pa.laboratory_id ORDER BY pa.is_primary DESC))[1] AS lab_id
        FROM catalog.person p
        LEFT JOIN catalog.person_affiliation pa ON pa.person_id = p.id
        GROUP BY p.id, p.display_name
        """,
    ).join(lab_name, on="lab_id", how="left")

    theses = query(
        conn,
        """
        SELECT t.id AS thesis_id, t.title, pr.level::text AS level,
               tp.assigned_laboratory_id AS lab_id
        FROM catalog.thesis t
        LEFT JOIN catalog.program pr ON pr.code = t.program_code
        LEFT JOIN catalog.thesis_participant tp
               ON tp.thesis_id = t.id AND tp.role = 'primary_advisor'
        """,
    ).with_columns(pl.col("level").replace_strict(LEVELS, default=None))
    theses = theses.join(lab_name, on="lab_id", how="left")

    # Una fila por (tesis, persona) con su rol más fuerte: la lista del comité
    # en la página de la tesis también nombra a los directores.
    participations = query(
        conn,
        """
        SELECT tp.thesis_id, tp.person_id,
               min(CASE tp.role WHEN 'primary_advisor' THEN 1
                                WHEN 'co_advisor' THEN 2
                                ELSE 3 END) AS strength
        FROM catalog.thesis_participant tp
        WHERE tp.role <> 'unknown'
        GROUP BY tp.thesis_id, tp.person_id
        """,
    ).with_columns(
        role=pl.col("strength").replace_strict(
            {1: "Director 1", 2: "Director 2", 3: COMMITTEE}, return_dtype=pl.String
        )
    )

    outputs = query(
        conn,
        """
        SELECT rp.id AS product_id, rp.title, rp.kind::text AS kind,
               rp.year::int AS year, v.name AS venue
        FROM catalog.research_product rp
        LEFT JOIN catalog.venue v ON v.id = rp.venue_id
        """,
    ).with_columns(pl.col("kind").replace_strict(KINDS, default="Otro"))
    output_labs = query(
        conn, "SELECT product_id, laboratory_id AS lab_id FROM catalog.product_laboratory"
    ).join(lab_name, on="lab_id")
    output_authors = query(
        conn, "SELECT DISTINCT product_id, person_id FROM catalog.product_author"
    )

    projects = query(
        conn, "SELECT id AS project_id, title, year::int AS year FROM catalog.research_project"
    )
    project_labs = query(
        conn, "SELECT project_id, laboratory_id AS lab_id FROM catalog.project_laboratory"
    ).join(lab_name, on="lab_id")
    project_members = query(conn, "SELECT project_id, person_id, role FROM catalog.project_member")

    return {
        "labs": labs,
        "people": people,
        "theses": theses,
        "participations": participations,
        "outputs": outputs,
        "output_labs": output_labs,
        "output_authors": output_authors,
        "projects": projects,
        "project_labs": project_labs,
        "project_members": project_members,
    }
