"""Builds the dashboard snapshot: Parquet files from the CIC catalog.

Everything this script writes is aggregated: counts per year, lab, role, venue or
term. The only exceptions are the titles of the research staff's articles,
conference papers and projects, and thesis titles with their directors and
committee. No id or student name leaves (the catalog does not store the
student), so the data/ folder can be copied to a public server.

It runs where the database is reachable:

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
# data/ tables that other scripts write after the export: openalex.py, title_index.py and
# snii.py. A new export does not delete them; the title index also holds the vectors
# title_index.py reuses so they are not paid for twice, and snii.parquet comes from a
# roster downloaded by hand.
OTHER_WRITERS = ("openalex_", "title_embeddings", "snii")


def build(d: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Every aggregated table, built from the record-level tables."""
    # A future year is a data-entry error: it must not move totals or trends. Its labs,
    # authors and teams go too, or they would still count in pairs and topics.
    known = pl.col("year").is_null() | (pl.col("year") <= current_year())
    outputs = d["outputs"].filter(known)
    projects = d["projects"].filter(known)
    kept, kept_projects = outputs.select("product_id"), projects.select("project_id")
    output_authors = d["output_authors"].join(kept, on="product_id", how="semi")
    project_members = d["project_members"].join(kept_projects, on="project_id", how="semi")
    # Namesakes are numbered after dropping future rows and empty profiles (see active_people).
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
            "POSTGRES_PASSWORD is missing. Copy .env.example to .env, put the password of "
            f"your {PG['dbname']} database there and run `uv run --env-file .env --group export "
            "cic-export` (see the README)."
        )
    with snapshot_lock(OUT):
        tables = build(load())
        write(tables, OUT)
    for name, frame in tables.items():
        print(f"{name:>18}: {frame.height:>7,} rows")
    print(f"Snapshot written to {OUT} ({datetime.date.today()})")
    if OUT.resolve() != DEFAULT_DATA_DIR.resolve():
        # deploy/sync.sh publishes data/ only: say so before someone syncs the old snapshot.
        print(
            f"Note: CIC_DATA_DIR points to {OUT}; deploy/sync.sh publishes data/, not this folder."
        )


if __name__ == "__main__":
    main()
