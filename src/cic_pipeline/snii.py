"""Links CIC research staff to SECIHTI's SNII roster (padrón).

The roster is published on datos.gob.mx (CC BY 4.0), but its server rejects downloads that
do not come from a browser. So it is downloaded by hand and this script only reads it:

    https://www.datos.gob.mx/dataset/sistema_nacional_investigadoras_investigadores_snii_s191
    uv run cic-snii ~/Downloads/s191_snii_2s_2025.csv

It runs on your machine, after cic-export; the VPS never reads the roster.
"""

import re
import sys
from pathlib import Path

import polars as pl

from cic_dashboard.config import data_dir
from cic_dashboard.text import words
from cic_pipeline.storage import publish, snapshot_lock

DATA = data_dir()

IPN = "Instituto Politecnico Nacional"
LEVELS = {"C": "Candidato", "1": "Nivel I", "2": "Nivel II", "3": "Nivel III", "E": "Emérito"}
# The roster marks a term that never ends, such as an emeritus one, with 2099 or later.
NO_END = 2099
# The roster fills a missing surname with "Sin Dato"; it is not part of the name.
FILLER = {"sin", "dato"}
# "s191_snii_2s_2025.csv" is the cut for the second half of 2025; the first half of 2026
# was published as "s191_snii_01s_2026.csv", with a zero that does not change the half.
CUT = re.compile(r"(\d)s_(\d{4})")


def cut_label(path: Path) -> str:
    """The roster's cut from the file name, as "2.º semestre de 2025" (shown to visitors)."""
    found = CUT.search(path.name)
    if not found:
        raise SystemExit(f"Cannot tell the cut from {path.name}; expected something like 2s_2025")
    half, year = found.groups()
    return f"{half}.º semestre de {year}"


def match(people: list[str], roster: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """Each person's SNII record, only when there is no doubt; and what is left to review.

    It searches within the IPN, since the roster does not tell the CIC apart from other
    centers. A person matches a record when they have exactly the same words, without
    accents and without the roster's "Sin Dato" filler: so "Grigori Sidorov" finds "Grigori
    Sidorov Sin Dato", but "Juan Pérez" does not take "Juan Carlos Pérez López", who may be
    someone else. A record claimed by two people is not assigned either, nor one without a
    start date. Whoever is not found stays out of the table: the dashboard never says that
    someone is not in the SNII.
    """
    records = roster_names(roster)
    claims: dict[str, list[tuple[str, dict]]] = {}
    review = []
    for person in people:
        record, problem = find_record(person, records)
        if record is not None:
            claims.setdefault(record["cvu"], []).append((person, record))
        elif problem:
            review.append(f"{person}: {problem}")
    found = []
    for claimants in claims.values():
        if len(claimants) > 1:
            review += [f"{person}: same record as another person" for person, _ in claimants]
            continue
        ((person, record),) = claimants
        row, problem = published_row(person, record)
        if row is None:
            review.append(f"{person}: {problem}")
        else:
            found.append(row)
    schema = {"person": pl.String, "level": pl.String, "start": pl.Int32, "end": pl.Int32}
    return pl.DataFrame(found, schema=schema), review


Record = tuple[set[str], dict]


def roster_names(roster: pl.DataFrame) -> list[Record]:
    """Each IPN record with the words of its full name, without accents or "Sin Dato"."""
    ipn = roster.filter(pl.col("institucion_acreditacion_comision") == IPN)
    return [
        (set(words(f"{r['nombre']} {r['apellido1']} {r['apellido2'] or ''}")) - FILLER, r)
        for r in ipn.iter_rows(named=True)
    ]


def find_record(person: str, records: list[Record]) -> tuple[dict | None, str | None]:
    """The only record with exactly this person's name, or why there is none to trust.

    Returns (record, None) on a match, (None, reason) when it needs a manual review, and
    (None, None) when the person is simply not in the roster.
    """
    name = set(words(person))
    exact = [r for record, r in records if record == name]
    if len(exact) == 1:
        return exact[0], None
    if exact:
        return None, "several records with the same name"
    if any(name < record for record, _ in records):
        return None, "the roster only has longer names"
    return None, None


def published_row(person: str, record: dict) -> tuple[dict | None, str | None]:
    """The snii.parquet row for a matched record, or why it cannot be published."""
    start, end = year(record["inicio_vigencia"]), year(record["fin_vigencia"])
    if start is None:
        return None, "the record has no start date"
    level = LEVELS.get((record["nivel"] or "").strip())
    if level is None:
        # A level code this script does not know yet: flag it instead of aborting the run.
        return None, f"unknown level in the roster ({record['nivel']!r})"
    return {"person": person, "level": level, "start": start, "end": end or None}, None


def year(date: str | None) -> int | None:
    """The year of a roster date ("2025-01-01T00:00:00"); None if missing or open-ended."""
    head = (date or "")[:4]
    if not head.isdigit():
        return None
    return int(head) if int(head) < NO_END else None


def run(path: Path) -> None:
    """Links the roster at `path` to the snapshot's people and publishes snii.parquet.

    Under the lock of data/, from reading the people to publishing: an export in between
    could otherwise leave a link to someone the new snapshot no longer has.
    """
    roster = pl.read_csv(path, infer_schema_length=0)
    with snapshot_lock(DATA):
        people = pl.read_parquet(DATA / "people.parquet").drop_nulls("lab")["person"].to_list()
        found, review = match(people, roster)
        publish({"snii": found.with_columns(cut=pl.lit(cut_label(path)))}, DATA)
    print(f"{found.height} of {len(people)} people in the SNII ({cut_label(path)}).")
    # Nothing was assigned to these people: check them by hand in the roster.
    for line in review:
        print(f"  Review: {line}")


def main(argv: list[str] | None = None) -> None:
    """Entry point of `cic-snii <padrón.csv>`."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise SystemExit(__doc__)
    run(Path(args[0]).expanduser())


if __name__ == "__main__":
    main()
