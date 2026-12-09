"""Vincula al personal investigador del CIC con el padrón del SNII de SECIHTI.

El padrón se publica en datos.gob.mx (CC BY 4.0), pero su servidor rechaza las descargas
que no vienen de un navegador. Por eso se descarga a mano y este script solo lo lee:

    https://www.datos.gob.mx/dataset/sistema_nacional_investigadoras_investigadores_snii_s191
    uv run cic-snii ~/Downloads/s191_snii_2s_2025.csv

Corre en tu máquina, después de cic-export; el VPS nunca lee el padrón.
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
# El padrón marca sin fin a quien no vence, como las personas eméritas: 2099 o más.
NO_END = 2099
# El padrón llena con "Sin Dato" el apellido que falta; no es parte del nombre.
FILLER = {"sin", "dato"}
# "s191_snii_2s_2025.csv" es el corte del segundo semestre de 2025; el del primero de 2026
# se publicó como "s191_snii_01s_2026.csv", con un cero que no cambia el semestre.
CUT = re.compile(r"(\d)s_(\d{4})")


def cut_label(path: Path) -> str:
    """El corte del padrón según el nombre del archivo, como "2.º semestre de 2025"."""
    found = CUT.search(path.name)
    if not found:
        raise SystemExit(f"No reconozco el corte en {path.name}; se espera algo como 2s_2025")
    half, year = found.groups()
    return f"{half}.º semestre de {year}"


def match(people: list[str], roster: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """El registro del SNII de cada persona, solo si no hay duda; y lo que queda por revisar.

    Busca dentro del IPN, porque el padrón no distingue al CIC de los demás centros. Una
    persona coincide con un registro si tienen exactamente las mismas palabras, sin acentos
    y sin el relleno "Sin Dato" del padrón: así "Grigori Sidorov" encuentra "Grigori Sidorov
    Sin Dato", pero "Juan Pérez" no se queda con "Juan Carlos Pérez López", que puede ser otra
    persona. Tampoco se asigna un registro que reclaman dos personas, ni uno sin fecha de
    inicio. Quien no aparece no queda en la tabla: el tablero nunca dice que alguien no está
    en el SNII.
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
            review += [f"{person}: el mismo registro que otra persona" for person, _ in claimants]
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
        return None, "varios registros con el mismo nombre"
    if any(name < record for record, _ in records):
        return None, "solo hay nombres más largos en el padrón"
    return None, None


def published_row(person: str, record: dict) -> tuple[dict | None, str | None]:
    """The snii.parquet row for a matched record, or why it cannot be published."""
    start, end = year(record["inicio_vigencia"]), year(record["fin_vigencia"])
    if start is None:
        return None, "el registro no tiene fecha de inicio"
    level = LEVELS.get((record["nivel"] or "").strip())
    if level is None:
        # A level code this script does not know yet: flag it instead of aborting the run.
        return None, f"nivel desconocido en el padrón ({record['nivel']!r})"
    return {"person": person, "level": level, "start": start, "end": end or None}, None


def year(date: str | None) -> int | None:
    """El año de una fecha del padrón ("2025-01-01T00:00:00"); None si falta o no vence."""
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
    print(f"{found.height} de {len(people)} personas en el SNII ({cut_label(path)}).")
    # No se asignó nada a estas personas: revísalas a mano en el padrón.
    for line in review:
        print(f"  Revisar: {line}")


def main(argv: list[str] | None = None) -> None:
    """Entry point of `cic-snii <padrón.csv>`."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise SystemExit(__doc__)
    run(Path(args[0]).expanduser())


if __name__ == "__main__":
    main()
