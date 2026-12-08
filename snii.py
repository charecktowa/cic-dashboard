"""Vincula al personal investigador del CIC con el padrón del SNII de SECIHTI.

El padrón se publica en datos.gob.mx (CC BY 4.0), pero su servidor rechaza las descargas
que no vienen de un navegador. Por eso se descarga a mano y este script solo lo lee:

    https://www.datos.gob.mx/dataset/sistema_nacional_investigadoras_investigadores_snii_s191
    uv run python snii.py ~/Downloads/s191_snii_2s_2025.csv

Corre en tu máquina, después de export.py; el VPS nunca lee el padrón.
"""

import os
import re
import sys
from pathlib import Path

import polars as pl

from text import words

DATA = Path(os.environ.get("CIC_DATA_DIR", Path(__file__).parent / "data"))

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
    ipn = roster.filter(pl.col("institucion_acreditacion_comision") == IPN)
    records = [
        (set(words(f"{r['nombre']} {r['apellido1']} {r['apellido2'] or ''}")) - FILLER, r)
        for r in ipn.iter_rows(named=True)
    ]
    claims: dict[str, list[tuple[str, dict]]] = {}
    review = []
    for person in people:
        name = set(words(person))
        exact = [r for record, r in records if record == name]
        partial = [r for record, r in records if name < record]
        if len(exact) == 1:
            claims.setdefault(exact[0]["cvu"], []).append((person, exact[0]))
        elif exact:
            review.append(f"{person}: varios registros con el mismo nombre")
        elif partial:
            review.append(f"{person}: solo hay nombres más largos en el padrón")
    found = []
    for claimants in claims.values():
        if len(claimants) > 1:
            review += [f"{person}: el mismo registro que otra persona" for person, _ in claimants]
            continue
        ((person, r),) = claimants
        start, end = year(r["inicio_vigencia"]), year(r["fin_vigencia"])
        if start is None:
            review.append(f"{person}: el registro no tiene fecha de inicio")
            continue
        level = LEVELS.get((r["nivel"] or "").strip())
        if level is None:
            # A level code this script does not know yet: flag it instead of aborting the run.
            review.append(f"{person}: nivel desconocido en el padrón ({r['nivel']!r})")
            continue
        found.append(
            {"person": person, "level": level, "start": start, "end": end if end else None}
        )
    schema = {"person": pl.String, "level": pl.String, "start": pl.Int32, "end": pl.Int32}
    return pl.DataFrame(found, schema=schema), review


def year(date: str | None) -> int | None:
    """El año de una fecha del padrón ("2025-01-01T00:00:00"); None si falta o no vence."""
    head = (date or "")[:4]
    if not head.isdigit():
        return None
    return int(head) if int(head) < NO_END else None


def main(path: Path) -> None:
    people = pl.read_parquet(DATA / "people.parquet").drop_nulls("lab")["person"].to_list()
    roster = pl.read_csv(path, infer_schema_length=0)
    found, review = match(people, roster)
    found.with_columns(cut=pl.lit(cut_label(path))).write_parquet(DATA / "snii.parquet")
    print(f"{found.height} de {len(people)} personas en el SNII ({cut_label(path)}).")
    # No se asignó nada a estas personas: revísalas a mano en el padrón.
    for line in review:
        print(f"  Revisar: {line}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).expanduser())
