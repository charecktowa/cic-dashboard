"""Vincula al personal investigador del CIC con OpenAlex y trae sus métricas y trabajos.

Dos pasos, ambos en tu máquina (el VPS nunca llama a OpenAlex):

    uv run --env-file .env cic-openalex match   # propone un autor por persona
    # revisa openalex_authors.csv a mano: corrige ids, borra los que no son
    uv run --env-file .env cic-openalex fetch   # métricas y trabajos de los revisados

Los datos de OpenAlex son CC0 (dominio público). Con OPENALEX_API_KEY en .env el
presupuesto diario es mayor; sin ella también alcanza para unas decenas de personas.
"""

import csv
import os
import sys
import time
import urllib.parse
from collections import Counter
from typing import Any

import polars as pl

from cic_dashboard import http_json
from cic_dashboard.config import REPO_ROOT, data_dir
from cic_dashboard.domain import HIDDEN_WORK_TYPES
from cic_dashboard.http_json import HttpError
from cic_dashboard.text import words
from cic_pipeline.storage import publish, snapshot_lock

DATA = data_dir()
# Versioned at the repository root so manual corrections are never lost.
MAPPING = REPO_ROOT / "openalex_authors.csv"
API = "https://api.openalex.org"
TOP_WORKS = 25
# Fuentes que son lugares donde se publica. Quedan fuera los repositorios (arXiv, SSRN,
# LA Referencia) y las plataformas de libros electrónicos (Springer eBooks).
VENUE_TYPES = ("journal", "conference", "book series")
# OpenAlex acepta hasta 100 valores unidos con "|" en un mismo filtro.
MAX_FILTER_VALUES = 100
IPN_NAMES = ("instituto politecnico nacional", "national polytechnic institute")
FIELDS = ["person", "openalex_ids", "display_name", "works_count", "institution", "status"]
# Estado de una fila revisada a mano: match la respeta.
REVIEWED = "corregido"
# Una llamada cada 0.2 s: lejos del límite de OpenAlex (10 por segundo sin llave, 30 con ella).
MIN_INTERVAL = 0.2
# Esperas antes de cada reintento (las de http_json); si el último también falla, el error
# se propaga. Se reintentan un 429, un 5xx, la red caída o una respuesta cortada.
BACKOFF = http_json.BACKOFF
TIMEOUT = 30
AUTHOR_SCHEMA = {
    "person": pl.String,
    "openalex_ids": pl.String,
    "works_count": pl.Int64,
    "cited_by_count": pl.Int64,
    "h_index": pl.Int64,
    "i10_index": pl.Int64,
    "topics": pl.String,
}
YEAR_SCHEMA = {"person": pl.String, "year": pl.Int64, "works": pl.Int64, "citations": pl.Int64}
WORK_SCHEMA = {
    "person": pl.String,
    "title": pl.String,
    "year": pl.Int64,
    "type": pl.String,
    "venue": pl.String,
    "doi": pl.String,
    "cited_by_count": pl.Int64,
    "is_oa": pl.Boolean,
}


class Throttle:
    """Spaces calls at least `interval` seconds apart, measured from the previous one."""

    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.last = float("-inf")

    def wait(self) -> None:
        pause = self.last + self.interval - time.monotonic()
        if pause > 0:
            time.sleep(pause)
        self.last = time.monotonic()


throttle = Throttle(MIN_INTERVAL)


def stop_if_out_of_budget(error: HttpError) -> None:
    """A 429 with nothing left for today will not pass by retrying: stop at once."""
    if error.status == 429 and error.headers.get("x-ratelimit-remaining") == "0":
        raise SystemExit(
            "Se acabó el presupuesto diario de OpenAlex; se renueva a medianoche UTC. "
            "Una llave gratuita en OPENALEX_API_KEY lo multiplica."
        )


def get(path: str, **params: str | int) -> dict[str, Any]:
    """Una llamada a la API de OpenAlex, con la llave si está en el entorno.

    La llave va en la cabecera y no en la URL: un error o un log muestran la URL. Las
    fallas pasajeras se reintentan con esperas crecientes (BACKOFF).
    """
    key = os.environ.get("OPENALEX_API_KEY")
    headers = {"User-Agent": "cic-dashboard", **({"Authorization": f"Bearer {key}"} if key else {})}
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"

    def attempt() -> dict[str, Any]:
        throttle.wait()
        return http_json.get_json(url, headers=headers, timeout=TIMEOUT)

    try:
        # time.sleep looked up on each call, so tests can swap the clock.
        return http_json.with_retries(
            attempt,
            retries=len(BACKOFF),
            sleep=lambda seconds: time.sleep(seconds),
            on_retry=stop_if_out_of_budget,
        )
    except HttpError as error:
        # The last attempt is not retried, so on_retry never saw it.
        stop_if_out_of_budget(error)
        raise


def is_ipn(author: dict[str, Any]) -> bool:
    institutions = [
        i.get("display_name") or "" for i in author.get("last_known_institutions") or []
    ]
    institutions += [
        (a.get("institution") or {}).get("display_name") or ""
        for a in author.get("affiliations") or []
    ]
    return any(" ".join(words(name)) in IPN_NAMES for name in institutions)


def name_score(person: str, author: dict[str, Any]) -> float:
    """Qué fracción de las palabras del nombre del CIC aparece en el nombre de OpenAlex."""
    wanted = set(words(person))
    names = [author.get("display_name") or ""] + (author.get("display_name_alternatives") or [])
    # Cada nombre por separado: unir todas las variantes inflaría el puntaje.
    return max((len(wanted & set(words(name))) / max(len(wanted), 1) for name in names), default=0)


def match() -> None:
    """Propone, para cada persona investigadora del CIC, su autor más probable en OpenAlex.

    Las filas marcadas a mano como `corregido` se conservan tal cual y no se vuelven a
    buscar: volver a correr match no deshace una corrección.
    """
    people = pl.read_parquet(DATA / "people.parquet").drop_nulls("lab")["person"].to_list()
    rows = [row for row in read_mapping() if row["status"] == REVIEWED]
    reviewed = {row["person"] for row in rows}
    for person in sorted(set(people) - reviewed):
        rows.append(propose(person))
        print(f"{rows[-1]['status']:>16}  {person}  →  {rows[-1].get('display_name', '')}")
    # Dos personas del CIC con un mismo autor de OpenAlex: al menos una está mal. Una fila
    # puede llevar varios ids, así que se cuentan uno por uno.
    claims = Counter(author_id for row in rows for author_id in set(split_ids(row)))
    for row in rows:
        if row["status"] != REVIEWED and any(claims[i] > 1 for i in split_ids(row)):
            row["status"] = "revisar"
    with MAPPING.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["person"]))
    print(f"\nRevisa {MAPPING.name}: corrige los ids marcados como 'revisar' y borra los erróneos.")


def propose(person: str) -> dict[str, Any]:
    """El autor de OpenAlex más probable para una persona, como fila del CSV."""
    candidates = get("/authors", search=person, per_page=10)["results"]
    scored = sorted(
        candidates,
        key=lambda a: (is_ipn(a), name_score(person, a), a.get("works_count", 0)),
        reverse=True,
    )
    if not scored:
        return {"person": person, "status": "sin coincidencia"}
    best = scored[0]
    institution = (best.get("last_known_institutions") or [{}])[0].get("display_name", "")
    confident = is_ipn(best) and name_score(person, best) >= 0.75
    return {
        "person": person,
        "openalex_ids": best["id"].rsplit("/", 1)[-1],
        "display_name": best.get("display_name", ""),
        "works_count": best.get("works_count", 0),
        "institution": institution,
        "status": "auto" if confident else "revisar",
    }


def split_ids(row: dict[str, Any]) -> list[str]:
    """Los ids de OpenAlex de una fila: una persona partida en varios perfiles lleva "A1|A2"."""
    return [i.strip() for i in (row.get("openalex_ids") or "").split("|") if i.strip()]


def read_mapping() -> list[dict[str, str]]:
    """Las filas de openalex_authors.csv; ninguna si todavía no existe."""
    if not MAPPING.exists():
        return []
    with MAPPING.open(newline="") as file:
        return list(csv.DictReader(file))


def works_filter(ids: list[str]) -> str:
    """Los trabajos de estos autores de OpenAlex, sin los tipos ocultos (tesis)."""
    return f"author.id:{'|'.join(ids)}" + "".join(f",type:!{t}" for t in HIDDEN_WORK_TYPES)


def venue_groups(ids: list[str]) -> list[tuple[str, int]]:
    """Los trabajos de estos autores por revista o congreso: (nombre, trabajos).

    Una sola consulta agrupada trae hasta 200 revistas, de la que más trabajos tiene a la
    que menos, y cuenta una vez un trabajo firmado por varios de estos autores. Solo cuentan
    los tipos de VENUE_TYPES; los trabajos sin revista no forman grupo.
    """
    venues_only = f",primary_location.source.type:{'|'.join(VENUE_TYPES)}"
    groups = get(
        "/works", filter=works_filter(ids) + venues_only, group_by="primary_location.source.id"
    )
    return [
        (group["key_display_name"], group["count"])
        for group in groups["group_by"]
        if group["key_display_name"]
    ]


def venue_counts(person: str, ids: list[str]) -> list[dict[str, Any]]:
    """Todos sus trabajos por revista o congreso, no solo los más citados."""
    return [{"person": person, "venue": v, "works": n} for v, n in venue_groups(ids)]


def cic_venue_counts(mapping: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Trabajos por revista de todo el CIC (lab nulo) y de cada laboratorio.

    Sumar las revistas de cada persona contaría dos veces un artículo con dos autores del
    CIC; una consulta con los ids de todo el grupo lo cuenta una vez. Solo cuenta el
    personal actual con laboratorio: el CSV conserva a quien ya se fue o a quien se agregó a
    mano, y su trayectoria no es del CIC.
    """
    people = pl.read_parquet(DATA / "people.parquet").drop_nulls("lab")
    labs = dict(people.select("person", "lab").iter_rows())
    groups: dict[str | None, list[str]] = {None: []}
    for row in mapping:
        if row["person"] not in labs:
            continue
        ids = split_ids(row)
        groups[None] += ids
        groups.setdefault(labs[row["person"]], []).extend(ids)
    rows = []
    for lab, ids in groups.items():
        unique = list(dict.fromkeys(ids))
        if len(unique) > MAX_FILTER_VALUES:
            raise SystemExit(
                f"{len(unique)} ids de OpenAlex en {lab or 'el CIC'}: el filtro acepta hasta "
                f"{MAX_FILTER_VALUES}. Hay que partir la consulta."
            )
        if unique:
            rows += [{"lab": lab, "venue": v, "works": n} for v, n in venue_groups(unique)]
    return rows


def fetch() -> None:
    """Métricas, citas por año, revistas y trabajos más citados de los autores revisados.

    Las cinco tablas se publican juntas, bajo el candado de data/: nunca quedan unas de
    esta corrida y otras de la anterior.
    """
    with snapshot_lock(DATA):
        publish(fetch_tables(), DATA)


def fetch_tables() -> dict[str, pl.DataFrame]:
    """Las cinco tablas de OpenAlex, con todas las consultas hechas antes de escribir nada."""
    mapping = [row for row in read_mapping() if row["openalex_ids"].strip()]
    authors, years, works, venues = [], [], [], []
    for row in mapping:
        person = row["person"]
        # Una persona puede estar partida en varios perfiles de OpenAlex: se suman.
        ids = split_ids(row)
        profiles = [get(f"/authors/{author_id}") for author_id in ids]
        stats = [p.get("summary_stats") or {} for p in profiles]
        topics = [t["display_name"] for p in profiles for t in (p.get("topics") or [])[:5]]
        authors.append(
            {
                "person": person,
                "openalex_ids": "|".join(ids),
                "works_count": sum(p.get("works_count", 0) for p in profiles),
                "cited_by_count": sum(p.get("cited_by_count", 0) for p in profiles),
                # El índice h no se suma; el del perfil principal es la mejor aproximación.
                "h_index": max((s.get("h_index", 0) for s in stats), default=0),
                "i10_index": max((s.get("i10_index", 0) for s in stats), default=0),
                "topics": " · ".join(dict.fromkeys(topics)),
            }
        )
        for p in profiles:
            for year in p.get("counts_by_year") or []:
                years.append(
                    {
                        "person": person,
                        "year": year["year"],
                        "works": year.get("works_count", 0),
                        "citations": year.get("cited_by_count", 0),
                    }
                )
        venues += venue_counts(person, ids)
        listed = get(
            "/works",
            filter=works_filter(ids),
            sort="cited_by_count:desc",
            per_page=TOP_WORKS,
            select="title,publication_year,type,doi,cited_by_count,open_access,primary_location",
        )["results"]
        for work in listed:
            source = ((work.get("primary_location") or {}).get("source") or {}).get("display_name")
            works.append(
                {
                    "person": person,
                    "title": work.get("title") or "",
                    "year": work.get("publication_year"),
                    "type": work.get("type") or "",
                    "venue": source or "",
                    "doi": work.get("doi") or "",
                    "cited_by_count": work.get("cited_by_count", 0),
                    "is_oa": bool((work.get("open_access") or {}).get("is_oa")),
                }
            )
        print(f"{person}: {authors[-1]['cited_by_count']:,} citas, {len(listed)} trabajos")
    # Si OpenAlex falla a medias (por ejemplo, se acaba el presupuesto del día), no se
    # escribe nada y los archivos anteriores quedan como estaban.
    cic_venues = cic_venue_counts(mapping)
    print(f"\n{len(authors)} perfiles de OpenAlex listos para {DATA}")
    return {
        "openalex_authors": pl.DataFrame(authors, schema=AUTHOR_SCHEMA),
        # With a schema, an empty list still gives the columns the app reads.
        "openalex_years": pl.DataFrame(years, schema=YEAR_SCHEMA)
        .group_by("person", "year")
        .agg(pl.sum("works", "citations")),
        "openalex_works": pl.DataFrame(works, schema=WORK_SCHEMA),
        "openalex_venues": pl.DataFrame(
            venues, schema={"person": pl.String, "venue": pl.String, "works": pl.Int64}
        ),
        "openalex_cic_venues": pl.DataFrame(
            cic_venues, schema={"lab": pl.String, "venue": pl.String, "works": pl.Int64}
        ),
    }


def main(argv: list[str] | None = None) -> None:
    """Entry point of `cic-openalex match | fetch`."""
    args = sys.argv[1:] if argv is None else argv
    commands = {"match": match, "fetch": fetch}
    if len(args) != 1 or args[0] not in commands:
        sys.exit("Uso: cic-openalex match | fetch")
    commands[args[0]]()


if __name__ == "__main__":
    main()
