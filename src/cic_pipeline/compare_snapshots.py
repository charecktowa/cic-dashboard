"""Compara dos instantáneas de data/ antes de publicar la nueva.

Después de recapturar y exportar, compara la instantánea nueva con un respaldo de la
anterior: cuántas filas tiene cada tabla y qué personas, laboratorios, tesis, productos y
proyectos entran o salen. Solo lee; no escribe en ninguna de las dos carpetas.

    uv run cic-compare-snapshots ~/respaldo/data data
    uv run --env-file .env cic-compare-snapshots ~/respaldo/data data --openalex

Con --openalex audita además openalex_authors.csv contra la instantánea nueva: qué
fracción de los títulos del CIC de cada persona aparece en su perfil de OpenAlex. Un
perfil equivocado casi no comparte títulos con el catálogo (así apareció uno en diciembre
de 2026). Esa parte sí llama a la API de OpenAlex.
"""

import argparse
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from cic_dashboard.text import words
from cic_pipeline import openalex
from cic_pipeline.title_documents import TITLE_DOCUMENT_SCHEMA, collect_title_documents

# Menos de esta fracción de títulos del CIC en el perfil de OpenAlex: revisar a mano.
LOW_SHARE = 0.3
# Cuántos elementos que entran o salen se listan por grupo; el resto solo se cuenta.
SHOWN = 15
# Sin estas tablas no hay nada que comparar.
REQUIRED = ("meta", "totals", "people", "thesis_titles", "output_titles", "project_titles")
# Conteos por persona de people.parquet: si cambian, cambió su perfil aunque no su nombre.
COUNTS = ("director_1", "director_2", "committee", "theses", "outputs", "projects")


@dataclass
class Change:
    """Lo que entra y lo que sale de un grupo entre las dos instantáneas."""

    label: str
    before: int
    after: int
    added: list[str]
    removed: list[str]


def diff(label: str, old: Iterable[str | None], new: Iterable[str | None]) -> Change:
    """Compara con repeticiones: una segunda tesis con el mismo título también cuenta."""
    before = Counter(item for item in old if item is not None)
    after = Counter(item for item in new if item is not None)
    return Change(
        label,
        before.total(),
        after.total(),
        sorted((after - before).elements()),
        sorted((before - after).elements()),
    )


def read(folder: Path, name: str) -> pl.DataFrame | None:
    """Una tabla de la instantánea; None si no existe (SNII y OpenAlex son opcionales)."""
    path = folder / f"{name}.parquet"
    return pl.read_parquet(path) if path.exists() else None


def check(folder: Path) -> None:
    missing = [name for name in REQUIRED if not (folder / f"{name}.parquet").exists()]
    if missing:
        raise SystemExit(f"{folder} no parece una instantánea: faltan {', '.join(missing)}")


def row_counts(old: Path, new: Path) -> pl.DataFrame:
    """Filas de cada tabla en las dos instantáneas; nulo donde la tabla no existe."""
    names = sorted({path.stem for folder in (old, new) for path in folder.glob("*.parquet")})

    def height(folder: Path, name: str) -> int | None:
        path = folder / f"{name}.parquet"
        return pl.scan_parquet(path).select(pl.len()).collect().item() if path.exists() else None

    return pl.DataFrame(
        {
            "tabla": names,
            "antes": [height(old, name) for name in names],
            "ahora": [height(new, name) for name in names],
        },
        schema={"tabla": pl.String, "antes": pl.Int64, "ahora": pl.Int64},
    ).with_columns(cambio=pl.col("ahora") - pl.col("antes"))


def totals(old: Path, new: Path) -> pl.DataFrame:
    """Las cifras generales de Inicio, antes y ahora."""
    before = pl.read_parquet(old / "totals.parquet").rename({"valor": "antes"})
    after = pl.read_parquet(new / "totals.parquet").rename({"valor": "ahora"})
    return before.join(after, on="metrica", how="full", coalesce=True).with_columns(
        cambio=pl.col("ahora") - pl.col("antes")
    )


def column(folder: Path, name: str, column: str) -> list[str | None]:
    return pl.read_parquet(folder / f"{name}.parquet", columns=[column])[column].to_list()


def output_keys(folder: Path) -> list[str]:
    """Un producto por año, tipo y título: si cambia el año, sale el viejo y entra el nuevo."""
    outputs = pl.read_parquet(folder / "output_titles.parquet")
    # pl.format da nulo si falta el año, y diff descartaría el producto.
    year = pl.col("year").cast(pl.String).fill_null("sin año")
    return outputs.select(pl.format("{} {}: {}", year, "kind", "title")).to_series().to_list()


def changes(old: Path, new: Path) -> list[Change]:
    """Personas, laboratorios, tesis, productos y proyectos que entran o salen."""

    def both(label: str, name: str, field: str, *, once: bool = False) -> Change:
        """Con `once`, cada valor cuenta una vez: la tabla repite la fila por persona."""
        before, after = column(old, name, field), column(new, name, field)
        if once:
            before, after = list(set(before)), list(set(after))
        return diff(label, before, after)

    result = [
        both("Personas", "people", "person"),
        # Un laboratorio por nombre, no por cada persona que tiene.
        both("Laboratorios", "people", "lab", once=True),
        # thesis_titles tiene una fila por tesis: dos con el mismo título son dos.
        both("Tesis", "thesis_titles", "title"),
        # Productos y proyectos traen una fila por cada autor o integrante del CIC.
        diff("Artículos y congresos", set(output_keys(old)), set(output_keys(new))),
        both("Proyectos", "project_titles", "title", once=True),
    ]
    # Opcionales: solo se comparan si las dos instantáneas las tienen.
    for label, name in [("En el SNII", "snii"), ("Con perfil de OpenAlex", "openalex_authors")]:
        if all((folder / f"{name}.parquet").exists() for folder in (old, new)):
            result.append(both(label, name, "person"))
    return result


def lab_moves(old: Path, new: Path) -> list[str]:
    """Personas que siguen en el tablero pero cambiaron de laboratorio."""
    before = pl.read_parquet(old / "people.parquet").select("person", "lab")
    after = pl.read_parquet(new / "people.parquet").select("person", "lab")
    moved = before.join(after, on="person", suffix="_ahora").filter(
        pl.col("lab").ne_missing(pl.col("lab_ahora"))
    )
    return [f"{p}: {a} → {b}" for p, a, b in moved.sort("person").iter_rows()]


def count_changes(old: Path, new: Path) -> pl.DataFrame:
    """Cuánto cambió cada conteo de las personas que siguen en el tablero.

    Atrapa lo que los títulos no muestran: una tesis que cambia de director o un producto que
    gana un autor del CIC sin cambiar de título.
    """
    before = pl.read_parquet(old / "people.parquet").select("person", *COUNTS)
    after = pl.read_parquet(new / "people.parquet").select("person", *COUNTS)
    # Los conteos son UInt32: una resta negativa daría la vuelta sin el cast.
    return (
        before.join(after, on="person", suffix="_ahora")
        .select(
            "person",
            *[
                (pl.col(f"{c}_ahora").cast(pl.Int64) - pl.col(c).cast(pl.Int64)).alias(c)
                for c in COUNTS
            ],
        )
        .filter(pl.any_horizontal(pl.col(c) != 0 for c in COUNTS))
        .sort("person")
    )


def stale_links(new: Path, mapping: list[dict[str, str]]) -> dict[str, list[str]]:
    """Nombres con datos del SNII u OpenAlex que ya no están en el tablero.

    Pasa cuando el catálogo corrige un nombre: el vínculo se queda con el viejo y el perfil
    deja de mostrar el nivel o las publicaciones hasta que se corrige a mano.
    """
    present = set(pl.read_parquet(new / "people.parquet")["person"])
    found = {
        "openalex_authors.csv": sorted(row["person"] for row in mapping if openalex.split_ids(row))
    }
    for name in ("snii", "openalex_authors"):
        frame = read(new, name)
        if frame is not None:
            found[f"{name}.parquet"] = frame["person"].to_list()
    return {source: sorted(set(people) - present) for source, people in found.items()}


def index_status(new: Path) -> str:
    """Si el índice de «Encuentra tu lab» corresponde a esta instantánea."""
    index = read(new, "title_embeddings")
    if index is None:
        return "no hay title_embeddings.parquet: corre cic-title-index"
    snapshot = pl.read_parquet(new / "meta.parquet")["snapshot"][0]
    # El índice guarda cada vínculo título-persona-laboratorio con su vector. Se comparan
    # filas completas: una segunda exportación el mismo día deja igual la fecha, pero puede
    # quitar títulos o cambiar a alguien de laboratorio.
    columns = list(TITLE_DOCUMENT_SCHEMA)
    wanted = set(collect_title_documents(new).select(columns).iter_rows())
    indexed = set(index.select(columns).iter_rows())
    pending, obsolete = len(wanted - indexed), len(indexed - wanted)
    stamp = set(index["snapshot"].to_list())
    if pending or obsolete or stamp != {snapshot}:
        return (
            f"{pending} vínculos nuevos o cambiados sin indexar y {obsolete} que ya no existen; "
            f"índice de {sorted(map(str, stamp))}, datos de {snapshot}: "
            "corre cic-title-index"
        )
    return f"al día con la instantánea del {snapshot}"


def plain(title: str | None) -> str:
    """Un título comparable entre fuentes: sin acentos, mayúsculas ni puntuación."""
    return " ".join(words(title or ""))


@dataclass
class Audit:
    """Cuántos títulos del CIC de una persona están en sus perfiles de OpenAlex."""

    person: str
    status: str
    ids: list[str]
    cic: set[str]
    profile: set[str]

    @property
    def shared(self) -> int:
        return len(self.cic & self.profile)

    @property
    def share(self) -> float | None:
        return self.shared / len(self.cic) if self.cic else None

    @property
    def doubtful(self) -> bool:
        return self.share is None or self.share < LOW_SHARE


def profile_titles(author_id: str) -> set[str]:
    """Todos los títulos de un autor de OpenAlex, página por página."""
    titles: set[str] = set()
    cursor: str | None = "*"
    while cursor:
        page = openalex.get(
            "/works", filter=f"author.id:{author_id}", per_page=200, cursor=cursor, select="title"
        )
        titles |= {plain(work["title"]) for work in page["results"]}
        cursor = page["meta"].get("next_cursor") if page["results"] else None
    return titles - {""}


def audit_openalex(new: Path, mapping: list[dict[str, str]]) -> Iterator[Audit]:
    """Una auditoría por cada persona con id de OpenAlex en el CSV, conforme se calcula."""
    titles = pl.read_parquet(new / "output_titles.parquet")
    cic = {
        person: {plain(title) for title in group["title"]} - {""}
        for (person,), group in titles.group_by("person")
    }
    for row in mapping:
        ids = openalex.split_ids(row)
        if ids:
            profile = set().union(*map(profile_titles, ids))
            yield Audit(row["person"], row["status"], ids, cic.get(row["person"], set()), profile)


def other_profiles(audit: Audit) -> list[tuple[str, str, int]]:
    """Otros autores del IPN con el mismo nombre: (id, nombre, títulos del CIC en común)."""
    found = []
    for author in openalex.get("/authors", search=audit.person, per_page=10)["results"]:
        author_id = author["id"].rsplit("/", 1)[-1]
        if author_id in audit.ids or not openalex.is_ipn(author):
            continue
        shared = len(profile_titles(author_id) & audit.cic)
        found.append((author_id, author["display_name"], shared))
    return found


def show(change: Change) -> None:
    print(
        f"\n== {change.label}: {change.before} → {change.after} "
        f"(entran {len(change.added)}, salen {len(change.removed)})"
    )
    for sign, items in (("+", change.added), ("-", change.removed)):
        for item in items[:SHOWN]:
            print(f"  {sign} {item}")
        if len(items) > SHOWN:
            print(f"  {sign} … y {len(items) - SHOWN} más")


def report(old: Path, new: Path) -> None:
    for folder in (old, new):
        check(folder)
    meta = [pl.read_parquet(f / "meta.parquet")["snapshot"][0] for f in (old, new)]
    print(f"Instantánea del {meta[0]} → {meta[1]}")
    with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True, fmt_str_lengths=60):
        print("\n== Filas por tabla")
        print(row_counts(old, new))
        print("\n== Cifras generales")
        print(totals(old, new))
    for change in changes(old, new):
        show(change)
    counts = count_changes(old, new)
    print(f"\n== Personas con algún conteo distinto: {counts.height}")
    if counts.height:
        with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True, tbl_width_chars=140):
            print(counts)
    moves = lab_moves(old, new)
    print(f"\n== Cambian de laboratorio: {len(moves)}")
    for line in moves:
        print(f"  {line}")
    print("\n== Vínculos con nombres que ya no están en el tablero")
    for source, people in stale_links(new, openalex.read_mapping()).items():
        print(f"  {source}: {', '.join(people) if people else 'ninguno'}")
    print(f"\n== Índice semántico: {index_status(new)}")


def report_openalex(new: Path, mapping: list[dict[str, str]]) -> None:
    print(f"\n== OpenAlex: títulos del CIC en cada perfil (revisar con menos de {LOW_SHARE:.0%})")
    doubtful = []
    for audit in audit_openalex(new, mapping):
        share = f"{audit.share:.0%}" if audit.share is not None else "sin títulos del CIC"
        flag = "  <-- REVISAR" if audit.doubtful else ""
        print(
            f"  {audit.status:<10} {audit.person:<36} CIC {len(audit.cic):>3}  "
            f"perfil {len(audit.profile):>4}  en común {audit.shared:>3} ({share}){flag}",
            flush=True,
        )
        if audit.doubtful:
            doubtful.append(audit)
    print(f"\n== Otros perfiles del IPN con el mismo nombre ({len(doubtful)} dudosos)")
    for audit in doubtful:
        print(f"\n* {audit.person} [{audit.status}] {'|'.join(audit.ids)}: {audit.shared}")
        for author_id, name, shared in other_profiles(audit):
            print(f"    candidato {author_id} {name!r}: {shared} títulos del CIC en común")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("old", type=Path, help="instantánea anterior (un respaldo de data/)")
    parser.add_argument("new", type=Path, help="instantánea nueva, normalmente data/")
    parser.add_argument(
        "--openalex", action="store_true", help="audita también los perfiles de OpenAlex"
    )
    args = parser.parse_args(argv)
    old, new = args.old.expanduser(), args.new.expanduser()
    report(old, new)
    if args.openalex:
        report_openalex(new, openalex.read_mapping())


if __name__ == "__main__":
    main()
