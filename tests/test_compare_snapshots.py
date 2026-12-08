"""compare_snapshots.py dice qué cambió entre dos instantáneas y qué perfil de OpenAlex dudar."""

import datetime
import os
import shutil
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from cic_pipeline import compare_snapshots as cs
from cic_pipeline import openalex
from cic_pipeline.title_documents import collect_title_documents

DAY = datetime.date(2026, 12, 5)
Output = tuple[str, str, int | None, str]


def snapshot(
    folder: Path,
    people: dict[str, str | None],
    *,
    theses: tuple[str, ...] = (),
    outputs: tuple[Output, ...] = (),
    projects: tuple[str, ...] = (),
    theses_of: dict[str, int] | None = None,
) -> Path:
    """Una instantánea mínima con las tablas que lee compare_snapshots.py.

    `theses_of` da el conteo de tesis de algunas personas; los demás conteos valen cero.
    """
    folder.mkdir()
    pl.DataFrame({"snapshot": [DAY], "titles": [0]}).write_parquet(folder / "meta.parquet")
    pl.DataFrame({"metrica": ["Tesis"], "valor": [len(theses)]}).write_parquet(
        folder / "totals.parquet"
    )
    pl.DataFrame(
        {"person": list(people), "lab": list(people.values())},
        schema={"person": pl.String, "lab": pl.String},
    ).with_columns([pl.lit(0, dtype=pl.UInt32).alias(c) for c in cs.COUNTS]).with_columns(
        theses=pl.col("person").replace_strict(theses_of or {}, default=0, return_dtype=pl.UInt32)
    ).write_parquet(folder / "people.parquet")
    for name, titles in [("thesis_titles", theses), ("project_titles", projects)]:
        pl.DataFrame({"title": list(titles)}, schema={"title": pl.String}).write_parquet(
            folder / f"{name}.parquet"
        )
    pl.DataFrame(
        list(outputs),
        schema={"person": pl.String, "title": pl.String, "year": pl.Int64, "kind": pl.String},
        orient="row",
    ).write_parquet(folder / "output_titles.parquet")
    return folder


def by_label(changes: list[cs.Change]) -> dict[str, cs.Change]:
    return {change.label: change for change in changes}


def test_changes_list_what_enters_and_leaves(tmp_path: Path) -> None:
    old = snapshot(
        tmp_path / "old",
        {"Ana": "IA", "Luis": "Redes", "Externa": None},
        theses=("Tesis vieja", "Tesis que sigue"),
        outputs=(("Ana", "Un artículo", 2025, "Artículo"),),
        projects=("Proyecto que sigue", "Proyecto viejo"),
    )
    new = snapshot(
        tmp_path / "new",
        {"Ana": "IA", "Eva": "Robótica", "Externa": None},
        # Dos tesis distintas con el mismo título: la segunda también entra.
        theses=("Tesis que sigue", "Tesis que sigue", "Tesis nueva"),
        outputs=(
            # El catálogo corrigió el año: sale el producto viejo y entra el nuevo.
            ("Ana", "Un artículo", 2026, "Artículo"),
            # Un producto sin año también se ve.
            ("Eva", "Sin fecha", None, "Congreso"),
        ),
        projects=("Proyecto que sigue", "Proyecto nuevo"),
    )

    changes = by_label(cs.changes(old, new))

    assert (changes["Personas"].added, changes["Personas"].removed) == (["Eva"], ["Luis"])
    # Un laboratorio nulo (personas externas) no es un laboratorio.
    assert changes["Laboratorios"].before == 2
    assert changes["Laboratorios"].added == ["Robótica"]
    assert changes["Laboratorios"].removed == ["Redes"]
    assert changes["Tesis"].added == ["Tesis nueva", "Tesis que sigue"]
    assert changes["Tesis"].removed == ["Tesis vieja"]
    assert changes["Artículos y congresos"].added == [
        "2026 Artículo: Un artículo",
        "sin año Congreso: Sin fecha",
    ]
    assert changes["Artículos y congresos"].removed == ["2025 Artículo: Un artículo"]
    assert changes["Proyectos"].added == ["Proyecto nuevo"]
    assert changes["Proyectos"].removed == ["Proyecto viejo"]
    # Sin SNII ni OpenAlex en las carpetas, esas tablas opcionales no se comparan.
    assert "En el SNII" not in changes


def test_optional_tables_are_compared_when_both_snapshots_have_them(tmp_path: Path) -> None:
    old = snapshot(tmp_path / "old", {"Ana": "IA", "Eva": "IA"})
    new = snapshot(tmp_path / "new", {"Ana": "IA", "Eva": "IA"})
    pl.DataFrame({"person": ["Ana"]}).write_parquet(old / "snii.parquet")
    pl.DataFrame({"person": ["Ana", "Eva"]}).write_parquet(new / "snii.parquet")

    assert by_label(cs.changes(old, new))["En el SNII"].added == ["Eva"]


def test_row_counts_leave_a_missing_table_empty(tmp_path: Path) -> None:
    old = snapshot(tmp_path / "old", {"Ana": "IA"})
    new = snapshot(tmp_path / "new", {"Ana": "IA", "Eva": "IA"})
    pl.DataFrame({"person": ["Ana"]}).write_parquet(new / "snii.parquet")

    counts = {row["tabla"]: row for row in cs.row_counts(old, new).iter_rows(named=True)}

    assert counts["people"] == {"tabla": "people", "antes": 1, "ahora": 2, "cambio": 1}
    assert counts["snii"] == {"tabla": "snii", "antes": None, "ahora": 1, "cambio": None}


def test_labs_count_once_however_many_people_they_have(tmp_path: Path) -> None:
    old = snapshot(tmp_path / "old", {"Ana": "IA"})
    new = snapshot(tmp_path / "new", {"Ana": "IA", "Eva": "IA"})

    labs = by_label(cs.changes(old, new))["Laboratorios"]

    assert (labs.before, labs.after, labs.added) == (1, 1, [])


def test_a_product_with_several_authors_enters_once(tmp_path: Path) -> None:
    old = snapshot(tmp_path / "old", {"Ana": "IA", "Eva": "IA"})
    # output_titles y project_titles repiten la fila por cada autor o integrante del CIC.
    new = snapshot(
        tmp_path / "new",
        {"Ana": "IA", "Eva": "IA"},
        outputs=(
            ("Ana", "En coautoría", 2026, "Artículo"),
            ("Eva", "En coautoría", 2026, "Artículo"),
        ),
    )

    outputs = by_label(cs.changes(old, new))["Artículos y congresos"]

    assert (outputs.after, outputs.added) == (1, ["2026 Artículo: En coautoría"])


def test_count_changes_catch_a_new_director_on_the_same_title(tmp_path: Path) -> None:
    # La tesis no cambia de título, pero ahora la dirige Eva y no Ana.
    old = snapshot(tmp_path / "old", {"Ana": "IA", "Eva": "IA"}, theses_of={"Ana": 3, "Eva": 1})
    new = snapshot(tmp_path / "new", {"Ana": "IA", "Eva": "IA"}, theses_of={"Ana": 2, "Eva": 2})

    counts = cs.count_changes(old, new)

    assert counts.select("person", "theses").rows() == [("Ana", -1), ("Eva", 1)]


def test_lab_moves_include_leaving_a_lab(tmp_path: Path) -> None:
    old = snapshot(tmp_path / "old", {"Ana": "IA", "Luis": "Redes", "Eva": "IA"})
    new = snapshot(tmp_path / "new", {"Ana": "Robótica", "Luis": None, "Eva": "IA"})

    assert cs.lab_moves(old, new) == ["Ana: IA → Robótica", "Luis: Redes → None"]


def test_stale_links_find_names_that_left_the_dashboard(tmp_path: Path) -> None:
    # El catálogo corrigió "Jose" por "José": los vínculos se quedaron con el nombre viejo.
    new = snapshot(tmp_path / "new", {"José Pérez": "IA", "Ana": "IA"})
    pl.DataFrame({"person": ["Jose Pérez", "Ana"]}).write_parquet(new / "snii.parquet")
    mapping = [
        {"person": "Jose Pérez", "openalex_ids": "A1", "status": "corregido"},
        # Sin id no hay vínculo que corregir.
        {"person": "Nadie", "openalex_ids": "", "status": "sin coincidencia"},
    ]

    assert cs.stale_links(new, mapping) == {
        "openalex_authors.csv": ["Jose Pérez"],
        "snii.parquet": ["Jose Pérez"],
    }


def test_index_status_counts_titles_without_a_vector(
    tables: dict[str, pl.DataFrame], tmp_path: Path
) -> None:
    new = tmp_path / "new"
    shutil.copytree(os.environ["CIC_DATA_DIR"], new)
    assert "corre cic-title-index" in cs.index_status(new)

    snapshot_day = pl.read_parquet(new / "meta.parquet")["snapshot"][0]
    index = collect_title_documents(new).with_columns(snapshot=pl.lit(snapshot_day))
    index.write_parquet(new / "title_embeddings.parquet")
    assert cs.index_status(new).startswith("al día")

    # Un vínculo nuevo que todavía no tiene vector.
    index.slice(1).write_parquet(new / "title_embeddings.parquet")
    assert cs.index_status(new).startswith("1 vínculos nuevos o cambiados sin indexar y 0 ")

    # Mismo día, mismos títulos, pero el índice guarda un laboratorio viejo.
    moved = index.with_columns(
        lab=pl.when(pl.int_range(pl.len()) == 0).then(pl.lit("Otro lab")).otherwise("lab")
    )
    moved.write_parquet(new / "title_embeddings.parquet")
    assert cs.index_status(new).startswith("1 vínculos nuevos o cambiados sin indexar y 1 ")

    # Mismo día, pero una exportación posterior quitó un título que sigue en el índice.
    gone = index.head(1).with_columns(title=pl.lit("Título retirado"))
    pl.concat([index, gone]).write_parquet(new / "title_embeddings.parquet")
    assert cs.index_status(new).startswith("0 vínculos nuevos o cambiados sin indexar y 1 ")


def test_report_runs_on_an_exported_snapshot(
    tables: dict[str, pl.DataFrame],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(openalex, "MAPPING", tmp_path / "sin_mapeo.csv")
    data = Path(os.environ["CIC_DATA_DIR"])

    cs.main([str(data), str(data)])

    out = capsys.readouterr().out
    people = tables["people"].height
    assert f"== Personas: {people} → {people} (entran 0, salen 0)" in out
    assert "== Cambian de laboratorio: 0" in out


def test_a_folder_without_the_tables_is_refused(tmp_path: Path) -> None:
    new = snapshot(tmp_path / "new", {"Ana": "IA"})
    with pytest.raises(SystemExit, match="faltan meta, totals"):
        cs.main([str(tmp_path), str(new)])


class FakeOpenAlex:
    """Responde /works por páginas y /authors con una búsqueda fija."""

    def __init__(self, works: dict[str, list[list[str]]], authors: list[dict[str, Any]]):
        self.works, self.authors = works, authors

    def get(self, path: str, **params: Any) -> dict[str, Any]:
        if path == "/authors":
            return {"results": self.authors}
        pages = self.works[params["filter"].removeprefix("author.id:")]
        page = 0 if params["cursor"] == "*" else int(params["cursor"])
        titles = pages[page] if page < len(pages) else []
        following = str(page + 1) if page + 1 < len(pages) else None
        return {"results": [{"title": t} for t in titles], "meta": {"next_cursor": following}}


IPN = {"last_known_institutions": [{"display_name": "Instituto Politécnico Nacional"}]}


def test_audit_compares_titles_across_pages_and_split_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    new = snapshot(
        tmp_path / "new",
        {"Ana": "IA", "Luis": "IA"},
        outputs=(
            ("Ana", "Redes neuronales para el español", 2025, "Artículo"),
            ("Ana", "Análisis de sentimientos", 2024, "Congreso"),
            ("Luis", "Criptografía ligera", 2025, "Artículo"),
        ),
    )
    fake = FakeOpenAlex(
        {
            # Ana está partida en dos perfiles; uno tiene dos páginas.
            "A1": [["REDES NEURONALES para el Espanol."], ["Otro trabajo"]],
            "A2": [["Analisis de sentimientos"]],
            # El perfil de Luis es de otra persona con el mismo nombre.
            "B1": [["Astrofísica de neutrinos"]],
        },
        [],
    )
    monkeypatch.setattr(openalex, "get", fake.get)
    mapping = [
        {"person": "Ana", "openalex_ids": "A1|A2", "status": "corregido"},
        {"person": "Luis", "openalex_ids": "B1", "status": "auto"},
        {"person": "Eva", "openalex_ids": "", "status": "sin coincidencia"},
    ]

    audits = {audit.person: audit for audit in cs.audit_openalex(new, mapping)}

    assert set(audits) == {"Ana", "Luis"}
    assert (audits["Ana"].shared, len(audits["Ana"].profile), audits["Ana"].share) == (2, 3, 1.0)
    assert not audits["Ana"].doubtful
    assert audits["Luis"].share == 0
    assert audits["Luis"].doubtful


def test_a_profile_without_cic_titles_is_doubtful() -> None:
    audit = cs.Audit("Ana", "auto", ["A1"], cic=set(), profile={"algo"})
    assert audit.share is None
    assert audit.doubtful


def test_other_profiles_are_from_the_ipn_and_not_the_current_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeOpenAlex(
        {"C1": [["Criptografia ligera"]]},
        [
            {"id": "https://openalex.org/B1", "display_name": "Luis", **IPN},
            {"id": "https://openalex.org/C1", "display_name": "Luis P.", **IPN},
            {"id": "https://openalex.org/D1", "display_name": "Luis", "affiliations": []},
        ],
    )
    monkeypatch.setattr(openalex, "get", fake.get)
    audit = cs.Audit("Luis", "auto", ["B1"], cic={"criptografia ligera"}, profile=set())

    assert cs.other_profiles(audit) == [("C1", "Luis P.", 1)]
