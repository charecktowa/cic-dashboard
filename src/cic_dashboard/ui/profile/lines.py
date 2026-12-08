"""A person's works as Markdown lists: theses, projects, catalog titles and OpenAlex works.

Every third-party string passes through md_escape(); a DOI is linked only when it is real.
"""

import polars as pl

from cic_dashboard.ui.markdown import doi_link, md_escape

WORK_TYPES = {
    "article": "Artículo",
    "conference-paper": "Congreso",
    "book-chapter": "Capítulo de libro",
    "book": "Libro",
    "preprint": "Preprint",
    "review": "Revisión",
    "dataset": "Datos",
}


def year_span(years: list[int]) -> str:
    """Los años de un proyecto en corto: [2019, 2021, 2022, 2023] → "2019, 2021–2023"."""
    if not years:
        return "sin año"
    runs: list[list[int]] = []
    for year in years:
        if runs and year == runs[-1][-1] + 1:
            runs[-1].append(year)
        else:
            runs.append([year])
    return ", ".join(f"{run[0]}–{run[-1]}" if len(run) > 1 else str(run[0]) for run in runs)


def thesis_lines(theses: pl.DataFrame) -> list[str]:
    """Tesis como lista Markdown: nivel, quién dirige, el comité y cuántas personas más."""

    def names(people: list[str | None]) -> str:
        return ", ".join(md_escape(p) for p in people if p)

    lines = []
    for thesis in theses.iter_rows(named=True):
        parts = [f"**{md_escape(thesis['title'])}**", thesis["level"] or ""]
        if directors := names([thesis["director_1"], thesis["director_2"]]):
            parts.append(f"Dirige: {directors}")
        if committee := names(thesis["committee"]):
            parts.append(f"Comité: {committee}")
        if others := thesis["others"]:
            parts.append(f"y {others} {'persona' if others == 1 else 'personas'} más")
        lines.append("- " + " · ".join(part for part in parts if part))
    return lines


def project_lines(projects: pl.DataFrame) -> list[str]:
    """Proyectos como lista Markdown, con sus años y el rol de la persona si se conoce."""
    lines = []
    for project in projects.iter_rows(named=True):
        parts = [f"**{md_escape(project['title'])}**", year_span(project["years"])]
        if project["role"] != "Indefinido":
            parts.append(md_escape(project["role"]))
        lines.append("- " + " · ".join(parts))
    return lines


def catalog_lines(works: pl.DataFrame) -> list[str]:
    """Títulos del catálogo del CIC como lista Markdown, con año y tipo."""
    lines = []
    for work in works.iter_rows(named=True):
        parts = [f"**{md_escape(work['title'])}**"]
        if work["year"]:
            parts.append(str(work["year"]))
        parts.append(work["kind"])
        lines.append("1. " + " · ".join(parts))
    return lines


def openalex_lines(works: pl.DataFrame) -> list[str]:
    """Trabajos de OpenAlex como lista Markdown, con año, tipo, citas y DOI."""
    lines = []
    for work in works.iter_rows(named=True):
        parts = [f"**{md_escape(work['title'])}**"]
        if work["year"]:
            parts.append(str(work["year"]))
        parts.append(WORK_TYPES.get(work["type"], work["type"] or "Otro"))
        if work["venue"]:
            parts.append(f"*{md_escape(work['venue'])}*")
        parts.append(f"{work['cited_by_count']:,} citas")
        if link := doi_link(work["doi"]):
            parts.append(link)
        if work["is_oa"]:
            parts.append(":material/lock_open: acceso abierto")
        lines.append("1. " + " · ".join(parts))
    return lines
