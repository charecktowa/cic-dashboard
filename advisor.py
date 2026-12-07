"""El perfil de una persona asesora. Lo usan Perfil de asesor, Asesores y el buscador."""

from collections.abc import Callable

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from common import (
    BLUE,
    CORAL,
    CURRENT_YEAR,
    KIND_COLORS,
    LABELS,
    OPENALEX_URL,
    ORANGE,
    PURPLE,
    ROLE_COLORS,
    ROLES,
    TEAL,
    distinctive,
    every_year,
    explain,
    lab_code,
    lab_codes,
    lab_colors,
    load,
    load_optional,
    show,
    show_openalex_venues,
    show_terms,
    show_venues,
    sparkline_help,
    year_axis,
    year_range,
)

WORK_TYPES = {
    "article": "Artículo",
    "conference-paper": "Congreso",
    "book-chapter": "Capítulo de libro",
    "book": "Libro",
    "preprint": "Preprint",
    "review": "Revisión",
    "dataset": "Datos",
}
# Las tesis de OpenAlex no se muestran: ahí el autor suele ser el alumno (ver
# openalex.HIDDEN_TYPES). Las del catálogo del CIC, sin alumno, van en la pestaña Tesis.
HIDDEN_WORK_TYPES = ["dissertation"]
# Caracteres que Markdown interpretaría dentro de un título.
MARKDOWN_SPECIAL = str.maketrans({c: f"\\{c}" for c in "\\`*_{}[]<>()#+-.!|"})
WORK_COLORS = {
    "Artículos": BLUE,
    "Congresos": CORAL,
    "Tesis dirigidas": TEAL,
    "Comités tutoriales": ORANGE,
    "Proyectos": PURPLE,
}
# Revistas y congresos que se listan en "Dónde publica".
VENUES_SHOWN = 15
# Proyectos a la vista en la pestaña "Proyectos"; el resto, en un desplegable.
PROJECTS_SHOWN = 10
# Cómo se compara una persona con el resto del personal investigador.
STANDING = {
    "theses": "Tesis en que participa",
    "director_1": "Tesis como Director 1",
    "outputs": "Productos",
    "projects_led": "Proyectos que lidera",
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
        return ", ".join(p.translate(MARKDOWN_SPECIAL) for p in people if p)

    lines = []
    for thesis in theses.iter_rows(named=True):
        parts = [f"**{thesis['title'].translate(MARKDOWN_SPECIAL)}**", thesis["level"] or ""]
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
        parts = [f"**{project['title'].translate(MARKDOWN_SPECIAL)}**", year_span(project["years"])]
        if project["role"] != "Indefinido":
            parts.append(project["role"].translate(MARKDOWN_SPECIAL))
        lines.append("- " + " · ".join(parts))
    return lines


def catalog_lines(works: pl.DataFrame) -> list[str]:
    """Títulos del catálogo del CIC como lista Markdown, con año y tipo."""
    lines = []
    for work in works.iter_rows(named=True):
        parts = [f"**{work['title'].translate(MARKDOWN_SPECIAL)}**"]
        if work["year"]:
            parts.append(str(work["year"]))
        parts.append(work["kind"])
        lines.append("1. " + " · ".join(parts))
    return lines


def openalex_lines(works: pl.DataFrame) -> list[str]:
    """Trabajos de OpenAlex como lista Markdown, con año, tipo, citas y DOI."""
    lines = []
    for work in works.iter_rows(named=True):
        parts = [f"**{work['title'].translate(MARKDOWN_SPECIAL)}**"]
        if work["year"]:
            parts.append(str(work["year"]))
        parts.append(WORK_TYPES.get(work["type"], work["type"] or "Otro"))
        if work["venue"]:
            parts.append(f"*{work['venue'].translate(MARKDOWN_SPECIAL)}*")
        parts.append(f"{work['cited_by_count']:,} citas")
        if work["doi"]:
            parts.append(f"[DOI]({work['doi']})")
        if work["is_oa"]:
            parts.append(":material/lock_open: acceso abierto")
        lines.append("1. " + " · ".join(parts))
    return lines


def render_profile(person: str) -> None:
    """Cifras, tipos de trabajo, producción por año, temas y colaboración de una persona."""
    profile = load("people").filter(pl.col("person") == person).row(0, named=True)
    per_year = load("person_year").filter(pl.col("person") == person)

    st.caption(profile["lab"] or "Sin laboratorio en el CIC (participa como persona externa)")
    render_snii(person)
    render_cards(profile, per_year)
    overview, theses, by_year, venues, projects, topics, standing, publications = st.tabs(
        [
            "Panorama",
            "Tesis",
            "Producción por año",
            "Dónde publica",
            "Proyectos",
            "Temas y colaboración",
            "Su lugar en el CIC",
            "Publicaciones (OpenAlex)",
        ]
    )
    with overview:
        render_overview(person, profile)
    with theses:
        render_theses(person)
    with by_year:
        render_by_year(person, per_year)
    with venues:
        render_venues(person)
    with projects:
        render_projects(person)
    with topics:
        render_topics(person)
    with standing:
        render_standing(person, profile)
    with publications:
        render_openalex(person)
    explain(
        """
- **¿A qué dedica su trabajo?** compara artículos en revista, trabajos en congreso, tesis que
  dirige (como Director 1 o 2), comités tutoriales y proyectos.
- **Dónde publica**: revistas y congresos de sus artículos en el catálogo del CIC (las
  variantes de escritura de un mismo nombre se cuentan juntas) y de todos sus trabajos en
  OpenAlex, sin tesis.
- **Tesis**: las tesis en que participa, por rol, con su nivel, quién las dirige y su
  comité. Nunca se muestra al alumno.
- **Proyectos**: los proyectos de investigación registrados en el sitio del CIC en que
  participa, con sus años y su rol (responsable técnico o colaborador).
- **Temas característicos**: términos de los títulos de sus tesis dirigidas, artículos,
  congresos y proyectos que esta persona usa más que el promedio del CIC. La etiqueta "×N"
  dice cuántas veces más, y el color es más intenso cuanto mayor es.
- **Con quién coincide**: personas que participaron en las mismas tesis, como directores o
  en el comité. Útil para pensar en un posible codirector.
- **Su lugar en el CIC**: su posición entre el personal investigador con laboratorio en el
  CIC; los empates comparten lugar.
- **SNII**: su nivel y vigencia según el padrón del Sistema Nacional de Investigadoras e
  Investigadores que publica SECIHTI. Si ya pasó el año en que vencía, dice *por actualizar*:
  el padrón tarda en reflejar las renovaciones. Si no aparece, puede ser que su nombre no
  coincida con el del padrón.
"""
    )


def render_snii(person: str) -> None:
    """Su nivel en el SNII y su vigencia, con el corte del padrón. Nada si no aparece.

    Que alguien no esté en la tabla no quiere decir que no esté en el SNII (su nombre pudo no
    coincidir), así que la ausencia nunca se muestra.
    """
    snii = load_optional("snii")
    found = snii.filter(pl.col("person") == person) if snii is not None else None
    if found is None or found.is_empty():
        return
    row = found.row(0, named=True)
    with st.container(horizontal=True, gap="small", vertical_alignment="center"):
        st.badge(f"SNII · {row['level']}", icon=":material/workspace_premium:", color="primary")
        st.caption(f"{snii_term(row)} · según el padrón del SNII del {row['cut']} (SECIHTI)")


def snii_term(row: dict) -> str:
    """La vigencia, sin dar por vencido a nadie: el padrón puede ser de hace meses.

    Si ya pasó el año en que vencía, lo más probable es que haya renovado y el padrón no lo
    diga todavía; por eso "por actualizar" y no la fecha.
    """
    if row["end"] is None:
        return f"Desde {row['start']}"
    if row["end"] < CURRENT_YEAR:
        return "Vigencia por actualizar"
    return f"Vigente {row['start']}–{row['end']}"


def render_cards(profile: dict, per_year: pl.DataFrame) -> None:
    """Las tarjetas con los totales de tesis, productos y proyectos."""
    sparkline = every_year(per_year.group_by("year").agg(pl.sum("outputs")), "outputs")
    with st.container(horizontal=True, gap="small"):
        st.metric("Tesis como Director 1", profile["director_1"], border=True)
        st.metric("Tesis como Director 2", profile["director_2"], border=True)
        st.metric("Comités tutoriales", profile["committee"], border=True)
        st.metric(
            "Productos",
            profile["outputs"],
            f"{profile['first_year']}–{profile['last_year']}" if profile["first_year"] else None,
            delta_color="off",
            delta_arrow="off",
            border=True,
            chart_data=sparkline["outputs"].to_list() or None,
            chart_type="bar",
            help=sparkline_help(sparkline),
        )
        st.metric(
            "Proyectos",
            profile["projects"],
            f"{profile['projects_led']} como responsable",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )


def render_overview(person: str, profile: dict) -> None:
    """A qué dedica su trabajo, sus tesis por nivel y rol, y sus publicaciones del CIC."""
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**¿A qué dedica su trabajo?**")
        work = pl.DataFrame(
            {
                "what": list(WORK_COLORS),
                "n": [
                    profile["articles"],
                    profile["conferences"],
                    profile["director_1"] + profile["director_2"],
                    profile["committee"],
                    profile["projects"],
                ],
            }
        )
        fig = px.bar(
            work,
            x="n",
            y="what",
            orientation="h",
            color="what",
            color_discrete_map=WORK_COLORS,
            category_orders={"what": list(WORK_COLORS)},
            labels={"n": "Cantidad", "what": ""},
        )
        fig.update_layout(height=300, showlegend=False)
        show(fig)
    with right:
        st.markdown("**Tesis por nivel y rol**")
        mix = load("advisor_roles").filter(pl.col("person") == person)
        if mix.is_empty():
            st.caption("Sin tesis en el catálogo.")
        else:
            # Los niveles en el mismo orden para todas las personas, como en Asesores; si
            # no, el primero sería el de la primera fila. La leyenda va arriba: abajo se
            # encimaba con el título «Nivel».
            levels = sorted(load("advisor_roles")["level"].unique())
            fig = px.bar(
                mix,
                x="level",
                y="theses",
                color="role",
                color_discrete_map=ROLE_COLORS,
                category_orders={"role": ROLES, "level": levels},
                labels=LABELS,
            )
            fig.update_layout(
                height=300, legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"}
            )
            show(fig)
    render_catalog_titles(person)


def render_by_year(person: str, per_year: pl.DataFrame) -> None:
    """Artículos y congresos por año, con el deslizador de años."""
    if per_year.is_empty():
        st.caption("Sin artículos ni congresos con año en el catálogo.")
    else:
        first, last = year_range(per_year["year"], key=f"years-{person}")
        scoped = per_year.filter(pl.col("year").is_between(first, last))
        fig = px.bar(
            scoped.sort("year"),
            x="year",
            y="outputs",
            color="kind",
            color_discrete_map=KIND_COLORS,
            category_orders={"kind": list(KIND_COLORS)},
            labels=LABELS,
        )
        fig.update_layout(height=320, legend={"orientation": "h", "y": 1.1})
        year_axis(fig, scoped["year"].unique().sort().to_list())
        show(fig)
    st.caption(
        "Las tesis no tienen año en el catálogo del CIC, así que no pueden ir en esta línea "
        "de tiempo; sus totales están en **Panorama**."
    )


def render_venues(person: str) -> None:
    """Dónde publica, según el catálogo del CIC y según OpenAlex."""
    st.markdown("**Según el catálogo del CIC**")
    render_catalog_venues(person)
    st.markdown("**Según OpenAlex**")
    render_openalex_venues(person)


def render_catalog_venues(person: str) -> None:
    """Las revistas y congresos donde más publica, según el catálogo del CIC."""
    venues = load_optional("person_venues")
    if venues is None:
        st.caption("Esta instantánea de datos todavía no incluye las revistas de cada persona.")
        return
    shown = show_venues(venues.filter(pl.col("person") == person), VENUES_SHOWN)
    if not shown:
        st.caption("Sin artículos ni congresos con revista registrada en el catálogo del CIC.")
        return
    st.caption(
        f"Sus {shown} revistas y congresos con más productos en el catálogo del CIC. "
        "Pasa el cursor sobre una barra para ver su primer y último año."
    )


def render_openalex_venues(person: str) -> None:
    """Las revistas y congresos con más de sus trabajos en OpenAlex."""
    venues = load_optional("openalex_venues")
    shown = (
        show_openalex_venues(venues.filter(pl.col("person") == person), VENUES_SHOWN)
        if venues is not None
        else 0
    )
    if not shown:
        st.caption(
            "Sin revistas de OpenAlex: esta persona no tiene un perfil vinculado, o la "
            "instantánea de datos todavía no las incluye."
        )
        return
    st.caption(
        f"Sus {shown} revistas y congresos con más trabajos en "
        f"[OpenAlex]({OPENALEX_URL}) (CC0): revistas, congresos y series de libros, sin "
        "tesis ni repositorios como arXiv o SSRN. OpenAlex indexa más de lo que registra el "
        "sitio del CIC, así que puede diferir del catálogo."
    )


def render_theses(person: str) -> None:
    """Las tesis en que participa, por rol, con sus directores y su comité."""
    theses = load_optional("thesis_titles")
    if theses is None:
        st.caption("Esta instantánea de datos todavía no incluye los títulos de tesis.")
        return
    by_role = {
        "Como Director 1": theses.filter(pl.col("director_1") == person),
        "Como Director 2": theses.filter(pl.col("director_2") == person),
        "En comité tutorial": theses.filter(pl.col("committee").list.contains(person)),
    }
    shown = {label: rows for label, rows in by_role.items() if not rows.is_empty()}
    if not shown:
        st.caption("Sin tesis en el catálogo del CIC.")
        return
    for i, (label, rows) in enumerate(shown.items()):
        with st.expander(f"{label} ({rows.height})", expanded=i == 0):
            ordered = rows.sort(["level", "title"], descending=[False, False])
            st.markdown("\n".join(thesis_lines(ordered)))
    st.caption(
        "Títulos del sitio del CIC, sin el nombre del alumno. Solo se nombra a quien aparece "
        'en este tablero; "personas más" son quienes también participaron, como '
        "profesores que ya no están en el CIC."
    )


def render_projects(person: str) -> None:
    """Los proyectos de investigación de una persona, los más recientes primero."""
    projects = load_optional("project_titles")
    if projects is None:
        st.caption("Esta instantánea de datos todavía no incluye los títulos de proyectos.")
        return
    mine = projects.filter(pl.col("person") == person)
    if mine.is_empty():
        st.caption("Sin proyectos registrados en el catálogo del CIC.")
        return
    st.markdown("\n".join(project_lines(mine.head(PROJECTS_SHOWN))))
    if mine.height > PROJECTS_SHOWN:
        with st.expander(f"Ver los {mine.height} proyectos"):
            st.markdown("\n".join(project_lines(mine.slice(PROJECTS_SHOWN))))
    st.caption(
        "Proyectos registrados en el sitio del CIC. Un proyecto registrado en varios años "
        "aparece una vez, con todos sus años."
    )


def render_topics(person: str) -> None:
    """Sus temas característicos y con quién coincide en tesis."""
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Temas característicos**")
        counts = load("term_person").filter(pl.col("person") == person).select("term", "titles")
        terms = distinctive(counts, 12).sort("score")
        if terms.is_empty():
            st.caption("Sin títulos suficientes para calcular temas.")
        else:
            show_terms(terms, "titles", height=340)
    with right:
        st.markdown("**Con quién coincide en tesis**")
        pairs = load("person_pairs").filter(pl.col("person") == person).sort("theses")
        if pairs.is_empty():
            st.caption("Sin colaboraciones registradas.")
        else:
            fig = px.bar(
                pairs,
                x="theses",
                y="other",
                orientation="h",
                color_discrete_sequence=[ORANGE],
                labels=LABELS,
            )
            fig.update_layout(height=340)
            show(fig)


def render_standing(person: str, profile: dict) -> None:
    """Su lugar entre el personal investigador del CIC y su punto en publicar vs. dirigir."""
    if profile["lab"] is None:
        st.caption(
            "Esta comparación es entre el personal con laboratorio en el CIC, y esta persona "
            "participa como externa."
        )
        return
    researchers = load("people").drop_nulls("lab")
    with st.container(horizontal=True, gap="small"):
        for column, label in STANDING.items():
            place = researchers.filter(pl.col(column) > profile[column]).height + 1
            st.metric(label, f"#{place} de {researchers.height}", border=True)
    st.markdown("**Publicar vs. dirigir**")
    render_publishing_vs_supervising(highlight=person)


def render_publishing_vs_supervising(highlight: str | None = None) -> None:
    """Cada persona investigadora por productos y tesis que dirige; `highlight` resalta a una.

    La leyenda lleva siglas y va debajo: con los nombres completos a un lado, en un celular no
    quedaría ancho para los puntos. El tooltip muestra el nombre completo.
    """
    researchers = load("people").drop_nulls("lab")
    colors = lab_colors()
    # Cada serie es un laboratorio y solo su nombre en la leyenda se acorta: dos siglas
    # iguales no juntarían a dos laboratorios en un mismo color.
    fig = px.scatter(
        researchers,
        x="outputs",
        y="director_1",
        size="projects_led",
        size_max=35,
        color="lab",
        color_discrete_map=colors,
        category_orders={"lab": sorted(colors, key=lab_code)},
        hover_name="person",
        hover_data={"lab": True, "outputs": True, "director_1": True, "projects_led": True},
        labels={**LABELS, "outputs": "Productos (artículos y congresos)"},
    )
    fig.for_each_trace(lambda trace: trace.update(name=lab_code(trace.name)))
    fig.update_traces(marker={"line": {"width": 0.5, "color": "white"}, "sizemin": 4})
    me = researchers.filter(pl.col("person") == highlight) if highlight else researchers.clear()
    if not me.is_empty():
        fig.update_traces(opacity=0.35)
        fig.add_trace(
            go.Scatter(
                x=me["outputs"],
                y=me["director_1"],
                mode="markers+text",
                text=me["person"],
                textposition="top center",
                marker={
                    "symbol": "star",
                    "size": 24,
                    "color": colors[me["lab"][0]],
                    "line": {"width": 1.5, "color": "white"},
                },
                name=highlight,
                showlegend=False,
                hovertemplate="<b>%{text}</b><br>Productos: %{x}<br>"
                "Tesis como Director 1: %{y}<extra></extra>",
            )
        )
    fig.update_layout(height=560, legend={"orientation": "h", "y": -0.15, "yanchor": "top"})
    show(fig)
    lab_codes(researchers["lab"].unique().to_list())


def render_catalog_titles(person: str) -> None:
    """Las 5 publicaciones más recientes del catálogo del CIC y, desplegables, hasta 30."""
    titles = load_optional("output_titles")
    works = (
        titles.filter(pl.col("person") == person).sort("year", descending=True, nulls_last=True)
        if titles is not None
        else None
    )
    if works is None or works.is_empty():
        return
    st.markdown("**Publicaciones en el catálogo del CIC**")
    st.markdown("\n".join(catalog_lines(works.head(5))))
    if works.height <= 5:
        return
    with st.expander(f"Ver las {works.height} publicaciones del catálogo"):
        st.markdown("\n".join(catalog_lines(works.head(30))))
        if works.height > 30:
            st.caption(f"Se muestran las 30 más recientes de {works.height}.")


def render_openalex(person: str) -> None:
    """Métricas, citas por año y trabajos más citados según OpenAlex."""
    authors = load_optional("openalex_authors")
    found = authors.filter(pl.col("person") == person) if authors is not None else None
    if found is None or found.is_empty():
        st.caption("Esta persona no tiene un perfil de OpenAlex vinculado.")
        return
    author = found.row(0, named=True)

    with st.container(horizontal=True, gap="small"):
        st.metric("Trabajos en OpenAlex", f"{author['works_count']:,}", border=True)
        st.metric("Citas", f"{author['cited_by_count']:,}", border=True)
        st.metric(
            "Índice h",
            author["h_index"],
            border=True,
            help="h trabajos con al menos h citas cada uno.",
        )
        st.metric(
            "Índice i10",
            author["i10_index"],
            border=True,
            help="Trabajos con al menos 10 citas.",
        )
    if author["topics"]:
        st.caption(f"Temas según OpenAlex: {author['topics']}")
    ids = [i for i in author["openalex_ids"].split("|") if i]
    if ids:
        st.link_button(
            "Ver perfil en OpenAlex",
            f"{OPENALEX_URL}/{ids[0]}",
            icon=":material/open_in_new:",
        )

    years = load_optional("openalex_years")
    if years is not None:
        cited = years.filter((pl.col("person") == person) & (pl.col("citations") > 0)).sort("year")
        if not cited.is_empty():
            fig = px.bar(
                cited,
                x="year",
                y="citations",
                color_discrete_sequence=[BLUE],
                labels={"year": "Año", "citations": "Citas recibidas"},
                title="Citas recibidas por año",
            )
            fig.update_layout(height=280)
            year_axis(fig, cited["year"].unique().sort().to_list())
            show(fig)

    works = load_optional("openalex_works")
    # Una instantánea anterior al filtro de openalex.py aún puede traer tesis.
    top = (
        works.filter((pl.col("person") == person) & ~pl.col("type").is_in(HIDDEN_WORK_TYPES)).sort(
            "cited_by_count", descending=True
        )
        if works is not None
        else None
    )
    if top is not None and not top.is_empty():
        st.markdown("**Trabajos más citados**")
        st.markdown("\n".join(openalex_lines(top.head(10))))
        if top.height > 10:
            with st.expander(f"Ver los {top.height} trabajos guardados"):
                st.markdown("\n".join(openalex_lines(top.slice(10))))
    st.caption(
        f"Fuente: [OpenAlex]({OPENALEX_URL}), datos de dominio público (CC0). OpenAlex cuenta "
        "todo lo que tiene indexado, no solo lo registrado en el sitio del CIC, así que sus "
        "cifras pueden diferir de las demás pestañas. Un perfil mal vinculado se puede reportar "
        "como dice **Acerca de**."
    )


@st.dialog("Perfil", width="large")
def profile_dialog(person: str, intro: Callable[[], None] | None = None) -> None:
    """El perfil en un diálogo; `intro`, si se da, dibuja algo propio de quien lo abre."""
    st.markdown(f"### {person}")
    profile_link(person, "Abrir en Perfil de asesor")
    if intro is not None:
        intro()
    render_profile(person)


def profile_link(person: str, label: str | None = None) -> None:
    """Enlace a la página Perfil de asesor, ya con esta persona elegida."""
    st.page_link(
        "views/perfil.py",
        label=label or person,
        icon=":material/person_search:",
        query_params={"persona": person},
    )
