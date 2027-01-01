import polars as pl
import streamlit as st

from cic_dashboard.snapshot.analytics import rising_terms, unique_duos
from cic_dashboard.snapshot.store import load, load_optional, snapshot_year
from cic_dashboard.ui.charts import every_year, sparkline_help, year_card
from cic_dashboard.ui.format import ratio
from cic_dashboard.ui.markdown import md_escape
from cic_dashboard.ui.widgets import footer

# The snapshot's year, not the clock's: in January the catalog has nothing of the new year.
data_year = snapshot_year()
with st.container(border=True, key="cic-home-hero"):
    intro, action = st.columns([3, 1.25], vertical_alignment="center")
    with intro:
        st.title("El CIC en datos")
        st.markdown(
            "Explora qué investiga el **Centro de Investigación en Computación del IPN**, "
            "quién lo hace y cómo cambia. Si buscas tema, laboratorio o asesor, empieza "
            "por tu idea."
        )
    with action:
        st.button(
            "Explora una idea",
            type="primary",
            icon=":material/search:",
            on_click=st.switch_page,
            args=("ui/pages/finder.py",),
            width="stretch",
        )
        st.caption("Encuentra laboratorios y asesores con temas afines.")
        st.button(
            "Pregúntale al CIC",
            icon=":material/forum:",
            on_click=st.switch_page,
            args=("ui/pages/chat.py",),
            width="stretch",
        )

outputs = load("outputs_by_year").filter(pl.col("lab").is_null())
per_year = every_year(
    outputs.filter(pl.col("year").is_between(data_year - 15, data_year - 1))
    .group_by("year")
    .agg(pl.sum("outputs")),
    "outputs",
)
# A row that wraps by itself: five cards on desktop, two per row on a phone.
with st.container(horizontal=True, gap="small"):
    for metric, value in load("totals").iter_rows():
        if metric == "Artículos y congresos":
            year_card(
                metric,
                f"{value:,}",
                per_year,
                "outputs",
                unit="productos",
                key="home",
                help=f"{sparkline_help(per_year) or ''} No se incluye {data_year} porque sus "
                "datos son parciales.".strip(),
            )
        else:
            st.metric(metric, f"{value:,}", border=True)

st.subheader("¿Por dónde empezar?")
# The finder and the chat already lead the hero, so the cards cover the other data sections
# (Acerca de stays in the menu): on a phone the top menu folds away, and this grid is how most
# visitors discover the rest of the site.
cards = [
    (
        "ui/pages/labs.py",
        ":material/science:",
        "Laboratorios",
        f"Compara los {load('lab_stats').height} laboratorios: tesis, artículos, proyectos y "
        "los temas que los distinguen.",
    ),
    (
        "ui/pages/advisors.py",
        ":material/school:",
        "Asesores",
        "Quién dirige más tesis, en qué temas trabaja cada persona y con quién colabora.",
    ),
    (
        "ui/pages/profile.py",
        ":material/person_search:",
        "Perfiles",
        "Todo sobre una persona: sus tesis, temas, proyectos y publicaciones.",
    ),
    (
        "ui/pages/topics.py",
        ":material/trending_up:",
        "Temas",
        "Cómo cambia cada tema con los años: qué temas crecen y cuáles van a la baja.",
    ),
    (
        "ui/pages/collaboration.py",
        ":material/hub:",
        "Colaboración",
        "Qué laboratorios y qué personas trabajan juntos con más frecuencia.",
    ),
    (
        "ui/pages/production.py",
        ":material/article:",
        "Producción",
        "Artículos, congresos y proyectos por año, y dónde publica el CIC.",
    ),
]
for start in range(0, len(cards), 3):
    for column, (page, icon, title, blurb) in zip(
        st.columns(3), cards[start : start + 3], strict=True
    ):
        # The key lets styles.py turn the whole card into the link's click target.
        slug = page.removeprefix("ui/pages/").removesuffix(".py")
        with column.container(border=True, height="stretch", key=f"cic-start-{slug}"):
            st.page_link(page, label=f"**{title}**", icon=icon)
            st.caption(blurb)

st.subheader("¿Sabías que…?")
labs = load("lab_stats")
# `rising` goes from the steepest fall to the steepest rise.
rising = rising_terms(4, 8).filter(pl.col("term").str.contains(" "))


def first_row(frame: pl.DataFrame, by: str) -> dict | None:
    """The row with the largest `by`, or None when the table is empty."""
    return None if frame.is_empty() else frame.sort(by, descending=True).row(0, named=True)


def trend(term: str, label: str) -> str | None:
    """How a term changed between the two windows, as in "deep learning subió (12 → 27)".

    The verb comes from the numbers, so it stays true with another snapshot.
    """
    row = rising.filter(pl.col("term") == term)
    if row.is_empty():
        return None
    before, now = row["before"][0], row["recent"][0]
    if before == 0:
        verb = "apareció"
    elif now == before:
        verb = "se mantuvo"
    else:
        verb = "subió" if now > before else "bajó"
    return f"{label} {verb} ({before} → {now})"


def top_lab_fact() -> str | None:
    top = first_row(labs, "theses")
    if top is None:
        return None
    return (
        f"**{md_escape(top['lab'])}** es el laboratorio con más tesis dirigidas: "
        f"**{top['theses']:,}**."
    )


def rising_fact() -> str | None:
    growing = rising.filter(pl.col("change") > 0).tail(3)["term"].reverse().to_list()
    if not growing:
        return None
    return (
        "Los temas que más crecieron en los títulos de los últimos 4 años completos son "
        + ", ".join(f"**{md_escape(term)}**" for term in growing)
        + "."
    )


def lab_pair_fact() -> str | None:
    pairs = load("lab_pairs").filter(pl.col("link") == "Artículos y congresos")
    top = first_row(pairs, "items")
    if top is None:
        return None
    return (
        f"Los laboratorios que más artículos comparten son **{md_escape(top['lab_a'])}** y "
        f"**{md_escape(top['lab_b'])}** ({top['items']:,})."
    )


def english_fact() -> str | None:
    recent = load("language").filter(
        pl.col("year").is_between(data_year - 4, data_year)
        & pl.col("source").is_in(["Artículo", "Congreso"])
    )
    if recent.is_empty():
        return None
    english = ratio(recent["english"].sum(), recent["titles"].sum())
    return (
        f"El **{english:.0%}** de los artículos y congresos de los últimos 5 años tiene título "
        "en inglés."
    )


def top_advisor_fact() -> str | None:
    top = first_row(load("people"), "director_1")
    if top is None or not top["director_1"]:
        return None
    return (
        f"**{md_escape(top['person'])}** es Director 1 de **{top['director_1']:,}** tesis, "
        "más que nadie en el catálogo."
    )


def doctorate_fact() -> str | None:
    doctorate = ratio(labs["doctorate"].sum(), labs["theses"].sum())
    if not doctorate:
        return None
    return (
        f"Una de cada {round(1 / doctorate)} tesis con laboratorio asignado es de doctorado "
        f"(**{doctorate:.0%}**)."
    )


def top_work_fact() -> str | None:
    # OpenAlex data is optional: the page must work without it.
    works = load_optional("openalex_works")
    top = first_row(works, "cited_by_count") if works is not None else None
    if top is None:
        return None
    year = f" ({top['year']})" if top["year"] else ""
    return (
        f"El trabajo más citado de alguien del CIC es «{md_escape(top['title'])}»{year}, de "
        f"**{md_escape(top['person'])}**: **{top['cited_by_count']:,}** citas en OpenAlex."
    )


def duo_fact() -> str | None:
    duos = unique_duos(load("person_pairs"))
    top = first_row(duos, "theses")
    if top is None:
        return None
    return (
        f"**{md_escape(top['person'])}** y **{md_escape(top['other'])}** coinciden en "
        f"**{top['theses']:,}** tesis: ninguna otra dupla del CIC se repite tanto."
    )


def falling_fact() -> str | None:
    falling = rising.filter(pl.col("change") < 0)
    if falling.is_empty():
        return None
    top = falling.row(0, named=True)
    # The contrast with what replaces plain neural networks. "large language" is the word
    # pair that is counted: the LLM titles that spell it out.
    contrast = [
        text
        for text in (
            trend("deep learning", "**deep learning**"),
            trend("large language", "**large language** (los LLM)"),
        )
        if text
    ]
    return (
        "El tema que más cayó en proporción de los títulos de los últimos 4 años completos es "
        f"**{md_escape(top['term'])}** ({top['before']} → {top['recent']} títulos)"
        + (", mientras " + " y ".join(contrast) if contrast else "")
        + "."
    )


candidates = [
    (":material/emoji_events:", top_lab_fact()),
    (":material/trending_up:", rising_fact()),
    (":material/handshake:", lab_pair_fact()),
    (":material/translate:", english_fact()),
    (":material/school:", top_advisor_fact()),
    (":material/workspace_premium:", doctorate_fact()),
    (":material/format_quote:", top_work_fact()),
    (":material/group:", duo_fact()),
    (":material/trending_down:", falling_fact()),
]
# A fact without data is left out, and the last row may be shorter than three.
facts = [(icon, fact) for icon, fact in candidates if fact]
for start in range(0, len(facts), 3):
    for column, (icon, fact) in zip(st.columns(3), facts[start : start + 3], strict=False):
        with column.container(border=True, height="stretch"):
            st.markdown(f"{icon} {fact}")

with st.expander("Cómo usar las gráficas", icon=":material/touch_app:"):
    st.markdown(
        """
- **Pasa el cursor** (o toca, en el celular) sobre una barra o un punto para ver sus números.
- **Haz clic en la leyenda** para ocultar una serie; **doble clic** para dejar solo esa.
- Al pasar el cursor (o tocar) una gráfica aparecen sus botones: **+** y **−** para acercarte,
  la **casita** para regresarla a su tamaño y la **cámara** para guardarla como imagen.
- Cada sección tiene un desplegable **¿Cómo se calcula?** que explica de dónde sale cada número.
"""
    )

footer()
