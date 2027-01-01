import plotly.express as px
import polars as pl
import streamlit as st

from cic_dashboard import text
from cic_dashboard.snapshot.analytics import rising_terms
from cic_dashboard.snapshot.store import last_complete_year, load, snapshot_year
from cic_dashboard.ui.charts import show
from cic_dashboard.ui.format import number, ratio
from cic_dashboard.ui.theme import CHART_COLORS, CORAL, GOLD, LABELS, LANGUAGE_COLORS
from cic_dashboard.ui.widgets import explain, footer

# The snapshot's year, not the clock's: in January the catalog has nothing of the new year.
data_year = snapshot_year()
term_year, term_lab = load("term_year"), load("term_lab")
ALL_THESES = "Todas"
SUGGESTIONS = {
    "IA clásica vs. moderna": "redes neuronales, deep learning, fuzzy, algoritmos geneticos",
    "Lenguaje": "nlp, natural language, lenguaje natural, sentiment",
    "Seguridad": "seguridad, criptografia, blockchain, malware",
    "Hardware": "fpga, embedded, sensores, iot",
}


def use_suggestion() -> None:
    picked = st.session_state.get("suggestion")
    if picked:
        st.session_state["terms"] = SUGGESTIONS[picked]


def follow_term(term: str) -> None:
    st.session_state["terms"] = term
    # The search box no longer holds the chosen idea: left selected, clicking it again would
    # only deselect it, without bringing its terms back.
    st.session_state["suggestion"] = None


st.title("Temas")
st.markdown(
    "Todos los títulos del CIC (tesis, artículos, congresos y proyectos) partidos en palabras "
    "y pares de palabras. Así se sigue cada tema con los años, sin modelos de inteligencia "
    "artificial."
)

# --- Follow a term ----------------------------------------------------------

st.subheader("Sigue un tema")
if "terms" not in st.session_state:
    st.session_state["terms"] = "deep learning, redes neuronales, blockchain, fuzzy"
st.pills("Ideas para comparar:", list(SUGGESTIONS), key="suggestion", on_change=use_suggestion)
left, right = st.columns([3, 2])
raw = left.text_input("Términos separados por comas, en español o inglés", key="terms")
sources = sorted(term_year["source"].unique())
picked = right.multiselect("Fuentes", sources, default=sources)
wanted = list(dict.fromkeys(" ".join(text.words(t)) for t in raw.split(",") if t.strip()))

in_titles = set(term_year.filter(pl.col("source").is_in(picked))["term"])
found = [term for term in wanted if term in in_titles]
# One color per term, the same in both charts: a repeated one would name two terms.
wanted = found[: len(CHART_COLORS)]
if len(found) > len(wanted):
    st.caption(f"Se comparan los primeros {len(wanted)} términos con resultados.")
term_colors = dict(zip(wanted, CHART_COLORS, strict=False))

hits = term_year.filter(pl.col("term").is_in(wanted) & pl.col("source").is_in(picked))
if hits.is_empty():
    st.warning(
        "Ningún título tiene esos términos. Prueba otra ortografía o una sola palabra.",
        icon=":material/search_off:",
    )
else:
    dated = hits.drop_nulls("year").group_by("term", "year").agg(pl.sum("titles"))
    if not dated.is_empty():
        # Years without matches count as zero so the lines do not jump.
        all_years = pl.DataFrame(
            {"year": range(int(number(dated["year"].min())), int(number(dated["year"].max())) + 1)},
            schema={"year": pl.Int32},
        )
        dated = (
            dated.select("term")
            .unique()
            .join(all_years, how="cross")
            .join(dated, on=["term", "year"], how="left")
            .with_columns(pl.col("titles").fill_null(0))
        )
    by_lab = (
        term_lab.filter(pl.col("term").is_in(wanted) & pl.col("source").is_in(picked))
        .group_by("term", "lab")
        .agg(pl.sum("titles"))
    )
    left, right = st.columns([3, 2])
    with left:
        fig = px.line(
            dated.sort("year"),
            x="year",
            y="titles",
            color="term",
            markers=True,
            labels=LABELS,
            category_orders={"term": wanted},
            color_discrete_map=term_colors,
            title="Títulos por año",
        )
        show(fig)
    with right:
        fig = px.bar(
            by_lab,
            x="titles",
            y="lab",
            color="term",
            orientation="h",
            labels=LABELS,
            category_orders={"term": wanted},
            color_discrete_map=term_colors,
            title="Por laboratorio",
        )
        fig.update_yaxes(categoryorder="total ascending")
        fig.update_layout(showlegend=False)
        show(fig)
explain(
    """
Cada título se pasa a minúsculas, sin acentos, y se quitan palabras vacías (*de*, *para*,
*the*, *of*…). Quedan palabras sueltas y pares de palabras vecinas, como *“deep learning”* o
*“redes neuronales”*. Un término solo se publica si aparece en **al menos tres títulos**.

Las tesis no tienen año en el catálogo, así que solo aparecen en la gráfica por laboratorio.
"""
)

# --- Rising and fading ------------------------------------------------------

st.subheader("¿Qué temas crecen y cuáles van a la baja?")
st.markdown(
    "Compara qué tanto aparece cada término en los títulos recientes contra la ventana "
    "anterior del mismo tamaño. Elige un término abajo o escríbelo en el buscador de arriba "
    "para ver su curva."
)
left, right, note = st.columns([2, 2, 1])
window = left.slider("Ventana (años)", 2, 8, 4)
min_titles = right.slider("Mínimo de títulos", 3, 30, 8)
trend_year = last_complete_year()
note.markdown(
    f"Ventana reciente: **{trend_year - window + 1}–{trend_year}**  \n"
    f"Anterior: **{trend_year - 2 * window + 1}–{trend_year - window}**"
)
rising = rising_terms(window, min_titles)
shown = (
    pl.concat([rising.head(12), rising.tail(12)])
    .unique("term")
    .with_columns(
        direction=pl.when(pl.col("change") > 0).then(pl.lit("Crece")).otherwise(pl.lit("Baja"))
    )
)
fig = px.bar(
    shown,
    x="change",
    y="term",
    color="direction",
    orientation="h",
    color_discrete_map={"Crece": GOLD, "Baja": CORAL},
    hover_data={"change": ":+.2f", "recent": True, "before": True, "direction": False},
    labels={
        **LABELS,
        "change": "Cambio en la proporción de títulos (puntos porcentuales)",
        "recent": "Títulos recientes",
        "before": "Títulos anteriores",
    },
)
fig.update_yaxes(categoryorder="total ascending")
fig.update_layout(height=18 * shown.height + 140, legend={"orientation": "h", "y": 1.05})
show(fig)
# Only terms with a curve in the sources picked above: the comparison reads every source, and
# a term without dated titles in the picked ones would lead to an empty chart.
with_curve = term_year.filter(pl.col("source").is_in(picked)).drop_nulls("year")["term"].unique()
followable = rising.filter(pl.col("term").is_in(with_curve.to_list()))
quick_terms = (
    followable.filter(pl.col("change") > 0).tail(4)["term"].reverse().to_list()
    + followable.filter(pl.col("change") < 0).head(4)["term"].to_list()
)
if quick_terms:
    st.caption("Ver la curva de un término arriba:")
    with st.container(horizontal=True, gap="small"):
        for idx, term in enumerate(quick_terms):
            st.button(
                term,
                key=f"trend-term-{idx}",
                icon=":material/show_chart:",
                on_click=follow_term,
                args=(term,),
            )
explain(
    f"""
Para cada término se calcula qué porcentaje de los títulos fechados (artículos, congresos y
proyectos) lo menciona en la ventana reciente, y se le resta ese porcentaje en la ventana
anterior. Un **+0.5** significa que medio punto porcentual más de los títulos lo usan ahora.

Solo se comparan años completos: los datos de {data_year} son parciales y no entran. Además, el
catálogo puede tardar en registrar lo más reciente.
"""
)

# --- Language ---------------------------------------------------------------

st.subheader("¿Español o inglés?")
language = load("language")
theses_lang = language.filter(pl.col("source") == "Tesis")
thesis_share = ratio(theses_lang["english"].sum(), theses_lang["titles"].sum())
# Each level and, on top, all theses together (including those with no level).
by_level = (
    pl.concat([theses_lang.drop_nulls("level"), theses_lang.with_columns(level=pl.lit(ALL_THESES))])
    .group_by("level")
    .agg(pl.sum("english", "titles"))
    .with_columns(spanish=pl.col("titles") - pl.col("english"))
    .unpivot(on=["spanish", "english"], index=["level", "titles"], variable_name="language")
    .with_columns(
        pl.col("language").replace_strict({"spanish": "Español", "english": "Inglés"}),
        share=pl.col("value") / pl.col("titles"),
    )
)
left, right = st.columns([1, 4])
left.metric("Tesis en inglés", f"{thesis_share:.0%}", border=True)
with right:
    # Titles go outside the chart: Plotly does not wrap them, and on a phone they would
    # be cut off or overlap the legend.
    st.markdown("**Todas las tesis, por idioma del título**")
    fig = px.bar(
        by_level,
        x="value",
        y="level",
        color="language",
        orientation="h",
        text="value",
        color_discrete_map=LANGUAGE_COLORS,
        category_orders={
            "level": [ALL_THESES, *sorted(theses_lang["level"].drop_nulls().unique())],
            "language": list(LANGUAGE_COLORS),
        },
        hover_data={"share": ":.0%", "titles": False},
        labels={
            **LABELS,
            "value": "Tesis",
            "language": "Idioma del título",
            "share": "Proporción",
        },
    )
    fig.update_layout(height=240, legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"})
    fig.update_yaxes(title=None)
    # Horizontal and inside their segment: in a narrow one Plotly would rotate or move them out.
    fig.update_traces(textposition="inside", textangle=0, insidetextanchor="middle")
    show(fig)

by_year = (
    language.drop_nulls("year")
    .filter(pl.col("year").is_between(data_year - 25, data_year) & (pl.col("titles") >= 5))
    .with_columns(share=pl.col("english") / pl.col("titles"))
    .sort("year")
)
st.markdown("**Títulos en inglés por año, según su fuente**")
fig = px.line(
    by_year,
    x="year",
    y="share",
    color="source",
    # Without a fixed order, the legend and colors changed from one load to the next.
    category_orders={"source": sorted(by_year["source"].unique())},
    markers=True,
    line_shape="spline",
    hover_data={"titles": True},
    labels={**LABELS, "share": "Títulos en inglés"},
)
fig.update_yaxes(tickformat=".0%")
show(fig)
explain(
    """
El idioma de cada título lo decide [Lingua](https://github.com/pemistahl/lingua-py), un
detector de idioma estadístico que funciona bien con textos cortos, eligiendo solo entre
español e inglés. Mira el título completo, así que uno en español con términos técnicos en
inglés, como *“Deep learning para detección de malware”*, cuenta como español. Si un título
trae su traducción al final,
entre paréntesis o corchetes, cuenta la parte original. Los títulos sin letras, como un
año, no se cuentan.

El catálogo registra el título de cada tesis, no el idioma en que está escrita; casi
siempre coinciden. Las tesis no tienen año, por eso no aparecen en la gráfica por año.
"""
)
footer()
