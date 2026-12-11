"""Finding labs and advisors from a thesis idea."""

import logging
import threading
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from functools import partial

import plotly.express as px
import polars as pl
import streamlit as st

from cic_dashboard import text
from cic_dashboard.llm.assistant import Suggestion, Summary, advisor_summary, neighbor_areas
from cic_dashboard.llm.dashscope import (
    MAX_QUERY_CHARS,
    MAX_RERANK_DOCUMENTS,
    DashScopeClient,
    DashScopeError,
    is_configured,
)
from cic_dashboard.search import billing, corpus, index, ranking
from cic_dashboard.search.billing import QuotaExceededError, billed_action
from cic_dashboard.search.index import TitleIndex
from cic_dashboard.search.limits import SEARCHES_AT_ONCE, LimitReason, SearchLimiter, client_key
from cic_dashboard.search.recommend import EVIDENCE_LIMIT
from cic_dashboard.search.service import Fallback, Results, SearchService
from cic_dashboard.snapshot.store import load, table_path
from cic_dashboard.snapshot.titles import tidy_titles
from cic_dashboard.ui.charts import show
from cic_dashboard.ui.format import count_label
from cic_dashboard.ui.markdown import md_escape
from cic_dashboard.ui.profile import profile_dialog
from cic_dashboard.ui.theme import LABELS, TEAL_SCALE, lab_colors
from cic_dashboard.ui.widgets import explain, footer

EXAMPLES = {
    "Noticias falsas": "detección de noticias falsas en redes sociales con lenguaje natural",
    "Visión": "visión por computadora y redes neuronales convolucionales para imágenes médicas",
    "Robots": "robots móviles, control y navegación autónoma",
    "Ciberseguridad": "ciberseguridad, criptografía y detección de intrusiones",
    "Cuántica": "computación cuántica y algoritmos cuánticos",
    "Blockchain": "blockchain y contratos inteligentes",
    "Educación": "aprendizaje automático aplicado a la educación",
}
NO_LAB = "Sin laboratorio en el CIC"
# One line per AI helper call, without the idea; searches log theirs in SearchService.
log = logging.getLogger("cic.finder")


# --- Resources shared by every session ------------------------------------------------------


@st.cache_resource
def search_slots() -> threading.BoundedSemaphore:
    """How many semantic searches run at once; the rest wait their turn.

    Only searches use it: it protects memory and CPU, and chat calls use neither.
    """
    return threading.BoundedSemaphore(SEARCHES_AT_ONCE)


@st.cache_resource
def search_limiter() -> SearchLimiter:
    """A single counter for every session in the process."""
    return SearchLimiter()


def visitor() -> str:
    """The key the search limits count against: the visitor's IP (see client_key)."""
    return client_key(st.context.headers, st.context.ip_address)


def charge() -> None:
    """Counts the current visitor action against the limits (see billing.charge)."""
    billing.charge(search_limiter(), visitor())


def index_version() -> int | None:
    """The index version (its modification time); None if it does not exist yet."""
    path = table_path("title_embeddings")
    return path.stat().st_mtime_ns if path.exists() else None


# One shared copy: the previous version is evicted as soon as the file changes.
@st.cache_resource(max_entries=1, show_spinner=False)
def title_index(version: int) -> TitleIndex:
    """The index prepared once for every session; `version` keys the cache."""
    return index.prepare_index(tidy_titles(pl.read_parquet(table_path("title_embeddings"))))


# --- Cached calls: a repeated idea is not paid for again -------------------------------------


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_query_embedding(query: str) -> list[float]:
    """Avoids repeating the external call when Streamlit reruns the page."""
    charge()
    return DashScopeClient.from_env().embed_query(query)


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_title_rerank(query: str, titles: tuple[str, ...]) -> list[tuple[int, float]]:
    """Avoids repeating the reranking when Streamlit reruns the page."""
    charge()
    return DashScopeClient.from_env().rerank_titles(query, titles)


# `_index` is the index SearchService already checked, passed in rather than loaded again:
# while the embedding is on its way, a data sync could replace the file, and the ranking
# would then use other titles than the ones the results are grouped with. The leading "_"
# keeps it out of the cache key, which stays (query, version).


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_variants(query: str, version: int, _index: TitleIndex) -> dict[str, list[str]]:
    """Lexical variants of the idea in the index vocabulary."""
    return corpus.lexical_variants(query, _index.corpus)


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_ranking(query: str, version: int, _index: TitleIndex) -> pl.DataFrame:
    """The titles that can back a recommendation, already ordered by the hybrid search.

    Computed once per idea: opening a profile or switching tabs does not repeat it.
    """
    vector = cached_query_embedding(query)
    ranked = ranking.hybrid_rank_titles(_index, query, vector)
    return ranked.head(max(EVIDENCE_LIMIT, MAX_RERANK_DOCUMENTS))


class StreamlitBackend:
    """The SemanticBackend of this page: Streamlit caches, a spinner and a search slot."""

    def index_version(self) -> int | None:
        return index_version()

    def title_index(self, version: int) -> TitleIndex:
        return title_index(version)

    def variants(self, query: str, version: int, index: TitleIndex) -> dict[str, list[str]]:
        return cached_variants(query, version, index)

    def ranking(self, query: str, version: int, index: TitleIndex) -> pl.DataFrame:
        return cached_ranking(query, version, index)

    def rerank(self, query: str, titles: tuple[str, ...]) -> list[tuple[int, float]]:
        return cached_title_rerank(query, titles)

    def busy(self) -> AbstractContextManager[object]:
        stack = ExitStack()
        stack.enter_context(st.spinner("Buscando títulos relacionados…"))
        stack.enter_context(search_slots())
        stack.enter_context(billed_action())
        return stack


def search(query: str) -> Results:
    return SearchService(StreamlitBackend()).search(query)


# --- Notices about the results -----------------------------------------------------------------

UNAVAILABLE = "El modelo no respondió esta vez"
# Icons shared by several notices on this page.
INFO_ICON = ":material/info:"
NO_MATCH_ICON = ":material/search_off:"
CLOUD_OFF_ICON = ":material/cloud_off:"
LIMIT_MESSAGES = {
    # The limit is per IP: a whole classroom can reach it, not just the viewer.
    LimitReason.CLIENT: "Hubo muchas búsquedas desde tu red en la última hora",
    LimitReason.HOUR: "El tablero alcanzó su límite de búsquedas por hora",
    LimitReason.DAY: "El tablero alcanzó su límite de búsquedas del día",
}
SEMANTIC_FAILED = (
    "No se pudo completar la búsqueda semántica. Se muestran los resultados por "
    "coincidencia de términos."
)
# (kind, text, icon) for each term search that is not caused by a limit.
FALLBACK_NOTICES = {
    Fallback.TOO_LONG: (
        "info",
        f"Tu idea pasa de {MAX_QUERY_CHARS} caracteres; se usa la búsqueda por términos.",
        INFO_ICON,
    ),
    Fallback.NO_INDEX: (
        "info",
        "Aún no se generó el índice semántico; se usa la búsqueda por términos.",
        INFO_ICON,
    ),
    Fallback.NO_KEY: (
        "info",
        "DashScope no está configurado en el servidor; se usa la búsqueda por términos.",
        INFO_ICON,
    ),
    Fallback.STALE_INDEX: (
        "info",
        "El índice semántico es de otra instantánea de datos; se usa la búsqueda por "
        "términos hasta reconstruirlo.",
        ":material/update:",
    ),
    Fallback.BAD_INDEX: ("warning", SEMANTIC_FAILED, CLOUD_OFF_ICON),
    Fallback.PROVIDER: ("warning", SEMANTIC_FAILED, CLOUD_OFF_ICON),
    Fallback.INTERNAL: ("warning", SEMANTIC_FAILED, CLOUD_OFF_ICON),
}


def notices(results: Results) -> list[tuple[str, str, str]]:
    """What the visitor should know about their search: (kind, text, icon) for each notice."""
    if results.fallback is Fallback.QUOTA:
        limit = LIMIT_MESSAGES[results.limit or LimitReason.DAY]
        info = (
            f"{limit}; se muestra la búsqueda por términos, que no tiene límite. Vuelve a "
            "intentar más tarde."
        )
        return [("info", info, ":material/hourglass_top:")]
    if results.fallback is not None:
        return [FALLBACK_NOTICES[results.fallback]]
    found = []
    if not results.reranked:
        warning = "No se pudo ordenar los títulos con el reranker; se usa el ranking híbrido."
        found.append(("warning", warning, CLOUD_OFF_ICON))
    if results.uncovered:
        missing = ", ".join(f"«{word}»" for word in results.uncovered)
        info = (
            f"Ningún título del catálogo menciona {missing}. Las sugerencias se basan en el "
            "resto de tu idea y en temas parecidos: tómalas como un punto de partida."
        )
        found.append(("info", info, NO_MATCH_ICON))
    return found


# --- The idea box and the AI helpers ------------------------------------------------------------


def set_idea(new_text: str) -> None:
    """Writes into the idea box from code, such as an example or a suggestion.

    The box is inside a form, where the browser does not show a value changed from the
    session. With a new key, Streamlit draws it again with the new text.
    """
    st.session_state["idea_text"] = new_text
    st.session_state["idea_version"] = st.session_state.get("idea_version", 0) + 1


def use_example() -> None:
    picked = st.session_state.get("example")
    if picked:
        set_idea(EXAMPLES[picked])
        st.session_state.pop("results", None)


@dataclass(frozen=True)
class Failure:
    """A summary that could not be requested (a limit or a chat failure): it can be retried."""

    message: str


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_neighbors(query: str, uncovered: tuple[str, ...], version: int) -> list[Suggestion]:
    """The nearby areas of an idea; `version` refreshes them when the index changes."""
    charge()
    chat = DashScopeClient.from_env().chat_json
    return neighbor_areas(chat, query, list(uncovered), title_index(version).corpus)


def suggest_neighbors(results: Results) -> None:
    """Asks the chat for nearby areas, if the limits allow, and stores them in the session.

    Only a model answer is stored. A limit or a failure is kept as a notice, and the button
    stays there to retry.
    """
    st.session_state.pop("neighbors_failure", None)
    version = index_version()
    # With the index version: if the catalog changes, the same idea is asked again.
    asked = (results.query, version)
    if version is None:
        log.info("nearby areas: no index")
        st.session_state["neighbors_failure"] = (asked, UNAVAILABLE)
        return
    try:
        # No spinner: a callback draws at the top of the page, not next to the button. No
        # semaphore turn: the chat only waits on the network and must not hold up searches.
        with billed_action():
            found = cached_neighbors(results.query, results.uncovered, version)
    except QuotaExceededError as exceeded:
        log.info("nearby areas: limit (%s)", exceeded.reason)
        message = f"{LIMIT_MESSAGES[exceeded.reason]}; intenta más tarde"
        st.session_state["neighbors_failure"] = (asked, message)
        return
    except DashScopeError:
        log.info("nearby areas: chat failure")
        st.session_state["neighbors_failure"] = (asked, UNAVAILABLE)
        return
    log.info("nearby areas: %d suggestions", len(found))
    st.session_state["neighbors"] = (asked, found)


@st.cache_data(ttl=3600, max_entries=256, show_spinner=False)
def cached_summary(query: str, person: str, works: tuple[str, ...]) -> Summary | None:
    """The summary of why a person fits an idea, once per idea and person."""
    charge()
    return advisor_summary(DashScopeClient.from_env().chat_json, query, person, list(works))


def forget_summary(key: tuple[str, str, int | None]) -> None:
    """Clears a failed summary from the session: the next time it is requested again."""
    st.session_state["summaries"].pop(key, None)


def render_fit(query: str, person: str, works: tuple[str, ...]) -> None:
    """Why this person fits the idea. Only shown in their profile when opened from here.

    It sits in a closed expander: on a phone it does not cover the card below, and the chat
    is only called if the visitor opens it. It is kept in the session: interacting inside
    the dialog does not call the chat again or count toward the limits. A limit or a failure
    is kept too, as a Failure, but with a button to retry.
    """
    fit = st.expander(
        "Por qué podría encajar con tu idea · resumen con IA",
        icon=":material/auto_awesome:",
        key=f"fit-{person}",
        on_change="rerun",
    )
    if not fit.open:
        return
    with fit:
        show_fit(query, person, works)


def show_fit(query: str, person: str, works: tuple[str, ...]) -> None:
    """The expander's content: requests the summary once and shows it."""
    stored: dict[tuple[str, str, int | None], Summary | Failure | None] = (
        st.session_state.setdefault("summaries", {})
    )
    # With the index version: if the catalog changes, so do the related works.
    key = (query, person, index_version())
    if key not in stored:
        try:
            # No semaphore turn: the chat only waits on the network (3 to 5 s, or up to the
            # timeout) and must not hold up semantic searches.
            with st.spinner("Resumiendo por qué encaja con tu idea…"), billed_action():
                stored[key] = cached_summary(query, person, works)
            log.info("AI summary: %s", "ready" if stored[key] else "no reliable summary")
        except QuotaExceededError as exceeded:
            log.info("AI summary: limit (%s)", exceeded.reason)
            stored[key] = Failure(f"{LIMIT_MESSAGES[exceeded.reason]}; intenta más tarde")
        except DashScopeError:
            log.info("AI summary: chat failure")
            stored[key] = Failure(UNAVAILABLE)
    summary = stored[key]
    if isinstance(summary, Summary):
        # Plain text: a model wrote it and it must not be rendered as formatting.
        st.text(summary.text)
        st.caption("Obra seleccionada")
        st.text(f"[{summary.work}] {works[summary.work - 1]}")
        st.caption("Sus obras afines, numeradas")
        st.text("\n".join(f"[{number}] {work}" for number, work in enumerate(works, start=1)))
        st.caption(
            "Resumen generado por IA (Qwen) a partir de sus obras afines a tu idea; cada "
            "número entre corchetes es una de las obras de la lista. Puede equivocarse: "
            "revisa sus trabajos antes de escribirle."
        )
    elif isinstance(summary, Failure):
        st.caption(f"{summary.message}.")
        st.button(
            "Reintentar el resumen",
            icon=":material/refresh:",
            on_click=forget_summary,
            args=(key,),
        )
    else:
        # The model answered, but without a summary citing the works: no retry.
        st.caption("No se pudo generar un resumen confiable para esta persona.")


def search_neighbor(query: str) -> None:
    """Runs a nearby area's search as if the visitor had typed it."""
    set_idea(query)
    st.session_state["pending_search"] = query


st.title("Encuentra tu laboratorio y tu asesor")
st.markdown(
    "Escribe tu idea de tesis o lo que te gustaría investigar, en español o en inglés. "
    "El tablero compara la idea con títulos de **tesis dirigidas, artículos, congresos y "
    "proyectos** del CIC, y muestra las obras que respaldan cada sugerencia."
)

st.pills(
    "¿Sin idea todavía? Prueba un ejemplo:",
    list(EXAMPLES),
    key="example",
    on_change=use_example,
)

with st.form("finder"):
    idea = st.text_area(
        "Tu idea",
        value=st.session_state.get("idea_text", ""),
        key=f"idea-{st.session_state.get('idea_version', 0)}",
        placeholder="Por ejemplo: detección de emociones en texto con deep learning",
        height=90,
        max_chars=MAX_QUERY_CHARS,
    )
    # The notice comes before the button: nothing leaves the server before the visitor reads it.
    if index_version() is not None and is_configured():
        st.caption(
            "Tu idea pasa por un modelo de lenguaje (Qwen, en Alibaba Cloud) para buscar y, si "
            "lo pides, resumir con IA. No se escribe en disco ni en los registros: queda en "
            "memoria del servidor, en la caché hasta una hora y en tu sesión mientras la "
            "tengas abierta. Evita datos personales o confidenciales."
        )
    submitted = st.form_submit_button("Buscar afinidades", type="primary", icon=":material/search:")

# The box's text outlives the box. Streamlit forgets a widget's state when its page is not
# shown, and `value` only counts when the box is created: without this, coming back to the
# page brought back the last example (or nothing) while the results were for what the
# visitor typed, and Buscar then searched that. With a key, `value` never resets a live box.
st.session_state["idea_text"] = idea

if submitted:
    if not idea.strip():
        st.info("Escribe tu idea o elige un ejemplo antes de buscar.", icon=":material/edit:")
        footer()
        st.stop()
    st.session_state["results"] = search(idea.strip())
elif pending := st.session_state.pop("pending_search", None):
    st.session_state["results"] = search(pending)

results: Results | None = st.session_state.get("results")
if results is None:
    st.info(
        "Escribe algunas palabras arriba o elige un ejemplo. Entre más específico, mejor: "
        "*“segmentación de imágenes satelitales”* da mejores pistas que *“inteligencia "
        "artificial”*.",
        icon=":material/edit:",
    )
    footer()
    st.stop()

query, recognized, labs, people = results.query, results.recognized, results.labs, results.people
variants, semantic = results.variants, results.semantic
if idea.strip() != query:
    st.caption(
        "Los resultados corresponden a la última búsqueda enviada. "
        "Presiona Buscar para actualizarlos."
    )
for kind, message, icon in notices(results):
    (st.warning if kind == "warning" else st.info)(message, icon=icon)

# The chat is only called if the visitor asks: no click, no cost.
if results.semantic and results.uncovered:
    current = (query, index_version())
    asked, neighbors = st.session_state.get("neighbors", ((), []))
    if asked != current:
        failed, message = st.session_state.get("neighbors_failure", ((), ""))
        if failed == current:
            st.info(f"{message}.", icon=":material/hourglass_top:")
        st.button(
            "Reintentar"
            if failed == current
            else "Sugerir áreas cercanas que sí están en el catálogo (IA)",
            icon=":material/refresh:" if failed == current else ":material/auto_awesome:",
            on_click=suggest_neighbors,
            args=(results,),
        )
    elif not neighbors:
        st.info(
            "No hay un área cercana con trabajos en el catálogo. Prueba con otras palabras de "
            "tu idea.",
            icon=NO_MATCH_ICON,
        )
    else:
        st.markdown("**Áreas cercanas con trabajos en el CIC** · sugeridas por IA")
        with st.container(horizontal=True, gap="small"):
            for number, suggestion in enumerate(neighbors):
                st.button(
                    suggestion.topic,
                    key=f"neighbor-{number}",
                    help=suggestion.query,
                    icon=":material/travel_explore:",
                    on_click=search_neighbor,
                    args=(suggestion.query,),
                )

term_counts = dict(load("term_df").iter_rows())
ignored = [term for term in text.terms(query) if " " not in term and term not in recognized]

st.markdown("**Términos reconocidos en el catálogo**")
if recognized:
    with st.container(horizontal=True, gap="small"):
        for term in recognized[:16]:
            st.badge(f"{term} · {term_counts.get(term, 0):,} títulos", color="primary")
        for term in ignored[:8]:
            if term in variants:
                matches = ", ".join(variants[term][:3])
                st.badge(f"{term} ≈ {matches}", color="primary")
            else:
                st.badge(f"{term} · sin títulos", color="gray")
elif semantic:
    st.caption(
        "No hay coincidencias literales suficientes; los resultados usan similitud semántica."
    )
else:
    st.warning(
        "Ningún término de tu idea aparece en al menos tres títulos del catálogo. Prueba con "
        "sinónimos, en inglés (muchos títulos lo están) o con palabras más generales.",
        icon=NO_MATCH_ICON,
    )
    footer()
    st.stop()

chart_labels = {**LABELS, "matched": "Obra más afín" if semantic else LABELS["matched"]}
# One read for the chart and the cards: load() rereads the table if its file changes,
# and with two reads a change mid-page could make them name different labs.
profiles = load("people")
left, right = st.columns(2, gap="large")
with left:
    st.subheader("Laboratorios afines")
    top_labs = labs.head(5).sort("affinity")
    if top_labs.is_empty():
        st.info("No hay laboratorios con títulos relacionados.")
    else:
        fig = px.bar(
            top_labs,
            x="affinity",
            y="lab",
            orientation="h",
            color="affinity",
            color_continuous_scale=TEAL_SCALE,
            range_color=[0, 100],
            hover_data={"matched": True, "affinity": True},
            labels=chart_labels,
        )
        fig.update_layout(coloraxis_showscale=False, height=60 * top_labs.height + 60)
        fig.update_xaxes(range=[0, 105])
        show(fig)
with right:
    st.subheader("Personas afines")
    # The color is the person's home lab, the one on the card below and in the rest of the
    # app. recommend() brings the closest work's lab, which in a co-directed thesis can be
    # another. Without a lab, a label: Plotly Express drops bars with a null color.
    home = dict(profiles.select("person", "lab").iter_rows())
    top_people = (
        people.head(5)
        .with_columns(
            lab=pl.col("person")
            .replace_strict(home, default=None, return_dtype=pl.String)
            .fill_null(NO_LAB)
        )
        .sort("affinity")
    )
    if top_people.is_empty():
        st.info("No hay asesores con títulos relacionados.")
    else:
        fig = px.bar(
            top_people,
            x="affinity",
            y="person",
            orientation="h",
            color="lab",
            color_discrete_map=lab_colors(),
            hover_data={"lab": True, "matched": True, "affinity": True},
            labels=chart_labels,
            category_orders={"person": people.head(5)["person"].to_list()},
        )
        # The legend goes on top: at the bottom it overlapped the axis title, and a negative "y"
        # does not work for every height, since it is a fraction of a chart that grows per person.
        fig.update_layout(
            height=45 * top_people.height + 100,
            legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"},
        )
        fig.update_xaxes(range=[0, 105])
        show(fig)

st.subheader("Cinco asesores y las obras relacionadas")
people_rows = list(people.head(5).iter_rows(named=True))
for start in range(0, len(people_rows), 2):
    columns = st.columns(2, gap="large")
    for column, row in zip(columns, people_rows[start : start + 2], strict=False):
        profile = profiles.filter(pl.col("person") == row["person"]).row(0, named=True)
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{md_escape(row['person'])}**")
            st.caption(profile["lab"] or NO_LAB)
            st.markdown(
                f"{profile['director_1']} tesis como Director 1 · "
                f"{profile['outputs']} productos · {profile['projects_led']} proyectos liderados"
            )
            if semantic:
                st.caption("Obra más afín")
                st.text(f"{row['evidence_source']}: {row['evidence_title']}")
                total = row["evidence_count"]
                with st.expander(f"Obras afines ({total})", icon=":material/library_books:"):
                    # Plain text: a title with * or _ must not turn into formatting.
                    st.text("\n".join(f"• {work}" for work in row["related"]))
                    if total > len(row["related"]):
                        st.caption(
                            f"Los {len(row['related'])} más afines de "
                            f"{count_label(total, 'título')} relacionados con tu idea."
                        )
            else:
                st.caption(f"En común contigo: {row['matched']}")
            if st.button(
                "Ver perfil completo",
                key=f"open-{row['person']}",
                icon=":material/open_in_full:",
            ):
                # The AI summary only exists with related works, that is, in the semantic
                # search; from the term search, the usual profile.
                fit = (
                    partial(render_fit, query, row["person"], tuple(row["related"]))
                    if semantic
                    else None
                )
                profile_dialog(row["person"], intro=fit)

st.subheader("¿Tu tema está creciendo?")
if recognized:
    trend = (
        load("term_year")
        .filter(pl.col("term").is_in(recognized[:5]))
        .drop_nulls("year")
        .group_by("term", "year")
        .agg(pl.sum("titles"))
        .sort("year")
    )
    fig = px.area(
        trend.filter(pl.col("year") >= 2000),
        x="year",
        y="titles",
        color="term",
        labels=LABELS,
        category_orders={"term": recognized[:5]},
    )
    fig.update_layout(height=300)
    show(fig)
    st.caption(
        "Títulos de artículos, congresos y proyectos con cada término, por año (las tesis no "
        "tienen año en el catálogo). Si quieres más detalle, ve a la página **Temas**."
    )
else:
    st.caption("La tendencia por término solo aparece cuando hay coincidencias literales.")

explain(
    """
**Qué se compara.** Cuando el índice y la API están disponibles, la idea se transforma en un
vector que recupera títulos de significado parecido, incluso entre idiomas. BM25 añade
coincidencias literales para términos técnicos y el ranking combina ambas señales. Un reranker
especializado vuelve a ordenar hasta 100 títulos candidatos según su relación con la idea. Si
el reranker falla, se conserva el ranking híbrido; si falla la búsqueda híbrida, la página usa
la búsqueda local por palabras y pares de palabras.

**Qué significan los resultados.** La afinidad es relativa al resultado mejor posicionado en
esta búsqueda; no es una probabilidad de éxito ni una evaluación de la calidad del asesor.
Cada recomendación muestra la obra por la que esa persona entró a la lista: casi siempre su
obra más afín, salvo cuando esa obra ya respaldó a otra persona y entra por la siguiente. En
**Obras afines** están hasta cinco de sus trabajos más relacionados con tu idea, del más afín
al menos. Primero, cada obra respalda a una
sola persona y a un solo laboratorio, el de quien la dirige o encabeza, para que un proyecto
con muchos integrantes no llene la lista; los demás pueden aparecer por otra obra suya. Si
después sobran lugares, una obra ya usada puede respaldar a alguien más, como un coasesor que
no tiene otra obra relacionada.

**El orden.** Va primero quien trabaja tu tema de fondo: cuenta la relevancia de sus tres
obras más afines, la mejor completa, la segunda a la mitad y la tercera a un cuarto. Así una
persona con un solo artículo parecido no queda por encima de quien tiene varios, pero dos
obras poco afines tampoco ganan a una muy cercana.

En la búsqueda semántica, si ningún título del catálogo menciona una palabra de tu idea de 6
letras o más, la página lo dice.

**Lo que hace la IA.** Dos ayudas usan un modelo de lenguaje (Qwen3.7 Flash), y solo cuando
las pides. Si una palabra de tu idea no tiene trabajos, el botón *Sugerir áreas cercanas*
propone hasta tres áreas que sí tienen títulos en el catálogo; cada una se comprueba antes de
mostrarse. En el perfil de una persona abierto desde aquí, el desplegable *Por qué podría
encajar con tu idea* da un resumen de 3 a 5 oraciones que cita sus obras afines por número,
como [1] o [2][3], con la lista debajo; solo usa esos títulos, y cada cita y la obra señalada
siempre son de ella.
Ambas pueden equivocarse: revisa los trabajos antes de escribirle a alguien.

**Limitaciones.** Solo se leen títulos, no resúmenes. Las tesis se vinculan con Director 1 y
Director 2; los comités no cuentan como experiencia de dirección. Es una herramienta para
explorar posibles laboratorios y asesores, no una recomendación definitiva.
""",
    label="¿Cómo funciona la búsqueda?",
)
footer()
