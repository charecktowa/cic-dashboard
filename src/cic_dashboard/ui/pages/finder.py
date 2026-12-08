"""Búsqueda de laboratorios y asesores a partir de una idea de tesis."""

import logging
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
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
    RerankError,
    is_configured,
)
from cic_dashboard.search.limits import SEARCHES_AT_ONCE, SearchLimiter, client_key
from cic_dashboard.search.semantic import (
    EVIDENCE_LIMIT,
    TitleIndex,
    apply_rerank,
    hybrid_rank_titles,
    lexical_variants,
    prepare_index,
    recommend,
    uncovered_words,
)
from cic_dashboard.snapshot.analytics import match
from cic_dashboard.snapshot.store import load, snapshot_date, table_path
from cic_dashboard.snapshot.titles import tidy_titles
from cic_dashboard.ui.advisor_profile import profile_dialog
from cic_dashboard.ui.charts import show
from cic_dashboard.ui.format import count_label
from cic_dashboard.ui.markdown import md_escape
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


class QuotaExceededError(Exception):
    """A paid DashScope call would go past a search limit; `reason` says which one."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class BilledAction:
    """One visitor action in progress, and whether it was already counted."""

    charged: bool = False


# The visitor action in progress; None outside billed_action().
_action: ContextVar[BilledAction | None] = ContextVar("billed_action", default=None)


@contextmanager
def billed_action() -> Iterator[None]:
    """One visitor action (a search, a summary, a suggestion) counts once at most.

    A search can miss two caches (embedding and rerank); both belong to the same action.
    """
    token = _action.set(BilledAction())
    try:
        yield
    finally:
        _action.reset(token)


def charge() -> None:
    """Counts the current action against the limits, or raises QuotaExceededError.

    Called only from inside the cached functions that reach DashScope, right before the
    call: Streamlit runs them only on a cache miss, so a repeated idea served from the
    cache costs nothing and uses no quota. Inside billed_action() the action counts once,
    however many caches it misses; outside it, every call counts.
    """
    action = _action.get()
    if action is not None and action.charged:
        return
    limit = search_limiter().allow(visitor())
    if limit:
        raise QuotaExceededError(limit)
    if action is not None:
        action.charged = True


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_query_embedding(query: str) -> list[float]:
    """Evita repetir la llamada externa si Streamlit vuelve a ejecutar la página."""
    charge()
    return DashScopeClient.from_env().embed_query(query)


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_title_rerank(query: str, titles: tuple[str, ...]) -> list[tuple[int, float]]:
    """Evita repetir el reranking cuando Streamlit vuelve a ejecutar la página."""
    charge()
    return DashScopeClient.from_env().rerank_titles(query, titles)


INDEX_PATH = table_path("title_embeddings")
NO_LAB = "Sin laboratorio en el CIC"
# Una línea por búsqueda y por ayuda con IA, sin la idea: cuántas hay y cómo se resolvieron.
log = logging.getLogger("cic.encuentra")


def index_version() -> int | None:
    """La versión del índice (su fecha de modificación); None si todavía no existe."""
    return INDEX_PATH.stat().st_mtime_ns if INDEX_PATH.exists() else None


# Uno solo y compartido: la versión anterior sale en cuanto cambia el archivo.
@st.cache_resource(max_entries=1, show_spinner=False)
def title_index(version: int) -> TitleIndex:
    """El índice preparado una vez para todas las sesiones; `version` distingue la caché."""
    return prepare_index(tidy_titles(pl.read_parquet(INDEX_PATH)))


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_variants(query: str, version: int) -> dict[str, list[str]]:
    """Variantes léxicas de la idea en el vocabulario del índice."""
    return lexical_variants(query, title_index(version).corpus)


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_ranking(query: str, version: int) -> pl.DataFrame:
    """Los títulos que pueden respaldar una recomendación, ya ordenados por la búsqueda híbrida.

    Se calcula una vez por idea: abrir un perfil o cambiar de pestaña no lo repite.
    """
    ranked = hybrid_rank_titles(title_index(version), query, cached_query_embedding(query))
    return ranked.head(max(EVIDENCE_LIMIT, MAX_RERANK_DOCUMENTS))


@st.cache_resource
def search_slots() -> threading.BoundedSemaphore:
    """Cuántas búsquedas semánticas corren a la vez; las demás esperan su turno.

    Solo las búsquedas lo usan: cuida memoria y CPU, y las llamadas al chat no ocupan ninguna.
    """
    return threading.BoundedSemaphore(SEARCHES_AT_ONCE)


@st.cache_resource
def search_limiter() -> SearchLimiter:
    """Un solo contador para todas las sesiones del proceso."""
    return SearchLimiter()


UNAVAILABLE = "El modelo no respondió esta vez"
# Icons shared by several notices on this page.
INFO_ICON = ":material/info:"
NO_MATCH_ICON = ":material/search_off:"
LIMIT_MESSAGES = {
    # El tope es por IP: puede alcanzarlo un salón entero, no solo quien lo ve.
    "visitante": "Hubo muchas búsquedas desde tu red en la última hora",
    "hora": "El tablero alcanzó su límite de búsquedas por hora",
    "día": "El tablero alcanzó su límite de búsquedas del día",
}


def set_idea(new_text: str) -> None:
    """Escribe en la caja de la idea desde el código, como un ejemplo o una sugerencia.

    La caja está dentro de un formulario, y ahí el navegador no muestra un valor cambiado
    desde la sesión. Con una clave nueva, Streamlit la dibuja otra vez con el texto nuevo.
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
    """Un resumen que no se pudo pedir (un tope o una falla del chat): se puede reintentar."""

    message: str


@dataclass(frozen=True)
class Results:
    """Lo que encontró una búsqueda enviada. Vive en la sesión: volver a dibujar la página
    (abrir un perfil, por ejemplo) lo reutiliza y nunca llama otra vez a DashScope."""

    query: str
    recognized: list[str]
    labs: pl.DataFrame
    people: pl.DataFrame
    variants: dict[str, list[str]]
    semantic: bool
    # (tipo, texto, ícono), con tipo "info" o "warning", para mostrar sobre los resultados.
    notices: list[tuple[str, str, str]]
    # Las palabras de la idea que ningún título menciona, como las escribió el visitante.
    uncovered: tuple[str, ...] = ()
    # Cómo se resolvió, para el log ("semántica", "por términos: tope por hora"…).
    mode: str = "semántica"


def as_written(query: str, term: str) -> str:
    """El término como lo escribió el visitante, con sus acentos ("odontología")."""
    for raw in re.findall(r"[\w-]+", query):
        if text.words(raw) == [term]:
            return raw
    return term


def recognized_terms(query: str) -> list[str]:
    """Los términos de la idea que aparecen en el catálogo."""
    known = set(load("term_df")["term"])
    return [term for term in text.terms(query) if term in known]


def term_results(query: str, notices: list[tuple[str, str, str]], reason: str) -> Results:
    """La búsqueda local por términos: no llama a ningún servicio. `reason` va al log."""
    recognized, labs, people = match(query)
    return Results(
        query, recognized, labs, people, {}, False, notices, mode=f"por términos: {reason}"
    )


def semantic_failure(query: str, reason: str) -> Results:
    """The term search, with a warning that the semantic search could not finish."""
    warning = (
        "No se pudo completar la búsqueda semántica. Se muestran los resultados por "
        "coincidencia de términos."
    )
    return term_results(query, [("warning", warning, ":material/cloud_off:")], reason)


def visitor() -> str:
    """The key the search limits count against: the visitor's IP (see client_key)."""
    return client_key(st.context.headers, st.context.ip_address)


def search(query: str) -> Results:
    """run_search() más una línea en el log: cómo se resolvió y cuánto tardó, sin la idea.

    Si algo inesperado falla, la línea dice "falló" y Streamlit registra la traza aparte.
    """
    started = time.perf_counter()
    mode = "falló"
    try:
        results = run_search(query)
        mode = results.mode
        return results
    finally:
        log.info("búsqueda %s en %.1f s", mode, time.perf_counter() - started)


def run_search(query: str) -> Results:
    """Busca una idea enviada. Es la única ruta que puede llamar a DashScope."""
    if len(query) > MAX_QUERY_CHARS:
        # The text box limits ideas in the browser only; a crafted request can send more.
        # Rejected here, before any quota is charged, instead of failing inside DashScope.
        info = f"Tu idea pasa de {MAX_QUERY_CHARS} caracteres; se usa la búsqueda por términos."
        return term_results(query, [("info", info, INFO_ICON)], "idea demasiado larga")
    version = index_version()
    if version is None:
        info = "Aún no se generó el índice semántico; se usa la búsqueda por términos."
        return term_results(query, [("info", info, INFO_ICON)], "sin índice")
    if not is_configured():
        info = "DashScope no está configurado en el servidor; se usa la búsqueda por términos."
        return term_results(query, [("info", info, INFO_ICON)], "sin llave")
    try:
        index = title_index(version)
    except ValueError:
        # A malformed index is a data problem, not the visitor's: the traceback goes to the
        # server log and the visitor gets the term search.
        log.exception("invalid semantic index")
        return semantic_failure(query, "índice inválido")
    # Checked before the limiter: a search that will not call DashScope costs no quota.
    if index.snapshot != snapshot_date():
        # Vínculos de otra instantánea: pueden nombrar títulos o personas que ya no están.
        # Hasta reconstruirlo, la búsqueda por términos.
        info = (
            "El índice semántico es de otra instantánea de datos; se usa la búsqueda por "
            "términos hasta reconstruirlo."
        )
        return term_results(
            query, [("info", info, ":material/update:")], "índice de otra instantánea"
        )
    notices: list[tuple[str, str, str]] = []
    mode = "semántica"
    try:
        with st.spinner("Buscando títulos relacionados…"), search_slots(), billed_action():
            variants = cached_variants(query, version)
            ranked = cached_ranking(query, version)
            candidate_titles = tuple(ranked.head(MAX_RERANK_DOCUMENTS)["title"].to_list())
            try:
                ranked = apply_rerank(ranked, cached_title_rerank(query, candidate_titles))
            except RerankError:
                warning = (
                    "No se pudo ordenar los títulos con el reranker; se usa el ranking híbrido."
                )
                notices.append(("warning", warning, ":material/cloud_off:"))
                mode = "semántica sin reranker"
            labs = recommend(index, ranked, group_by="lab")
            people = recommend(index, ranked, group_by="person")
    except QuotaExceededError as exceeded:
        info = (
            f"{LIMIT_MESSAGES[exceeded.reason]}; se muestra la búsqueda por términos, que no "
            "tiene límite. Vuelve a intentar más tarde."
        )
        return term_results(
            query, [("info", info, ":material/hourglass_top:")], f"tope ({exceeded.reason})"
        )
    except DashScopeError:
        # Embedding failed, or the key went missing: RerankError was handled above.
        return semantic_failure(query, "falla de DashScope")
    except ValueError:
        # Not a provider failure: a bug in ranking or grouping. Logged with its traceback so
        # it is not mistaken for a DashScope outage; the visitor still gets results.
        log.exception("semantic search failed")
        return semantic_failure(query, "error interno")
    uncovered = tuple(
        as_written(query, term) for term in uncovered_words(query, index.corpus, variants)
    )
    if uncovered:
        missing = ", ".join(f"«{word}»" for word in uncovered)
        info = (
            f"Ningún título del catálogo menciona {missing}. Las sugerencias se basan en el "
            "resto de tu idea y en temas parecidos: tómalas como un punto de partida."
        )
        notices.append(("info", info, NO_MATCH_ICON))
    return Results(
        query, recognized_terms(query), labs, people, variants, True, notices, uncovered, mode
    )


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_neighbors(query: str, uncovered: tuple[str, ...], version: int) -> list[Suggestion]:
    """Las áreas vecinas de una idea; `version` las renueva si cambia el índice."""
    charge()
    chat = DashScopeClient.from_env().chat_json
    return neighbor_areas(chat, query, list(uncovered), title_index(version).corpus)


def suggest_neighbors(results: Results) -> None:
    """Pide al chat las áreas vecinas, si caben en los topes, y las guarda en la sesión.

    Solo una respuesta del modelo queda guardada. Un tope o una falla quedan como aviso, y
    el botón sigue ahí para reintentar.
    """
    st.session_state.pop("neighbors_failure", None)
    version = index_version()
    # Con la versión del índice: si el catálogo cambia, la misma idea se pregunta de nuevo.
    asked = (results.query, version)
    if version is None:
        log.info("áreas cercanas: sin índice")
        st.session_state["neighbors_failure"] = (asked, UNAVAILABLE)
        return
    try:
        # Sin spinner: un callback dibuja arriba de la página, no junto al botón. Sin turno
        # del semáforo: el chat solo espera la red, y no debe hacer esperar a las búsquedas.
        with billed_action():
            found = cached_neighbors(results.query, results.uncovered, version)
    except QuotaExceededError as exceeded:
        log.info("áreas cercanas: tope (%s)", exceeded.reason)
        message = f"{LIMIT_MESSAGES[exceeded.reason]}; intenta más tarde"
        st.session_state["neighbors_failure"] = (asked, message)
        return
    except DashScopeError:
        log.info("áreas cercanas: falla del chat")
        st.session_state["neighbors_failure"] = (asked, UNAVAILABLE)
        return
    log.info("áreas cercanas: %d sugerencias", len(found))
    st.session_state["neighbors"] = (asked, found)


@st.cache_data(ttl=3600, max_entries=256, show_spinner=False)
def cached_summary(query: str, person: str, works: tuple[str, ...]) -> Summary | None:
    """El resumen de por qué una persona encaja con una idea, una vez por idea y persona."""
    charge()
    return advisor_summary(DashScopeClient.from_env().chat_json, query, person, list(works))


def forget_summary(key: tuple[str, str, int | None]) -> None:
    """Borra un resumen fallido de la sesión: la próxima vez se pide de nuevo."""
    st.session_state["summaries"].pop(key, None)


def render_fit(query: str, person: str, works: tuple[str, ...]) -> None:
    """Por qué esta persona encaja con la idea. Solo aparece en su perfil abierto desde aquí.

    Va en un desplegable cerrado: en un teléfono no tapa la ficha que sigue abajo, y el chat
    solo se llama si el visitante lo abre. Se guarda en la sesión: interactuar dentro del
    diálogo no vuelve a llamar al chat ni a contar en los topes. Un tope o una falla también
    se guardan, como Failure, pero con un botón para reintentar.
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
    """El contenido del desplegable: pide el resumen una vez y lo muestra."""
    stored: dict[tuple[str, str, int | None], Summary | Failure | None] = (
        st.session_state.setdefault("summaries", {})
    )
    # Con la versión del índice: si el catálogo cambia, las obras afines también.
    key = (query, person, index_version())
    if key not in stored:
        try:
            # Sin turno del semáforo: el chat solo espera la red (de 3 a 5 s, o hasta el
            # tiempo límite) y no debe hacer esperar a las búsquedas semánticas.
            with st.spinner("Resumiendo por qué encaja con tu idea…"), billed_action():
                stored[key] = cached_summary(query, person, works)
            log.info("resumen con IA: %s", "listo" if stored[key] else "sin resumen confiable")
        except QuotaExceededError as exceeded:
            log.info("resumen con IA: tope (%s)", exceeded.reason)
            stored[key] = Failure(f"{LIMIT_MESSAGES[exceeded.reason]}; intenta más tarde")
        except DashScopeError:
            log.info("resumen con IA: falla del chat")
            stored[key] = Failure(UNAVAILABLE)
    summary = stored[key]
    if isinstance(summary, Summary):
        # Texto plano: lo escribió un modelo y no debe interpretarse como formato.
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
        # El modelo respondió, pero sin un resumen que cite sus obras: no se reintenta.
        st.caption("No se pudo generar un resumen confiable para esta persona.")


def search_neighbor(query: str) -> None:
    """Lanza la búsqueda de un área vecina como si el visitante la hubiera escrito."""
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
    # El aviso va antes del botón: nada sale del servidor sin que el visitante lo haya leído.
    if index_version() is not None and is_configured():
        st.caption(
            "Tu idea pasa por un modelo de lenguaje (Qwen, en Alibaba Cloud) para buscar y, si "
            "lo pides, resumir con IA. No se escribe en disco ni en los registros: queda en "
            "memoria del servidor, en la caché hasta una hora y en tu sesión mientras la "
            "tengas abierta. Evita datos personales o confidenciales."
        )
    submitted = st.form_submit_button("Buscar afinidades", type="primary", icon=":material/search:")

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
for kind, message, icon in results.notices:
    (st.warning if kind == "warning" else st.info)(message, icon=icon)

# El chat solo se llama si el visitante lo pide: sin clic, no hay costo.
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
# Una sola lectura para la gráfica y las tarjetas: load() relee la tabla si su archivo
# cambia, y con dos lecturas un cambio a media página las haría decir laboratorios distintos.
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
    # El color es el laboratorio de adscripción, el de la tarjeta de abajo y el del resto de
    # la app. recommend() trae el de la obra más afín, que en una tesis codirigida puede ser
    # otro. Sin laboratorio, una etiqueta: Plotly Express omite las barras con color nulo.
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
        # La leyenda va arriba: abajo se encimaba con el título del eje, y una "y" negativa
        # no sirve para toda altura, porque es fracción de una gráfica que crece por persona.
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
                    # Texto plano: un título con * o _ no debe volverse formato.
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
                # El resumen con IA solo existe con obras afines, es decir, en la búsqueda
                # semántica; desde la búsqueda por términos, el perfil de siempre.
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
