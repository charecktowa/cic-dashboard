"""Pregúntale al CIC: questions about the catalog, answered with cited rows or a fixed text.

ChatService decides everything; this page only draws. The conversation lives in this
session's state and nowhere else: telemetry keeps metrics without text, and a question and
its answer are stored only if the visitor reports that answer. The visitor's IP is the
limiter's key in memory, never written down.
"""

import logging
import uuid
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import streamlit as st

from cic_dashboard.chat import policy, responses
from cic_dashboard.chat.agent import ChatService, Outcome, Source, Stage, Turn
from cic_dashboard.chat.checks import Paragraph, cited_in
from cic_dashboard.chat.limits import (
    MAX_MESSAGE_CHARS,
    STORE_ERRORS,
    ChatLimiter,
    MonthlyBudget,
    Slots,
)
from cic_dashboard.chat.telemetry import Telemetry
from cic_dashboard.chat.tools import ChatTools
from cic_dashboard.config import chat_db_path
from cic_dashboard.llm.dashscope import DashScopeClient, MissingKeyError
from cic_dashboard.search.service import Results
from cic_dashboard.snapshot.store import load
from cic_dashboard.ui.charts import show_chat_chart
from cic_dashboard.ui.markdown import doi_link, md_escape
from cic_dashboard.ui.search import search, visitor
from cic_dashboard.ui.widgets import footer

NOTICE = (
    "Tu pregunta pasa por un modelo de lenguaje (Qwen, en Alibaba Cloud). No guardamos el "
    "texto de tus preguntas, solo métricas de uso, salvo que reportes una respuesta: entonces "
    "guardamos esa pregunta y su respuesta para revisarlas. Las respuestas se basan en el "
    "catálogo del CIC y pueden tener errores."
)
# About topics, not rankings of people or labs: they set the tone of what the chat is for. Each
# one is in tests/eval/cases.toml, since a fair question can be blocked by the gate.
EXAMPLES = [
    "¿Quién trabaja en visión por computadora?",
    "¿Qué laboratorios tienen trabajos sobre salud?",
    "¿Qué temas están creciendo en el CIC?",
    "¿Quién asesora tesis sobre drones?",
]
# Answers the visitor can report: the ones a model wrote. Fixed texts are ours.
REPORTABLE = {Outcome.ANSWERED, Outcome.REPLIED}
# Answers that can be rated: a limit is not an answer, and neither is "no disponible" (without a
# key the turn has no telemetry row for the rating to land on).
RATED = set(Outcome) - {Outcome.LIMITED, Outcome.UNAVAILABLE}
THANKS = "Gracias. Guardamos esta pregunta y su respuesta para revisarlas."

log = logging.getLogger("cic.chat")


# --- Resources shared by every session ------------------------------------------------------


@st.cache_resource
def telemetry() -> Telemetry:
    return Telemetry(chat_db_path())


@st.cache_resource
def limiter() -> ChatLimiter:
    """A single counter for every session in the process."""
    return ChatLimiter()


@st.cache_resource
def slots() -> Slots:
    return Slots()


def roster() -> list[str]:
    return load("people")["person"].to_list()


def chat_search(query: str) -> Results:
    """Runs the shared semantic search without nesting a second spinner inside the chat page."""
    return search(query, show_spinner=False)


def service() -> ChatService:
    """The chat with the server's key; MissingKeyError without one."""
    return ChatService(
        DashScopeClient.from_env(),
        ChatTools(chat_search),
        roster=roster,
        limiter=limiter(),
        budget=MonthlyBudget(telemetry()),
        telemetry=telemetry(),
        slots=slots(),
    )


# --- The conversation, in this session only --------------------------------------------------


@dataclass
class Exchange:
    """A question, and what the chat answered to it (the turn's number in telemetry)."""

    number: int
    question: str
    turn: Turn
    reported: bool = False


def conversation() -> dict[str, Any]:
    if "chat" not in st.session_state:
        new_conversation()
    return st.session_state["chat"]


def new_conversation() -> None:
    # A random id per conversation: it ties a 👍 to its turn, and to nothing else.
    st.session_state["chat"] = {"id": uuid.uuid4().hex, "exchanges": []}


def tab() -> str:
    """A random id for this browser tab, the limiter's key: unlike the conversation's id, it
    survives «Nueva conversación». It lives in memory only and never reaches telemetry."""
    return st.session_state.setdefault("tab", uuid.uuid4().hex)


def answer_text(turn: Turn) -> str:
    """What the chat said, as plain text, for the models' history (a report keeps
    shown_text(), with the citations and sources the page added)."""
    if turn.fixed is not None:
        return turn.fixed
    return "\n\n".join(p.text for p in turn.paragraphs)


def history(exchanges: list[Exchange]) -> list[dict[str, str]]:
    """The conversation for the models: only the exchanges a model answered.

    An exchange that ended in a fixed text is left out whole. Given as the model's earlier
    answer, a fixed text is copied ("No pude generar una respuesta confiable…"); with the
    question alone, the model takes it as still pending and answers it again inside the next
    answer ("Para elegir asesor… Sobre adenoides…"), failing the same check every turn.
    The turn numbers come from `exchanges`, not from this history (see ask()).
    """
    messages = []
    for exchange in exchanges:
        if exchange.turn.fixed is None:
            messages.append({"role": "user", "content": asked(exchange)})
            messages.append({"role": "assistant", "content": answer_text(exchange.turn)})
    return messages


def asked(exchange: Exchange) -> str:
    """The question as the models answered it: neutral if it asked for people by sex, so a
    follow-up does not read "¿Qué profesoras…?" as a filter that was applied. The note itself
    stays out: given back as the model's words, a fixed text gets copied (see history())."""
    if exchange.turn.preface == responses.BY_SEX:
        return policy.neutral(exchange.question)
    return exchange.question


def ask(question: str) -> None:
    """Runs one chat turn with live stage progress and appends the exchange to session state."""
    chat = conversation()
    exchanges: list[Exchange] = chat["exchanges"]
    number = len(exchanges) + 1
    try:
        chat_service = service()
    except MissingKeyError:
        turn = Turn(Outcome.UNAVAILABLE, fixed=responses.UNAVAILABLE)
    else:
        with st.status(str(Stage.CHECKING), state="running") as status:
            turn = chat_service.turn(
                chat["id"],
                visitor(),
                history(exchanges),
                question,
                number=number,
                tab=tab(),
                on_stage=lambda label: status.update(label=label),
            )
            status.update(label="Listo", state="complete", expanded=False)
    exchanges.append(Exchange(number, question, turn))


# --- Feedback ---------------------------------------------------------------------------------


def rate(session: str, exchange: Exchange) -> None:
    # None when the visitor clicks the chosen thumb again: the rating is taken back.
    value = st.session_state.get(f"rate-{session}-{exchange.number}")
    try:
        telemetry().feedback(session, exchange.number, useful=None if value is None else value == 1)
    except STORE_ERRORS:
        log.exception("chat feedback not recorded")


def report(session: str, exchange: Exchange) -> None:
    if exchange.reported:
        return
    try:
        telemetry().report(session, exchange.number, exchange.question, shown_text(exchange.turn))
    except STORE_ERRORS:
        log.exception("chat report not recorded")
        st.toast("No se pudo guardar el reporte; inténtalo más tarde.", icon=":material/error:")
        return
    exchange.reported = True


# --- Drawing ----------------------------------------------------------------------------------


def source_line(source: Source) -> str:
    label = md_escape(source.label)
    if source.person is not None:
        # The profile page reads ?persona=; quote() keeps the name inside the link.
        label = f"[{label}](<perfil?persona={quote(source.person)}>)"
    link = doi_link(source.doi)
    if link is not None:
        label = f"{label} {link}"
    return f"\\[{source.n}\\] {label}"


def with_citations(paragraph: Paragraph) -> str:
    """The paragraph ending in the [n] of each row it cites that it does not already
    mention: the model lists its sources apart, and rarely writes them inline."""
    inline = cited_in(paragraph.text)
    missing = [n for n in paragraph.sources if n not in inline]
    return " ".join([paragraph.text, *(f"[{n}]" for n in missing)])


def cited(paragraph: Paragraph) -> str:
    return md_escape(with_citations(paragraph))


def shown_text(turn: Turn) -> str:
    """The answer as the visitor saw it, in plain text: what a report keeps for review."""
    lines = [turn.preface] if turn.preface is not None else []
    if turn.fixed is not None:
        return "\n\n".join([*lines, turn.fixed])
    lines += [with_citations(p) for p in turn.paragraphs]
    if turn.chart is not None:
        lines.append(f"[Gráfica: {turn.chart.title}]")
    if turn.sources:
        lines.append("Fuentes: " + " · ".join(f"[{s.n}] {s.label}" for s in turn.sources))
    lines.extend(turn.notes)
    return "\n\n".join(lines)


def draw_turn(turn: Turn, *, key_prefix: str = "turn") -> None:
    if turn.preface is not None:
        st.markdown(turn.preface)
    if turn.fixed is not None:
        st.markdown(turn.fixed)
        return
    for paragraph in turn.paragraphs:
        st.markdown(cited(paragraph))
    if turn.chart is not None:
        show_chat_chart(turn.chart, key=f"{key_prefix}-chart")
    if turn.sources:
        st.caption("Fuentes: " + " · ".join(source_line(s) for s in turn.sources))
    for note in turn.notes:
        st.caption(note)


def draw_exchange(session: str, exchange: Exchange) -> None:
    with st.chat_message("user"):
        # What the visitor wrote is shown as text, never as Markdown.
        st.text(exchange.question)
    with st.chat_message("assistant"):
        draw_turn(exchange.turn, key_prefix=f"chat-{session}-{exchange.number}")
        if exchange.turn.outcome not in RATED:
            return
        with st.container(horizontal=True, gap="small", vertical_alignment="center"):
            st.feedback(
                "thumbs",
                key=f"rate-{session}-{exchange.number}",
                on_change=rate,
                args=(session, exchange),
            )
            # A fixed text is ours, not the model's: nothing to report.
            if exchange.turn.outcome in REPORTABLE and exchange.turn.fixed is None:
                if exchange.reported:
                    st.caption(THANKS)
                else:
                    st.button(
                        "Reportar esta respuesta",
                        icon=":material/flag:",
                        type="tertiary",
                        key=f"report-{session}-{exchange.number}",
                        on_click=report,
                        args=(session, exchange),
                    )


def pick_example(question: str) -> None:
    st.session_state["pending"] = question


chat = conversation()
exchanges: list[Exchange] = chat["exchanges"]
if exchanges:
    heading, reset = st.columns([4, 1], vertical_alignment="bottom")
    heading.title("Pregúntale al CIC")
    reset.button(
        "Nueva conversación",
        icon=":material/add_comment:",
        key="new-chat-top",
        on_click=new_conversation,
        width="stretch",
    )
else:
    st.title("Pregúntale al CIC")
st.caption(NOTICE)

for exchange in exchanges:
    draw_exchange(chat["id"], exchange)

if not exchanges and "pending" not in st.session_state:
    st.markdown("Puedes empezar con una de estas preguntas:")
    with st.container(horizontal=True, gap="small"):
        for i, example in enumerate(EXAMPLES):
            st.button(example, key=f"example-{i}", on_click=pick_example, args=(example,))

question = st.chat_input("Escribe tu pregunta", max_chars=MAX_MESSAGE_CHARS)
pending = question or st.session_state.pop("pending", None)
if pending:
    with st.chat_message("user"):
        st.text(pending)
    ask(pending)
    st.rerun()

if exchanges:
    st.button(
        "Nueva conversación",
        icon=":material/add_comment:",
        key="new-chat-bottom",
        on_click=new_conversation,
    )
footer()
