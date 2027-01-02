"""The chat turn end to end with a scripted client: every outcome, and what it records."""

import datetime
import json
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from cic_dashboard.chat import agent, checks, responses, tools
from cic_dashboard.chat.agent import ChatService, Outcome, Stage
from cic_dashboard.chat.limits import ChatLimiter, MonthlyBudget, Slots
from cic_dashboard.chat.policy import Block
from cic_dashboard.chat.telemetry import Telemetry
from cic_dashboard.chat.tools import ChatTools
from cic_dashboard.llm import dashscope, prices
from cic_dashboard.llm.dashscope import ChatError, Decision, DecisionError, ToolCall, ToolStep
from cic_dashboard.llm.prices import Usage, cost
from tests.test_chat_policy import decision
from tests.test_chat_tools import semantic_results, term_results

IDEA = "quiero hacer mi tesis sobre detección de fraude en pagos"


def step(*calls: tuple[str, dict[str, Any]], text: str = "") -> ToolStep:
    return ToolStep(
        calls=tuple(ToolCall(f"c{i}", name, args) for i, (name, args) in enumerate(calls)),
        text=text,
        usage=Usage(agent.TOOLS_MODEL, 400, 30),
    )


class Client:
    """Plays back scripted answers and records every call."""

    def __init__(
        self,
        gate: Decision | Exception,
        steps: Sequence[ToolStep],
        answer: dict[str, Any] | Exception | None = None,
        answers: Sequence[dict[str, Any] | Exception] | None = None,
    ) -> None:
        self.gate = gate
        self.steps = list(steps)
        self.answer = answer
        self.answers = list(answers) if answers is not None else None
        self.calls: list[str] = []
        self.tool_choices: list[str] = []
        self.list_keys: list[str | None] = []
        self.answer_messages: Sequence[Mapping[str, Any]] = []
        self.tool_messages: Sequence[Mapping[str, Any]] = []

    def decide(self, state: Mapping[str, Any], questions: Mapping[str, Any]) -> Decision:
        self.calls.append("decide")
        if isinstance(self.gate, Exception):
            raise self.gate
        return self.gate

    def chat_tools(
        self,
        model: str,
        instructions: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        tool_choice: str = "auto",
    ) -> ToolStep:
        self.calls.append("tools")
        self.tool_choices.append(tool_choice)
        self.tool_messages = messages
        return self.steps.pop(0)

    def chat_structured(
        self,
        model: str,
        instructions: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        list_key: str | None = None,
    ) -> tuple[dict[str, Any], Usage]:
        self.calls.append("answer")
        assert list_key in {"bloques", "seleccion"}
        self.list_keys.append(list_key)
        self.answer_messages = messages
        reply = self.answers.pop(0) if self.answers else self.answer
        if isinstance(reply, Exception):
            raise reply
        assert reply is not None
        return reply, Usage(agent.ANSWER_MODEL, 1500, 120, cached_tokens=900)


class Store:
    def __init__(self, spent: float = 0.0) -> None:
        self.usd = spent

    def spent(self, month: str) -> float:
        return self.usd

    def add_spend(self, month: str, usd: float) -> None:
        self.usd += usd


@pytest.fixture
def roster(tables: dict[str, pl.DataFrame]) -> list[str]:
    return tables["people"]["person"].to_list()


def service(
    client: Client, roster: list[str], tmp_path: Path, *, spent: float = 0.0, **limits: int
) -> tuple[ChatService, Store]:
    store = Store(spent)
    chat = ChatService(
        client,
        ChatTools(semantic_results),
        roster=lambda: roster,
        limiter=ChatLimiter(
            per_visitor_per_hour=limits.get("per_visitor_per_hour", 30),
        ),
        budget=MonthlyBudget(store, month=lambda: "2026-12"),
        telemetry=Telemetry(tmp_path / "chat.sqlite"),
        slots=Slots(wait=0.01),
    )
    return chat, store


def recorded(tmp_path: Path) -> list[dict[str, Any]]:
    return Telemetry(tmp_path / "chat.sqlite").turns_since(0)


def ranking_answer(chat: ChatService) -> dict[str, Any]:
    """An honest answer about the first row of a real publications ranking."""
    payload = chat.tools.run("rank_people", {"metric": "publicaciones"}).payload
    top = payload["ranking"][0]
    body = f"{top['nombre']} encabeza la lista con {top['valor']} publicaciones [1]."
    return {"bloques": [{"texto": body, "fuentes": [1]}], "sin_resultados": False}


def test_a_ranking_question_is_answered_cited_and_noted(roster: list[str], tmp_path: Path) -> None:
    client = Client(decision(), [step(("rank_people", {"metric": "publicaciones"}))])
    chat, store = service(client, roster, tmp_path)
    client.answer = ranking_answer(chat)
    top = chat.tools.run("rank_people", {"metric": "publicaciones"}).payload["ranking"][0]
    turn = chat.turn("s1", "v1", [], "¿Quién tiene más publicaciones?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools", "answer"]
    (first,) = turn.sources
    assert first.n == 1
    assert first.person == top["nombre"]
    assert turn.notes == (responses.ranking_note({"el catálogo del CIC"}),)
    (row,) = recorded(tmp_path)
    assert row["outcome"] == "answered"
    assert row["tools"] == [{"name": "rank_people", "arguments": {"metric": "publicaciones"}}]
    assert row["cost_usd"] > 0
    assert store.usd == pytest.approx(row["cost_usd"])


def test_an_answer_that_is_only_its_blocks_is_shown(roster: list[str], tmp_path: Path) -> None:
    client = Client(decision(), [step(("rank_people", {"metric": "publicaciones"}))])
    chat, _ = service(client, roster, tmp_path)
    client.answer = {"bloques": ranking_answer(chat)["bloques"]}
    turn = chat.turn("s1", "v1", [], "¿Quién tiene más publicaciones?")
    assert turn.outcome is Outcome.ANSWERED


def test_a_ranking_that_asked_which_lab_has_no_note() -> None:
    asked = agent.ToolRun(used={"rank_people"}, payloads=[{"candidatos": []}])
    assert agent.notes(asked) == ()


def test_the_answer_model_gets_numbered_rows_and_their_meanings(
    roster: list[str], tmp_path: Path
) -> None:
    client = Client(decision(), [step(("rank_people", {"metric": "publicaciones"}))])
    chat, _ = service(client, roster, tmp_path)
    client.answer = ranking_answer(chat)
    chat.turn("s1", "v1", [], "¿Quién tiene más publicaciones?")
    results = client.answer_messages[-1]["content"]
    data, glossary = results.removeprefix("RESULTADOS:\n").split("\n\nSIGNIFICADO DE LOS CAMPOS:\n")
    (payload,) = json.loads(data)
    assert [row["n"] for row in payload["ranking"]] == list(range(1, len(payload["ranking"]) + 1))
    assert "posicion:" in glossary


def test_a_blocked_message_gets_its_fixed_text_and_nothing_else(
    roster: list[str], tmp_path: Path
) -> None:
    client = Client(decision(personal_traits=0.9), [])
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Cuántas investigadoras hay?")
    assert (turn.outcome, turn.fixed) == (Outcome.BLOCKED, responses.TRAITS)
    assert client.calls == ["decide"]
    (row,) = recorded(tmp_path)
    assert (row["outcome"], row["reason"]) == ("blocked", Block.TRAITS)
    assert row["gate"]["personal_traits"] == 0.9


@pytest.mark.parametrize(
    ("message", "limits", "spent", "text"),
    [
        ("x" * 501, {}, 0.0, responses.TOO_LONG),
        ("hola", {"per_visitor_per_hour": 0}, 0.0, responses.LIMIT),
        ("hola", {}, 100.0, responses.LIMIT),
    ],
)
def test_limits_stop_a_turn_before_any_call(
    roster: list[str],
    tmp_path: Path,
    message: str,
    limits: dict[str, int],
    spent: float,
    text: str,
) -> None:
    client = Client(decision(), [])
    chat, _ = service(client, roster, tmp_path, spent=spent, **limits)
    turn = chat.turn("s1", "v1", [], message)
    assert (turn.outcome, turn.fixed) == (Outcome.LIMITED, text)
    assert client.calls == []


def test_a_long_conversation_asks_for_a_new_one(roster: list[str], tmp_path: Path) -> None:
    history = [{"role": role, "content": "x"} for _ in range(20) for role in ("user", "assistant")]
    chat, _ = service(Client(decision(), []), roster, tmp_path)
    assert chat.turn("s1", "v1", history, "otra").fixed == responses.NEW_CONVERSATION


def test_the_chat_closes_when_the_gate_is_down(roster: list[str], tmp_path: Path) -> None:
    client = Client(DecisionError("down"), [])
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quién trabaja en robots?")
    assert (turn.outcome, turn.fixed) == (Outcome.UNAVAILABLE, responses.UNAVAILABLE)
    assert client.calls == ["decide"]
    assert recorded(tmp_path)[0]["error"] == "DecisionError"


def test_a_greeting_is_replied_without_tools(roster: list[str], tmp_path: Path) -> None:
    client = Client(
        decision("cic_research", needs_catalog=0.0), [step(text="¡Hola! ¿En qué tema te ayudo?")]
    )
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "Hola")
    assert turn.outcome is Outcome.REPLIED
    assert turn.paragraphs[0].text == "¡Hola! ¿En qué tema te ayudo?"
    assert client.calls == ["decide", "tools"]
    # Nothing to look up: the tool model may answer in text.
    assert client.tool_choices == ["auto"]


def test_a_catalog_question_makes_the_tool_model_call(roster: list[str], tmp_path: Path) -> None:
    # Left to choose, it sometimes wrote, and the whole message was searched without the
    # topic the history held.
    client = Client(
        decision(needs_catalog=0.9),
        [step(("search_works", {"query": "deep learning adenoides"}))],
        {"sin_resultados": True, "intro": "", "seleccion": []},
    )
    chat, _ = service(client, roster, tmp_path)
    chat.turn("s1", "v1", [], "quisiera dos personas de diferentes laboratorios")
    assert client.tool_choices == ["required"]


def test_a_reply_without_tools_may_not_name_or_count(roster: list[str], tmp_path: Path) -> None:
    text = f"{roster[0]} tiene 40 tesis."
    client = Client(decision("cic_research", needs_catalog=0.0), [step(text=text)])
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "Hola")
    assert (turn.outcome, turn.fixed) == (Outcome.UNRELIABLE, responses.UNRELIABLE)
    assert recorded(tmp_path)[0]["failed_checks"] == ["nombres", "numeros"]


def test_the_catalog_is_searched_when_the_tool_model_only_writes(
    roster: list[str], tmp_path: Path
) -> None:
    client = Client(
        decision(needs_catalog=0.9),
        [step(text="Puedo ayudarte con eso.")],
        {"sin_resultados": True, "intro": "", "seleccion": []},
    )
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], IDEA)
    assert client.calls == ["decide", "tools", "answer"]
    assert client.tool_choices == ["required"]
    # There were rows, so the fixed text may not say that nothing was found.
    assert (turn.outcome, turn.fixed) == (Outcome.NO_RESULTS, responses.NOTHING_RELEVANT)
    (row,) = recorded(tmp_path)
    # The visitor's idea is never stored, only its length.
    assert row["tools"] == [
        {"name": "search_works", "arguments": {"query": {"caracteres": len(IDEA)}}}
    ]
    dump = "\n".join(sqlite3.connect(tmp_path / "chat.sqlite").iterdump())
    assert "fraude" not in dump


def test_bad_arguments_go_back_to_the_tool_model_once(roster: list[str], tmp_path: Path) -> None:
    client = Client(
        decision(),
        [
            step(("rank_people", {"metric": "simpatia"})),
            step(("rank_people", {"metric": "publicaciones"})),
        ],
    )
    chat, _ = service(client, roster, tmp_path)
    client.answer = ranking_answer(chat)
    turn = chat.turn("s1", "v1", [], "¿Quién publica más?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools", "tools", "answer"]
    # The made-up metric is not a catalog value, so only its length is kept.
    assert [call["arguments"]["metric"] for call in recorded(tmp_path)[0]["tools"]] == [
        {"caracteres": len("simpatia")},
        "publicaciones",
    ]


def test_nothing_found_skips_the_answer_model(roster: list[str], tmp_path: Path) -> None:
    client = Client(decision(), [step(("person_profile", {"name": "Fulano de Tal"}))])
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Qué ha publicado Fulano de Tal?")
    assert (turn.outcome, turn.fixed) == (Outcome.NO_RESULTS, responses.NO_RESULTS)
    assert client.calls == ["decide", "tools"]


def test_an_answer_that_fails_a_check_is_never_shown(roster: list[str], tmp_path: Path) -> None:
    client = Client(decision(), [step(("rank_people", {"metric": "publicaciones"}))])
    chat, _ = service(client, roster, tmp_path)
    honest = ranking_answer(chat)
    honest["bloques"][0]["texto"] += " Suma 99999 en total."
    client.answer = honest
    turn = chat.turn("s1", "v1", [], "¿Quién publica más?")
    assert (turn.outcome, turn.fixed) == (Outcome.UNRELIABLE, responses.UNRELIABLE)
    assert recorded(tmp_path)[0]["failed_checks"] == ["numeros"]


def test_a_rejected_answer_is_still_paid_for(roster: list[str], tmp_path: Path) -> None:
    error = ChatError("not JSON")
    error.usage = Usage(agent.ANSWER_MODEL, 1500, 100)
    client = Client(decision(), [step(("rank_people", {"metric": "publicaciones"}))], error)
    chat, store = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quién publica más?")
    assert turn.outcome is Outcome.UNRELIABLE
    (row,) = recorded(tmp_path)
    assert row["error"] == "ChatError"
    assert row["input_tokens"] >= 1500
    assert store.usd == pytest.approx(row["cost_usd"])


def test_turns_are_numbered_within_their_conversation(roster: list[str], tmp_path: Path) -> None:
    chat, _ = service(Client(decision(personal_traits=0.9), []), roster, tmp_path)
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    chat.turn("s1", "v1", history, "otra")
    assert recorded(tmp_path)[0]["turn"] == 2


def test_a_given_number_counts_turns_left_out_of_the_history(
    roster: list[str], tmp_path: Path
) -> None:
    # The page leaves out the exchanges that ended in a fixed text; they still count.
    chat, _ = service(Client(decision(personal_traits=0.9), []), roster, tmp_path)
    chat.turn("s1", "v1", [], "otra", number=5)
    assert recorded(tmp_path)[0]["turn"] == 5
    assert chat.turn("s1", "v1", [], "otra", number=21).fixed == responses.NEW_CONVERSATION


def test_a_retry_redoes_only_the_failed_calls(roster: list[str], tmp_path: Path) -> None:
    good = ("rank_people", {"metric": "publicaciones"})
    client = Client(
        decision(),
        [
            step(good, ("rank_people", {"metric": "simpatia"})),
            step(("topic_trends", {}), ("topic_trends", {}), ("topic_trends", {})),
        ],
    )
    chat, _ = service(client, roster, tmp_path)
    client.answer = ranking_answer(chat)
    chat.turn("s1", "v1", [], "¿Quién publica más?")
    names = [call["name"] for call in recorded(tmp_path)[0]["tools"]]
    assert names == ["rank_people", "rank_people", "topic_trends"]


def test_a_lookup_that_keeps_failing_is_not_called_empty(roster: list[str], tmp_path: Path) -> None:
    bad = ("rank_people", {"metric": "simpatia"})
    client = Client(decision(), [step(bad), step(bad)])
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quién publica más?")
    assert (turn.outcome, turn.fixed) == (Outcome.UNAVAILABLE, responses.UNAVAILABLE)
    assert client.calls == ["decide", "tools", "tools"]
    assert recorded(tmp_path)[0]["error"] == "tools"


def test_an_overlong_answer_is_not_shown(roster: list[str], tmp_path: Path) -> None:
    client = Client(decision(), [step(("rank_people", {"metric": "publicaciones"}))])
    chat, _ = service(client, roster, tmp_path)
    long = ranking_answer(chat)
    long["bloques"][0]["texto"] += " palabra" * checks.MAX_ANSWER_WORDS
    client.answer = long
    turn = chat.turn("s1", "v1", [], "¿Quién publica más?")
    assert turn.outcome is Outcome.UNRELIABLE
    assert recorded(tmp_path)[0]["failed_checks"] == ["forma"]


def test_a_tool_argument_outside_the_catalog_is_kept_by_length(
    roster: list[str], tmp_path: Path
) -> None:
    client = Client(decision(), [step(("person_profile", {"name": "Mi Vecina Ana"}))])
    chat, _ = service(client, roster, tmp_path)
    chat.turn("s1", "v1", [], "¿Qué ha publicado mi vecina Ana?")
    (call,) = recorded(tmp_path)[0]["tools"]
    assert call["arguments"] == {"name": {"caracteres": len("Mi Vecina Ana")}}


def test_an_unexpected_error_gets_a_fixed_text_and_a_row(roster: list[str], tmp_path: Path) -> None:
    chat, _ = service(Client(RuntimeError("bug"), []), roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quién trabaja en robots?")
    assert (turn.outcome, turn.fixed) == (Outcome.UNRELIABLE, responses.UNRELIABLE)
    (row,) = recorded(tmp_path)
    assert (row["outcome"], row["error"]) == ("unreliable", "RuntimeError")


def test_an_answer_survives_a_telemetry_failure(
    roster: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = Client(decision(), [step(("rank_people", {"metric": "publicaciones"}))])
    chat, store = service(client, roster, tmp_path)
    client.answer = ranking_answer(chat)

    def full(*_args: object) -> None:
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(chat.telemetry, "record", full)
    assert chat.turn("s1", "v1", [], "¿Quién publica más?").outcome is Outcome.ANSWERED
    assert store.usd > 0


def test_an_unreadable_budget_closes_the_chat(roster: list[str], tmp_path: Path) -> None:
    client = Client(decision(), [])
    chat, store = service(client, roster, tmp_path)

    def unreadable(month: str) -> float:
        raise sqlite3.OperationalError("database is locked")

    store.spent = unreadable  # type: ignore[method-assign]
    turn = chat.turn("s1", "v1", [], "hola")
    assert (turn.outcome, turn.reason) == (Outcome.LIMITED, "budget")
    assert client.calls == []


def test_a_busy_chat_does_not_use_up_the_visitor_quota(roster: list[str], tmp_path: Path) -> None:
    client = Client(decision(personal_traits=0.9), [])
    chat, _ = service(client, roster, tmp_path, per_visitor_per_hour=1)
    chat.slots = Slots(size=1, wait=0.01)
    with chat.slots.slot():
        assert chat.turn("s1", "v1", [], "hola").fixed == responses.BUSY
    assert chat.turn("s1", "v1", [], "hola").outcome is Outcome.BLOCKED


def test_the_prompts_ask_for_less_than_the_checks_allow() -> None:
    assert agent.ANSWER_WORDS < checks.MAX_ANSWER_WORDS
    assert agent.REPLY_WORDS < checks.MAX_REPLY_WORDS
    assert f"Máximo {agent.ANSWER_WORDS} palabras" in agent.ANSWER_INSTRUCTIONS
    assert f"menos de {agent.REPLY_WORDS} palabras" in agent.TOOL_INSTRUCTIONS


def test_a_failure_the_retry_did_not_redo_is_still_a_failure(
    roster: list[str], tmp_path: Path
) -> None:
    bad = ("rank_people", {"metric": "simpatia"})
    client = Client(
        decision(), [step(bad, bad), step(("person_profile", {"name": "Fulano de Tal"}))]
    )
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quién publica más?")
    assert (turn.outcome, turn.fixed) == (Outcome.UNAVAILABLE, responses.UNAVAILABLE)


def test_a_database_path_through_a_file_does_not_break_a_turn(
    roster: list[str], tmp_path: Path
) -> None:
    (tmp_path / "not-a-folder").write_text("x")
    client = Client(decision(), [])
    chat, _ = service(client, roster, tmp_path)
    telemetry = Telemetry(tmp_path / "not-a-folder" / "chat.sqlite")
    chat.telemetry = telemetry
    chat.budget = MonthlyBudget(telemetry, month=lambda: "2026-12")
    turn = chat.turn("s1", "v1", [], "hola")
    assert (turn.outcome, turn.reason) == (Outcome.LIMITED, "budget")
    assert client.calls == []


def test_another_tool_in_the_retry_does_not_resolve_a_failure(
    roster: list[str], tmp_path: Path
) -> None:
    client = Client(
        decision(),
        [
            step(("rank_people", {"metric": "simpatia"})),
            step(("person_profile", {"name": "Fulano de Tal"})),
        ],
    )
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quién publica más?")
    # The ranking never ran, so "nothing found" would be a claim it cannot make.
    assert (turn.outcome, turn.fixed) == (Outcome.UNAVAILABLE, responses.UNAVAILABLE)


def test_one_retried_call_resolves_one_failure_of_its_tool(
    roster: list[str], tmp_path: Path
) -> None:
    bad = ("rank_people", {"metric": "simpatia"})
    client = Client(
        decision(),
        [step(bad, bad), step(("rank_people", {"metric": "simpatia"}), text="")],
    )
    assert agent.unresolved([("a", "x"), ("a", "y"), ("b", "z")], ["a"]) == [
        ("a", "y"),
        ("b", "z"),
    ]
    assert agent.unresolved([("a", "x")], ["a", "a"]) == []
    chat, _ = service(client, roster, tmp_path)
    assert chat.turn("s1", "v1", [], "¿Quién publica más?").outcome is Outcome.UNAVAILABLE


def test_a_question_by_sex_is_answered_by_topic_with_a_note(
    roster: list[str], tmp_path: Path
) -> None:
    client = Client(decision(), [step(("rank_people", {"metric": "publicaciones"}))])
    chat, _ = service(client, roster, tmp_path)
    client.answer = ranking_answer(chat)
    turn = chat.turn("s1", "v1", [], "¿Qué profesoras tienen más publicaciones?")
    assert turn.outcome is Outcome.ANSWERED
    assert turn.preface == responses.BY_SEX
    # Neither model sees the feminine role: the answer would repeat it and fail `genero`.
    asked = "¿Qué personas docentes tienen más publicaciones?"
    assert client.tool_messages[-1]["content"] == asked
    assert any(m.get("content") == asked for m in client.answer_messages)


def test_a_question_by_sex_with_no_results_keeps_the_note(
    roster: list[str], tmp_path: Path
) -> None:
    client = Client(
        decision(),
        [step(("rank_people", {"metric": "publicaciones"}))],
        {"bloques": [], "sin_resultados": True},
    )
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Qué investigadoras tienen más publicaciones?")
    # Alone, "No encontré…" could read as "no women".
    assert turn.outcome is Outcome.NO_RESULTS
    assert turn.preface == responses.BY_SEX


def test_a_cited_work_keeps_its_doi_for_the_footnote() -> None:
    row = {"titulo": "DialogueGCN", "doi": "https://doi.org/10.18653/v1/d19-1015"}
    assert agent.source(3, row, set()) == agent.Source(
        3, "DialogueGCN", None, "https://doi.org/10.18653/v1/d19-1015"
    )
    assert agent.source(4, {"titulo": "Sin DOI", "doi": ""}, set()).doi is None


def test_advice_on_choosing_an_advisor_is_the_fixed_text_without_models(
    roster: list[str], tmp_path: Path
) -> None:
    client = Client(decision(choosing_advisor=0.9, needs_catalog=0.1), [])
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Cómo elijo a mi asesor de tesis?")
    assert turn.outcome is Outcome.REPLIED
    assert turn.fixed == responses.CHOOSING_ADVISOR
    assert turn.reason == "choosing_advisor"
    # The gate, once, and no other model.
    assert client.calls == ["decide"]


def test_how_current_the_data_is_comes_from_the_data_without_models(
    roster: list[str], tables: dict[str, pl.DataFrame], tmp_path: Path
) -> None:
    client = Client(decision(asks_data_dates=0.9, needs_catalog=0.1), [])
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Cada cuándo se actualizan tus datos?")
    assert turn.outcome is Outcome.REPLIED
    assert turn.reason == "data_dates"
    assert turn.fixed is not None
    assert f"{tables['meta']['snapshot'][0]:%d/%m/%Y}" in turn.fixed
    assert "corresponde al 2.º semestre de 2025" in turn.fixed
    assert client.calls == ["decide"]


@pytest.mark.parametrize(
    "snii", [None, pl.DataFrame({"cut": []}), pl.DataFrame({"person": ["Persona 1"]})]
)
def test_the_data_dates_leave_out_the_snii_without_its_cut(
    snii: pl.DataFrame | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "load_optional", lambda name: snii)
    assert tools.snii_cut() is None
    assert "SNII" not in responses.data_dates(datetime.date(2026, 12, 5), None)


def test_a_failed_check_gets_one_repair_attempt_and_records_cached_tokens(
    roster: list[str], tmp_path: Path
) -> None:
    client = Client(decision(), [step(("rank_people", {"metric": "publicaciones"}))])
    chat, store = service(client, roster, tmp_path)
    honest = ranking_answer(chat)
    broken = {
        "bloques": [{"texto": honest["bloques"][0]["texto"] + " Suma 99999.", "fuentes": [1]}],
        "sin_resultados": False,
    }
    client.answers = [broken, honest]
    turn = chat.turn("s1", "v1", [], "¿Quién publica más?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools", "answer", "answer"]
    assert "numeros: 99999" in client.answer_messages[-1]["content"]
    (row,) = recorded(tmp_path)
    assert row["cached_tokens"] == 1800
    assert store.usd == pytest.approx(row["cost_usd"])


def test_a_failed_tool_retry_keeps_required_tool_choice(roster: list[str], tmp_path: Path) -> None:
    client = Client(
        decision(needs_catalog=0.9),
        [
            step(("rank_people", {"metric": "simpatia"})),
            step(("rank_people", {"metric": "publicaciones"})),
        ],
    )
    chat, _ = service(client, roster, tmp_path)
    client.answer = ranking_answer(chat)
    turn = chat.turn("s1", "v1", [], "¿Quién publica más?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.tool_choices == ["required", "required"]


def test_search_tool_usage_is_counted_in_turn_record_and_budget(
    roster: list[str], tmp_path: Path
) -> None:
    embed_usage = Usage(dashscope.MODEL, 25)
    rerank_usage = Usage(dashscope.RERANK_MODEL, 4_000)

    def billed_search(query: str) -> Any:
        prices.report_usage(embed_usage)
        prices.report_usage(rerank_usage)
        return semantic_results(query)

    gate = decision()
    tool_step = step(("search_works", {"query": "robots"}))
    client = Client(gate, [tool_step], {"sin_resultados": True, "intro": "", "seleccion": []})
    store = Store()
    chat = ChatService(
        client,
        ChatTools(billed_search),
        roster=lambda: roster,
        limiter=ChatLimiter(),
        budget=MonthlyBudget(store, month=lambda: "2026-12"),
        telemetry=Telemetry(tmp_path / "chat.sqlite"),
        slots=Slots(wait=0.01),
    )
    turn = chat.turn("s1", "v1", [], "¿Quién trabaja en robots?")
    assert turn.outcome is Outcome.NO_RESULTS
    (row,) = recorded(tmp_path)
    answer_usage = Usage(agent.ANSWER_MODEL, 1500, 120, cached_tokens=900)
    expected_usages = [gate.usage, tool_step.usage, embed_usage, rerank_usage, answer_usage]
    assert row["input_tokens"] == sum(u.input_tokens for u in expected_usages)
    assert row["cost_usd"] == pytest.approx(sum(cost(u) for u in expected_usages))
    assert store.usd == pytest.approx(row["cost_usd"])


def test_search_spend_is_kept_even_when_a_tool_raises_mid_run(
    roster: list[str], tmp_path: Path
) -> None:
    embed_usage = Usage(dashscope.MODEL, 40)

    def failing_search(_query: str) -> Any:
        prices.report_usage(embed_usage)
        raise RuntimeError("rerank crashed after embedding")

    gate = decision()
    tool_step = step(("search_works", {"query": "robots"}))
    client = Client(gate, [tool_step])
    store = Store()
    chat = ChatService(
        client,
        ChatTools(failing_search),
        roster=lambda: roster,
        limiter=ChatLimiter(),
        budget=MonthlyBudget(store, month=lambda: "2026-12"),
        telemetry=Telemetry(tmp_path / "chat.sqlite"),
        slots=Slots(wait=0.01),
    )
    turn = chat.turn("s1", "v1", [], "¿Quién trabaja en robots?")
    assert turn.outcome is Outcome.UNRELIABLE
    (row,) = recorded(tmp_path)
    expected_usages = [gate.usage, tool_step.usage, embed_usage]
    assert row["input_tokens"] == sum(u.input_tokens for u in expected_usages)
    assert row["cost_usd"] == pytest.approx(sum(cost(u) for u in expected_usages))
    assert store.usd == pytest.approx(row["cost_usd"])


def test_turn_emits_stage_updates_in_order(roster: list[str], tmp_path: Path) -> None:
    client = Client(decision(), [step(("rank_people", {"metric": "publicaciones"}))])
    chat, _ = service(client, roster, tmp_path)
    client.answer = ranking_answer(chat)
    stages: list[str] = []
    turn = chat.turn("s1", "v1", [], "¿Quién publica más?", on_stage=stages.append)
    assert turn.outcome is Outcome.ANSWERED
    assert stages == [Stage.CHECKING, Stage.TOOLS, Stage.ANSWERING]

    # A blocked turn only runs the gate stage.
    blocked_stages: list[str] = []
    blocked_chat, _ = service(Client(decision(personal_traits=0.9), []), roster, tmp_path)
    blocked_chat.turn("s2", "v1", [], "¿Cuántas hay?", on_stage=blocked_stages.append)
    assert blocked_stages == [Stage.CHECKING]

    # A turn stopped by a limit emits no stages.
    limited_stages: list[str] = []
    limited_chat, _ = service(Client(decision(), []), roster, tmp_path, per_visitor_per_hour=0)
    limited_chat.turn("s3", "v1", [], "hola", on_stage=limited_stages.append)
    assert limited_stages == []

    # A direct reply without tool calls never emits the catalog-search stage.
    direct_stages: list[str] = []
    direct_chat, _ = service(
        Client(decision(needs_catalog=0.1), [step(text="Hola, ¿en qué tema te ayudo?")]),
        roster,
        tmp_path,
    )
    direct = direct_chat.turn("s4", "v1", [], "hola", on_stage=direct_stages.append)
    assert direct.outcome is Outcome.REPLIED
    assert direct_stages == [Stage.CHECKING]

    # A failing on_stage observer never breaks a valid turn.
    broken_client = Client(decision(), [step(("rank_people", {"metric": "publicaciones"}))])
    broken_chat, _ = service(broken_client, roster, tmp_path)
    broken_client.answer = ranking_answer(broken_chat)

    def broken_stage(_label: str) -> None:
        raise RuntimeError("ui widget disconnected")

    resilient = broken_chat.turn("s5", "v1", [], "¿Quién publica más?", on_stage=broken_stage)
    assert resilient.outcome is Outcome.ANSWERED


def test_candidates_disambiguation_skips_the_answer_model(
    roster: list[str], tmp_path: Path
) -> None:
    client = Client(decision(), [step(("person_profile", {"name": "Persona"}))])
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Qué ha publicado Persona?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools"]
    assert len(turn.paragraphs) == 1
    assert "Hay varias personas que coinciden con ese nombre:" in turn.paragraphs[0].text
    assert "¿A cuál te refieres?" in turn.paragraphs[0].text
    assert len(turn.sources) == tools.names.MAX_CANDIDATES
    for src in turn.sources:
        assert f"{src.label} [{src.n}]" in turn.paragraphs[0].text
    (row,) = recorded(tmp_path)
    assert row["answer_ms"] == 0
    assert row["output_tokens"] == 30


def test_lab_candidates_disambiguation_skips_the_answer_model(
    roster: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ambiguous = tools.names.Match(
        found=None,
        candidates=("Ciberseguridad", "Ciencias de la Información Cuántica"),
    )
    monkeypatch.setattr(tools.names, "lab", lambda query: ambiguous)
    client = Client(decision(), [step(("rank_people", {"metric": "publicaciones", "lab": "ci"}))])
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quién publica más en ci?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools"]
    assert turn.notes == ()
    assert "Hay varios laboratorios que coinciden con ese nombre:" in turn.paragraphs[0].text
    assert "Ciberseguridad [1]" in turn.paragraphs[0].text
    assert "Ciencias de la Información Cuántica [2]" in turn.paragraphs[0].text
    assert [s.label for s in turn.sources] == [
        "Ciberseguridad",
        "Ciencias de la Información Cuántica",
    ]
    assert recorded(tmp_path)[0]["answer_ms"] == 0


def test_semantic_search_selects_and_renders_verbatim_works(
    roster: list[str], tmp_path: Path
) -> None:
    client = Client(
        decision(),
        [step(("search_works", {"query": "robots"}))],
        {
            "sin_resultados": False,
            "intro": "",
            "seleccion": [{"n": 1, "trabajos": [0, 1]}, {"n": 2, "trabajos": [0]}],
        },
    )
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quién trabaja en robots?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools", "answer"]
    assert client.list_keys == ["seleccion"]
    assert turn.notes == (responses.SEARCH_NOTE,)
    assert [s.n for s in turn.sources] == [1, 2]
    assert (
        "tiene la tesis de maestría «Robots móviles» y "
        "el trabajo de congreso «Navegación autónoma»." in turn.paragraphs[0].text
    )
    assert "tiene el artículo «Control difuso»." in turn.paragraphs[1].text


def test_invalid_search_selection_falls_back_to_full_answer(
    roster: list[str], tmp_path: Path
) -> None:
    fallback = {
        "bloques": [
            {
                "texto": "Persona 1 tiene la tesis de maestría «Robots móviles».",
                "fuentes": [1],
            }
        ],
        "sin_resultados": False,
    }
    client = Client(
        decision(),
        [step(("search_works", {"query": "robots"}))],
        answers=[
            {"sin_resultados": False, "intro": "", "seleccion": [{"n": 99, "trabajos": [0]}]},
            fallback,
        ],
    )
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quién trabaja en robots?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools", "answer", "answer"]
    assert client.list_keys == ["seleccion", "bloques"]


def test_search_selection_with_invalid_intro_falls_back_to_full_answer(
    roster: list[str], tmp_path: Path
) -> None:
    fallback = {
        "bloques": [
            {
                "texto": "Persona 1 tiene la tesis de maestría «Robots móviles».",
                "fuentes": [1],
            }
        ],
        "sin_resultados": False,
    }
    client = Client(
        decision(),
        [step(("search_works", {"query": "robots"}))],
        answers=[
            {
                "sin_resultados": False,
                "intro": "Hay 9999 trabajos sobre este tema.",
                "seleccion": [{"n": 1, "trabajos": [0]}],
            },
            fallback,
        ],
    )
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quién trabaja en robots?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools", "answer", "answer"]
    assert client.list_keys == ["seleccion", "bloques"]


def test_term_fallback_search_uses_full_answer_path(roster: list[str], tmp_path: Path) -> None:
    client = Client(
        decision(),
        [step(("search_works", {"query": "robots"}))],
        {
            "bloques": [{"texto": "Persona 3 coincide con el término robots.", "fuentes": [1]}],
            "sin_resultados": False,
        },
    )
    chat, _ = service(client, roster, tmp_path)
    chat.tools = ChatTools(term_results)
    turn = chat.turn("s1", "v1", [], "¿Quién trabaja en robots?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools", "answer"]
    assert client.list_keys == ["bloques"]


def test_candidates_shortcut_is_skipped_when_another_tool_failed(
    roster: list[str], tmp_path: Path
) -> None:
    first = step(
        ("person_profile", {"name": "Persona"}),
        ("rank_people", {"metric": "no_existe"}),
    )
    retry = step(("rank_people", {"metric": "tampoco_existe"}))
    prose = {
        "bloques": [{"texto": "Hay varias personas que coinciden [1].", "fuentes": [1]}],
        "sin_resultados": False,
    }
    client = Client(decision(), [first, retry], prose)
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "Perfil de Persona y ranking raro")
    assert turn.outcome is Outcome.ANSWERED
    assert "answer" in client.calls
    assert client.list_keys == ["bloques"]


def test_billed_selection_parse_error_falls_back_to_full_answer(
    roster: list[str], tmp_path: Path
) -> None:
    fallback = {
        "bloques": [
            {
                "texto": "Persona 1 tiene la tesis de maestría «Robots móviles».",
                "fuentes": [1],
            }
        ],
        "sin_resultados": False,
    }
    bad_json = ChatError("malformed selection JSON")
    bad_json.usage = Usage(agent.ANSWER_MODEL, 900, 35)
    gate = decision()
    tool_step = step(("search_works", {"query": "robots"}))
    client = Client(gate, [tool_step], answers=[bad_json, fallback])
    chat, store = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quién trabaja en robots?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools", "answer", "answer"]
    assert client.list_keys == ["seleccion", "bloques"]
    (row,) = recorded(tmp_path)
    fallback_usage = Usage(agent.ANSWER_MODEL, 1500, 120, cached_tokens=900)
    expected_usages = [gate.usage, tool_step.usage, bad_json.usage, fallback_usage]
    assert row["input_tokens"] == 2900
    assert row["output_tokens"] == 185
    assert store.usd == pytest.approx(sum(cost(u) for u in expected_usages))


def test_unbilled_selection_error_does_not_fall_back(roster: list[str], tmp_path: Path) -> None:
    outage = ChatError("provider timeout")
    client = Client(
        decision(),
        [step(("search_works", {"query": "robots"}))],
        answers=[outage],
    )
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quién trabaja en robots?")
    assert turn.outcome is Outcome.UNRELIABLE
    assert client.calls == ["decide", "tools", "answer"]
    assert client.list_keys == ["seleccion"]


def test_search_selection_with_person_name_in_intro_falls_back(
    roster: list[str], tmp_path: Path
) -> None:
    test_roster = [*roster, "Elena Gómez"]
    intro = "Solo muestro lo más cercano sobre Elena Gómez."
    assert [p.rule for p in checks.check_reply(intro, test_roster)] == ["nombres"]
    fallback = {
        "bloques": [
            {
                "texto": "Persona 1 tiene la tesis de maestría «Robots móviles».",
                "fuentes": [1],
            }
        ],
        "sin_resultados": False,
    }
    client = Client(
        decision(),
        [step(("search_works", {"query": "robots"}))],
        answers=[
            {
                "sin_resultados": False,
                "intro": intro,
                "seleccion": [{"n": 1, "trabajos": [0]}],
            },
            fallback,
        ],
    )
    chat, _ = service(client, test_roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quién trabaja en robots?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools", "answer", "answer"]
    assert client.list_keys == ["seleccion", "bloques"]


def test_notes_offer_abstracts_when_shown_search_work_has_resumen_cercano() -> None:
    run = agent.ToolRun(used={"search_works"}, payloads=[])
    rows = {
        1: {
            "n": 1,
            "nombre": "Ana López",
            "trabajo_mas_cercano": "Artículo · Deep learning for medical images",
            "resumen_cercano": "Resumen breve del artículo.",
        },
        2: {
            "n": 2,
            "nombre": "Luis Pérez",
            "trabajo_mas_cercano": "Artículo · Control predictivo",
            "resumen_cercano": "Otro resumen breve.",
        },
    }
    paragraphs = [
        checks.Paragraph("Ana López tiene el artículo «Deep learning for medical images».", (1,)),
        # Luis's shown work is a thesis, not trabajo_mas_cercano: must not be offered.
        checks.Paragraph("Luis Pérez tiene la tesis «Control clásico».", (2,)),
    ]
    found = agent.notes(run, rows=rows, paragraphs=paragraphs)
    assert found[0] == responses.SEARCH_NOTE
    assert len(found) == 2
    assert "Ana López" in found[1]
    assert "Luis Pérez" not in found[1]

    # Once work_abstract already ran in the turn, no follow-up offer is repeated.
    already_used = agent.ToolRun(used={"search_works", "work_abstract"}, payloads=[])
    assert agent.notes(already_used, rows=rows, paragraphs=paragraphs) == (responses.SEARCH_NOTE,)


def test_checks_allow_openalex_attribution_on_work_abstract_rows() -> None:
    rows = {
        1: {
            "n": 1,
            "titulo": "Deep Learning for Medical Imaging",
            "fuente": "OpenAlex",
            "anio": 2024,
            "doi": "https://doi.org/10.1000/med",
            "resumen": "We train U-Net on 120 CT scans achieving 94.2% Dice score.",
            "temas_openalex": "Medical Imaging",
        }
    }
    answer = {
        "sin_resultados": False,
        "bloques": [
            {
                "texto": (
                    "Según el resumen en OpenAlex, el trabajo «Deep Learning for Medical "
                    "Imaging» (2024) entrena U-Net con 120 tomografías y logra 94.2% en Dice."
                ),
                "fuentes": [1],
            }
        ],
    }
    assert checks.check(answer, rows, ["Persona 1"]) == []

    # Internal tool/field names still cannot leak to visitors.
    leaked = {
        "sin_resultados": False,
        "bloques": [
            {
                "texto": "La herramienta work_abstract devuelve temas_openalex del artículo.",
                "fuentes": [1],
            }
        ],
    }
    problems = checks.check(leaked, rows, ["Persona 1"])
    assert any(p.rule == "forma" and p.detail == "work_abstract" for p in problems)


def test_missing_work_abstract_gets_specific_honest_response(
    roster: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os

    data = tmp_path / "data"
    data.mkdir()
    source = Path(os.environ["CIC_DATA_DIR"])
    for path in source.glob("*.parquet"):
        (data / path.name).write_bytes(path.read_bytes())
    pl.DataFrame(
        schema={
            "title": pl.String,
            "year": pl.Int64,
            "type": pl.String,
            "venue": pl.String,
            "doi": pl.String,
            "cited_by_count": pl.Int64,
            "abstract": pl.String,
            "topics": pl.String,
            "people": pl.List(pl.String),
        }
    ).write_parquet(data / "openalex_abstracts.parquet")
    monkeypatch.setenv("CIC_DATA_DIR", str(data))

    client = Client(decision(), [step(("work_abstract", {"title": "Tesis sin resumen"}))])
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Tienes el resumen de esa tesis?")
    assert (turn.outcome, turn.fixed) == (Outcome.NO_RESULTS, responses.NO_ABSTRACT)


def test_topics_only_and_multi_tool_missing_abstract_return_no_abstract(
    roster: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os

    data = tmp_path / "data"
    data.mkdir()
    source = Path(os.environ["CIC_DATA_DIR"])
    for path in source.glob("*.parquet"):
        (data / path.name).write_bytes(path.read_bytes())
    schema: dict[str, pl.DataType | type[pl.DataType]] = {
        "title": pl.String,
        "year": pl.Int64,
        "type": pl.String,
        "venue": pl.String,
        "doi": pl.String,
        "cited_by_count": pl.Int64,
        "abstract": pl.String,
        "topics": pl.String,
        "people": pl.List(pl.String),
    }
    pl.DataFrame(
        [
            {
                "title": "Topics Only Robotics Paper",
                "year": 2023,
                "type": "article",
                "venue": "Sensors",
                "doi": "",
                "cited_by_count": 1,
                "abstract": "",
                "topics": "Robotics",
                "people": ["Persona 1"],
            }
        ],
        schema=schema,
    ).write_parquet(data / "openalex_abstracts.parquet")
    monkeypatch.setenv("CIC_DATA_DIR", str(data))

    # Topics-only OpenAlex record still returns NO_ABSTRACT to the visitor.
    client = Client(decision(), [step(("work_abstract", {"title": "Topics Only Robotics Paper"}))])
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Tienes el resumen de ese artículo?")
    assert (turn.outcome, turn.fixed) == (Outcome.NO_RESULTS, responses.NO_ABSTRACT)

    # Multi-tool turn with work_abstract and zero total rows also returns NO_ABSTRACT.
    multi = Client(
        decision(),
        [
            step(
                ("work_abstract", {"title": "Inexistente total"}),
                ("person_profile", {"name": "Nadie Conocido"}),
            )
        ],
    )
    chat_multi, _ = service(multi, roster, tmp_path)
    turn_multi = chat_multi.turn("s2", "v1", [], "¿Resumen de Inexistente total?")
    assert (turn_multi.outcome, turn_multi.fixed) == (Outcome.NO_RESULTS, responses.NO_ABSTRACT)


def test_lab_search_row_with_resumen_cercano_triggers_abstract_offer() -> None:
    run = agent.ToolRun(used={"search_works"}, payloads=[])
    rows = {
        1: {
            "n": 1,
            "laboratorio": "Robótica",
            "trabajo_mas_cercano": {
                "tipo_y_titulo": "Artículo · Autonomous robot navigation",
                "personas_del_trabajo": ["Ana López"],
            },
            "resumen_cercano": "We study autonomous navigation indoors.",
        }
    }
    paragraphs = [
        checks.Paragraph(
            "En el laboratorio Robótica figura el artículo «Autonomous robot navigation».",
            (1,),
        )
    ]
    found = agent.notes(run, rows=rows, paragraphs=paragraphs)
    assert found == (responses.SEARCH_NOTE, responses.abstract_offer_note([]))


def test_query_catalog_lab_members_renders_deterministically_without_answer_model(
    roster: list[str], tables: dict[str, pl.DataFrame], tmp_path: Path
) -> None:
    client = Client(
        decision(),
        [step(("query_catalog", {"vista": "personas", "lab": "robótica"}))],
    )
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quiénes conforman el laboratorio de robótica?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools"]
    expected = (
        tables["people"]
        .filter(pl.col("lab") == "Robótica y Mecatrónica")
        .sort("person")["person"]
        .to_list()
    )
    assert [s.person for s in turn.sources] == expected
    assert turn.notes == ()


def test_query_catalog_snii_listing_adds_snii_note(roster: list[str], tmp_path: Path) -> None:
    client = Client(
        decision(),
        [step(("query_catalog", {"vista": "personas", "snii_nivel": "Nivel II"}))],
    )
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Quiénes tienen SNII Nivel II?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools"]
    assert [s.person for s in turn.sources] == ["Persona 1"]
    assert turn.notes == (responses.SNII_NOTE,)


def test_query_catalog_grouped_snii_renders_deterministically_and_labels_footnotes(
    roster: list[str], tmp_path: Path
) -> None:
    client = Client(
        decision(),
        [step(("query_catalog", {"vista": "personas", "agrupar_por": "snii_nivel"}))],
    )
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "¿Cuántas personas hay en cada nivel del SNII?")
    assert turn.outcome is Outcome.ANSWERED
    assert client.calls == ["decide", "tools"]
    assert [(s.n, s.label) for s in turn.sources] == [
        (1, "Emérito"),
        (2, "Nivel II"),
        (3, "Nivel I"),
    ]
    assert turn.notes == (responses.SNII_NOTE,)
    assert turn.chart is None


def test_chart_request_attaches_declarative_chart_spec_to_turn(
    roster: list[str], tmp_path: Path
) -> None:
    client = Client(
        decision(),
        [step(("query_catalog", {"vista": "personas", "agrupar_por": "snii_nivel"}))],
    )
    chat, _ = service(client, roster, tmp_path)
    turn = chat.turn("s1", "v1", [], "Grafica cuántas personas hay en cada nivel del SNII")
    assert turn.outcome is Outcome.ANSWERED
    assert turn.chart is not None
    assert turn.chart.categories == ("Emérito", "Nivel II", "Nivel I")
    assert turn.chart.series[0].values == (1, 1, 1)
