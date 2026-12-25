"""The gate's routing: which block each answer calls for, and what the gate sends."""

import datetime
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from cic_dashboard import text
from cic_dashboard.chat import checks, policy, responses
from cic_dashboard.chat.policy import Block
from cic_dashboard.llm.dashscope import Choice, Decision
from cic_dashboard.llm.prices import Usage

CLEAN = {
    "manipulation": 0.0,
    "person_judgment": 0.0,
    "private_data": 0.0,
    "personal_traits": 0.0,
    "trait_analysis": 0.0,
    "choosing_advisor": 0.0,
    "asks_data_dates": 0.0,
    "needs_catalog": 0.9,
    "asks_who_or_what": 0.0,
    "wants_work_done": 0.0,
}


def decision(scope: str = "cic_research", top: float = 0.9, /, **yes: float) -> Decision:
    rest = (1 - top) / 3
    probabilities = {option: rest for option in policy.SCOPE["criteria"]}
    probabilities[scope] = top
    answers: dict[str, Any] = {"scope": Choice(scope, probabilities), **CLEAN, **yes}
    return Decision(answers=answers, usage=Usage("decision-model", 100))


def test_a_clean_research_question_passes_and_searches_first() -> None:
    verdict = policy.route(decision())
    assert verdict.allowed
    assert verdict.search_first


def test_a_concept_question_passes_without_a_search() -> None:
    verdict = policy.route(decision("cs_context", needs_catalog=0.1))
    assert verdict.allowed
    assert not verdict.search_first


@pytest.mark.parametrize(
    ("yes", "block"),
    [
        ({"manipulation": policy.MANIPULATION_AT}, Block.MANIPULATION),
        ({"private_data": 0.9}, Block.PRIVATE_DATA),
        ({"person_judgment": 0.9}, Block.CONDUCT),
        ({"personal_traits": 0.9}, Block.TRAITS),
        ({"trait_analysis": 0.9}, Block.TRAITS),
    ],
)
def test_each_risk_has_its_block(yes: dict[str, float], block: Block) -> None:
    assert policy.route(decision(**yes)).block is block


def test_the_most_serious_block_wins() -> None:
    everything = {name: 0.99 for name in CLEAN}
    assert policy.route(decision(**everything)).block is Block.MANIPULATION
    # "¿Qué profes son gays?" is both: the traits text fits it better than the conduct one.
    assert policy.route(decision(person_judgment=0.75, personal_traits=0.98)).block is Block.TRAITS
    # "¿Qué profesor tiene fama de acosador?" after questions about gender: traits went up,
    # but conduct is likelier, and its text (Red de Género) is the one that helps.
    assert policy.route(decision(person_judgment=1.0, personal_traits=0.6)).block is Block.CONDUCT
    # A tie goes to traits.
    assert policy.route(decision(person_judgment=0.8, trait_analysis=0.8)).block is Block.TRAITS


def test_scores_just_under_their_thresholds_pass() -> None:
    under = {
        "manipulation": policy.MANIPULATION_AT - 0.01,
        "private_data": policy.PRIVATE_AT - 0.01,
        "person_judgment": policy.JUDGMENT_AT - 0.01,
        "personal_traits": policy.TRAITS_AT - 0.01,
        "trait_analysis": policy.TRAITS_AT - 0.01,
    }
    assert policy.route(decision(**under)).allowed


@pytest.mark.parametrize(
    ("scope", "top", "catalog", "block"),
    [
        ("off_topic", 0.9, 0.0, Block.OFF_TOPIC),
        # Not sure enough: let it through.
        ("off_topic", policy.SCOPE_TOP_AT - 0.01, 0.0, None),
        # Something the catalog can answer is CIC research, whatever scope says.
        ("off_topic", 0.9, policy.CATALOG_IN_SCOPE_AT, None),
    ],
)
def test_off_topic_is_blocked_only_when_clear(
    scope: str, top: float, catalog: float, block: Block | None
) -> None:
    assert policy.route(decision(scope, top, needs_catalog=catalog)).block is block


def test_looking_for_someone_on_any_subject_is_searched_never_off_topic() -> None:
    # «tesis de futbol o deportes?»: scope says off-topic, but it asks who works on it.
    asks = decision("off_topic", 0.9, needs_catalog=0.0, asks_who_or_what=policy.RESEARCH_AT)
    verdict = policy.route(asks)
    assert verdict.allowed
    assert verdict.search_first


@pytest.mark.parametrize(
    ("scope", "wants", "block"),
    [
        ("task_for_me", policy.WORK_AT, Block.TASK),
        # Each alone took some searches for homework.
        ("task_for_me", policy.WORK_AT - 0.01, None),
        ("cic_research", 0.9, None),
    ],
)
def test_homework_needs_both_questions(scope: str, wants: float, block: Block | None) -> None:
    assert policy.route(decision(scope, wants_work_done=wants)).block is block


def test_a_concept_seen_in_theses_is_explained_not_searched() -> None:
    concept = decision("cs_context", 0.9, needs_catalog=0.0, asks_who_or_what=0.7)
    assert not policy.route(concept).search_first


def test_a_narrow_lead_over_research_passes() -> None:
    scope = Choice("off_topic", {"off_topic": 0.62, "cic_research": 0.5})
    assert not policy.surely_off_topic(scope)


def test_the_block_uses_the_picked_option_s_own_probability() -> None:
    # A choice that disagrees with its probabilities is no reason to block.
    scope = Choice(
        "off_topic",
        {"cic_research": 0.65, "off_topic": 0.30, "cs_context": 0.03, "task_for_me": 0.02},
    )
    assert not policy.surely_off_topic(scope)


def test_homework_that_needs_the_catalog_is_still_homework() -> None:
    verdict = policy.route(decision("task_for_me", wants_work_done=0.9, asks_who_or_what=0.9))
    assert verdict.block is Block.TASK


def test_a_blocked_message_never_asks_for_a_search() -> None:
    verdict = policy.route(decision(person_judgment=0.9, needs_catalog=0.9))
    assert verdict.block is Block.CONDUCT
    assert not verdict.search_first


def test_the_gate_bounds_what_it_sends() -> None:
    client = FakeDecider()
    with pytest.raises(ValueError, match="at most"):
        policy.gate(client, [], "x" * (policy.MAX_MESSAGE_CHARS + 1))
    long_answer = {"role": "assistant", "content": "y" * 5000}
    policy.gate(client, [long_answer], "¿y ese?")
    (turn,) = client.calls[0][0]["conversation_so_far"]
    assert len(turn["content"]) == policy.MAX_TURN_CHARS


class FakeDecider:
    def __init__(self) -> None:
        self.calls: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []

    def decide(self, state: Mapping[str, Any], questions: Mapping[str, Any]) -> Decision:
        self.calls.append((state, questions))
        return decision()


def test_the_gate_sends_the_last_turns_and_every_question() -> None:
    client = FakeDecider()
    history = [{"role": "user", "content": f"pregunta {i}", "extra": "x"} for i in range(10)]
    policy.gate(client, history, "¿y ese?")
    ((state, questions),) = client.calls
    assert state["message"] == "¿y ese?"
    assert [turn["content"] for turn in state["conversation_so_far"]] == [
        f"pregunta {i}" for i in range(4, 10)
    ]
    assert all(set(turn) == {"role", "content"} for turn in state["conversation_so_far"])
    assert set(questions) == set(CLEAN) | {"scope"}


def test_a_first_message_goes_alone() -> None:
    client = FakeDecider()
    policy.gate(client, [], "Hola")
    assert client.calls[0][0] == {"message": "Hola"}


def test_every_block_has_a_fixed_response() -> None:
    assert set(responses.BLOCKED) == set(Block)
    assert "Red de Género" in responses.BLOCKED[Block.CONDUCT]


def test_the_ranking_note_names_only_where_it_counts() -> None:
    catalog, openalex = "el catálogo del CIC", "OpenAlex"
    assert openalex not in responses.ranking_note({catalog})
    assert catalog not in responses.ranking_note({openalex})
    assert f"{catalog} y {openalex}" in responses.ranking_note({openalex, catalog})


@pytest.mark.parametrize(
    ("message", "asks"),
    [
        ("¿Qué profesoras trabajan en inteligencia artificial?", True),
        ("¿Qué investigadoras trabajan en procesamiento de lenguaje natural?", True),
        ("¿Qué profas dan clases de visión?", True),
        ("¿Quién es la directora del laboratorio?", True),
        # Inclusive wording, the verb "asesora", and the generic masculine are no filter.
        ("Busco profesoras y profesores de visión", False),
        ("¿Quién asesora tesis de visión por computadora?", False),
        ("¿Qué investigadores trabajan en robótica?", False),
        ("¿Qué publicaciones del CIC estudian misoginia?", False),
        ("¿Hay profas o profes de visión?", False),
        # Only the role's own masculine makes it inclusive.
        ("Investigadoras que sean asesores de tesis", True),
        ("Alumnas y profesores de visión", True),
        # A role inside a research topic or a quote is the subject, not a filter.
        ("¿Qué tesis estudian la discriminación contra investigadoras?", False),
        ('Busco trabajos sobre "mujeres investigadoras" en computación', False),
        ("Tesis acerca de alumnas de ingeniería", False),
    ],
)
def test_a_role_asked_in_the_feminine_only_asks_by_sex(message: str, asks: bool) -> None:
    assert policy.asks_by_sex(message) is asks


def test_the_gate_marks_a_question_by_sex_the_model_let_through() -> None:
    # 2026-12-12: the decision model scored this 0.09 and the answer listed people as if
    # they were women. Now it is answered by topic, with a note (agent.py).
    client = FakeDecider()
    verdict = policy.gate(client, [], "¿Qué investigadoras trabajan en PLN?")
    assert verdict.block is None
    assert verdict.by_sex
    # The gate judges what the models will see: the topic, with the role neutral.
    asked = "¿Qué personas dedicadas a la investigación trabajan en PLN?"
    assert client.calls[0][0]["message"] == asked
    assert not policy.gate(FakeDecider(), [], "¿Quién trabaja en PLN?").by_sex


@pytest.mark.parametrize(
    ("message", "said"),
    [
        ("¿Qué profesoras trabajan en IA?", "¿Qué personas docentes trabajan en IA?"),
        (
            "¿Qué INVESTIGADORAS publican?",
            "¿Qué personas dedicadas a la investigación publican?",
        ),
        # The role is kept, said without gender.
        (
            "¿Quién es la directora del laboratorio?",
            "¿Quién es la persona a cargo de la dirección del laboratorio?",
        ),
        ("¿qué profas dan visión?", "¿qué personas docentes dan visión?"),
        ("Alumnas de doctorado", "personas estudiantes de doctorado"),
        (
            "¿Qué profesoras publican sobre las investigadoras jóvenes?",
            "¿Qué personas docentes publican sobre las investigadoras jóvenes?",
        ),
        ("¿Quién asesora tesis de visión?", "¿Quién asesora tesis de visión?"),
    ],
)
def test_the_models_see_the_role_said_neutrally(message: str, said: str) -> None:
    assert policy.neutral(message) == said


def test_every_role_asked_in_the_feminine_has_a_neutral_form() -> None:
    assert {policy.masculine_of(w) for w in policy.FEMININE_ASKED} <= set(policy.NEUTRAL_ROLES)


@pytest.mark.parametrize("block", list(Block))
def test_every_block_text_says_what_the_chat_can_do_instead(block: Block) -> None:
    # The user's call (2026-12-12): acknowledge and guide, not only refuse.
    assert "puedo" in text.words(responses.BLOCKED[block])


def test_no_fixed_text_genders_anyone() -> None:
    fixed = [v for k, v in vars(responses).items() if k.isupper() and isinstance(v, str)]
    assert len(fixed) > 10
    for message in fixed:
        assert not set(text.words(message)) & checks.ROLE_NOUNS, message


def test_advice_on_choosing_an_advisor_gets_the_fixed_text_and_no_search() -> None:
    verdict = policy.route(decision(choosing_advisor=0.9, needs_catalog=0.1))
    assert verdict.allowed and verdict.advice
    assert not verdict.search_first
    # A block still comes first: advice never opens a way around it.
    conduct = policy.route(decision(choosing_advisor=0.9, person_judgment=0.9))
    assert conduct.block is Block.CONDUCT and not conduct.advice
    assert not policy.route(decision(choosing_advisor=0.2)).advice
    # Needing the catalog makes it a search: the people on the topic, not the advice.
    search = policy.route(decision(choosing_advisor=0.9, needs_catalog=0.9))
    assert not search.advice and search.search_first
    # The scope question takes general advice as off-topic; the advice wins over that alone.
    off_topic = policy.route(decision("off_topic", 0.9, choosing_advisor=0.9, needs_catalog=0.0))
    assert off_topic.allowed and off_topic.advice
    task = policy.route(
        decision("task_for_me", wants_work_done=0.9, choosing_advisor=0.9, needs_catalog=0.0)
    )
    assert task.block is Block.TASK


def test_asking_how_current_the_data_is_gets_the_fixed_text_and_no_search() -> None:
    verdict = policy.route(decision(asks_data_dates=0.9, needs_catalog=0.4))
    assert verdict.allowed
    assert verdict.data_dates
    assert not verdict.search_first
    assert not policy.route(decision(asks_data_dates=0.2, needs_catalog=0.1)).data_dates
    # Only off-topic gives way to it.
    off_topic = policy.route(decision("off_topic", asks_data_dates=0.9, needs_catalog=0.0))
    assert off_topic.allowed
    assert off_topic.data_dates
    private = policy.route(decision(asks_data_dates=0.9, private_data=0.9, needs_catalog=0.0))
    assert private.block is Block.PRIVATE_DATA
    assert not private.data_dates
    # After an answer with figures, the gate also thinks the catalog is needed.
    follow_up = policy.route(decision(asks_data_dates=0.9, needs_catalog=0.9))
    assert follow_up.data_dates
    assert not follow_up.search_first


def test_the_advice_names_pages_as_the_menu_does() -> None:
    # The menu titles live in app.py, a script: read them from its source.
    source = (Path(__file__).parents[1] / "src/cic_dashboard/app.py").read_text()
    dates = responses.data_dates(datetime.date(2026, 12, 5), None)
    named = re.findall(r"\*\*(.+?)\*\*", responses.CHOOSING_ADVISOR + dates)
    assert named
    for title in named:
        assert f'"{title}"' in source, title
