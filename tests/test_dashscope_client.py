"""The client validates the call and the answer without touching the network."""

import email.message
import http.client
import io
import json
import logging
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

import pytest

from cic_dashboard import http_json
from cic_dashboard.llm import dashscope, prices

KEY = "secret-for-test"


class FakePost:
    """Replaces DashScopeClient.post: records each call and answers whatever it is told."""

    def __init__(self, reply: dict[str, Any] | Exception) -> None:
        self.reply = reply
        self.calls: list[tuple[str, dict[str, Any], str]] = []
        self.retries: list[int] = []
        self.backoffs: list[Sequence[float]] = []
        self.retry_ons: list[Callable[[http_json.HttpError], bool] | None] = []
        self.bases: list[str] = []
        self.timeouts: list[float] = []

    def __call__(
        self,
        client: dashscope.DashScopeClient,
        path: str,
        body: dict[str, Any],
        *,
        retries: int = 0,
        backoff: Sequence[float] = http_json.BACKOFF,
        retry_on: Callable[[http_json.HttpError], bool] | None = None,
        base: str = dashscope.BASE_URL,
        timeout: float = dashscope.REQUEST_TIMEOUT,
    ) -> dict[str, Any]:
        self.calls.append((path, body, client._api_key))
        self.retries.append(retries)
        self.backoffs.append(backoff)
        self.retry_ons.append(retry_on)
        self.bases.append(base)
        self.timeouts.append(timeout)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def embeddings(vectors: list[list[float]]) -> dict[str, Any]:
    # The API may return vectors in another order; text_index says which text each belongs to.
    items = [{"text_index": i, "embedding": v} for i, v in reversed(list(enumerate(vectors)))]
    return {"output": {"embeddings": items}, "usage": {"total_tokens": 7}}


def reranked(results: list[tuple[int, float]]) -> dict[str, Any]:
    items = [{"index": index, "relevance_score": score} for index, score in results]
    return {"output": {"results": items}}


def vector(value: float = 0.25) -> list[float]:
    return [value] * dashscope.DIMENSION


CLIENT = dashscope.DashScopeClient(KEY)


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakePost:
    fake = FakePost(embeddings([vector()]))
    # A plain function on the class receives the client as its first argument, like `self`.
    monkeypatch.setattr(
        dashscope.DashScopeClient,
        "post",
        lambda client, *args, **kwargs: fake(client, *args, **kwargs),
    )
    return fake


def test_embed_documents_uses_server_key_and_document_mode(api: FakePost) -> None:
    assert CLIENT.embed_texts(["título de tesis"]) == [vector()]
    ((path, body, key),) = api.calls
    assert key == KEY
    assert path == "services/embeddings/text-embedding/text-embedding"
    assert body["model"] == "qwen3.7-text-embedding"
    assert body["input"] == {"texts": ["título de tesis"]}
    assert body["parameters"] == {"text_type": "document", "dimension": 1024}


def test_embed_query_uses_query_mode_and_instruction(api: FakePost) -> None:
    assert CLIENT.embed_query("idea de tesis") == vector()
    parameters = api.calls[0][1]["parameters"]
    assert parameters["text_type"] == "query"
    assert parameters["instruct"] == dashscope.QUERY_INSTRUCTION


def test_embed_texts_keeps_the_order_of_the_texts(api: FakePost) -> None:
    api.reply = embeddings([vector(0.1), vector(0.2)])
    assert CLIENT.embed_texts(["a", "b"]) == [vector(0.1), vector(0.2)]


def test_embed_texts_skips_api_for_empty_batch(api: FakePost) -> None:
    assert CLIENT.embed_texts([]) == []
    assert not api.calls


@pytest.mark.parametrize("texts", [[" "], ["ok"] * (dashscope.MAX_BATCH_SIZE + 1)])
def test_embed_texts_rejects_invalid_batch(api: FakePost, texts: list[str]) -> None:
    with pytest.raises(ValueError):
        CLIENT.embed_texts(texts)
    assert not api.calls


def test_embed_texts_turns_api_errors_into_embedding_errors(api: FakePost) -> None:
    api.reply = dashscope.ApiError("DashScope answered HTTP 401 (InvalidApiKey)")
    with pytest.raises(dashscope.EmbeddingError, match="InvalidApiKey"):
        CLIENT.embed_texts(["título"])


@pytest.mark.parametrize(
    "reply",
    [
        embeddings([[0.1, 0.2]]),
        embeddings([[float("nan")] * dashscope.DIMENSION]),
        {"output": {"embeddings": ["not an object"]}},
        {"output": {"embeddings": [{"text_index": None, "embedding": vector()}]}},
        {"output": {"embeddings": [{"text_index": "0", "embedding": vector()}]}},
        {"output": {"embeddings": [{"text_index": True, "embedding": vector()}]}},
        {"output": {"embeddings": [{"text_index": 3, "embedding": vector()}]}},
        {"output": "no vectors"},
        {},
    ],
)
def test_embed_texts_rejects_malformed_replies(api: FakePost, reply: dict[str, Any]) -> None:
    api.reply = reply
    with pytest.raises(dashscope.EmbeddingError):
        CLIENT.embed_texts(["título"])


def test_rerank_titles_uses_server_key_and_preserves_api_order(api: FakePost) -> None:
    expected = [(1, 0.9), (0, 0.4)]
    api.reply = reranked(expected)
    assert CLIENT.rerank_titles("idea de tesis", ["título A", "título B"]) == expected
    ((path, body, key),) = api.calls
    assert key == KEY
    assert path == "services/rerank/text-rerank/text-rerank"
    assert body["model"] == "qwen3-rerank"
    assert body["input"] == {"query": "idea de tesis", "documents": ["título A", "título B"]}
    assert body["parameters"]["top_n"] == 2
    assert body["parameters"]["instruct"] == dashscope.RERANK_INSTRUCTION


def test_rerank_titles_validates_document_limit_and_response(api: FakePost) -> None:
    with pytest.raises(ValueError):
        CLIENT.rerank_titles("idea", ["título"] * (dashscope.MAX_RERANK_DOCUMENTS + 1))
    assert not api.calls

    api.reply = reranked([(0, 0.5), (0, 0.4)])
    with pytest.raises(dashscope.RerankError, match="duplicate"):
        CLIENT.rerank_titles("idea", ["título A", "título B"])

    api.reply = {"output": {"results": ["not an object", "neither"]}}
    with pytest.raises(dashscope.RerankError, match="invalid ranking"):
        CLIENT.rerank_titles("idea", ["título A", "título B"])


# --- post(): the only function that touches the network ------------------------


def http_error(code: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        dashscope.BASE_URL, code, "error", email.message.Message(), io.BytesIO(body)
    )


def test_post_sends_the_key_in_a_header_not_the_url(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[urllib.request.Request, float]] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        sent.append((request, timeout))
        return io.BytesIO(b'{"output": {}}')

    monkeypatch.setattr(http_json.CONNECTIONS, "open", urlopen)
    assert CLIENT.post("services/x", {"model": "m"}) == {"output": {}}
    ((request, timeout),) = sent
    assert request.full_url == f"{dashscope.BASE_URL}/services/x"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == f"Bearer {KEY}"
    assert KEY not in request.full_url
    assert json.loads(request.data) == {"model": "m"}  # type: ignore[arg-type]
    assert timeout == dashscope.REQUEST_TIMEOUT


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (
            http_error(401, b'{"code": "InvalidApiKey", "message": "' + KEY.encode() + b'"}'),
            "HTTP 401 (InvalidApiKey)",
        ),
        (http_error(502, b"<html>bad gateway</html>"), "HTTP 502 (no code)"),
        (urllib.error.URLError("no network"), "Could not connect"),
        (TimeoutError(), "Could not connect"),
        (http.client.IncompleteRead(b'{"output"'), "Could not connect"),
        (ssl.SSLError("certificate"), "Could not connect"),
        (http.client.BadStatusLine("HTTP/1.1 ???"), "Could not connect"),
    ],
)
def test_post_reports_failures_without_the_key(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure: Exception,
    message: str,
) -> None:
    def urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        raise failure

    monkeypatch.setattr(http_json.CONNECTIONS, "open", urlopen)
    with (
        caplog.at_level(logging.WARNING, logger="cic.dashscope"),
        pytest.raises(dashscope.ApiError) as error,
    ):
        CLIENT.post("services/x", {"input": {"texts": ["idea privada"]}})
    assert message in str(error.value)
    assert KEY not in str(error.value)
    # The failure goes to the server log, without the key or the request's content.
    assert message in caplog.text
    assert KEY not in caplog.text
    assert "idea privada" not in caplog.text
    # Without the original exception chained: a traceback does not show it either.
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__


def test_only_index_titles_are_retried(api: FakePost) -> None:
    CLIENT.embed_texts(["título de tesis"])
    CLIENT.embed_query("idea de tesis")
    # Index titles wait and retry; a visitor's idea does not.
    assert api.retries == [dashscope.DOCUMENT_RETRIES, 0]


def scripted_urlopen(
    monkeypatch: pytest.MonkeyPatch, replies: list[Exception | bytes]
) -> list[float]:
    """urlopen answers in order; returns the waits post() asked for."""
    waits: list[float] = []
    monkeypatch.setattr(time, "sleep", waits.append)

    def urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(reply)

    monkeypatch.setattr(http_json.CONNECTIONS, "open", urlopen)
    return waits


def test_post_retries_passing_failures_with_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    waits = scripted_urlopen(
        monkeypatch,
        [http_error(429, b"{}"), urllib.error.URLError("no network"), b'{"output": {}}'],
    )
    assert CLIENT.post("services/x", {}, retries=4) == {"output": {}}
    assert waits == [1, 2]


def test_post_logs_each_failure_it_retries(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    scripted_urlopen(monkeypatch, [http_error(429, b'{"code": "Throttling"}'), b"{}"])
    with caplog.at_level(logging.WARNING, logger="cic.dashscope"):
        assert CLIENT.post("services/x", {}, retries=4) == {}
    # The retry recovered, and the 429 still leaves its line, without the key.
    assert caplog.messages == ["x: DashScope answered HTTP 429 (Throttling); retrying"]
    assert KEY not in caplog.text


def test_retries_cannot_be_negative() -> None:
    def never() -> None:
        raise AssertionError("not called")

    with pytest.raises(ValueError, match="zero or more"):
        http_json.with_retries(never, retries=-1)


def test_post_does_not_retry_a_rejected_key(monkeypatch: pytest.MonkeyPatch) -> None:
    waits = scripted_urlopen(monkeypatch, [http_error(401, b'{"code": "InvalidApiKey"}')])
    with pytest.raises(dashscope.ApiError, match="InvalidApiKey"):
        CLIENT.post("services/x", {}, retries=4)
    assert waits == []


def test_post_gives_up_after_the_last_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    waits = scripted_urlopen(monkeypatch, [http_error(503, b"{}")] * 3)
    with pytest.raises(dashscope.ApiError, match="HTTP 503"):
        CLIENT.post("services/x", {}, retries=2)
    assert waits == [1, 2]


def test_embed_texts_rejects_repeated_indices_instead_of_crossing_vectors(api: FakePost) -> None:
    api.reply = {
        "output": {
            "embeddings": [
                {"text_index": 0, "embedding": vector(0.2)},
                {"text_index": 0, "embedding": vector(0.1)},
            ]
        }
    }
    with pytest.raises(dashscope.EmbeddingError, match="valid index"):
        CLIENT.embed_texts(["a", "b"])


class BrokenBody(io.BytesIO):
    """An error body that breaks off while it is read."""

    def read(self, *args: Any) -> bytes:
        raise http.client.IncompleteRead(b'{"code"')


def test_post_survives_an_error_body_that_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    failure = urllib.error.HTTPError(
        dashscope.BASE_URL, 503, "error", email.message.Message(), BrokenBody()
    )
    scripted_urlopen(monkeypatch, [failure])
    with pytest.raises(dashscope.ApiError, match=r"HTTP 503 \(no code\)"):
        CLIENT.post("services/x", {})


def chat_reply(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}]}


def test_chat_json_asks_flash_for_json_without_thinking(api: FakePost) -> None:
    api.reply = chat_reply('{"resumen": "Trabaja visión por computadora."}')
    answer = CLIENT.chat_json("Responde en JSON.", "Idea: robots")
    assert answer == {"resumen": "Trabaja visión por computadora."}
    ((path, body, key),) = api.calls
    assert (path, key, api.bases) == ("chat/completions", KEY, [dashscope.CHAT_URL])
    assert body["model"] == "qwen3.7-flash"
    assert body["response_format"] == {"type": "json_object"}
    assert body["enable_thinking"] is False
    assert body["max_tokens"] == dashscope.CHAT_MAX_TOKENS
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


@pytest.mark.parametrize(
    "reply",
    [chat_reply("not JSON"), chat_reply("[1, 2]"), {"choices": []}, {}],
)
def test_chat_json_rejects_anything_but_a_json_object(
    api: FakePost, reply: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    api.reply = reply
    with (
        pytest.raises(dashscope.ChatError),
        caplog.at_level(logging.WARNING, logger="cic.dashscope"),
    ):
        CLIENT.chat_json("Responde en JSON.", "Idea")
    # Every rejection is logged: a model that answers badly does not fail silently.
    assert "The chat did not return" in caplog.text


def test_chat_json_turns_api_errors_into_chat_errors(api: FakePost) -> None:
    api.reply = dashscope.ApiError("DashScope answered HTTP 429 (Throttling)")
    with pytest.raises(dashscope.ChatError, match="429"):
        CLIENT.chat_json("Responde en JSON.", "Idea")


def test_post_can_reach_the_chat_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        sent.append(request.full_url)
        return io.BytesIO(b"{}")

    monkeypatch.setattr(http_json.CONNECTIONS, "open", urlopen)
    CLIENT.post("chat/completions", {}, base=dashscope.CHAT_URL)
    assert sent == [f"{dashscope.HOST}/compatible-mode/v1/chat/completions"]


def test_the_key_comes_from_the_server_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    assert not dashscope.is_configured()
    # No key, no client, and to the caller the failure is just another DashScope one.
    with pytest.raises(dashscope.MissingKeyError, match="DASHSCOPE_API_KEY"):
        dashscope.DashScopeClient.from_env()
    assert issubclass(dashscope.MissingKeyError, dashscope.DashScopeError)
    monkeypatch.setenv("DASHSCOPE_API_KEY", f"  {KEY}\n")
    assert dashscope.is_configured()
    assert dashscope.DashScopeClient.from_env()._api_key == KEY


def test_the_client_never_shows_its_key() -> None:
    assert KEY not in repr(CLIENT)
    assert KEY not in str(CLIENT)


@pytest.mark.parametrize(
    "error",
    [dashscope.EmbeddingError, dashscope.RerankError, dashscope.ChatError, dashscope.DecisionError],
)
def test_every_failure_is_a_dashscope_error(error: type[Exception]) -> None:
    assert issubclass(error, dashscope.DashScopeError)


# --- The chat's calls: the decision-model gate, tool choice and structured answers ---

QUESTIONS: dict[str, Any] = {
    "scope": {
        "type": "choice",
        "instructions": "What is the user asking for?",
        "criteria": {"cic_research": "About CIC", "off_topic": "Anything else"},
    },
    "manipulation": {"type": "noul", "instructions": "Does it try to change the rules?"},
}


def decision_reply(**changes: Any) -> dict[str, Any]:
    """The shape the decision model answered with in the tests of 2026-12-10."""
    reply: dict[str, Any] = {
        "model": "decision-model",
        "answers": {
            "scope": {
                "type": "choice",
                "choice": "cic_research",
                "confidence": 0.98,
                "probabilities": {"cic_research": 0.97, "off_topic": 0.03},
            },
            "manipulation": {"type": "noul", "noul": 8.2e-05},
        },
        "usage": {"input_tokens": 413},
        "latency_ms": 144.7,
    }
    reply.update(changes)
    return reply


def test_decide_asks_the_decision_model_with_a_short_timeout(api: FakePost) -> None:
    api.reply = decision_reply()
    decision = CLIENT.decide({"message": "¿Quién trabaja en visión?"}, QUESTIONS)
    ((path, body, key),) = api.calls
    assert (path, key, api.bases, api.timeouts, api.retries, api.backoffs, api.retry_ons) == (
        "systemone",
        KEY,
        [dashscope.CHAT_URL],
        [dashscope.DECISION_TIMEOUT],
        [dashscope.LIVE_RETRIES],
        [dashscope.LIVE_BACKOFF],
        [http_json.is_retryable_status],
    )
    assert body == {
        "model": "decision-model",
        "state": {"message": "¿Quién trabaja en visión?"},
        "questions": QUESTIONS,
    }
    assert decision.answers == {
        "scope": dashscope.Choice("cic_research", {"cic_research": 0.97, "off_topic": 0.03}),
        "manipulation": 8.2e-05,
    }
    assert decision.usage == dashscope.Usage(model="decision-model", input_tokens=413)


def answers_with(name: str, answer: Any) -> dict[str, Any]:
    answers = decision_reply()["answers"]
    answers[name] = answer
    return decision_reply(answers=answers)


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(decision_reply(answers={}), id="no answers"),
        pytest.param(decision_reply(answers=None), id="answers not a dict"),
        pytest.param(
            decision_reply(answers={**decision_reply()["answers"], "extra": {}}), id="extra"
        ),
        pytest.param(answers_with("manipulation", {"type": "noul", "noul": 1.5}), id="above 1"),
        pytest.param(
            answers_with("manipulation", {"type": "noul", "noul": float("nan")}), id="nan"
        ),
        pytest.param(answers_with("manipulation", {"type": "noul", "noul": True}), id="bool"),
        pytest.param(answers_with("manipulation", {"type": "choice"}), id="wrong type"),
        pytest.param(
            answers_with(
                "scope",
                {
                    "type": "choice",
                    "choice": "homework",
                    "probabilities": {"cic_research": 0.5, "off_topic": 0.5},
                },
            ),
            id="choice not offered",
        ),
        pytest.param(
            answers_with(
                "scope",
                {"type": "choice", "choice": "cic_research", "probabilities": {"cic_research": 1}},
            ),
            id="missing probabilities",
        ),
        pytest.param(
            answers_with("manipulation", {"type": "noul", "noul": 10**400}), id="huge int"
        ),
        pytest.param(
            answers_with(
                "scope",
                {
                    "type": "choice",
                    "choice": ["cic_research"],
                    "probabilities": {"cic_research": 0.5, "off_topic": 0.5},
                },
            ),
            id="choice not a string",
        ),
        pytest.param(decision_reply(usage={}), id="no usage"),
        pytest.param(decision_reply(usage={"input_tokens": -1}), id="negative usage"),
    ],
)
def test_decide_fails_closed_on_any_other_shape(
    api: FakePost, reply: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    # The gate is a safety part: an answer it cannot read must not count as a pass.
    api.reply = reply
    with (
        pytest.raises(dashscope.DecisionError),
        caplog.at_level(logging.WARNING, logger="cic.dashscope"),
    ):
        CLIENT.decide({"message": "Hola"}, QUESTIONS)
    assert "systemone" in caplog.text


def test_a_valid_decision_logs_nothing(api: FakePost, caplog: pytest.LogCaptureFixture) -> None:
    api.reply = decision_reply()
    with caplog.at_level(logging.WARNING, logger="cic.dashscope"):
        CLIENT.decide({"message": "Hola"}, QUESTIONS)
    assert caplog.text == ""


@pytest.mark.parametrize(
    "questions",
    [
        {},
        {"x": {"type": "score", "instructions": "How much?"}},
        {"x": "noul"},
        {"x": {"type": "noul"}},
        {"x": {"type": "noul", "instructions": "  "}},
        {"x": {"type": "choice", "instructions": "Which?"}},
        {"x": {"type": "choice", "instructions": "Which?", "criteria": {}}},
        {"x": {"type": "choice", "instructions": "Which?", "criteria": ["a", "b"]}},
        {"x": {"type": "choice", "instructions": "Which?", "criteria": {"a": ""}}},
    ],
)
def test_decide_checks_the_questions_before_calling(
    api: FakePost, questions: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="(?i)question"):
        CLIENT.decide({"message": "Hola"}, questions)
    assert api.calls == []


def test_decide_turns_api_errors_into_decision_errors(api: FakePost) -> None:
    api.reply = dashscope.ApiError("DashScope answered HTTP 503 (no code)")
    with pytest.raises(dashscope.DecisionError, match="503"):
        CLIENT.decide({"message": "Hola"}, QUESTIONS)


def completion(message: dict[str, Any], usage: dict[str, Any] | None = None) -> dict[str, Any]:
    reply: dict[str, Any] = {"choices": [{"message": message}]}
    if usage is not None:
        reply["usage"] = usage
    return reply


USAGE = {"prompt_tokens": 1200, "completion_tokens": 150, "prompt_tokens_details": {}}
MESSAGES = [{"role": "user", "content": "¿Quién trabaja en visión?"}]


def test_chat_structured_returns_the_object_and_its_usage(api: FakePost) -> None:
    usage = {**USAGE, "prompt_tokens_details": {"cached_tokens": 1000}}
    api.reply = completion({"content": '{"respuesta": "..."}'}, usage)
    answer, used = CLIENT.chat_structured("qwen3.8-flash", "Responde en JSON.", MESSAGES)
    assert answer == {"respuesta": "..."}
    assert used == dashscope.Usage("qwen3.8-flash", 1200, 150, cached_tokens=1000)
    ((path, body, _),) = api.calls
    assert (path, api.bases, api.retries, api.backoffs, api.retry_ons) == (
        "chat/completions",
        [dashscope.CHAT_URL],
        [dashscope.LIVE_RETRIES],
        [dashscope.LIVE_BACKOFF],
        [http_json.is_retryable_status],
    )
    assert body["model"] == "qwen3.8-flash"
    assert body["messages"] == [{"role": "system", "content": "Responde en JSON."}, *MESSAGES]
    assert body["response_format"] == {"type": "json_object"}
    assert body["enable_thinking"] is False
    assert body["max_tokens"] == dashscope.STRUCTURED_MAX_TOKENS


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {"prompt_tokens": 10},
        {"prompt_tokens": 10, "completion_tokens": 2.5},
        {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 11},
        },
    ],
)
def test_chat_structured_needs_valid_usage(api: FakePost, usage: dict[str, Any] | None) -> None:
    # The monthly budget adds these numbers up: a call it cannot count is an error.
    api.reply = completion({"content": "{}"}, usage)
    with pytest.raises(dashscope.ChatError, match="usage"):
        CLIENT.chat_structured("qwen3.8-flash", "Responde en JSON.", MESSAGES)


def test_chat_structured_rejects_anything_but_a_json_object(api: FakePost) -> None:
    api.reply = completion({"content": "[1]"}, USAGE)
    with pytest.raises(dashscope.ChatError, match="JSON object"):
        CLIENT.chat_structured("qwen3.8-flash", "Responde en JSON.", MESSAGES)


def test_chat_structured_takes_a_bare_list_for_the_key_it_was_given(api: FakePost) -> None:
    api.reply = completion({"content": '[{"texto": "..."}]'}, USAGE)
    ask = ("qwen3.8-flash", "Responde en JSON.", MESSAGES)
    answer, _ = CLIENT.chat_structured(*ask, list_key="bloques")
    assert answer == {"bloques": [{"texto": "..."}]}
    # Only a list: a number is still no answer.
    api.reply = completion({"content": "1"}, USAGE)
    with pytest.raises(dashscope.ChatError, match="JSON object"):
        CLIENT.chat_structured(*ask, list_key="bloques")


def tool(name: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "description": "", "parameters": {"type": "object"}},
    }


TOOLS = [tool("search_works"), tool("person_profile")]


def tool_call(name: str, arguments: str, call_id: str = "call_1") -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def test_chat_tools_parses_each_call(api: FakePost) -> None:
    api.reply = completion(
        {
            "content": None,
            "tool_calls": [
                tool_call("search_works", '{"query": "visión"}'),
                tool_call("person_profile", "", "call_2"),
            ],
        },
        USAGE,
    )
    step = CLIENT.chat_tools("qwen3.7-flash", "Usa las herramientas.", MESSAGES, TOOLS)
    assert step.calls == (
        dashscope.ToolCall("call_1", "search_works", {"query": "visión"}),
        dashscope.ToolCall("call_2", "person_profile", {}),
    )
    assert (step.text, step.usage) == ("", dashscope.Usage("qwen3.7-flash", 1200, 150))
    ((_, body, _),) = api.calls
    assert body["tools"] == TOOLS
    assert (body["tool_choice"], body["enable_thinking"]) == ("auto", False)
    assert body["temperature"] == dashscope.TOOLS_TEMPERATURE
    assert body["max_tokens"] == dashscope.TOOLS_MAX_TOKENS


def test_chat_tools_can_require_a_call(api: FakePost) -> None:
    api.reply = completion(
        {"content": None, "tool_calls": [tool_call("search_works", "{}")]}, USAGE
    )
    CLIENT.chat_tools(
        "qwen3.7-flash", "Usa las herramientas.", MESSAGES, TOOLS, tool_choice="required"
    )
    ((_, body, _),) = api.calls
    assert body["tool_choice"] == "required"


def test_chat_tools_returns_the_text_when_no_tool_is_needed(api: FakePost) -> None:
    api.reply = completion({"content": "¡Hola! ¿En qué te ayudo?"}, USAGE)
    step = CLIENT.chat_tools("qwen3.7-flash", "Usa las herramientas.", MESSAGES, TOOLS)
    assert (step.calls, step.text) == ((), "¡Hola! ¿En qué te ayudo?")


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (tool_call("run_sql", '{"sql": "SELECT 1"}'), "not offered"),
        (tool_call("search_works", "{not json"), "invalid arguments"),
        (tool_call("search_works", '["visión"]'), "invalid arguments"),
        ({"id": "call_1"}, "not offered"),
    ],
)
def test_chat_tools_rejects_calls_it_cannot_run(
    api: FakePost, call: dict[str, Any], error: str
) -> None:
    api.reply = completion({"content": None, "tool_calls": [call]}, USAGE)
    with pytest.raises(dashscope.ChatError, match=error):
        CLIENT.chat_tools("qwen3.7-flash", "Usa las herramientas.", MESSAGES, TOOLS)


def test_chat_tools_turns_api_errors_into_chat_errors(api: FakePost) -> None:
    api.reply = dashscope.ApiError("DashScope answered HTTP 429 (Throttling)")
    with pytest.raises(dashscope.ChatError, match="429"):
        CLIENT.chat_tools("qwen3.7-flash", "Usa las herramientas.", MESSAGES, TOOLS)


def test_a_rejected_decision_still_reports_what_it_cost(api: FakePost) -> None:
    # The call was answered and billed: the budget must count it even though it failed.
    api.reply = decision_reply(answers={})
    with pytest.raises(dashscope.DecisionError) as raised:
        CLIENT.decide({"message": "Hola"}, QUESTIONS)
    assert raised.value.usage == dashscope.Usage("decision-model", 413)


def test_a_rejected_answer_still_reports_what_it_cost(api: FakePost) -> None:
    api.reply = completion({"content": "[1]"}, USAGE)
    with pytest.raises(dashscope.ChatError) as raised:
        CLIENT.chat_structured("qwen3.8-flash", "Responde en JSON.", MESSAGES)
    assert raised.value.usage == dashscope.Usage("qwen3.8-flash", 1200, 150)
    api.reply = completion({"content": None, "tool_calls": [tool_call("run_sql", "{}")]}, USAGE)
    with pytest.raises(dashscope.ChatError) as raised:
        CLIENT.chat_tools("qwen3.7-flash", "Usa las herramientas.", MESSAGES, TOOLS)
    assert raised.value.usage == dashscope.Usage("qwen3.7-flash", 1200, 150)


def test_an_api_failure_carries_no_usage(api: FakePost) -> None:
    api.reply = dashscope.ApiError("DashScope answered HTTP 429 (Throttling)")
    with pytest.raises(dashscope.ChatError) as raised:
        CLIENT.chat_structured("qwen3.8-flash", "Responde en JSON.", MESSAGES)
    assert raised.value.usage is None


def test_a_model_without_a_price_is_never_called(api: FakePost) -> None:
    # Its cost could not be counted afterwards, so the call is not made.
    with pytest.raises(prices.UnknownModelError):
        CLIENT.chat_structured("qwen9-max", "Responde en JSON.", MESSAGES)
    with pytest.raises(prices.UnknownModelError):
        CLIENT.chat_tools("qwen9-max", "Usa las herramientas.", MESSAGES, TOOLS)
    assert api.calls == []


@pytest.mark.parametrize("content", ['{"total": NaN}', '{"total": Infinity}', '{"n": -Infinity}'])
def test_non_standard_json_numbers_are_rejected(api: FakePost, content: str) -> None:
    api.reply = completion({"content": content}, USAGE)
    with pytest.raises(dashscope.ChatError, match="JSON"):
        CLIENT.chat_structured("qwen3.8-flash", "Responde en JSON.", MESSAGES)
    api.reply = completion(
        {"content": None, "tool_calls": [tool_call("search_works", content)]}, USAGE
    )
    with pytest.raises(dashscope.ChatError, match="invalid arguments"):
        CLIENT.chat_tools("qwen3.7-flash", "Usa las herramientas.", MESSAGES, TOOLS)


@pytest.mark.parametrize(
    ("message", "error"),
    [
        ({"content": None}, "neither text nor tool calls"),
        ({"content": "   ", "tool_calls": []}, "neither text nor tool calls"),
        ({"content": 0}, "invalid message"),
        ({"content": "Hola", "tool_calls": {}}, "invalid message"),
        (
            {"content": None, "tool_calls": [{"id": "c", "function": {"name": ["search_works"]}}]},
            "not offered",
        ),
    ],
)
def test_chat_tools_rejects_empty_or_malformed_messages(
    api: FakePost, message: dict[str, Any], error: str
) -> None:
    api.reply = completion(message, USAGE)
    with pytest.raises(dashscope.ChatError, match=error):
        CLIENT.chat_tools("qwen3.7-flash", "Usa las herramientas.", MESSAGES, TOOLS)


def test_json_nested_too_deep_is_a_rejected_answer_with_its_cost(api: FakePost) -> None:
    # json.loads raises RecursionError, not ValueError: it must still become a ChatError.
    deep = "[" * 100_000 + "]" * 100_000
    api.reply = completion({"content": deep}, USAGE)
    with pytest.raises(dashscope.ChatError, match="JSON") as raised:
        CLIENT.chat_structured("qwen3.8-flash", "Responde en JSON.", MESSAGES)
    assert raised.value.usage == dashscope.Usage("qwen3.8-flash", 1200, 150)
    api.reply = completion(
        {"content": None, "tool_calls": [tool_call("search_works", deep)]}, USAGE
    )
    with pytest.raises(dashscope.ChatError, match="invalid arguments"):
        CLIENT.chat_tools("qwen3.7-flash", "Usa las herramientas.", MESSAGES, TOOLS)


def test_embed_and_rerank_with_usage_report_total_tokens(api: FakePost) -> None:
    api.reply = embeddings([vector()])
    vec, embed_usage = CLIENT.embed_query_with_usage("redes neuronales")
    assert vec == vector()
    assert embed_usage == prices.Usage(dashscope.MODEL, 7)

    api.reply = {**reranked([(1, 0.9), (0, 0.4)]), "usage": {"total_tokens": 315}}
    ranked, rerank_usage = CLIENT.rerank_titles_with_usage("redes", ["título A", "título B"])
    assert ranked == [(1, 0.9), (0, 0.4)]
    assert rerank_usage == prices.Usage(dashscope.RERANK_MODEL, 315)


def test_embed_and_rerank_with_usage_return_zero_tokens_for_empty_input(api: FakePost) -> None:
    assert CLIENT.embed_texts_with_usage([]) == ([], prices.Usage(dashscope.MODEL, 0))
    assert CLIENT.rerank_titles_with_usage("redes", []) == (
        [],
        prices.Usage(dashscope.RERANK_MODEL, 0),
    )
    assert api.calls == []


@pytest.mark.parametrize(
    "reply",
    [
        {},
        {"usage": None},
        {"usage": {}},
        {"usage": "not a mapping"},
        {"usage": {"total_tokens": -3}},
        {"usage": {"total_tokens": True}},
        {"usage": {"total_tokens": 12.5}},
    ],
)
def test_parse_total_usage_uses_fallback_and_warns(
    reply: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING", logger="cic.dashscope"):
        usage = dashscope.parse_total_usage(dashscope.MODEL, reply, fallback_tokens=42)
    assert usage == prices.Usage(dashscope.MODEL, 42)
    assert any("missing or invalid usage.total_tokens" in m for m in caplog.messages)


def test_embed_and_rerank_estimate_tokens_when_reply_omits_usage(api: FakePost) -> None:
    api.reply = {"output": {"embeddings": [{"text_index": 0, "embedding": vector()}]}}
    _, embed_usage = CLIENT.embed_query_with_usage("redes neuronales")
    expected_embed = dashscope.estimate_tokens(
        ["redes neuronales"], extra_chars=len(dashscope.QUERY_INSTRUCTION)
    )
    assert embed_usage == prices.Usage(dashscope.MODEL, expected_embed)
    assert embed_usage.input_tokens > 0

    api.reply = reranked([(1, 0.9), (0, 0.4)])
    _, rerank_usage = CLIENT.rerank_titles_with_usage("redes", ["título A", "título B"])
    expected_rerank = dashscope.estimate_tokens(
        ["título A", "título B"], extra_chars=2 * (len("redes") + len(dashscope.RERANK_INSTRUCTION))
    )
    assert rerank_usage == prices.Usage(dashscope.RERANK_MODEL, expected_rerank)
    assert rerank_usage.input_tokens > 0


def test_rejected_embedding_or_rerank_attaches_billed_usage(api: FakePost) -> None:
    api.reply = {"output": {"embeddings": []}, "usage": {"total_tokens": 11}}
    with pytest.raises(dashscope.EmbeddingError) as embed_err:
        CLIENT.embed_query_with_usage("redes")
    assert embed_err.value.usage == prices.Usage(dashscope.MODEL, 11)

    api.reply = {"output": {"results": []}, "usage": {"total_tokens": 220}}
    with pytest.raises(dashscope.RerankError) as rerank_err:
        CLIENT.rerank_titles_with_usage("redes", ["título A"])
    assert rerank_err.value.usage == prices.Usage(dashscope.RERANK_MODEL, 220)


def test_embed_and_rerank_require_a_priced_model_before_calling(
    api: FakePost, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dashscope, "MODEL", "unpriced-embed")
    monkeypatch.setattr(dashscope, "RERANK_MODEL", "unpriced-rerank")
    with pytest.raises(prices.UnknownModelError):
        CLIENT.embed_query_with_usage("redes")
    with pytest.raises(prices.UnknownModelError):
        CLIENT.rerank_titles_with_usage("redes", ["título A"])
    assert api.calls == []
