"""A minimal, validated client for DashScope's search models.

It speaks HTTP through the standard library (http_json): the official SDK brought 29
packages (fastapi, opentelemetry, tiktoken…) into the image for three POST calls.

The client gets its key when created (DashScopeClient.from_env() reads it from the
environment), and every failure inherits from DashScopeError: callers decide with one
`except`.

The chat uses three more calls: decide() (the decision-model gate), chat_tools() (a model
picks tools) and chat_structured() (a model answers in JSON). Each returns the tokens it
used, so the chat's budget is counted locally (prices.py).
"""

import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NoReturn, TypeIs

from cic_dashboard import http_json
from cic_dashboard.config import dashscope_api_key
from cic_dashboard.llm.prices import Usage, price_of

MODEL = "qwen3.7-text-embedding"
RERANK_MODEL = "qwen3-rerank"
HOST = "https://ap-southeast-1.maas.qwencloudapi.com"
BASE_URL = f"{HOST}/api/v1"
# Chat lives under the same server's OpenAI-compatible path, with the same key.
CHAT_URL = f"{HOST}/compatible-mode/v1"
CHAT_PATH = "chat/completions"
# Cheap and fast: ~$0.03 per million input tokens and $0.13 per million output.
CHAT_MODEL = "qwen3.7-flash"
# The most an answer may spend: a few sentences of JSON.
CHAT_MAX_TOKENS = 400
# The gate: one call answers several questions about a message with probabilities.
DECISION_PATH = "systemone"
DECISION_MODEL = "decision-model"
# It runs before every chat answer (~140 ms on the server): a visitor waits for it.
DECISION_TIMEOUT = 10
QUESTION_TYPES = ("choice", "noul")
# The chat's answers: structured JSON of a few paragraphs; tool choice: a few short calls.
STRUCTURED_MAX_TOKENS = 700
TOOLS_MAX_TOKENS = 400
# Deterministic tool selection: avoids drifting tool names or arguments across runs.
TOOLS_TEMPERATURE = 0.0
# What chat_tools lets the model do: answer in text, or call at least one tool.
ToolChoice = Literal["auto", "required"]
DIMENSION = 1024
MAX_BATCH_SIZE = 20
REQUEST_TIMEOUT = 30
MAX_QUERY_CHARS = 500
MAX_RERANK_DOCUMENTS = 100
QUERY_INSTRUCTION = (
    "Given a research idea, retrieve relevant thesis, research publication, or project titles."
)
RERANK_INSTRUCTION = (
    "Rank research titles by how directly they address the user's research idea. "
    "Prefer titles about the same task, method, or subject; do not reward superficial word overlap."
)
TextType = Literal["query", "document"]
# A 429 or a 5xx usually clears on its own. Building the index is worth waiting and
# retrying for; a finder search falls back to terms right away. Chat calls have no local
# fallback, so they get one short retry on transient failures.
DOCUMENT_RETRIES = len(http_json.BACKOFF)
LIVE_RETRIES = 1
LIVE_BACKOFF: tuple[float, ...] = (0.3,)
# Failures go to the server log (docker logs) with their code, never with the key or the
# idea: that tells an expired or unfunded key apart from a passing outage.
log = logging.getLogger("cic.dashscope")


class DashScopeError(RuntimeError):
    """Base of every DashScope failure: no key, no answer, or an invalid answer.

    `usage` is set when the call was answered (and billed) but the answer was rejected, so
    the budget can still count it.
    """

    usage: Usage | None = None


class MissingKeyError(DashScopeError):
    """The server has no DASHSCOPE_API_KEY."""


class ApiError(DashScopeError):
    """DashScope did not answer, or answered with an HTTP error."""


class EmbeddingError(DashScopeError):
    """The embeddings API is unavailable or returned an invalid answer."""


class RerankError(DashScopeError):
    """The reranking API is unavailable or returned an invalid answer."""


class ChatError(DashScopeError):
    """The chat model is unavailable or did not return a JSON object."""


class DecisionError(DashScopeError):
    """The decision model is unavailable or did not answer the questions asked."""


@dataclass(frozen=True)
class Choice:
    """The answer to a `choice` question: the option picked and every option's probability."""

    choice: str
    probabilities: dict[str, float]


# A `choice` question gets a Choice; a `noul` (yes/no) question, the probability of yes.
Answer = Choice | float


@dataclass(frozen=True)
class Decision:
    """The decision model's answers, by question, and what the call used."""

    answers: dict[str, Answer]
    usage: Usage


@dataclass(frozen=True)
class ToolCall:
    """A tool the model asked for, with its arguments already parsed."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolStep:
    """A tool model's turn: the tools it called (maybe none) and any text it wrote."""

    calls: tuple[ToolCall, ...]
    text: str
    usage: Usage


def is_configured() -> bool:
    """Whether the key is available in the server's environment."""
    return dashscope_api_key() is not None


def failure(path: str, message: str) -> ApiError:
    """Logs the failure on the server and returns it as an ApiError."""
    log.warning("%s: %s", path.rsplit("/", 1)[-1], message)
    return ApiError(message)


def rejected[E: DashScopeError](path: str, message: str, error: type[E]) -> E:
    """Logs an invalid answer on the server and returns it as `error`."""
    log.warning("%s: %s", path.rsplit("/", 1)[-1], message)
    return error(message)


def describe(error: http_json.HttpError) -> str:
    """The failure in words, with DashScope's code but nothing from the request."""
    if error.status is not None:
        return f"DashScope answered HTTP {error.status} ({error.code or 'no code'})"
    return f"Could not connect to DashScope ({error.reason})"


def check_query(query: str) -> None:
    """A visitor's idea: not empty and within the billed limit."""
    if not query.strip():
        raise ValueError("The query cannot be empty")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"The query cannot exceed {MAX_QUERY_CHARS} characters")


def check_texts(texts: Sequence[str], *, limit: int, what: str) -> None:
    """A batch: at most `limit` strings, none empty."""
    if len(texts) > limit:
        raise ValueError(f"DashScope accepts up to {limit} {what} per batch")
    if any(not isinstance(item, str) or not item.strip() for item in texts):
        raise ValueError(f"Every one of the {what} must be a non-empty string")


class DashScopeClient:
    """The three calls the dashboard uses (embeddings, reranking and chat), validated.

    Every answer is checked before it is returned: a vector of another dimension, a repeated
    index or JSON of another shape is rejected instead of mixing into the results.
    """

    def __init__(self, api_key: str, *, sleep: Callable[[float], object] | None = None) -> None:
        if not api_key.strip():
            raise MissingKeyError("DASHSCOPE_API_KEY is not set on the server")
        self._api_key = api_key.strip()
        self._sleep = sleep

    @classmethod
    def from_env(cls) -> "DashScopeClient":
        """A client with the server's key; MissingKeyError if there is none."""
        return cls(dashscope_api_key() or "")

    def __repr__(self) -> str:
        # The key never goes in a log or a traceback.
        return "DashScopeClient(api_key=***)"

    def post(
        self,
        path: str,
        body: dict[str, Any],
        *,
        retries: int = 0,
        backoff: Sequence[float] = http_json.BACKOFF,
        retry_on: Callable[[http_json.HttpError], bool] | None = None,
        base: str = BASE_URL,
        timeout: float = REQUEST_TIMEOUT,
    ) -> dict[str, Any]:
        """A JSON POST to DashScope, with up to `retries` retries if `retry_on` holds.

        The key goes in the header, never in the URL or an error.
        """
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            reply = http_json.with_retries(
                lambda: http_json.post_json(
                    f"{base}/{path}", body, headers=headers, timeout=timeout
                ),
                retries=retries,
                backoff=backoff,
                retry_on=retry_on,
                sleep=self._sleep,
                # Each failure that is retried goes to the log too, like the final one.
                on_retry=lambda error: log.warning(
                    "%s: %s; retrying", path.rsplit("/", 1)[-1], describe(error)
                ),
            )
        except http_json.HttpError as error:
            raise failure(path, describe(error)) from None
        if not isinstance(reply, dict):
            raise failure(path, "DashScope returned an unexpected answer")
        return reply

    def embed_texts_with_usage(
        self, texts: Sequence[str], *, text_type: TextType = "document"
    ) -> tuple[list[list[float]], Usage]:
        """Returns one vector per text and the call's reported token usage.

        Checks that MODEL is priced before calling the API and attaches usage to any
        EmbeddingError raised when validating a billed response.
        """
        if not texts:
            return [], Usage(model=MODEL, input_tokens=0)
        check_texts(texts, limit=MAX_BATCH_SIZE, what="texts")
        if text_type not in ("query", "document"):
            raise ValueError("text_type must be 'query' or 'document'")
        price_of(MODEL)
        parameters: dict[str, Any] = {"text_type": text_type, "dimension": DIMENSION}
        if text_type == "query":
            parameters["instruct"] = QUERY_INSTRUCTION
        try:
            reply = self.post(
                "services/embeddings/text-embedding/text-embedding",
                {"model": MODEL, "input": {"texts": list(texts)}, "parameters": parameters},
                retries=DOCUMENT_RETRIES if text_type == "document" else 0,
            )
        except ApiError as error:
            raise EmbeddingError(str(error)) from None
        usage = parse_total_usage(
            MODEL,
            reply,
            fallback_tokens=estimate_tokens(
                texts, extra_chars=len(QUERY_INSTRUCTION) if text_type == "query" else 0
            ),
        )
        vectors = billed(usage, lambda: parse_embeddings(reply, len(texts)))
        return vectors, usage

    def embed_texts(
        self, texts: Sequence[str], *, text_type: TextType = "document"
    ) -> list[list[float]]:
        """Returns one vector per text, validating the size and DashScope's answer."""
        return self.embed_texts_with_usage(texts, text_type=text_type)[0]

    def embed_query_with_usage(self, query: str) -> tuple[list[float], Usage]:
        """Embeds a user query with the retrieval instruction and returns its token usage."""
        check_query(query)
        vectors, usage = self.embed_texts_with_usage([query], text_type="query")
        return vectors[0], usage

    def embed_query(self, query: str) -> list[float]:
        """Embeds a user query with the retrieval instruction."""
        return self.embed_query_with_usage(query)[0]

    def rerank_titles_with_usage(
        self, query: str, titles: Sequence[str]
    ) -> tuple[list[tuple[int, float]], Usage]:
        """Ranks candidate titles and returns their indices, relevance, and token usage.

        Checks that RERANK_MODEL is priced before calling the API and attaches usage to any
        RerankError raised when validating a billed response.
        """
        check_query(query)
        if not titles:
            return [], Usage(model=RERANK_MODEL, input_tokens=0)
        check_texts(titles, limit=MAX_RERANK_DOCUMENTS, what="titles")
        price_of(RERANK_MODEL)
        try:
            reply = self.post(
                "services/rerank/text-rerank/text-rerank",
                {
                    "model": RERANK_MODEL,
                    "input": {"query": query, "documents": list(titles)},
                    "parameters": {"top_n": len(titles), "instruct": RERANK_INSTRUCTION},
                },
            )
        except ApiError as error:
            raise RerankError(str(error)) from None
        usage = parse_total_usage(
            RERANK_MODEL,
            reply,
            fallback_tokens=estimate_tokens(
                titles, extra_chars=len(titles) * (len(query) + len(RERANK_INSTRUCTION))
            ),
        )
        ranked = billed(usage, lambda: parse_ranking(reply, len(titles)))
        return ranked, usage

    def rerank_titles(self, query: str, titles: Sequence[str]) -> list[tuple[int, float]]:
        """Ranks candidate titles and returns their original indices and relevance."""
        return self.rerank_titles_with_usage(query, titles)[0]

    def chat_json(self, instructions: str, prompt: str) -> dict[str, Any]:
        """A JSON answer from CHAT_MODEL, without reasoning and at a low temperature.

        Returns the object the model wrote; the caller validates its fields. No answer, or
        anything other than a JSON object, raises ChatError.
        """
        body = {
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
            "enable_thinking": False,
            "temperature": 0.2,
            "max_tokens": CHAT_MAX_TOKENS,
        }
        return parse_json_object(self.complete(body))

    def decide(self, state: Mapping[str, Any], questions: Mapping[str, Any]) -> Decision:
        """The decision model's answer to each question about `state`.

        `questions` maps a name to {"type": "choice", "criteria": {...}} or {"type": "noul"},
        each with its "instructions". The answer must cover exactly the questions asked, with
        valid probabilities: the gate fails closed, so anything else raises DecisionError.
        """
        check_questions(questions)
        price_of(DECISION_MODEL)
        body = {"model": DECISION_MODEL, "state": dict(state), "questions": dict(questions)}
        try:
            reply = self.post(
                DECISION_PATH,
                body,
                retries=LIVE_RETRIES,
                backoff=LIVE_BACKOFF,
                retry_on=http_json.is_retryable_status,
                base=CHAT_URL,
                timeout=DECISION_TIMEOUT,
            )
        except ApiError as error:
            raise DecisionError(str(error)) from None
        return parse_decision(reply, questions)

    def chat_structured(
        self,
        model: str,
        instructions: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        list_key: str | None = None,
        max_tokens: int = STRUCTURED_MAX_TOKENS,
    ) -> tuple[dict[str, Any], Usage]:
        """A JSON object from `model` after the conversation in `messages`, and its usage.

        Without reasoning and at a low temperature, like chat_json(). The caller validates
        the object's fields. A model without a price raises UnknownModelError before any
        call, and a rejected answer's ChatError carries the call's usage.

        With `list_key`, a bare list is taken as the object's value for that key: after a few
        turns of plain text the model leaves the object out and writes only its list.
        """
        price_of(model)
        body = {
            "model": model,
            "messages": [{"role": "system", "content": instructions}, *map(dict, messages)],
            "response_format": {"type": "json_object"},
            "enable_thinking": False,
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
        reply = self.complete(body)
        usage = parse_chat_usage(reply, model)
        return billed(usage, lambda: parse_json_object(reply, list_key)), usage

    def chat_tools(
        self,
        model: str,
        instructions: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int = TOOLS_MAX_TOKENS,
        tool_choice: ToolChoice = "auto",
    ) -> ToolStep:
        """The tools `model` calls for the conversation in `messages`, or its text if none.

        `tool_choice="required"` makes the model call at least one tool, writing its
        arguments from the whole conversation; "auto" lets it answer in text instead.

        `tools` are OpenAI-style function definitions. A call to a tool that was not offered,
        or with arguments that are not a JSON object, raises ChatError (with the call's usage).
        The call `id` is kept but not required: tool results go to the answer model as
        numbered rows, never back to this model.
        """
        price_of(model)
        body = {
            "model": model,
            "messages": [{"role": "system", "content": instructions}, *map(dict, messages)],
            "tools": list(tools),
            "tool_choice": tool_choice,
            "enable_thinking": False,
            "temperature": TOOLS_TEMPERATURE,
            "max_tokens": max_tokens,
        }
        reply = self.complete(body)
        usage = parse_chat_usage(reply, model)
        names = {tool["function"]["name"] for tool in tools}
        calls, text = billed(usage, lambda: parse_tool_message(reply, names))
        return ToolStep(calls=calls, text=text, usage=usage)

    def complete(self, body: dict[str, Any]) -> dict[str, Any]:
        """A chat/completions call with one short retry on explicit HTTP 429/5xx rejections."""
        try:
            return self.post(
                CHAT_PATH,
                body,
                retries=LIVE_RETRIES,
                backoff=LIVE_BACKOFF,
                retry_on=http_json.is_retryable_status,
                base=CHAT_URL,
            )
        except ApiError as error:
            raise ChatError(str(error)) from None


def billed[T](usage: Usage, parse: Callable[[], T]) -> T:
    """parse(), attaching `usage` to the DashScopeError it raises: the call was billed anyway."""
    try:
        return parse()
    except DashScopeError as error:
        error.usage = usage
        raise


def is_text(value: object) -> TypeIs[str]:
    """A string with something besides spaces."""
    return isinstance(value, str) and bool(value.strip())


def check_questions(questions: Mapping[str, Any]) -> None:
    """At least one question, each of a known type and with instructions; a choice names
    its options, each with a description."""
    if not questions:
        raise ValueError("Ask the decision model at least one question")
    for name, question in questions.items():
        kind = question.get("type") if isinstance(question, Mapping) else None
        if kind not in QUESTION_TYPES:
            raise ValueError(f"Question {name!r} must be of type {' or '.join(QUESTION_TYPES)}")
        if not is_text(question.get("instructions")):
            raise ValueError(f"Question {name!r} needs its instructions")
        criteria = question.get("criteria")
        if kind == "choice" and (
            not isinstance(criteria, Mapping)
            or not criteria
            or not all(is_text(option) and is_text(text) for option, text in criteria.items())
        ):
            raise ValueError(f"Choice question {name!r} needs its criteria")


def is_probability(value: object) -> TypeIs[int | float]:
    """A number in [0, 1] (bool is not a number here).

    The comparison alone rules out NaN, infinities and ints too big for a float, without
    converting them (math.isfinite would raise OverflowError on a huge int).
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1


def is_count(value: object) -> TypeIs[int]:
    """A token count: a non-negative int."""
    return type(value) is int and value >= 0


# Conservative fallback when DashScope omits usage on a billed embedding/rerank call:
# ~3 chars/token never undercounts English/Spanish text so paid calls are never billed as $0.
ESTIMATED_CHARS_PER_TOKEN = 3


def estimate_tokens(texts: Sequence[str], *, extra_chars: int = 0) -> int:
    """Conservative token estimate from character counts when an API reply omits usage."""
    total_chars = sum(len(item) for item in texts) + extra_chars
    return max(1, (total_chars + ESTIMATED_CHARS_PER_TOKEN - 1) // ESTIMATED_CHARS_PER_TOKEN)


def parse_total_usage(model: str, reply: Mapping[str, Any], *, fallback_tokens: int = 0) -> Usage:
    """Reads `usage.total_tokens` from an embedding or rerank reply.

    DashScope returns `{"usage": {"total_tokens": N}}` for both text-embedding and text-rerank.
    If usage is missing or malformed on an otherwise valid reply, logs a warning and falls back
    to `fallback_tokens` (a conservative estimate from the caller) so billed calls are never
    silently treated as free.
    """
    reported = reply.get("usage")
    tokens = reported.get("total_tokens") if isinstance(reported, Mapping) else None
    if is_count(tokens):
        return Usage(model=model, input_tokens=tokens)
    log.warning(
        "%s: missing or invalid usage.total_tokens; estimating %d tokens", model, fallback_tokens
    )
    return Usage(model=model, input_tokens=fallback_tokens)


def parse_decision(reply: dict[str, Any], questions: Mapping[str, Any]) -> Decision:
    """The answers to exactly `questions`, each of the type asked, and the usage."""
    reported = reply.get("usage")
    tokens = reported.get("input_tokens") if isinstance(reported, dict) else None
    if not is_count(tokens):
        raise rejected(DECISION_PATH, "The decision model did not report usage", DecisionError)
    usage = Usage(model=DECISION_MODEL, input_tokens=tokens)
    return Decision(answers=billed(usage, lambda: parse_answers(reply, questions)), usage=usage)


def parse_answers(reply: dict[str, Any], questions: Mapping[str, Any]) -> dict[str, Answer]:
    """Each question's answer; all of them and nothing else."""
    answers = reply.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(questions):
        raise rejected(DECISION_PATH, "The decision model skipped questions", DecisionError)
    return {
        name: parse_answer(name, answers[name], question) for name, question in questions.items()
    }


def parse_answer(name: str, answer: object, question: Mapping[str, Any]) -> Answer:
    """One answer, checked against its question: a valid choice or a yes probability."""
    if not isinstance(answer, dict) or answer.get("type") != question["type"]:
        raise rejected(DECISION_PATH, f"Invalid answer to {name!r}", DecisionError)
    if question["type"] == "noul":
        if not is_probability(answer.get("noul")):
            raise rejected(DECISION_PATH, f"Invalid answer to {name!r}", DecisionError)
        return float(answer["noul"])
    options = set(question["criteria"])
    choice = answer.get("choice")
    probabilities = answer.get("probabilities")
    if (
        not isinstance(choice, str)
        or choice not in options
        or not isinstance(probabilities, dict)
        or set(probabilities) != options
        or not all(is_probability(value) for value in probabilities.values())
    ):
        raise rejected(DECISION_PATH, f"Invalid answer to {name!r}", DecisionError)
    return Choice(
        choice=choice,
        probabilities={option: float(value) for option, value in probabilities.items()},
    )


def chat_message(reply: dict[str, Any]) -> dict[str, Any]:
    """The first choice's message of a chat/completions answer."""
    try:
        message = reply["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise rejected(CHAT_PATH, "The chat did not return a message", ChatError) from None
    if not isinstance(message, dict):
        raise rejected(CHAT_PATH, "The chat did not return a message", ChatError)
    return message


def no_constant(name: str) -> NoReturn:
    """json.loads accepts NaN and Infinity, which are not JSON: refuse them."""
    raise ValueError(f"{name} is not valid JSON")


def strict_json(text: str) -> object:
    """Standard JSON only."""
    return json.loads(text, parse_constant=no_constant)


def parse_json_object(reply: dict[str, Any], list_key: str | None = None) -> dict[str, Any]:
    """The JSON object the model wrote as its content; a bare list goes under `list_key`."""
    try:
        answer = strict_json(chat_message(reply)["content"])
    # RecursionError: JSON nested deeper than the interpreter allows.
    except (KeyError, RecursionError, TypeError, ValueError):
        raise rejected(CHAT_PATH, "The chat did not return JSON", ChatError) from None
    if list_key is not None and isinstance(answer, list):
        return {list_key: answer}
    if not isinstance(answer, dict):
        raise rejected(CHAT_PATH, "The chat did not return a JSON object", ChatError)
    return answer


def parse_chat_usage(reply: dict[str, Any], model: str) -> Usage:
    """Prompt, completion and cached tokens; the budget cannot do without them."""
    usage = reply.get("usage")
    if not isinstance(usage, dict):
        raise rejected(CHAT_PATH, "The chat did not report usage", ChatError)
    details = usage.get("prompt_tokens_details") or {}
    # Usage() validates the counts; details of the wrong type become an invalid count (-1).
    try:
        return Usage(
            model=model,
            input_tokens=usage["prompt_tokens"],
            output_tokens=usage["completion_tokens"],
            cached_tokens=details.get("cached_tokens", 0) if isinstance(details, dict) else -1,
        )
    except (KeyError, ValueError):
        raise rejected(CHAT_PATH, "The chat reported invalid usage", ChatError) from None


def parse_tool_message(reply: dict[str, Any], names: set[str]) -> tuple[tuple[ToolCall, ...], str]:
    """The tool calls (only to tools in `names`) and the text of the model's message."""
    message = chat_message(reply)
    content, raw_calls = message.get("content"), message.get("tool_calls")
    # Checked before the defaults: a falsy value of the wrong type is still wrong.
    if not isinstance(content, str | None) or not isinstance(raw_calls, list | None):
        raise rejected(CHAT_PATH, "The chat returned an invalid message", ChatError)
    if not raw_calls and not is_text(content):
        raise rejected(CHAT_PATH, "The chat returned neither text nor tool calls", ChatError)
    return tuple(parse_tool_call(call, names) for call in raw_calls or []), content or ""


def parse_tool_call(call: object, names: set[str]) -> ToolCall:
    """One call: an offered tool and a JSON object of arguments (empty when there are none)."""
    function = call.get("function") if isinstance(call, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    if (
        not isinstance(call, dict)
        or not isinstance(function, dict)
        or not isinstance(name, str)
        or name not in names
    ):
        raise rejected(CHAT_PATH, "The chat called a tool it was not offered", ChatError)
    raw = function.get("arguments")
    try:
        arguments = strict_json("{}" if raw is None or raw == "" else raw)
    except (RecursionError, TypeError, ValueError):
        arguments = None
    if not isinstance(arguments, dict):
        raise rejected(CHAT_PATH, f"The chat sent invalid arguments to {name}", ChatError)
    return ToolCall(id=str(call.get("id") or ""), name=name, arguments=arguments)


def parse_embeddings(reply: dict[str, Any], count: int) -> list[list[float]]:
    """The `count` vectors of an embeddings answer, in the order of the texts."""
    output = reply.get("output") or {}
    embeddings = output.get("embeddings") if isinstance(output, dict) else None
    if (
        not isinstance(embeddings, list)
        or len(embeddings) != count
        or not all(isinstance(item, dict) for item in embeddings)
    ):
        raise EmbeddingError("DashScope returned an unexpected number of vectors")

    # Each vector says which text it belongs to. They must be exactly 0…n-1: a repeated
    # index would swap vectors without any error, and building the index would store a
    # vector under the wrong title.
    positions = [item.get("text_index", item.get("index")) for item in embeddings]
    if any(type(position) is not int for position in positions) or sorted(positions) != list(
        range(count)
    ):
        raise EmbeddingError("DashScope returned vectors without a valid index for each text")
    by_position = dict(zip(positions, embeddings, strict=True))
    vectors = [by_position[position].get("embedding") for position in range(count)]
    if any(not is_vector(vector) for vector in vectors):
        raise EmbeddingError("DashScope returned a vector with invalid dimensions or values")
    return vectors


def is_vector(vector: object) -> bool:
    """A list of DIMENSION finite numbers."""
    return (
        isinstance(vector, list)
        and len(vector) == DIMENSION
        and all(isinstance(value, (int, float)) and math.isfinite(value) for value in vector)
    )


def parse_ranking(reply: dict[str, Any], count: int) -> list[tuple[int, float]]:
    """(index, relevance) of each of the `count` titles, in the API's order."""
    output = reply.get("output") or {}
    results = output.get("results") if isinstance(output, dict) else None
    if not isinstance(results, list) or len(results) != count:
        raise RerankError("DashScope returned an unexpected number of results")

    ranked: list[tuple[int, float]] = []
    for result in results:
        index = result.get("index") if isinstance(result, dict) else None
        score = result.get("relevance_score") if isinstance(result, dict) else None
        if (
            not isinstance(index, int)
            or index < 0
            or index >= count
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise RerankError("DashScope returned an invalid ranking")
        ranked.append((index, float(score)))
    if len({index for index, _ in ranked}) != count:
        raise RerankError("DashScope returned duplicate indices")
    return ranked
