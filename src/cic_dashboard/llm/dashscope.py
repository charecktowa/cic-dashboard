"""A minimal, validated client for DashScope's search models.

It speaks HTTP through the standard library (http_json): the official SDK brought 29
packages (fastapi, opentelemetry, tiktoken…) into the image for three POST calls.

The client gets its key when created (DashScopeClient.from_env() reads it from the
environment), and every failure inherits from DashScopeError: callers decide with one
`except`.
"""

import json
import logging
import math
from collections.abc import Callable, Sequence
from typing import Any, Literal

from cic_dashboard import http_json
from cic_dashboard.config import dashscope_api_key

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
# retrying for; a visitor is not: better the term search right away.
DOCUMENT_RETRIES = len(http_json.BACKOFF)
# Failures go to the server log (docker logs) with their code, never with the key or the
# idea: that tells an expired or unfunded key apart from a passing outage.
log = logging.getLogger("cic.dashscope")


class DashScopeError(RuntimeError):
    """Base of every DashScope failure: no key, no answer, or an invalid answer."""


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


def is_configured() -> bool:
    """Whether the key is available in the server's environment."""
    return dashscope_api_key() is not None


def failure(path: str, message: str) -> ApiError:
    """Logs the failure on the server and returns it as an ApiError."""
    log.warning("%s: %s", path.rsplit("/", 1)[-1], message)
    return ApiError(message)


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
        self, path: str, body: dict[str, Any], *, retries: int = 0, base: str = BASE_URL
    ) -> dict[str, Any]:
        """A JSON POST to DashScope, with up to `retries` retries if the failure is transient.

        The key goes in the header, never in the URL or an error.
        """
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            reply = http_json.with_retries(
                lambda: http_json.post_json(
                    f"{base}/{path}", body, headers=headers, timeout=REQUEST_TIMEOUT
                ),
                retries=retries,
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

    def embed_texts(
        self, texts: Sequence[str], *, text_type: TextType = "document"
    ) -> list[list[float]]:
        """Returns one vector per text, validating the size and DashScope's answer."""
        if not texts:
            return []
        check_texts(texts, limit=MAX_BATCH_SIZE, what="textos")
        if text_type not in ("query", "document"):
            raise ValueError("text_type must be 'query' or 'document'")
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
        return parse_embeddings(reply, len(texts))

    def embed_query(self, query: str) -> list[float]:
        """Embeds a user query with the retrieval instruction."""
        check_query(query)
        return self.embed_texts([query], text_type="query")[0]

    def rerank_titles(self, query: str, titles: Sequence[str]) -> list[tuple[int, float]]:
        """Ranks candidate titles and returns their original indices and relevance."""
        check_query(query)
        if not titles:
            return []
        check_texts(titles, limit=MAX_RERANK_DOCUMENTS, what="titles")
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
        return parse_ranking(reply, len(titles))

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
        try:
            reply = self.post(CHAT_PATH, body, base=CHAT_URL)
        except ApiError as error:
            raise ChatError(str(error)) from None
        try:
            answer = json.loads(reply["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError):
            failure(CHAT_PATH, "The chat did not return JSON")
            raise ChatError("The chat did not return JSON") from None
        if not isinstance(answer, dict):
            failure(CHAT_PATH, "The chat did not return a JSON object")
            raise ChatError("The chat did not return a JSON object")
        return answer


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
