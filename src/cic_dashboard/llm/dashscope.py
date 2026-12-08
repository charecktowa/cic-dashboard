"""Cliente mínimo y validado para los modelos de búsqueda de DashScope.

Habla HTTP con la biblioteca estándar (http_json): el SDK oficial traía 29 paquetes
(fastapi, opentelemetry, tiktoken…) a la imagen para tres llamadas POST.

La llave se le da al cliente al crearlo (DashScopeClient.from_env() la lee del entorno), y
todas las fallas heredan de DashScopeError: quien llama decide con un solo `except`.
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
# El chat vive en la ruta compatible con OpenAI del mismo servidor y con la misma llave.
CHAT_URL = f"{HOST}/compatible-mode/v1"
CHAT_PATH = "chat/completions"
# Barato y rápido: ~$0.03 por millón de tokens de entrada y $0.13 de salida.
CHAT_MODEL = "qwen3.7-flash"
# Lo que una respuesta puede gastar como máximo: unas pocas frases en JSON.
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
# Un 429 o un 5xx suelen pasar solos. Al construir el índice vale la pena esperar y
# reintentar; con un visitante no: mejor la búsqueda por términos ya.
DOCUMENT_RETRIES = len(http_json.BACKOFF)
# Las fallas quedan en el log del servidor (docker logs) con su código, nunca con la llave
# ni con la idea: así se distingue una llave vencida o sin saldo de una caída pasajera.
log = logging.getLogger("cic.dashscope")


class DashScopeError(RuntimeError):
    """Base de toda falla de DashScope: sin llave, sin respuesta o con una respuesta inválida."""


class MissingKeyError(DashScopeError):
    """El servidor no tiene DASHSCOPE_API_KEY."""


class ApiError(DashScopeError):
    """DashScope no respondió, o respondió con un error HTTP."""


class EmbeddingError(DashScopeError):
    """La API de embeddings no está disponible o devolvió una respuesta inválida."""


class RerankError(DashScopeError):
    """La API de reranking no está disponible o devolvió una respuesta inválida."""


class ChatError(DashScopeError):
    """El modelo de chat no está disponible o no devolvió un objeto JSON."""


def is_configured() -> bool:
    """Indica si la clave está disponible en el entorno del servidor."""
    return dashscope_api_key() is not None


def failure(path: str, message: str) -> ApiError:
    """Deja la falla en el log del servidor y la devuelve como ApiError."""
    log.warning("%s: %s", path.rsplit("/", 1)[-1], message)
    return ApiError(message)


def describe(error: http_json.HttpError) -> str:
    """La falla en palabras, con el código de DashScope pero nada de la petición."""
    if error.status is not None:
        return f"DashScope respondió con HTTP {error.status} ({error.code or 'sin código'})"
    return f"No se pudo conectar con DashScope ({error.reason})"


def check_query(query: str) -> None:
    """Una idea de visitante: no vacía y dentro del límite que se cobra."""
    if not query.strip():
        raise ValueError("La consulta no puede estar vacía")
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"La consulta no puede superar {MAX_QUERY_CHARS} caracteres")


def check_texts(texts: Sequence[str], *, limit: int, what: str) -> None:
    """Un lote: a lo más `limit` cadenas, ninguna vacía."""
    if len(texts) > limit:
        raise ValueError(f"DashScope admite hasta {limit} {what} por lote")
    if any(not isinstance(item, str) or not item.strip() for item in texts):
        raise ValueError(f"Todos los {what} deben ser cadenas no vacías")


class DashScopeClient:
    """Las tres llamadas que usa el tablero (embeddings, reranking y chat), validadas.

    Cada respuesta se revisa antes de devolverse: un vector de otra dimensión, un índice
    repetido o un JSON con otra forma se rechazan en vez de mezclarse con los resultados.
    """

    def __init__(self, api_key: str, *, sleep: Callable[[float], object] | None = None) -> None:
        if not api_key.strip():
            raise MissingKeyError("Falta configurar DASHSCOPE_API_KEY en el servidor")
        self._api_key = api_key.strip()
        self._sleep = sleep

    @classmethod
    def from_env(cls) -> "DashScopeClient":
        """Un cliente con la llave del servidor; MissingKeyError si no hay."""
        return cls(dashscope_api_key() or "")

    def __repr__(self) -> str:
        # La llave nunca en un log ni en una traza.
        return "DashScopeClient(api_key=***)"

    def post(
        self, path: str, body: dict[str, Any], *, retries: int = 0, base: str = BASE_URL
    ) -> dict[str, Any]:
        """Un POST JSON a DashScope, con hasta `retries` reintentos si la falla es pasajera.

        La llave va en la cabecera, nunca en la URL ni en un error.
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
                    "%s: %s; se reintenta", path.rsplit("/", 1)[-1], describe(error)
                ),
            )
        except http_json.HttpError as error:
            raise failure(path, describe(error)) from None
        if not isinstance(reply, dict):
            raise failure(path, "DashScope devolvió una respuesta inesperada")
        return reply

    def embed_texts(
        self, texts: Sequence[str], *, text_type: TextType = "document"
    ) -> list[list[float]]:
        """Devuelve un vector por texto, validando el tamaño y la respuesta de DashScope."""
        if not texts:
            return []
        check_texts(texts, limit=MAX_BATCH_SIZE, what="textos")
        if text_type not in ("query", "document"):
            raise ValueError("text_type debe ser 'query' o 'document'")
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
        """Vectoriza una consulta de usuario con la instrucción de recuperación."""
        check_query(query)
        return self.embed_texts([query], text_type="query")[0]

    def rerank_titles(self, query: str, titles: Sequence[str]) -> list[tuple[int, float]]:
        """Ordena títulos candidatos y devuelve sus índices originales y relevancia."""
        check_query(query)
        if not titles:
            return []
        check_texts(titles, limit=MAX_RERANK_DOCUMENTS, what="títulos")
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
        """Una respuesta en JSON de CHAT_MODEL, sin razonamiento y con temperatura baja.

        Devuelve el objeto que escribió el modelo; quien llama valida sus campos. Sin
        respuesta o con algo que no sea un objeto JSON, ChatError.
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
            failure(CHAT_PATH, "El chat no devolvió JSON")
            raise ChatError("El chat no devolvió JSON") from None
        if not isinstance(answer, dict):
            failure(CHAT_PATH, "El chat no devolvió un objeto JSON")
            raise ChatError("El chat no devolvió un objeto JSON")
        return answer


def parse_embeddings(reply: dict[str, Any], count: int) -> list[list[float]]:
    """Los `count` vectores de una respuesta de embeddings, en el orden de los textos."""
    output = reply.get("output") or {}
    embeddings = output.get("embeddings") if isinstance(output, dict) else None
    if (
        not isinstance(embeddings, list)
        or len(embeddings) != count
        or not all(isinstance(item, dict) for item in embeddings)
    ):
        raise EmbeddingError("DashScope devolvió una cantidad inesperada de vectores")

    # Cada vector dice a qué texto corresponde. Deben ser exactamente 0…n-1: un índice
    # repetido cruzaría los vectores sin ningún error, y al construir el índice guardaría un
    # vector bajo el título equivocado.
    positions = [item.get("text_index", item.get("index")) for item in embeddings]
    if any(type(position) is not int for position in positions) or sorted(positions) != list(
        range(count)
    ):
        raise EmbeddingError("DashScope devolvió vectores sin un índice válido para cada texto")
    by_position = dict(zip(positions, embeddings, strict=True))
    vectors = [by_position[position].get("embedding") for position in range(count)]
    if any(not is_vector(vector) for vector in vectors):
        raise EmbeddingError("DashScope devolvió un vector con dimensiones o valores inválidos")
    return vectors


def is_vector(vector: object) -> bool:
    """Una lista de DIMENSION números finitos."""
    return (
        isinstance(vector, list)
        and len(vector) == DIMENSION
        and all(isinstance(value, (int, float)) and math.isfinite(value) for value in vector)
    )


def parse_ranking(reply: dict[str, Any], count: int) -> list[tuple[int, float]]:
    """(índice, relevancia) de cada uno de los `count` títulos, en el orden de la API."""
    output = reply.get("output") or {}
    results = output.get("results") if isinstance(output, dict) else None
    if not isinstance(results, list) or len(results) != count:
        raise RerankError("DashScope devolvió una cantidad inesperada de resultados")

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
            raise RerankError("DashScope devolvió un ranking inválido")
        ranked.append((index, float(score)))
    if len({index for index, _ in ranked}) != count:
        raise RerankError("DashScope devolvió índices duplicados")
    return ranked
