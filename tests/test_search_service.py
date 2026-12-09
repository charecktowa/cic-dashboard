"""SearchService decides which search runs and why, without Streamlit or the network."""

import math
from contextlib import AbstractContextManager, nullcontext

import polars as pl
import pytest

from cic_dashboard import text
from cic_dashboard.llm.dashscope import DIMENSION, MODEL, EmbeddingError, RerankError
from cic_dashboard.search import corpus as corpus_module
from cic_dashboard.search import service as service_module
from cic_dashboard.search.billing import QuotaExceededError
from cic_dashboard.search.corpus import BM25_B, BM25_K1, Corpus, bm25_scores
from cic_dashboard.search.index import TitleIndex, prepare_index
from cic_dashboard.search.limits import LimitReason
from cic_dashboard.search.ranking import hybrid_rank_titles
from cic_dashboard.search.service import Fallback, Results, SearchService
from cic_dashboard.snapshot.store import load, snapshot_date

pytestmark = pytest.mark.usefixtures("tables")
IDEA = "deep learning para análisis de sentimiento"


def vector(*head: float) -> list[float]:
    """A vector of the model's width that starts with `head`."""
    return [*head] + [0.0] * (DIMENSION - len(head))


def fake_index() -> TitleIndex:
    """A small index built from the fake snapshot's people, dated like that snapshot."""
    people = load("people").filter(pl.col("lab").is_not_null()).head(3)["person"].to_list()
    titles = ["Deep learning para análisis de sentimiento", "Robots móviles", "Criptografía"]
    return prepare_index(
        pl.DataFrame(
            {
                "title_id": ["a", "b", "c"],
                "title": titles,
                "source": ["Tesis", "Artículo", "Proyecto"],
                "person": people,
                "lab": ["NLP", "Robótica", "Ciber"],
                "model": [MODEL] * 3,
                "dimension": [DIMENSION] * 3,
                "embedding": [vector(1.0), vector(0.0, 1.0), vector(0.6, 0.8)],
                "snapshot": [snapshot_date()] * 3,
            }
        )
    )


class FakeBackend:
    """A SemanticBackend that answers from memory and records what was asked."""

    def __init__(self, *, version: int | None = 1, index: TitleIndex | None = None) -> None:
        self.version = version
        self.index = index or fake_index()
        self.calls: list[str] = []
        self.busy_count = 0
        self.ranking_error: Exception | None = None
        self.ranked_with: list[TitleIndex] = []
        self.rerank_error: Exception | None = None

    def index_version(self) -> int | None:
        return self.version

    def title_index(self, version: int) -> TitleIndex:
        return self.index

    def variants(self, query: str, version: int, index: TitleIndex) -> dict[str, list[str]]:
        return {}

    def ranking(self, query: str, version: int, index: TitleIndex) -> pl.DataFrame:
        self.calls.append("ranking")
        self.ranked_with.append(index)
        if self.ranking_error:
            raise self.ranking_error
        return hybrid_rank_titles(index, query, vector(1.0))

    def rerank(self, query: str, titles: tuple[str, ...]) -> list[tuple[int, float]]:
        self.calls.append("rerank")
        if self.rerank_error:
            raise self.rerank_error
        return [(i, 1.0 - i / 10) for i in range(len(titles))]

    def busy(self) -> AbstractContextManager[object]:
        self.busy_count += 1
        return nullcontext()


@pytest.fixture(autouse=True)
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "llave-de-prueba")


def test_a_semantic_search_ranks_reranks_and_groups_once() -> None:
    backend = FakeBackend()
    results = SearchService(backend).run(IDEA)
    assert results.semantic
    assert results.reranked
    assert results.mode == "semántica"
    assert backend.calls == ["ranking", "rerank"]
    # The spinner, the slot and the billed action wrap the whole paid part, once.
    assert backend.busy_count == 1
    assert not results.people.is_empty()


def test_the_ranking_uses_the_index_that_was_checked() -> None:
    # If the backend were asked for the index again after the (slow, paid) embedding, a data
    # sync in between could hand the ranking a different index than the one used to group.
    backend = FakeBackend()
    SearchService(backend).run(IDEA)
    assert backend.ranked_with == [backend.index]
    assert backend.ranked_with[0] is backend.index


@pytest.mark.parametrize(
    ("version", "query", "fallback"),
    [(1, "x" * 501, Fallback.TOO_LONG), (None, IDEA, Fallback.NO_INDEX)],
)
def test_term_fallbacks_never_reach_the_paid_calls(
    version: int | None, query: str, fallback: Fallback
) -> None:
    backend = FakeBackend(version=version)
    results = SearchService(backend).run(query)
    assert results.fallback is fallback
    assert not results.semantic
    assert backend.calls == []
    assert backend.busy_count == 0


def test_no_key_means_term_search(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY")
    backend = FakeBackend()
    assert SearchService(backend).run(IDEA).fallback is Fallback.NO_KEY
    assert backend.calls == []


def test_an_index_from_another_snapshot_is_not_used() -> None:
    stale = fake_index()
    backend = FakeBackend(index=TitleIndex(**{**stale.__dict__, "snapshot": None}))
    assert SearchService(backend).run(IDEA).fallback is Fallback.STALE_INDEX
    assert backend.calls == []


@pytest.mark.parametrize(
    ("snapshot_generation", "index_generation", "usable"),
    [
        ("export-b", "export-a", False),  # two exports on the same day
        ("export-a", "export-a", True),
        ("export-a", None, True),  # an index from before the column: the date decides
        (None, "export-a", True),
    ],
)
def test_an_index_from_another_export_of_the_same_day_is_not_used(
    monkeypatch: pytest.MonkeyPatch,
    snapshot_generation: str | None,
    index_generation: str | None,
    usable: bool,
) -> None:
    monkeypatch.setattr(service_module, "snapshot_generation", lambda: snapshot_generation)
    index = TitleIndex(**{**fake_index().__dict__, "generation": index_generation})
    results = SearchService(FakeBackend(index=index)).run(IDEA)
    assert results.semantic is usable
    assert (results.fallback is Fallback.STALE_INDEX) is not usable


def test_a_reached_limit_says_which_one() -> None:
    backend = FakeBackend()
    backend.ranking_error = QuotaExceededError(LimitReason.HOUR)
    results = SearchService(backend).run(IDEA)
    assert (results.fallback, results.limit) == (Fallback.QUOTA, LimitReason.HOUR)
    assert results.mode == "por términos: tope (hora)"


def test_a_provider_failure_falls_back_to_terms() -> None:
    backend = FakeBackend()
    backend.ranking_error = EmbeddingError("HTTP 503")
    assert SearchService(backend).run(IDEA).fallback is Fallback.PROVIDER


def test_a_failed_rerank_keeps_the_hybrid_order() -> None:
    backend = FakeBackend()
    backend.rerank_error = RerankError("HTTP 503")
    results = SearchService(backend).run(IDEA)
    assert results.semantic
    assert not results.reranked
    assert results.mode == "semántica sin reranker"


def test_results_say_how_they_were_resolved() -> None:
    empty = pl.DataFrame()
    assert Results("q", [], empty, empty, fallback=Fallback.NO_INDEX).mode == (
        "por términos: sin índice"
    )


TITLES = [
    "Redes neuronales para análisis de sentimiento",
    "Análisis de sentimiento en redes sociales",
    "Robots móviles con redes neuronales",
    "Criptografía ligera",
    "",
]


def reference_bm25(query: str, titles: list[str]) -> list[float]:
    """BM25 as it was computed before the inverted index: a pass over every title."""
    documents = [text.terms(title) for title in titles]
    average = sum(map(len, documents)) / len(documents)
    scores = [0.0] * len(documents)
    for term in text.terms(query):
        frequency = sum(term in terms for terms in documents)
        if not frequency:
            continue
        idf = math.log1p((len(documents) - frequency + 0.5) / (frequency + 0.5))
        for i, terms in enumerate(documents):
            tf = terms.count(term)
            if tf:
                norm = tf + BM25_K1 * (1 - BM25_B + BM25_B * len(terms) / average)
                scores[i] += idf * tf * (BM25_K1 + 1) / norm
    return scores


def test_bm25_with_the_inverted_index_matches_the_full_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Without variants the two compute exactly the same formula.
    monkeypatch.setattr(corpus_module, "lexical_variants", lambda query, corpus: {})
    query = "redes neuronales y análisis de sentimiento"
    scores = bm25_scores(query, Corpus.of(TITLES))
    assert scores.tolist() == pytest.approx(reference_bm25(query, TITLES))
    assert Corpus.of(TITLES).postings["redes neuronales"].tolist() == [0, 2]
