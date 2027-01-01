"""The finder's search, shared by the pages that run it (Encuentra tu lab and the chat).

The caches, the search slots and the limiter live here, not in a page script: a page cannot
be imported, and two copies would split the limits. Every search either page runs counts
against the same per-visitor and global limits, and a repeated idea is paid for once.
"""

import threading
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

import polars as pl
import streamlit as st

from cic_dashboard.llm import prices
from cic_dashboard.llm.dashscope import MAX_RERANK_DOCUMENTS, DashScopeClient, DashScopeError
from cic_dashboard.search import billing, corpus, index, ranking
from cic_dashboard.search.billing import billed_action
from cic_dashboard.search.index import TitleIndex
from cic_dashboard.search.limits import SEARCHES_AT_ONCE, SearchLimiter, client_key
from cic_dashboard.search.recommend import EVIDENCE_LIMIT
from cic_dashboard.search.service import Results, SearchService
from cic_dashboard.snapshot.store import table_path
from cic_dashboard.snapshot.titles import tidy_titles


@st.cache_resource
def search_slots() -> threading.BoundedSemaphore:
    """How many semantic searches run at once; the rest wait their turn.

    Every semantic search takes one, from the finder or from the chat's search tools: it
    protects memory and CPU. The language-model calls themselves (the chat's models, the
    finder's helpers) take none; the chat has its own slots for whole turns.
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
    """Avoids repeating the external call when Streamlit reruns the page.

    Reports token usage to the active usage collector only on cache misses so cached
    lookups are never double-billed.
    """
    charge()
    try:
        vector, usage = DashScopeClient.from_env().embed_query_with_usage(query)
    except DashScopeError as error:
        prices.report_usage(error.usage)
        raise
    prices.report_usage(usage)
    return vector


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_title_rerank(query: str, titles: tuple[str, ...]) -> list[tuple[int, float]]:
    """Avoids repeating the reranking when Streamlit reruns the page.

    Reports token usage to the active usage collector only on cache misses so cached
    rerankings are never double-billed.
    """
    charge()
    try:
        ranked, usage = DashScopeClient.from_env().rerank_titles_with_usage(query, titles)
    except DashScopeError as error:
        prices.report_usage(error.usage)
        raise
    prices.report_usage(usage)
    return ranked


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


# How long a semantic search waits for a free search slot before falling back to terms.
SEARCH_SLOT_WAIT_SECONDS = 20.0


@contextmanager
def acquire_slot(
    semaphore: threading.BoundedSemaphore, timeout: float = SEARCH_SLOT_WAIT_SECONDS
) -> Iterator[None]:
    """Acquires `semaphore` within `timeout` seconds; raises DashScopeError if still busy."""
    if not semaphore.acquire(timeout=timeout):
        raise DashScopeError("Semantic search slots are busy")
    try:
        yield
    finally:
        semaphore.release()


class StreamlitBackend:
    """The SemanticBackend of this page: Streamlit caches, an optional spinner and a search slot."""

    def __init__(self, *, show_spinner: bool = True) -> None:
        self.show_spinner = show_spinner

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

    @contextmanager
    def busy(self) -> Iterator[None]:
        """Holds a bounded search slot, one billed action, and an optional UI spinner."""
        with ExitStack() as stack:
            if self.show_spinner:
                stack.enter_context(st.spinner("Buscando títulos relacionados…"))
            stack.enter_context(acquire_slot(search_slots()))
            stack.enter_context(billed_action())
            yield


def search(query: str, *, show_spinner: bool = True) -> Results:
    """Runs the finder's search; pass `show_spinner=False` when already inside another spinner."""
    return SearchService(StreamlitBackend(show_spinner=show_spinner)).search(query)
