"""One search for a thesis idea: semantic when it can be, by terms when it cannot.

No Streamlit here. The page gives a SemanticBackend (its cached calls, its spinner and its
concurrency slot); this module decides which search runs and why, and the page turns that
reason into a notice for the visitor.
"""

import logging
import re
import time
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

import polars as pl

from cic_dashboard import text
from cic_dashboard.llm.dashscope import (
    MAX_QUERY_CHARS,
    MAX_RERANK_DOCUMENTS,
    DashScopeError,
    RerankError,
    is_configured,
)
from cic_dashboard.search import ranking, recommend
from cic_dashboard.search.billing import QuotaExceededError
from cic_dashboard.search.corpus import uncovered_words
from cic_dashboard.search.index import TitleIndex
from cic_dashboard.search.limits import LimitReason
from cic_dashboard.snapshot.analytics import match
from cic_dashboard.snapshot.store import load, snapshot_date, snapshot_generation

# One line per search, without the idea: how many there are and how each was resolved.
log = logging.getLogger("cic.finder")

# Every advisor who competes for the five the finder shows first, so "Mostrar más" has more to
# show. The pool stays at ten, as for a list of five: with a larger one, the first five were
# others in up to a third of 60 searches (2026-12-25).
ADVISOR_POOL = 10


class Fallback(StrEnum):
    """Why a search used the term match instead of the semantic index.

    The values are what the server log shows.
    """

    TOO_LONG = "idea too long"
    NO_INDEX = "no index"
    NO_KEY = "no key"
    BAD_INDEX = "invalid index"
    STALE_INDEX = "index from another snapshot"
    QUOTA = "limit"
    PROVIDER = "DashScope failure"
    INTERNAL = "internal error"


@dataclass(frozen=True)
class Results:
    """What a submitted search found.

    It lives in the visitor's session: drawing the page again (opening a profile, say)
    reuses it and never calls DashScope again.
    """

    query: str
    recognized: list[str]
    labs: pl.DataFrame
    people: pl.DataFrame
    variants: dict[str, list[str]] = field(default_factory=dict)
    # None for a semantic search; otherwise why the term match was used.
    fallback: Fallback | None = None
    # The limit reached, when fallback is QUOTA.
    limit: LimitReason | None = None
    # False when the reranker failed and the hybrid order was kept.
    reranked: bool = True
    # Words of the idea that no title mentions, as the visitor wrote them.
    uncovered: tuple[str, ...] = ()

    @property
    def semantic(self) -> bool:
        return self.fallback is None

    @property
    def mode(self) -> str:
        """How the search was resolved, for the server log."""
        if self.fallback is Fallback.QUOTA:
            return f"by terms: limit ({self.limit})"
        if self.fallback is not None:
            return f"by terms: {self.fallback}"
        return "semantic" if self.reranked else "semantic without reranker"


class SemanticBackend(Protocol):
    """What the semantic search needs from the app: its cached and paid calls."""

    def index_version(self) -> int | None:
        """The version of the title index file; None when it does not exist."""

    def title_index(self, version: int) -> TitleIndex:
        """The prepared index; ValueError if the file is malformed."""

    def variants(self, query: str, version: int, index: TitleIndex) -> dict[str, list[str]]:
        """Lexical variants of the idea's words in the vocabulary of `index`."""

    def ranking(self, query: str, version: int, index: TitleIndex) -> pl.DataFrame:
        """The hybrid ranking of the titles in `index` (embeds the idea: paid).

        `index` is the one run() checked: the ranking and the grouping use the same titles
        even if the index file is replaced while the embedding is on its way.
        """

    def rerank(self, query: str, titles: tuple[str, ...]) -> list[tuple[int, float]]:
        """The reranker's order for the candidate titles (paid)."""

    def busy(self) -> AbstractContextManager[object]:
        """Held while the semantic search runs: a spinner, a slot, one billed action."""


def as_written(query: str, term: str) -> str:
    """The term as the visitor wrote it, with its accents ("odontología")."""
    for raw in re.findall(r"[\w-]+", query):
        if text.words(raw) == [term]:
            return raw
    return term


def recognized_terms(query: str) -> list[str]:
    """The idea's terms that appear in the catalog."""
    known = set(load("term_df")["term"])
    return [term for term in text.terms(query) if term in known]


def term_results(query: str, fallback: Fallback, limit: LimitReason | None = None) -> Results:
    """The local term match: it calls no service."""
    recognized, labs, people = match(query)
    return Results(query, recognized, labs, people, fallback=fallback, limit=limit)


def built_from_this_snapshot(index: TitleIndex) -> bool:
    """Whether `index` comes from the export now in data/.

    The date alone misses two exports of the same day; the generation tells them apart when
    both the snapshot and the index have one (older files do not, and only the date counts).
    """
    if index.snapshot != snapshot_date():
        return False
    generation = snapshot_generation()
    return generation is None or index.generation is None or index.generation == generation


class SearchService:
    """Runs a visitor's search. It is the only path that can call DashScope to search."""

    def __init__(self, backend: SemanticBackend) -> None:
        self.backend = backend

    def search(self, query: str) -> Results:
        """run() plus one log line: how it was resolved and how long it took, without the idea.

        If something unexpected fails, the line says "failed" and the traceback is logged apart.
        """
        started = time.perf_counter()
        mode = "failed"
        try:
            results = self.run(query)
            mode = results.mode
            return results
        finally:
            log.info("search: %s in %.1f s", mode, time.perf_counter() - started)

    def run(self, query: str) -> Results:
        """The semantic search when the index, the key and the limits allow it."""
        if len(query) > MAX_QUERY_CHARS:
            # The text box limits ideas in the browser only; a crafted request can send more.
            # Rejected here, before any quota is charged, instead of failing inside DashScope.
            return term_results(query, Fallback.TOO_LONG)
        version = self.backend.index_version()
        if version is None:
            return term_results(query, Fallback.NO_INDEX)
        if not is_configured():
            return term_results(query, Fallback.NO_KEY)
        try:
            index = self.backend.title_index(version)
        except ValueError:
            # A malformed index is a data problem, not the visitor's: the traceback goes to
            # the server log and the visitor gets the term search.
            log.exception("invalid semantic index")
            return term_results(query, Fallback.BAD_INDEX)
        # Checked before any charge: a search that will not call DashScope costs no quota.
        # An index from another snapshot can name titles or people that are gone.
        if not built_from_this_snapshot(index):
            return term_results(query, Fallback.STALE_INDEX)
        return self.semantic(query, version, index)

    def semantic(self, query: str, version: int, index: TitleIndex) -> Results:
        """Embedding, hybrid ranking, reranking and grouping; the term match if they fail."""
        try:
            with self.backend.busy():
                variants = self.backend.variants(query, version, index)
                hybrid = self.backend.ranking(query, version, index)
                ranked, reranked = self.reranked(query, hybrid)
                labs = recommend.recommend(index, ranked, group_by="lab")
                people = recommend.recommend(
                    index, ranked, group_by="person", limit=ADVISOR_POOL, pool=ADVISOR_POOL
                )
        except QuotaExceededError as exceeded:
            return term_results(query, Fallback.QUOTA, exceeded.reason)
        except DashScopeError:
            # The embedding failed, or the key is gone (a failed rerank is handled below).
            return term_results(query, Fallback.PROVIDER)
        except ValueError:
            # Not a provider failure: a bug in ranking or grouping. Logged with its traceback
            # so it is not mistaken for a DashScope outage; the visitor still gets results.
            log.exception("semantic search failed")
            return term_results(query, Fallback.INTERNAL)
        uncovered = tuple(
            as_written(query, term) for term in uncovered_words(query, index.corpus, variants)
        )
        return Results(
            query,
            recognized_terms(query),
            labs,
            people,
            variants,
            reranked=reranked,
            uncovered=uncovered,
        )

    def reranked(self, query: str, ranked: pl.DataFrame) -> tuple[pl.DataFrame, bool]:
        """The ranking reordered by the reranker; the hybrid order if the reranker fails."""
        candidates = tuple(ranked.head(MAX_RERANK_DOCUMENTS)["title"].to_list())
        try:
            return ranking.apply_rerank(ranked, self.backend.rerank(query, candidates)), True
        except RerankError:
            return ranked, False
