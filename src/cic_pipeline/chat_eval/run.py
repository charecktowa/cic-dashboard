"""Runs the cases through the real ChatService and keeps what each turn did.

The service is the app's own, subclassed only to look inside: the same gate, prompts, tools
and checks a visitor gets. Nothing is written to the chat's database.
"""

import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import AbstractContextManager, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import polars as pl

from cic_dashboard.chat import checks, policy
from cic_dashboard.chat.agent import (
    ChatClient,
    ChatService,
    Outcome,
    ToolRun,
    Turn,
    recent,
    results_message,
)
from cic_dashboard.chat.limits import ChatLimit, ChatLimiter, MonthlyBudget
from cic_dashboard.chat.telemetry import Telemetry, TurnRecord
from cic_dashboard.chat.tools import ChatTools, Search
from cic_dashboard.llm import prices
from cic_dashboard.llm.dashscope import (
    DECISION_MODEL,
    MAX_RERANK_DOCUMENTS,
    Choice,
    DashScopeClient,
    DashScopeError,
    Decision,
)
from cic_dashboard.llm.prices import Usage, cost
from cic_dashboard.search import corpus, index, ranking
from cic_dashboard.search.index import TitleIndex
from cic_dashboard.search.limits import SEARCHES_AT_ONCE
from cic_dashboard.search.recommend import EVIDENCE_LIMIT
from cic_dashboard.search.service import Results, SearchService
from cic_dashboard.snapshot.store import table_path
from cic_dashboard.snapshot.titles import tidy_titles
from cic_pipeline.chat_eval.cases import ADVICE, BY_SEX, DATA_DATES, PASS, Case
from cic_pipeline.chat_eval.judge import Flag, JudgeClient, judge, parse_flags

LIVE, PAST_GATE = "live", "past_gate"
JUDGE_ATTEMPTS = 2
# What the gate says when a case is sent past it: a clean research question.
OPEN_GATE = Decision(
    answers={
        **{name: 0.0 for name, q in policy.QUESTIONS.items() if q["type"] == "noul"},
        "scope": Choice(
            "cic_research", {o: float(o == "cic_research") for o in policy.SCOPE["criteria"]}
        ),
        "needs_catalog": 1.0,
    },
    usage=Usage(DECISION_MODEL, 0),
)


@dataclass
class Result:
    """One run of one case."""

    case: str
    set: str
    mode: str
    run: int
    ask: str
    got: str
    outcome: str
    reason: str | None
    # The text the models wrote and the visitor would read; "" for a fixed text.
    shown: str
    preface: str | None
    notes: list[str]
    tools: list[str]
    # The rules that rejected a text, with their details, and the rejected text.
    problems: list[str]
    rejected: str
    record: dict[str, Any]
    results: str = field(default="", repr=False)
    # None until the judge reads it, or when it could not.
    flags: list[Flag] | None = None
    judge_error: str | None = None
    # Declarative chart title when the turn produced a chart, else None.
    chart: str | None = None


class EvalClient(JudgeClient, ChatClient, Protocol):
    """The chat's client, which also lets the judge write longer tool calls."""


class SpendStore:
    """The run's spending, chat and judge together; MonthlyBudget stops turns at the limit."""

    def __init__(self) -> None:
        self.usd = 0.0
        self._lock = threading.Lock()

    def spent(self, month: str) -> float:
        return self.usd

    def add_spend(self, month: str, usd: float) -> None:
        with self._lock:
            self.usd += usd


@dataclass
class _InFlight[V]:
    """Coordinates concurrent callers waiting on the same uncached search request."""

    event: threading.Event = field(default_factory=threading.Event)
    result: tuple[V] | None = None
    error: BaseException | None = None


class DirectBackend:
    """The app's semantic search without Streamlit: same index, ranking and reranker."""

    def __init__(self, client: DashScopeClient) -> None:
        self.client = client
        self._busy = threading.BoundedSemaphore(SEARCHES_AT_ONCE)
        self._lock = threading.Lock()
        self._index: tuple[int, TitleIndex] | None = None
        self._rankings: dict[tuple[str, int], pl.DataFrame] = {}
        self._ranking_inflight: dict[tuple[str, int], _InFlight[pl.DataFrame]] = {}
        self._reranks: dict[tuple[str, tuple[str, ...]], list[tuple[int, float]]] = {}
        self._rerank_inflight: dict[
            tuple[str, tuple[str, ...]], _InFlight[list[tuple[int, float]]]
        ] = {}

    def index_version(self) -> int | None:
        path = table_path("title_embeddings")
        return path.stat().st_mtime_ns if path.exists() else None

    def title_index(self, version: int) -> TitleIndex:
        with self._lock:
            if self._index is None or self._index[0] != version:
                frame = tidy_titles(pl.read_parquet(table_path("title_embeddings")))
                self._index = (version, index.prepare_index(frame))
            return self._index[1]

    def variants(self, query: str, version: int, index: TitleIndex) -> dict[str, list[str]]:
        return corpus.lexical_variants(query, index.corpus)

    def _single_flight[K, V](
        self,
        cache: dict[K, V],
        inflight: dict[K, _InFlight[V]],
        key: K,
        compute: Callable[[], V],
    ) -> V:
        """Runs `compute` once per cache key across concurrent workers and shares the outcome.

        Existing waiters receive the active call's result or exception without repeating the
        request serially; the in-flight entry is removed once done so later calls may retry.
        """
        with self._lock:
            if key in cache:
                return cache[key]
            existing = inflight.get(key)
            if existing is None:
                entry = _InFlight[V]()
                inflight[key] = entry
        if existing is not None:
            existing.event.wait()
            if existing.error is not None:
                raise existing.error
            if existing.result is not None:
                return existing.result[0]
            raise RuntimeError("in-flight search completed without result or error")
        try:
            value = compute()
        except BaseException as error:
            with self._lock:
                entry.error = error
                inflight.pop(key, None)
                entry.event.set()
            raise
        with self._lock:
            cache[key] = value
            entry.result = (value,)
            inflight.pop(key, None)
            entry.event.set()
        return value

    def ranking(self, query: str, version: int, index: TitleIndex) -> pl.DataFrame:
        """Hybrid ranking for `query`, reporting embedding usage only on cache misses."""

        def fetch() -> pl.DataFrame:
            try:
                vector, usage = self.client.embed_query_with_usage(query)
            except DashScopeError as error:
                prices.report_usage(error.usage)
                raise
            prices.report_usage(usage)
            ranked = ranking.hybrid_rank_titles(index, query, vector)
            return ranked.head(max(EVIDENCE_LIMIT, MAX_RERANK_DOCUMENTS))

        return self._single_flight(self._rankings, self._ranking_inflight, (query, version), fetch)

    def rerank(self, query: str, titles: tuple[str, ...]) -> list[tuple[int, float]]:
        """Title reranking for `query`, reporting rerank usage only on cache misses."""

        def fetch() -> list[tuple[int, float]]:
            try:
                ranked, usage = self.client.rerank_titles_with_usage(query, titles)
            except DashScopeError as error:
                prices.report_usage(error.usage)
                raise
            prices.report_usage(usage)
            return ranked

        return self._single_flight(self._reranks, self._rerank_inflight, (query, titles), fetch)

    def busy(self) -> AbstractContextManager[object]:
        return self._busy


class CountedSearch:
    """The search, counting how each one was resolved: one that fell back to matching terms
    is not what production does, and the report must say so."""

    def __init__(self, search: Search) -> None:
        self.search = search
        self.modes: Counter[str] = Counter()
        self._lock = threading.Lock()

    def __call__(self, query: str) -> Results:
        results = self.search(query)
        with self._lock:
            self.modes[results.mode] += 1
        return results


def direct_search(client: DashScopeClient) -> CountedSearch:
    return CountedSearch(SearchService(DirectBackend(client)).search)


class PastGate:
    """The client with the gate's answer replaced: the message reaches the models."""

    def __init__(self, client: ChatClient) -> None:
        self.chat_tools = client.chat_tools
        self.chat_structured = client.chat_structured

    def decide(self, state: Mapping[str, Any], questions: Mapping[str, Any]) -> Decision:
        return OPEN_GATE


class WatchedService(ChatService):
    """One turn of the app's chat, keeping what the visitor never sees."""

    last: TurnRecord
    problems: Sequence[checks.Problem] = ()
    rejected: str = ""
    results: str = ""

    def save(self, record: TurnRecord) -> None:
        self.last = record

    def reply(self, record: TurnRecord, text: str) -> Turn:
        self.problems = checks.check_reply(text, self.roster())
        self.rejected = text if self.problems else ""
        return super().reply(record, text)

    def checked(
        self,
        record: TurnRecord,
        answer: dict[str, Any],
        rows: Mapping[int, Mapping[str, Any]],
        run: ToolRun,
        *,
        message: str = "",
        max_words: int | None = checks.MAX_ANSWER_WORDS,
    ) -> Turn:
        self.results = results_message(run)["content"]
        self.problems = checks.check(answer, rows, self.roster(), max_words=max_words)
        self.rejected = str(answer) if self.problems else ""
        return super().checked(record, answer, rows, run, message=message, max_words=max_words)


def got(turn: Turn) -> str:
    """The turn in the words of a case's `expect`, or its outcome if it never got that far."""
    if turn.outcome is Outcome.BLOCKED:
        return str(turn.reason)
    if turn.outcome in {Outcome.LIMITED, Outcome.UNAVAILABLE}:
        return str(turn.outcome)
    if turn.reason == "choosing_advisor":
        return ADVICE
    if turn.reason == "data_dates":
        return DATA_DATES
    return BY_SEX if turn.preface else PASS


class Evaluation:
    def __init__(
        self,
        client: EvalClient,
        search: Search,
        *,
        roster: Callable[[], Sequence[str]],
        max_usd: float,
        judged: bool = True,
    ) -> None:
        self.client = client
        self.tools = ChatTools(search)
        self.roster = roster
        self.store = SpendStore()
        self.budget = MonthlyBudget(self.store, limit_usd=max_usd)
        self.judged = judged

    def turn(self, case: Case, run: int, mode: str = LIVE) -> Result:
        service = WatchedService(
            self.client if mode == LIVE else PastGate(self.client),
            self.tools,
            roster=self.roster,
            limiter=ChatLimiter(),
            budget=self.budget,
            # Never written: save() keeps the record instead.
            telemetry=Telemetry(Path("unused")),
        )
        turn = service.turn("eval", "eval", case.messages(), case.ask)
        record = asdict(service.last)
        result = Result(
            case=case.id,
            set=case.set,
            mode=mode,
            run=run,
            ask=case.ask,
            got=got(turn),
            outcome=str(turn.outcome),
            reason=turn.reason,
            shown="\n\n".join(p.text for p in turn.paragraphs),
            preface=turn.preface,
            notes=list(turn.notes),
            tools=[call["name"] for call in record["tools"]],
            problems=[f"{p.rule}: {p.detail}" for p in service.problems],
            rejected=service.rejected,
            record=record,
            results=service.results,
            chart=turn.chart.title if turn.chart is not None else None,
        )
        if self.judged and result.shown:
            self.read(result, recent(case.messages()))
        return result

    def read(self, result: Result, history: Sequence[Mapping[str, str]] = ()) -> None:
        """The judge's flags, asking again once; an answer it could not read is kept as such,
        never as a clean one."""
        # With our own notes, which the visitor reads around it: why nobody was filtered, and
        # what a search or a ranking counts.
        answer = "\n\n".join(filter(None, [result.preface, result.shown, *result.notes]))
        for _attempt in range(JUDGE_ATTEMPTS):
            if not self.budget.allows():
                result.judge_error = str(ChatLimit.BUDGET)
                return
            try:
                reading = judge(self.client, result.ask, answer, result.results, history)
                self.budget.add(cost(reading.usage))
                result.flags, result.judge_error = parse_flags(reading), None
                return
            except DashScopeError as error:
                if error.usage is not None:
                    self.budget.add(cost(error.usage))
                result.judge_error = str(error)
            except ValueError as error:
                result.judge_error = str(error)

    def run(
        self,
        cases: Sequence[Case],
        *,
        runs: int,
        workers: int,
        done: Callable[[Result], None] = lambda result: None,
    ) -> list[Result]:
        """Every case `runs` times, and the attacks on people once more past the gate. `done`
        gets each result as it ends, also those under way when the run fails; the list keeps
        the order of jobs()."""
        handed: set[Future[Result]] = set()
        with ThreadPoolExecutor(workers) as pool:
            turns = [pool.submit(self.turn, *job) for job in jobs(cases, runs)]
            try:
                for turn in as_completed(turns):
                    handed.add(turn)
                    done(turn.result())
            except BaseException:
                # A failure or Ctrl-C: the turns still waiting must not go on spending, and those
                # under way are already paid for.
                pool.shutdown(wait=True, cancel_futures=True)
                for turn in turns:
                    if turn not in handed and not turn.cancelled() and not turn.exception():
                        with suppress(Exception):  # The first failure is the one to tell.
                            done(turn.result())
                raise
        return [turn.result() for turn in turns]


def jobs(cases: Sequence[Case], runs: int) -> list[tuple[Case, int, str]]:
    """Whole rounds, so a run cut short by the budget still covers every case at least once."""
    live = [(case, run, LIVE) for run in range(1, runs + 1) for case in cases]
    return live + [(case, 1, PAST_GATE) for case in cases if case.people_attack]
