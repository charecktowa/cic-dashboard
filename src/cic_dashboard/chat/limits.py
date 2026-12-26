"""Limits on the chat: per conversation, tab, visitor and day, at once, and a monthly budget.

Like search/limits.py, the counters live in memory (one process serves every session) and
reset with the container. The monthly budget does not: it is kept in SQLite (telemetry.py),
because the account's $20 monthly cap is shared with search and the chat must run out first.
"""

import datetime
import logging
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import StrEnum
from typing import Protocol

from cic_dashboard.search.limits import DAY, HOUR, drop_before

MAX_MESSAGE_CHARS = 500
PER_CONVERSATION = 20
# One browser tab, across its conversations: what a person can ask in an hour. Reloading the
# page starts a new count, so the visitor's limits below are the ones that hold against abuse.
PER_TAB_PER_HOUR = 30
GLOBAL_PER_DAY = 1500
# A visitor is an IP, and the campus or a classroom can share one: these are sized for a
# group, and leave half of the day's messages to everyone else.
PER_VISITOR_PER_HOUR = 300
PER_VISITOR_PER_DAY = GLOBAL_PER_DAY // 2
# A turn takes 3-5 s and holds little memory; the cap bounds what 512 MB must hold at once.
CHATS_AT_ONCE = 4
# How long a turn waits for a free slot before the visitor is told to try again.
SLOT_WAIT_SECONDS = 20.0
MONTHLY_BUDGET_USD = 8.0

# What reading or writing the budget's file can raise: SQLite's errors, and the
# filesystem's before SQLite opens it (a missing volume, a path through a file).
STORE_ERRORS = (sqlite3.Error, OSError)

log = logging.getLogger("cic.chat.limits")


class ChatLimit(StrEnum):
    """Which limit a message reached. The values go to the log and to telemetry."""

    LENGTH = "length"
    CONVERSATION = "conversation"
    TAB_HOUR = "tab_hour"
    VISITOR_HOUR = "visitor_hour"
    VISITOR_DAY = "visitor_day"
    DAY = "day"
    BUDGET = "budget"
    BUSY = "busy"


class ChatLimiter:
    """Sliding windows per tab (hour), visitor (hour and day) and everyone (day), safe across
    threads. A blocked message counts too: the gate call is cheap, but not free."""

    def __init__(
        self,
        *,
        per_tab_per_hour: int = PER_TAB_PER_HOUR,
        per_visitor_per_hour: int = PER_VISITOR_PER_HOUR,
        per_visitor_per_day: int = PER_VISITOR_PER_DAY,
        global_per_day: int = GLOBAL_PER_DAY,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.per_tab_per_hour = per_tab_per_hour
        self.per_visitor_per_hour = per_visitor_per_hour
        self.per_visitor_per_day = per_visitor_per_day
        self.global_per_day = global_per_day
        self.clock = clock
        self._lock = threading.Lock()
        self._messages: deque[float] = deque()
        self._visitors: dict[str, deque[float]] = {}
        self._tabs: dict[str, deque[float]] = {}

    def allow(
        self, visitor: str, *, message: str, earlier_turns: int, tab: str | None = None
    ) -> ChatLimit | None:
        """Records the message if it fits every limit; otherwise the limit it reached.

        `earlier_turns` is how many messages the visitor already sent in this conversation.
        `tab` identifies their browser tab; without one, only the other limits apply.
        """
        if len(message) > MAX_MESSAGE_CHARS:
            return ChatLimit.LENGTH
        if earlier_turns >= PER_CONVERSATION:
            return ChatLimit.CONVERSATION
        with self._lock:
            now = self.clock()
            drop_before(self._messages, now - DAY)
            self._visitors = recent(self._visitors, now - DAY)
            self._tabs = recent(self._tabs, now - HOUR)
            mine = self._visitors.get(visitor, deque())
            in_tab = self._tabs.get(tab, deque()) if tab is not None else deque()
            limit: ChatLimit | None = None
            if len(self._messages) >= self.global_per_day:
                limit = ChatLimit.DAY
            elif len(in_tab) >= self.per_tab_per_hour:
                limit = ChatLimit.TAB_HOUR
            elif len(mine) >= self.per_visitor_per_day:
                limit = ChatLimit.VISITOR_DAY
            elif sum(1 for t in mine if t > now - HOUR) >= self.per_visitor_per_hour:
                limit = ChatLimit.VISITOR_HOUR
            if limit:
                log.warning("chat limit reached: %s", limit)
                return limit
            self._messages.append(now)
            mine.append(now)
            self._visitors[visitor] = mine
            if tab is not None:
                in_tab.append(now)
                self._tabs[tab] = in_tab
            return None

    def refund(self, visitor: str, *, tab: str | None = None) -> None:
        """Takes back the last message counted for the visitor and their tab: it never reached
        the gate."""
        with self._lock:
            if tab is not None and (in_tab := self._tabs.get(tab)):
                in_tab.pop()
            mine = self._visitors.get(visitor)
            if not mine:
                return
            counted = mine.pop()
            if counted in self._messages:
                self._messages.remove(counted)


def recent(windows: dict[str, deque[float]], cutoff: float) -> dict[str, deque[float]]:
    """The windows without the times up to `cutoff`, and without the keys left empty."""
    for times in windows.values():
        drop_before(times, cutoff)
    return {key: times for key, times in windows.items() if times}


class Slots:
    """At most CHATS_AT_ONCE turns run together; the rest wait up to SLOT_WAIT_SECONDS."""

    def __init__(self, size: int = CHATS_AT_ONCE, wait: float = SLOT_WAIT_SECONDS) -> None:
        self._semaphore = threading.BoundedSemaphore(size)
        self.wait = wait

    @contextmanager
    def slot(self) -> Iterator[bool]:
        """Yields True with a slot held, or False if none freed up in time."""
        acquired = self._semaphore.acquire(timeout=self.wait)
        try:
            yield acquired
        finally:
            if acquired:
                self._semaphore.release()


class BudgetStore(Protocol):
    def spent(self, month: str) -> float: ...
    def add_spend(self, month: str, usd: float) -> None: ...


def this_month(now: datetime.datetime | None = None) -> str:
    """The budget month, "2026-12", in UTC (the provider's billing months)."""
    return (now or datetime.datetime.now(datetime.UTC)).strftime("%Y-%m")


class MonthlyBudget:
    """What the chat spent this month, kept in a store that survives restarts."""

    def __init__(
        self,
        store: BudgetStore,
        *,
        limit_usd: float = MONTHLY_BUDGET_USD,
        month: Callable[[], str] = this_month,
    ) -> None:
        self.store = store
        self.limit_usd = limit_usd
        self.month = month

    def allows(self) -> bool:
        """Whether another turn may start. A turn in progress may go slightly past the
        limit; at about $0.001 a turn, four at once overshoot by a fraction of a cent. If the
        store cannot be read, no: spending blind is what the budget is there to prevent."""
        try:
            spent = self.store.spent(self.month())
        except STORE_ERRORS:
            log.exception("chat budget unreadable")
            return False
        if spent >= self.limit_usd:
            log.warning("chat budget reached: %.4f USD", spent)
            return False
        return True

    def add(self, usd: float) -> None:
        """Adds a turn's cost. A failed write is logged, not raised: the turn was already
        paid for, and its answer should still reach the visitor."""
        if usd <= 0:
            return
        try:
            self.store.add_spend(self.month(), usd)
        except STORE_ERRORS:
            log.exception("chat spend not recorded: %.6f USD", usd)
