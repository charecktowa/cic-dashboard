"""Chat limits: each window, the order they are checked in, slots and the monthly budget."""

import sqlite3
import threading

import pytest

from cic_dashboard.chat import limits
from cic_dashboard.chat.limits import ChatLimit, ChatLimiter, MonthlyBudget, Slots
from cic_dashboard.search.limits import DAY, HOUR


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def limiter(clock: Clock, **sizes: int) -> ChatLimiter:
    return ChatLimiter(clock=clock, **sizes)


def test_a_long_message_or_conversation_is_refused_before_counting() -> None:
    clock = Clock()
    chat = limiter(clock, per_visitor_per_hour=1)
    long = "x" * (limits.MAX_MESSAGE_CHARS + 1)
    assert chat.allow("a", message=long, earlier_turns=0) is ChatLimit.LENGTH
    assert chat.allow("a", message="hola", earlier_turns=limits.PER_CONVERSATION) is (
        ChatLimit.CONVERSATION
    )
    # Neither counted: the visitor still has their one message this hour.
    assert chat.allow("a", message="hola", earlier_turns=0) is None


def test_the_hourly_window_slides() -> None:
    clock = Clock()
    chat = limiter(clock, per_visitor_per_hour=2)
    assert chat.allow("a", message="1", earlier_turns=0) is None
    assert chat.allow("a", message="2", earlier_turns=1) is None
    assert chat.allow("a", message="3", earlier_turns=2) is ChatLimit.VISITOR_HOUR
    # Another visitor is not affected.
    assert chat.allow("b", message="1", earlier_turns=0) is None
    clock.now += HOUR + 1
    assert chat.allow("a", message="3", earlier_turns=2) is None


def test_the_daily_limits_hold_after_the_hour() -> None:
    clock = Clock()
    chat = limiter(clock, per_visitor_per_hour=10, per_visitor_per_day=2, global_per_day=3)
    for _ in range(2):
        assert chat.allow("a", message="m", earlier_turns=0) is None
        clock.now += HOUR + 1
    assert chat.allow("a", message="m", earlier_turns=0) is ChatLimit.VISITOR_DAY
    assert chat.allow("b", message="m", earlier_turns=0) is None
    assert chat.allow("c", message="m", earlier_turns=0) is ChatLimit.DAY
    clock.now += DAY
    assert chat.allow("a", message="m", earlier_turns=0) is None


def test_slots_bound_turns_at_once() -> None:
    slots = Slots(size=1, wait=0.01)
    with slots.slot() as first:
        assert first
        outcome: list[bool] = []

        def second() -> None:
            with slots.slot() as got:
                outcome.append(got)

        thread = threading.Thread(target=second)
        thread.start()
        thread.join()
        assert outcome == [False]
    with slots.slot() as again:
        assert again


class Store:
    def __init__(self) -> None:
        self.months: dict[str, float] = {}

    def spent(self, month: str) -> float:
        return self.months.get(month, 0.0)

    def add_spend(self, month: str, usd: float) -> None:
        self.months[month] = self.spent(month) + usd


def test_the_budget_stops_the_chat_for_the_rest_of_the_month() -> None:
    store = Store()
    month = ["2026-12"]
    budget = MonthlyBudget(store, limit_usd=0.01, month=lambda: month[0])
    budget.add(0.006)
    assert budget.allows()
    budget.add(0.005)
    assert not budget.allows()
    month[0] = "2027-01"
    assert budget.allows()
    assert store.months == {"2026-12": pytest.approx(0.011)}


def test_a_free_turn_writes_nothing() -> None:
    store = Store()
    MonthlyBudget(store, month=lambda: "2026-12").add(0.0)
    assert store.months == {}


def test_a_refund_gives_back_the_last_message() -> None:
    clock = Clock()
    chat = limiter(clock, per_visitor_per_hour=1, global_per_day=1)
    assert chat.allow("a", message="m", earlier_turns=0) is None
    chat.refund("a")
    assert chat.allow("a", message="m", earlier_turns=0) is None
    chat.refund("nobody")


class BrokenStore:
    def spent(self, month: str) -> float:
        raise sqlite3.OperationalError("database is locked")

    def add_spend(self, month: str, usd: float) -> None:
        raise sqlite3.OperationalError("database or disk is full")


class MissingFolder:
    def spent(self, month: str) -> float:
        raise NotADirectoryError("var")

    def add_spend(self, month: str, usd: float) -> None:
        raise PermissionError("read-only file system")


@pytest.mark.parametrize("store", [BrokenStore(), MissingFolder()])
def test_a_broken_budget_store_closes_the_chat_without_raising(
    store: BrokenStore | MissingFolder,
) -> None:
    budget = MonthlyBudget(store, month=lambda: "2026-12")
    assert not budget.allows()
    budget.add(0.001)
