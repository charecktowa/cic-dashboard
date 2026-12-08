"""Charging paid DashScope calls against the search limits, once per visitor action."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from cic_dashboard.search.limits import LimitReason, SearchLimiter


class QuotaExceededError(Exception):
    """A paid DashScope call would go past a search limit; `reason` says which one."""

    def __init__(self, reason: LimitReason) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class BilledAction:
    """One visitor action in progress, and whether it was already counted."""

    charged: bool = False


# The visitor action in progress; None outside billed_action().
_action: ContextVar[BilledAction | None] = ContextVar("billed_action", default=None)


@contextmanager
def billed_action() -> Iterator[None]:
    """One visitor action (a search, a summary, a suggestion) counts once at most.

    A search can miss two caches (embedding and rerank); both belong to the same action.
    """
    token = _action.set(BilledAction())
    try:
        yield
    finally:
        _action.reset(token)


def charge(limiter: SearchLimiter, client: str) -> None:
    """Counts the current action against the limits, or raises QuotaExceededError.

    Call it right before a paid request, from inside the cached function that makes it:
    the cache runs that function only on a miss, so a repeated idea served from the cache
    costs nothing and uses no quota. Inside billed_action() the action counts once, however
    many caches it misses; outside it, every call counts.
    """
    action = _action.get()
    if action is not None and action.charged:
        return
    limit = limiter.allow(client)
    if limit:
        raise QuotaExceededError(limit)
    if action is not None:
        action.charged = True
