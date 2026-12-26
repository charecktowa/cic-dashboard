"""Limits on semantic searches: each one makes calls billed to the DashScope key.

The app runs in a single process, so an in-memory counter is shared by every session; it
resets with the container, which can only allow a few extra searches.
"""

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from enum import StrEnum

HOUR, DAY = 3600.0, 86400.0
# With the longest idea, a search costs ~$0.0017 (the reranker bills the idea once per each
# of the 100 titles): these limits cap spending at about $5.10 a day.
# Opening a profile, asking for nearby areas or the chat looking up a topic also counts.
GLOBAL_PER_HOUR = 600
# Per IP, and a classroom or the campus can share one: sized for a group, and half of the
# hour's searches stay for everyone else.
PER_CLIENT_PER_HOUR = GLOBAL_PER_HOUR // 2
GLOBAL_PER_DAY = 3000
# With the index prepared, each running search adds ~5 MB and ~0.1 s of CPU; the cap
# bounds memory and CPU when many arrive at once. The rest wait their turn.
SEARCHES_AT_ONCE = 4
# Every limit reached is logged, without the IP: that shows whether the limits are too low.
log = logging.getLogger("cic.limits")


class LimitReason(StrEnum):
    """Which limit a search reached. The values are what the server log shows."""

    DAY = "day"
    HOUR = "hour"
    CLIENT = "visitor"


class SearchLimiter:
    """Sliding windows per visitor, per hour and per day, safe across threads."""

    def __init__(
        self,
        *,
        per_client_per_hour: int = PER_CLIENT_PER_HOUR,
        global_per_hour: int = GLOBAL_PER_HOUR,
        global_per_day: int = GLOBAL_PER_DAY,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.per_client_per_hour = per_client_per_hour
        self.global_per_hour = global_per_hour
        self.global_per_day = global_per_day
        self.clock = clock
        self._lock = threading.Lock()
        self._searches: deque[float] = deque()
        self._clients: dict[str, deque[float]] = {}

    def allow(self, client: str) -> LimitReason | None:
        """Records a search if it fits the limits; otherwise returns the one reached."""
        with self._lock:
            # The clock is read under the lock: the windows stay ordered even when two
            # threads arrive together, and drop_before() can prune from the left only.
            now = self.clock()
            drop_before(self._searches, now - DAY)
            for times in self._clients.values():
                drop_before(times, now - HOUR)
            # Rebuilt rather than deleted from while iterating: visitors with no search in
            # the last hour are forgotten.
            self._clients = {key: times for key, times in self._clients.items() if times}
            mine = self._clients.get(client, deque())
            limit: LimitReason | None = None
            if len(self._searches) >= self.global_per_day:
                limit = LimitReason.DAY
            elif sum(1 for t in self._searches if t > now - HOUR) >= self.global_per_hour:
                limit = LimitReason.HOUR
            elif len(mine) >= self.per_client_per_hour:
                limit = LimitReason.CLIENT
            if limit:
                log.warning("limit reached: %s", limit)
                return limit
            self._searches.append(now)
            mine.append(now)
            self._clients[client] = mine
            return None


def drop_before(times: deque[float], cutoff: float) -> None:
    """Drops the times up to `cutoff` from the left (the window is ordered)."""
    while times and times[0] <= cutoff:
        times.popleft()


def client_key(headers: Mapping[str, str], ip_address: str | None) -> str:
    """Who is searching: the real IP Cloudflare sets or, without Cloudflare, the connection's.

    Behind Nginx Proxy Manager, the connection's IP is the proxy's. CF-Connecting-IP is only
    trustworthy if nothing but Cloudflare reaches the server (see Seguridad in the README).
    """
    forwarded = headers.get("CF-Connecting-IP", "").strip()
    return forwarded or ip_address or "no-ip"
