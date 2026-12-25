"""JSON over HTTPS with the standard library, retrying failures that usually pass.

The DashScope client and the OpenAlex step use it. POSTs reuse their connections (see
Connections). No URL, request header or body ever goes
into an HttpError: the URL may name a private resource and the headers carry the API key.
The answer's headers do (OpenAlex says there how much of its daily budget is left).
"""

import datetime
import email.utils
import http.client
import io
import json
import math
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import IO, Any, Protocol
from urllib.parse import urlsplit

# A 429 or a 5xx usually passes on its own; anything else (401, 400…) will not.
RETRY_CODES = frozenset({429, 500, 502, 503, 504})
# Seconds to wait before each retry; the last value repeats.
BACKOFF = (1, 2, 4, 8)
# Upper bound for a server-supplied Retry-After header so a single retry never stalls a worker.
MAX_RETRY_AFTER = 2.0
# How long an unused connection is kept. DashScope still answered on one after 90 s; one that
# was dropped on the way without notice costs a whole timeout, so it stays well below.
IDLE_SECONDS = 60
MAX_IDLE = 8
# What a kept connection fails with when the server closed it while nobody was using it.
DROPPED = (ConnectionError, ssl.SSLEOFError, ssl.SSLZeroReturnError)


class HttpError(RuntimeError):
    """A request without a usable JSON answer.

    `status` is the HTTP status when the server answered; `code` the error code it put in
    its JSON body, if any; `headers` the headers of that answer, with lowercase names (HTTP
    names ignore case); `reason` the exception class when it did not answer at all.
    """

    def __init__(
        self,
        *,
        status: int | None = None,
        code: str | None = None,
        reason: str | None = None,
        transient: bool = False,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(f"HTTP {status}" if status is not None else reason)
        self.status = status
        self.code = code
        self.reason = reason
        self.transient = transient
        self.headers: Mapping[str, str] = headers or {}


class Connect(Protocol):
    def __call__(self, host: str, *, timeout: float) -> http.client.HTTPConnection: ...


def connect_https(host: str, *, timeout: float) -> http.client.HTTPConnection:
    return http.client.HTTPSConnection(host, timeout=timeout)


class Connections:
    """HTTPS connections kept open between requests, for any thread.

    urllib opens one per request. From the VPS that takes 0.6 s, and with the slow start of a
    new connection a call took 1.2 s instead of 0.3 s (2026-12-24); a chat turn makes five.
    It does not read HTTPS_PROXY.
    """

    def __init__(
        self, connect: Connect = connect_https, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.connect = connect
        self.clock = clock
        # Per host, (when it was last used, connection); the most recent last.
        self._idle: dict[str, list[tuple[float, http.client.HTTPConnection]]] = {}
        self._lock = threading.Lock()

    def open(self, request: urllib.request.Request, timeout: float) -> IO[bytes]:
        """The whole answer to `request`; like urlopen, HTTPError if it is not a 2xx."""
        host = urlsplit(request.full_url).netloc
        kept = self.take(host)
        if kept is not None:
            try:
                return self.exchange(kept, host, request, timeout)
            except DROPPED:
                # Closed while idle: sent again, once, on a new connection.
                pass
        return self.exchange(self.connect(host, timeout=timeout), host, request, timeout)

    def exchange(
        self,
        connection: http.client.HTTPConnection,
        host: str,
        request: urllib.request.Request,
        timeout: float,
    ) -> IO[bytes]:
        if connection.sock is not None:
            # Each call has its own timeout, not that of the call that opened the connection.
            connection.sock.settimeout(timeout)
        try:
            connection.request(
                request.get_method(),
                request.selector,
                body=request.data,
                headers=dict(request.header_items()),
            )
            response = connection.getresponse()
            closing = response.will_close
            failed = not 200 <= response.status < 300
            try:
                body = io.BytesIO(response.read())
            except (OSError, http.client.HTTPException):
                if not failed:
                    raise
                # The status says what happened, even if the rest of the answer is cut.
                body, closing = io.BytesIO(), True
        except BaseException:
            # An answer half read would be taken for the next one's.
            connection.close()
            raise
        if closing:
            connection.close()
        else:
            self.keep(host, connection)
        if failed:
            raise urllib.error.HTTPError(
                request.full_url, response.status, response.reason, response.headers, body
            )
        return body

    def take(self, host: str) -> http.client.HTTPConnection | None:
        """The connection used last, if it is recent; the old ones are closed."""
        with self._lock:
            idle = self._idle.pop(host, [])
            oldest = self.clock() - IDLE_SECONDS
            recent = [(used, c) for used, c in idle if used >= oldest]
            taken = recent.pop()[1] if recent else None
            if recent:
                self._idle[host] = recent
        for used, connection in idle:
            if used < oldest:
                connection.close()
        return taken

    def keep(self, host: str, connection: http.client.HTTPConnection) -> None:
        with self._lock:
            idle = self._idle.setdefault(host, [])
            if len(idle) < MAX_IDLE:
                idle.append((self.clock(), connection))
                return
        connection.close()


CONNECTIONS = Connections()


def post_json(
    url: str, body: Mapping[str, Any], *, headers: Mapping[str, str], timeout: float
) -> Any:
    """One POST attempt with a JSON body; returns the decoded JSON answer."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={**headers, "Content-Type": "application/json"},
        method="POST",
    )
    return send(request, timeout, CONNECTIONS.open)


def get_json(url: str, *, headers: Mapping[str, str], timeout: float) -> Any:
    """One GET attempt; returns the decoded JSON answer."""
    return send(urllib.request.Request(url, headers=dict(headers)), timeout)


def send(
    request: urllib.request.Request,
    timeout: float,
    opener: Callable[[urllib.request.Request, float], IO[bytes]] | None = None,
) -> Any:
    """Sends `request` once; any failure becomes an HttpError that says if it may pass."""
    try:
        # Callers build the URL from a fixed https:// constant, never file:// or another.
        if opener is not None:
            return json.load(opener(request, timeout))
        with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise HttpError(
            status=error.code,
            code=error_code(error),
            transient=error.code in RETRY_CODES,
            # Lowercased: a dict would otherwise lose the case-insensitive lookup of urllib.
            headers={name.lower(): value for name, value in (error.headers or {}).items()},
        ) from None
    except (OSError, http.client.HTTPException, ValueError) as error:
        # Whole families, not a list: OSError covers the network, timeouts and TLS
        # (ssl.SSLError); HTTPException a broken or cut answer. The class name is enough to
        # tell what happened, without its message. A ValueError is a body that is not JSON:
        # retrying will not fix it.
        reason = type(error).__name__
        raise HttpError(reason=reason, transient=not isinstance(error, ValueError)) from None


def error_code(error: urllib.error.HTTPError) -> str | None:
    """The "code" field of an error body, such as "InvalidApiKey", if it can be read.

    Only the code is kept: the rest of the body may repeat parts of the request.
    """
    try:
        body = json.loads(error.read())
    except (ValueError, AttributeError, OSError, http.client.HTTPException):
        # Reading the body can fail too, if the connection is cut.
        return None
    code = body.get("code") if isinstance(body, dict) else None
    return code if isinstance(code, str) and code else None


def is_retryable_status(error: HttpError) -> bool:
    """Whether `error` is an explicit retryable HTTP status (429/5xx), not a client timeout."""
    return error.status in RETRY_CODES


def retry_after_seconds(
    headers: Mapping[str, str],
    *,
    cap: float = MAX_RETRY_AFTER,
    now: Callable[[], datetime.datetime] | None = None,
) -> float | None:
    """Retry-After wait in seconds (numeric or HTTP-date), capped at `cap`; None if unreadable."""
    raw = headers.get("retry-after")
    if raw is None:
        return None
    value = raw.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            target = email.utils.parsedate_to_datetime(value)
        except (OverflowError, TypeError, ValueError):
            return None
        if target.tzinfo is None:
            target = target.replace(tzinfo=datetime.UTC)
        current = (now or (lambda: datetime.datetime.now(datetime.UTC)))()
        seconds = max(0.0, (target - current).total_seconds())
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, cap)


def retry_delay(error: HttpError, attempt: int, backoff: Sequence[float] = BACKOFF) -> float:
    """Seconds to wait before retry `attempt`: Retry-After if valid, else `backoff`."""
    suggested = retry_after_seconds(error.headers)
    if suggested is not None:
        return suggested
    return float(backoff[min(attempt, len(backoff) - 1)])


def with_retries[T](
    call: Callable[[], T],
    *,
    retries: int,
    backoff: Sequence[float] = BACKOFF,
    retry_on: Callable[[HttpError], bool] | None = None,
    sleep: Callable[[float], object] | None = None,
    on_retry: Callable[[HttpError], object] | None = None,
) -> T:
    """`call()`, tried again up to `retries` times while `retry_on` (default: transient) holds.

    `on_retry` sees each failure that will be retried, so a failure that a retry recovers
    still leaves a trace; the last failure is raised instead.
    """
    if retries < 0:
        raise ValueError("retries must be zero or more")
    if retries > 0 and not backoff:
        raise ValueError("backoff must not be empty when retries > 0")
    should_retry = retry_on or (lambda error: error.transient)
    attempt = 0
    while True:
        try:
            return call()
        except HttpError as error:
            if not should_retry(error) or attempt == retries:
                raise
            if on_retry is not None:
                on_retry(error)
            (sleep or time.sleep)(retry_delay(error, attempt, backoff))
            attempt += 1
