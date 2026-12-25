"""POSTs reuse their connections: a real server on this machine, over plain HTTP."""

import datetime
import http.client
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from cic_dashboard import http_json
from cic_dashboard.http_json import IDLE_SECONDS, MAX_IDLE, Connections, HttpError


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        server: Any = self.server
        body = self.rfile.read(int(self.headers["Content-Length"]))
        server.seen.append((self.client_address[1], self.path, body, self.headers["X-Key"]))
        if self.path == "/hangs":
            server.release.wait(5)
            self.close_connection = True
            return
        answer = b'{"code": "Throttling"}' if self.path == "/busy" else b'{"ok": true}'
        cut = self.path in {"/cut", "/cut-error"}
        status = {"/busy": 429, "/cut-error": 401}.get(self.path, 200)
        self.send_response(status)
        self.send_header("Content-Length", str(len(answer) + (50 if cut else 0)))
        if self.path == "/last":
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(answer)
        # Closed without a word, as a server does with a connection idle for too long.
        self.close_connection = cut or self.path in {"/last", "/drops"}

    def log_message(self, format: str, *args: Any) -> None:
        pass


class Server(ThreadingHTTPServer):
    # With the default of 5 waiting, macOS resets some of the connections opened at once.
    request_queue_size = 128


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    running: Any = Server(("127.0.0.1", 0), Handler)
    running.seen, running.release, running.now = [], threading.Event(), 0.0
    monkeypatch.setattr(
        http_json,
        "CONNECTIONS",
        Connections(http.client.HTTPConnection, clock=lambda: running.now),
    )
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield running
    running.release.set()
    http_json.CONNECTIONS = Connections()
    running.shutdown()
    running.server_close()


def post(server: Any, path: str = "/x", timeout: float = 5) -> Any:
    url = f"http://127.0.0.1:{server.server_port}{path}"
    return http_json.post_json(url, {"a": 1}, headers={"X-Key": "k"}, timeout=timeout)


def connections_used(server: Any) -> int:
    return len({port for port, *_ in server.seen})


def test_calls_in_a_row_share_one_connection(server: Any) -> None:
    answers = [post(server), post(server, "/y?z=1"), post(server)]
    assert answers == [{"ok": True}] * 3
    assert connections_used(server) == 1
    assert [(path, body, key) for _, path, body, key in server.seen] == [
        ("/x", b'{"a": 1}', "k"),
        ("/y?z=1", b'{"a": 1}', "k"),
        ("/x", b'{"a": 1}', "k"),
    ]


def test_an_error_answer_keeps_its_code_and_the_connection(server: Any) -> None:
    with pytest.raises(HttpError) as error:
        post(server, "/busy")
    assert (error.value.status, error.value.code, error.value.transient) == (
        429,
        "Throttling",
        True,
    )
    post(server)
    assert connections_used(server) == 1


@pytest.mark.parametrize(
    ("path", "status", "transient"), [("/cut-error", 401, False), ("/cut", None, True)]
)
def test_a_cut_answer_keeps_its_status_only_if_it_is_an_error(
    server: Any, path: str, status: int | None, transient: bool
) -> None:
    with pytest.raises(HttpError) as error:
        post(server, path)
    assert (error.value.status, error.value.transient) == (status, transient)
    assert post(server) == {"ok": True}
    assert connections_used(server) == 2


@pytest.mark.parametrize("path", ["/drops", "/last"])
def test_a_connection_the_server_closed_is_replaced(server: Any, path: str) -> None:
    post(server, path)
    assert post(server) == {"ok": True}
    assert connections_used(server) == 2
    # Answered once each: the second was sent again only because it never arrived.
    assert len(server.seen) == 2


def test_an_old_connection_is_not_trusted(server: Any) -> None:
    post(server)
    server.now += IDLE_SECONDS + 1
    post(server)
    assert connections_used(server) == 2


def test_a_timeout_is_not_sent_again_and_its_connection_is_dropped(server: Any) -> None:
    post(server)
    with pytest.raises(HttpError) as error:
        post(server, "/hangs", timeout=0.2)
    assert error.value.transient
    assert [path for _, path, *_ in server.seen] == ["/x", "/hangs"]
    assert post(server) == {"ok": True}
    assert connections_used(server) == 2


def test_threads_never_share_a_connection_at_once(server: Any) -> None:
    calls = [threading.Thread(target=post, args=(server,)) for _ in range(3 * MAX_IDLE)]
    for call in calls:
        call.start()
    for call in calls:
        call.join()
    assert len(server.seen) == 3 * MAX_IDLE
    assert all(len(idle) <= MAX_IDLE for idle in http_json.CONNECTIONS._idle.values())


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({}, None),
        ({"retry-after": "0.5"}, 0.5),
        ({"retry-after": " 10 "}, http_json.MAX_RETRY_AFTER),
        ({"retry-after": "-1"}, None),
        ({"retry-after": "nan"}, None),
        ({"retry-after": "not-a-date"}, None),
    ],
)
def test_retry_after_seconds_parses_and_caps_numeric_values(
    headers: dict[str, str], expected: float | None
) -> None:
    assert http_json.retry_after_seconds(headers) == expected


def test_retry_after_seconds_parses_http_date_headers() -> None:
    now = datetime.datetime(2026, 10, 21, 7, 28, 0, tzinfo=datetime.UTC)
    soon = {"retry-after": "Wed, 21 Oct 2026 07:28:01 GMT"}
    later = {"retry-after": "Wed, 21 Oct 2026 07:28:30 GMT"}
    past = {"retry-after": "Wed, 21 Oct 2026 07:27:55 GMT"}
    overflow = {"retry-after": f"Wed, 21 Oct {'9' * 25} 07:28:00 GMT"}
    assert http_json.retry_after_seconds(soon, now=lambda: now) == 1.0
    assert http_json.retry_after_seconds(later, now=lambda: now) == http_json.MAX_RETRY_AFTER
    assert http_json.retry_after_seconds(past, now=lambda: now) == 0.0
    assert http_json.retry_after_seconds(overflow, now=lambda: now) is None


def test_with_retries_uses_retry_after_and_custom_backoff() -> None:
    attempts = 0
    waits: list[float] = []

    def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise HttpError(status=429, transient=True, headers={"retry-after": "0.5"})
        if attempts == 2:
            raise HttpError(status=503, transient=True)
        return "ok"

    result = http_json.with_retries(flaky, retries=2, backoff=(0.2, 0.4), sleep=waits.append)
    assert result == "ok"
    assert waits == [0.5, 0.4]


def test_with_retries_can_restrict_retries_to_http_status_codes() -> None:
    attempts = 0

    def timed_out() -> str:
        nonlocal attempts
        attempts += 1
        raise HttpError(reason="TimeoutError", transient=True)

    with pytest.raises(HttpError, match="TimeoutError"):
        http_json.with_retries(
            timed_out, retries=2, backoff=(0.1,), retry_on=http_json.is_retryable_status
        )
    assert attempts == 1


def test_with_retries_rejects_empty_backoff_when_retrying() -> None:
    with pytest.raises(ValueError, match="backoff"):
        http_json.with_retries(lambda: "ok", retries=1, backoff=())
