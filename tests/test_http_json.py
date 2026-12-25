"""POSTs reuse their connections: a real server on this machine, over plain HTTP."""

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
        self.send_response(429 if self.path == "/busy" else 200)
        self.send_header("Content-Length", str(len(answer)))
        if self.path == "/last":
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(answer)
        # Closed without a word, as a server does with a connection idle for too long.
        self.close_connection = self.path in {"/last", "/drops"}

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    running: Any = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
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
