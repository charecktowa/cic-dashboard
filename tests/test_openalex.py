"""cic-openalex talks to the API without a network: urlopen is replaced by fixed answers."""

import email.message
import http.client
import io
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl
import pytest

from cic_dashboard.http_json import HttpError
from cic_pipeline import openalex


@dataclass
class FakeApi:
    """Answers in order (a dict or an exception), what openalex.get() sent, and a clock.

    The clock only moves with sleep(), so the waits do not depend on real time.
    """

    replies: list[dict | Exception] = field(default_factory=list)
    requests: list[urllib.request.Request] = field(default_factory=list)
    sleeps: list[float] = field(default_factory=list)
    now: float = 1000.0

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeApi:
    fake = FakeApi()

    def urlopen(request: urllib.request.Request, timeout: float) -> io.BytesIO:
        fake.requests.append(request)
        reply = fake.replies.pop(0) if fake.replies else {}
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    # openalex uses the fake clock instead of the time module; no pause between calls unless
    # a test asks for one.
    monkeypatch.setattr(openalex, "time", fake)
    monkeypatch.setattr(openalex, "throttle", openalex.Throttle(0))
    return fake


def http_error(code: int, **headers: str) -> urllib.error.HTTPError:
    message = email.message.Message()
    for name, value in headers.items():
        message[name] = value
    return urllib.error.HTTPError(openalex.API, code, "error", message, None)


def test_the_key_goes_in_a_header_not_the_url(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENALEX_API_KEY", "llave-de-prueba")
    openalex.get("/authors", search="Ana López")
    (request,) = api.requests
    assert request.get_header("Authorization") == "Bearer llave-de-prueba"
    assert "llave-de-prueba" not in request.full_url


def test_without_a_key_there_is_no_authorization(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As in .env.example: the variable exists but is empty.
    monkeypatch.setenv("OPENALEX_API_KEY", "")
    openalex.get("/authors", search="Ana López")
    (request,) = api.requests
    assert request.get_header("Authorization") is None


@pytest.mark.parametrize(
    "failure",
    [
        http_error(429),
        http_error(503),
        urllib.error.URLError("sin red"),
        # The connection drops or goes silent halfway through the answer.
        http.client.IncompleteRead(b"{"),
        TimeoutError("lectura"),
        ConnectionResetError("cortada"),
    ],
)
def test_passing_failures_are_retried(api: FakeApi, failure: Exception) -> None:
    api.replies = [failure, {"results": []}]
    assert openalex.get("/authors") == {"results": []}
    assert len(api.requests) == 2
    assert api.sleeps == [openalex.BACKOFF[0]]


def test_retries_stop_after_the_backoff(api: FakeApi) -> None:
    api.replies = [http_error(503)] * (len(openalex.BACKOFF) + 1)
    with pytest.raises(HttpError):
        openalex.get("/authors")
    assert len(api.requests) == len(openalex.BACKOFF) + 1
    assert api.sleeps == list(openalex.BACKOFF)


def test_a_bad_request_is_not_retried(api: FakeApi) -> None:
    api.replies = [http_error(404)]
    with pytest.raises(HttpError):
        openalex.get("/authors/A0")
    assert len(api.requests) == 1
    assert not api.sleeps


@pytest.mark.parametrize("header", ["X-RateLimit-Remaining", "x-ratelimit-remaining"])
def test_an_exhausted_daily_budget_stops_at_once(api: FakeApi, header: str) -> None:
    # HTTP header names ignore case: a proxy may send them in lowercase.
    api.replies = [http_error(429, **{header: "0"})]
    with pytest.raises(SystemExit, match="daily budget"):
        openalex.get("/authors")
    assert len(api.requests) == 1


def test_an_exhausted_budget_on_the_last_attempt_still_says_so(api: FakeApi) -> None:
    exhausted = http_error(429, **{"X-RateLimit-Remaining": "0"})
    api.replies = [*[http_error(503)] * len(openalex.BACKOFF), exhausted]
    with pytest.raises(SystemExit, match="daily budget"):
        openalex.get("/authors")
    assert len(api.requests) == len(openalex.BACKOFF) + 1


def test_calls_are_spaced_out(api: FakeApi, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openalex, "throttle", openalex.Throttle(0.2))
    openalex.get("/authors")
    openalex.get("/authors")
    # The clock did not move between the two calls: the second waits the full interval.
    assert api.sleeps == [pytest.approx(0.2)]


# A candidate match would accept as "auto" (name and IPN affiliation): if it ends up
# as "revisar", it is only because its id clashes with another row's.
CONFIDENT_LUIS = {
    "id": "https://openalex.org/A9",
    "display_name": "Luis Pérez",
    "last_known_institutions": [{"display_name": "Instituto Politécnico Nacional"}],
}


def test_match_keeps_rows_reviewed_by_hand(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pl.DataFrame({"person": ["Ana López", "Luis Pérez"], "lab": ["IA", "IA"]}).write_parquet(
        tmp_path / "people.parquet"
    )
    mapping = tmp_path / "openalex_authors.csv"
    mapping.write_text(
        "person,openalex_ids,display_name,works_count,institution,status\n"
        "Ana López,A9,Ana López,12,Instituto Politécnico Nacional,corregido\n"
        "Luis Pérez,A1,Luis Pérez,3,,auto\n"
    )
    monkeypatch.setattr(openalex, "DATA", tmp_path)
    monkeypatch.setattr(openalex, "MAPPING", mapping)
    # OpenAlex proposes for Luis the same author Ana already has as corrected.
    api.replies = [{"results": [CONFIDENT_LUIS]}]

    openalex.match()

    rows = {row["person"]: row for row in openalex.read_mapping()}
    assert rows["Ana López"]["openalex_ids"] == "A9"
    assert rows["Ana López"]["status"] == "corregido"
    assert rows["Luis Pérez"]["status"] == "revisar"
    # Only Luis was searched: the corrected row is not queried again.
    assert len(api.requests) == 1
    assert "Luis" in api.requests[0].full_url


def test_fetch_counts_every_work_by_venue(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mapping = tmp_path / "openalex_authors.csv"
    mapping.write_text(
        "person,openalex_ids,display_name,works_count,institution,status\n"
        "Ana López,A9,Ana López,12,Instituto Politécnico Nacional,auto\n"
    )
    pl.DataFrame({"person": ["Ana López"], "lab": ["IA"]}).write_parquet(
        tmp_path / "people.parquet"
    )
    monkeypatch.setattr(openalex, "DATA", tmp_path)
    monkeypatch.setattr(openalex, "MAPPING", mapping)
    ieee = {"key": "https://openalex.org/S1", "key_display_name": "IEEE Access", "count": 7}
    api.replies = [
        {
            "works_count": 12,
            "cited_by_count": 40,
            "summary_stats": {"h_index": 3},
            "counts_by_year": [{"year": 2024, "works_count": 2, "cited_by_count": 5}],
        },
        {
            "group_by": [
                {"key": "https://openalex.org/S1", "key_display_name": "IEEE Access", "count": 7},
                {"key": "https://openalex.org/S2", "key_display_name": "", "count": 2},
            ]
        },
        {"results": []},
        # The whole CIC's venues, then their lab's, then the abstracts page.
        {"group_by": [ieee]},
        {"group_by": [ieee]},
        {"results": [], "meta": {}},
    ]

    openalex.fetch()

    cic = pl.read_parquet(tmp_path / "openalex_cic_venues.parquet")
    assert cic.to_dicts() == [
        {"lab": None, "venue": "IEEE Access", "works": 7},
        {"lab": "IA", "venue": "IEEE Access", "works": 7},
    ]
    venues = pl.read_parquet(tmp_path / "openalex_venues.parquet")
    assert venues.to_dicts() == [{"person": "Ana López", "venue": "IEEE Access", "works": 7}]
    grouped = next(r for r in api.requests if "group_by" in r.full_url)
    # This person's works, minus the theses, which are never published.
    assert "author.id%3AA9" in grouped.full_url
    assert "dissertation" in grouped.full_url
    # Only publication venues: no repositories like arXiv or SSRN.
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(grouped.full_url).query)
    assert "primary_location.source.type:journal|conference|book series" in query["filter"][0]


def test_match_compares_each_id_of_a_split_profile(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pl.DataFrame({"person": ["Ana López", "Luis Pérez"], "lab": ["IA", "IA"]}).write_parquet(
        tmp_path / "people.parquet"
    )
    mapping = tmp_path / "openalex_authors.csv"
    # Ana is split across two OpenAlex profiles.
    mapping.write_text(
        "person,openalex_ids,display_name,works_count,institution,status\n"
        "Ana López,A7|A9,Ana López,12,Instituto Politécnico Nacional,corregido\n"
    )
    monkeypatch.setattr(openalex, "DATA", tmp_path)
    monkeypatch.setattr(openalex, "MAPPING", mapping)
    api.replies = [{"results": [CONFIDENT_LUIS]}]

    openalex.match()

    rows = {row["person"]: row for row in openalex.read_mapping()}
    assert rows["Luis Pérez"]["status"] == "revisar"
    assert rows["Ana López"]["status"] == "corregido"


def test_cic_venues_count_a_shared_work_once(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pl.DataFrame(
        {"person": ["Ana López", "Luis Pérez", "Externa"], "lab": ["IA", "Redes", None]}
    ).write_parquet(tmp_path / "people.parquet")
    monkeypatch.setattr(openalex, "DATA", tmp_path)
    mapping = [
        # Ana is split across two profiles; one is repeated by mistake in another row.
        {"person": "Ana López", "openalex_ids": "A7|A9"},
        {"person": "Luis Pérez", "openalex_ids": "A1|A9"},
        # Neither an external person nor someone who left the CIC counts.
        {"person": "Externa", "openalex_ids": "A5"},
        {"person": "Se fue", "openalex_ids": "A6"},
    ]

    def ieee(works: int) -> dict:
        return {"group_by": [{"key": "S1", "key_display_name": "IEEE Access", "count": works}]}

    # OpenAlex already counts Ana and Luis's work once: the CIC has 5, not 3 + 4.
    api.replies = [ieee(5), ieee(3), ieee(4)]

    rows = openalex.cic_venue_counts(mapping)

    # Each group keeps the count OpenAlex gave it, without adding its people's.
    assert rows == [
        {"lab": None, "venue": "IEEE Access", "works": 5},
        {"lab": "IA", "venue": "IEEE Access", "works": 3},
        {"lab": "Redes", "venue": "IEEE Access", "works": 4},
    ]

    # One query per group, each with the whole group's ids and no repeats: OpenAlex
    # counts a work signed by several of them once.
    filters = [
        urllib.parse.parse_qs(urllib.parse.urlsplit(r.full_url).query)["filter"][0]
        for r in api.requests
    ]
    assert [f.split(",")[0] for f in filters] == [
        "author.id:A7|A9|A1",
        "author.id:A7|A9",
        "author.id:A1|A9",
    ]


def test_cic_venues_refuse_more_ids_than_a_filter_takes(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pl.DataFrame({"person": ["Ana López"], "lab": ["IA"]}).write_parquet(
        tmp_path / "people.parquet"
    )
    monkeypatch.setattr(openalex, "DATA", tmp_path)
    ids = "|".join(f"A{i}" for i in range(openalex.MAX_FILTER_VALUES + 1))
    with pytest.raises(SystemExit, match="up to 100"):
        openalex.cic_venue_counts([{"person": "Ana López", "openalex_ids": ids}])
    assert not api.requests


def test_a_failed_fetch_keeps_the_previous_files(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mapping = tmp_path / "openalex_authors.csv"
    mapping.write_text(
        "person,openalex_ids,display_name,works_count,institution,status\n"
        "Ana López,A9,Ana López,12,Instituto Politécnico Nacional,auto\n"
    )
    pl.DataFrame({"person": ["Ana López"], "lab": ["IA"]}).write_parquet(
        tmp_path / "people.parquet"
    )
    previous = tmp_path / "openalex_authors.parquet"
    previous.write_bytes(b"instantanea anterior")
    monkeypatch.setattr(openalex, "DATA", tmp_path)
    monkeypatch.setattr(openalex, "MAPPING", mapping)
    # The person is fetched in full, but the CIC query runs out of budget.
    api.replies = [
        {"works_count": 12, "cited_by_count": 40},
        {"group_by": []},
        {"results": []},
        http_error(429, **{"X-RateLimit-Remaining": "0"}),
    ]

    with pytest.raises(SystemExit):
        openalex.fetch()

    assert previous.read_bytes() == b"instantanea anterior"
    assert sorted(p.name for p in tmp_path.glob("openalex_*.parquet")) == [
        "openalex_authors.parquet"
    ]


def test_a_failed_write_keeps_all_six_previous_files(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # All six tables are read together: a failure on one file must not leave new ones next to
    # old ones.
    mapping = tmp_path / "openalex_authors.csv"
    mapping.write_text(
        "person,openalex_ids,display_name,works_count,institution,status\n"
        "Ana López,A9,Ana López,12,Instituto Politécnico Nacional,auto\n"
    )
    pl.DataFrame({"person": ["Ana López"], "lab": ["IA"]}).write_parquet(
        tmp_path / "people.parquet"
    )
    names = ["authors", "years", "works", "abstracts", "venues", "cic_venues"]
    for name in names:
        pl.DataFrame({"v": [1]}).write_parquet(tmp_path / f"openalex_{name}.parquet")
    monkeypatch.setattr(openalex, "DATA", tmp_path)
    monkeypatch.setattr(openalex, "MAPPING", mapping)
    api.replies = [
        {"works_count": 12, "cited_by_count": 40},
        {"group_by": []},
        {"results": []},
        {"group_by": []},  # the lab
        {"group_by": []},  # the whole CIC
        {"results": [], "meta": {}},  # abstracts
    ]
    original = pl.DataFrame.write_parquet

    def fail_on_works(frame: pl.DataFrame, path: Path, **kwargs: object) -> None:
        if Path(path).stem == "openalex_works":
            raise OSError("disk full")
        original(frame, path)

    monkeypatch.setattr(pl.DataFrame, "write_parquet", fail_on_works)
    with pytest.raises(OSError, match="disk full"):
        openalex.fetch()

    for name in names:
        assert pl.read_parquet(tmp_path / f"openalex_{name}.parquet").columns == ["v"], name


def test_no_linked_profiles_still_publish_tables_the_pages_can_read(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mapping = tmp_path / "openalex_authors.csv"
    mapping.write_text("person,openalex_ids,display_name,works_count,institution,status\n")
    pl.DataFrame({"person": ["Ana López"], "lab": ["IA"]}).write_parquet(
        tmp_path / "people.parquet"
    )
    monkeypatch.setattr(openalex, "DATA", tmp_path)
    monkeypatch.setattr(openalex, "MAPPING", mapping)
    openalex.fetch()
    published = sorted(tmp_path.glob("openalex_*.parquet"))
    assert len(published) == 6
    for path in published:
        frame = pl.read_parquet(path)
        assert frame.is_empty()
        assert {"person", "lab", "abstract"} & set(frame.columns), path.name


def test_reconstruct_abstract_strips_prefix_urls_and_short_stubs() -> None:
    inverted = {
        "Abstract:": [0],
        "This": [1],
        "paper": [2],
        "trains": [3],
        "neural": [4],
        "networks": [5],
        "for": [6],
        "medical": [7],
        "images": [8],
        "using": [9],
        "clinical": [10],
        "data": [11],
        "https://example.org/code": [12],
        "and": [13],
        "validation.": [14],
    }
    text = openalex.reconstruct_abstract(inverted)
    assert text == (
        "This paper trains neural networks for medical images using clinical data and validation."
    )
    assert "https://" not in text
    assert openalex.reconstruct_abstract({"Too": [0], "short": [1]}) == ""
    assert openalex.reconstruct_abstract(None) == ""


def test_fetch_abstracts_paginates_deduplicates_and_maps_people(api: FakeApi) -> None:
    long_inv = {f"word{i}": [i] for i in range(12)}
    work_a = {
        "id": "https://openalex.org/W1",
        "title": "Deep learning for seismic signals",
        "publication_year": 2024,
        "type": "article",
        "doi": "https://doi.org/10.1000/w1",
        "cited_by_count": 15,
        "primary_location": {"source": {"display_name": "IEEE Access"}},
        "abstract_inverted_index": long_inv,
        "topics": [{"display_name": "Seismology"}, {"display_name": "Deep Learning"}],
        "authorships": [
            {"author": {"id": "https://openalex.org/A1"}},
            {"author": {"id": "https://openalex.org/A2"}},
        ],
    }
    work_b = {
        "id": "https://openalex.org/W2",
        "title": "Topics only paper",
        "publication_year": 2023,
        "type": "conference-paper",
        "abstract_inverted_index": None,
        "topics": [{"display_name": "Computer Vision"}],
        "authorships": [{"author": {"id": "https://openalex.org/A2"}}],
    }
    api.replies = [
        {"results": [work_a], "meta": {"next_cursor": "C2"}},
        {"results": [work_a, work_b], "meta": {"next_cursor": None}},
    ]
    mapping = [
        {"person": "Ana López", "openalex_ids": "A1"},
        {"person": "Luis Pérez", "openalex_ids": "A2"},
    ]

    rows = openalex.fetch_abstracts(mapping)

    assert len(rows) == 2
    assert rows[0]["title"] == "Deep learning for seismic signals"
    assert rows[0]["people"] == ["Ana López", "Luis Pérez"]
    assert rows[0]["topics"] == "Seismology · Deep Learning"
    assert rows[0]["abstract"].startswith("word0 word1")
    assert rows[1]["title"] == "Topics only paper"
    assert rows[1]["abstract"] == ""
    assert rows[1]["people"] == ["Luis Pérez"]
    assert len(api.requests) == 2
    assert "cursor=C2" in api.requests[1].full_url


def test_fetch_abstracts_chunks_more_than_max_filter_values(api: FakeApi) -> None:
    mapping = [
        {"person": f"Person {i}", "openalex_ids": f"A{i}"}
        for i in range(openalex.MAX_FILTER_VALUES + 5)
    ]
    late_work = {
        "id": "https://openalex.org/W-late",
        "title": "Work from the second chunk",
        "publication_year": 2025,
        "type": "article",
        "abstract_inverted_index": {f"term{i}": [i] for i in range(12)},
        "topics": [{"display_name": "AI"}],
        "authorships": [{"author": {"id": "https://openalex.org/A104"}}],
    }
    api.replies = [
        {"results": [], "meta": {"next_cursor": None}},
        {"results": [late_work], "meta": {"next_cursor": None}},
    ]

    rows = openalex.fetch_abstracts(mapping)
    assert len(api.requests) == 2
    filters = [
        urllib.parse.parse_qs(urllib.parse.urlsplit(req.full_url).query)["filter"][0]
        for req in api.requests
    ]
    first_ids = filters[0].split(",", 1)[0].removeprefix("author.id:").split("|")
    second_ids = filters[1].split(",", 1)[0].removeprefix("author.id:").split("|")
    assert first_ids == [f"A{i}" for i in range(openalex.MAX_FILTER_VALUES)]
    assert second_ids == [f"A{i}" for i in range(openalex.MAX_FILTER_VALUES, len(mapping))]
    assert len(rows) == 1
    assert rows[0]["title"] == "Work from the second chunk"
    assert rows[0]["people"] == ["Person 104"]
