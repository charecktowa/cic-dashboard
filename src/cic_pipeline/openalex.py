"""Links CIC research staff to OpenAlex and fetches their metrics and works.

Two steps, both on your machine (the VPS never calls OpenAlex):

    uv run --env-file .env cic-openalex match   # proposes one author per person
    # review openalex_authors.csv by hand: fix ids, delete the wrong ones
    uv run --env-file .env cic-openalex fetch   # metrics and works of the reviewed rows

OpenAlex data is CC0 (public domain). With OPENALEX_API_KEY in .env the daily budget is
larger; without it there is still enough for a few dozen people.

The CSV's status values (auto, revisar, sin coincidencia, corregido) stay in Spanish: they
are data in a file reviewed by hand.
"""

import csv
import os
import re
import sys
import time
import urllib.parse
from collections import Counter
from typing import Any

import polars as pl

from cic_dashboard import http_json
from cic_dashboard.config import REPO_ROOT, data_dir
from cic_dashboard.domain import HIDDEN_WORK_TYPES
from cic_dashboard.http_json import HttpError
from cic_dashboard.text import words
from cic_pipeline.storage import publish, snapshot_lock

DATA = data_dir()
# Versioned at the repository root so manual corrections are never lost.
MAPPING = REPO_ROOT / "openalex_authors.csv"
API = "https://api.openalex.org"
WORKS_PATH = "/works"
TOP_WORKS = 25
# Sources that are publication venues. Repositories (arXiv, SSRN, LA Referencia) and
# e-book platforms (Springer eBooks) are left out.
VENUE_TYPES = ("journal", "conference", "book series")
# OpenAlex accepts up to 100 values joined with "|" in a single filter.
MAX_FILTER_VALUES = 100
IPN_NAMES = ("instituto politecnico nacional", "national polytechnic institute")
FIELDS = ["person", "openalex_ids", "display_name", "works_count", "institution", "status"]
# Status of a row reviewed by hand: match leaves it alone.
REVIEWED = "corregido"
# One call every 0.2 s: well under OpenAlex's limit (10 per second without a key, 30 with one).
MIN_INTERVAL = 0.2
# Waits before each retry (http_json's); if the last one fails too, the error propagates.
# A 429, a 5xx, a network failure or a truncated answer are retried.
BACKOFF = http_json.BACKOFF
TIMEOUT = 30
AUTHOR_SCHEMA = {
    "person": pl.String,
    "openalex_ids": pl.String,
    "works_count": pl.Int64,
    "cited_by_count": pl.Int64,
    "h_index": pl.Int64,
    "i10_index": pl.Int64,
    "topics": pl.String,
}
YEAR_SCHEMA = {"person": pl.String, "year": pl.Int64, "works": pl.Int64, "citations": pl.Int64}
WORK_SCHEMA = {
    "person": pl.String,
    "title": pl.String,
    "year": pl.Int64,
    "type": pl.String,
    "venue": pl.String,
    "doi": pl.String,
    "cited_by_count": pl.Int64,
    "is_oa": pl.Boolean,
}
ABSTRACT_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "title": pl.String,
    "year": pl.Int64,
    "type": pl.String,
    "venue": pl.String,
    "doi": pl.String,
    "cited_by_count": pl.Int64,
    "abstract": pl.String,
    "topics": pl.String,
    "people": pl.List(pl.String),
}
ABSTRACT_PAGE_SIZE = 200
ABSTRACT_MIN_WORDS = 10
ABSTRACT_TOPICS = 3
ABSTRACT_SELECT = (
    "id,title,publication_year,type,doi,cited_by_count,"
    "primary_location,abstract_inverted_index,topics,authorships"
)
# Leading label some publishers embed inside the inverted index ("Abstract:", "Resumen.").
ABSTRACT_PREFIX = re.compile(r"^(?:abstract|resumen)\s*[:.\-–—]?\s*", re.IGNORECASE)
# Bare links inside abstracts would trip the chat's LINK check if repeated verbatim; the
# work's DOI lives in its own column instead.
ABSTRACT_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


class Throttle:
    """Spaces calls at least `interval` seconds apart, measured from the previous one."""

    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.last = float("-inf")

    def wait(self) -> None:
        pause = self.last + self.interval - time.monotonic()
        if pause > 0:
            time.sleep(pause)
        self.last = time.monotonic()


throttle = Throttle(MIN_INTERVAL)


def stop_if_out_of_budget(error: HttpError) -> None:
    """A 429 with nothing left for today will not pass by retrying: stop at once."""
    if error.status == 429 and error.headers.get("x-ratelimit-remaining") == "0":
        raise SystemExit(
            "OpenAlex's daily budget is spent; it renews at midnight UTC. "
            "A free key in OPENALEX_API_KEY multiplies it."
        )


def get(path: str, **params: str | int) -> dict[str, Any]:
    """A call to the OpenAlex API, with the key if it is in the environment.

    The key goes in the header, not the URL: an error or a log shows the URL. Transient
    failures are retried with growing waits (BACKOFF).
    """
    key = os.environ.get("OPENALEX_API_KEY")
    headers = {"User-Agent": "cic-dashboard", **({"Authorization": f"Bearer {key}"} if key else {})}
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"

    def attempt() -> dict[str, Any]:
        throttle.wait()
        return http_json.get_json(url, headers=headers, timeout=TIMEOUT)

    try:
        # time.sleep looked up on each call, so tests can swap the clock.
        return http_json.with_retries(
            attempt,
            retries=len(BACKOFF),
            sleep=lambda seconds: time.sleep(seconds),
            on_retry=stop_if_out_of_budget,
        )
    except HttpError as error:
        # The last attempt is not retried, so on_retry never saw it.
        stop_if_out_of_budget(error)
        raise


def is_ipn(author: dict[str, Any]) -> bool:
    institutions = [
        i.get("display_name") or "" for i in author.get("last_known_institutions") or []
    ]
    institutions += [
        (a.get("institution") or {}).get("display_name") or ""
        for a in author.get("affiliations") or []
    ]
    return any(" ".join(words(name)) in IPN_NAMES for name in institutions)


def name_score(person: str, author: dict[str, Any]) -> float:
    """The share of the CIC name's words that appear in the OpenAlex name."""
    wanted = set(words(person))
    names = [author.get("display_name") or ""] + (author.get("display_name_alternatives") or [])
    # Each name on its own: joining every variant would inflate the score.
    return max((len(wanted & set(words(name))) / max(len(wanted), 1) for name in names), default=0)


def match() -> None:
    """Proposes, for each CIC researcher, their most likely OpenAlex author.

    Rows marked `corregido` by hand are kept as they are and not searched again: running
    match again never undoes a correction.
    """
    people = pl.read_parquet(DATA / "people.parquet").drop_nulls("lab")["person"].to_list()
    rows = [row for row in read_mapping() if row["status"] == REVIEWED]
    reviewed = {row["person"] for row in rows}
    for person in sorted(set(people) - reviewed):
        rows.append(propose(person))
        print(f"{rows[-1]['status']:>16}  {person}  →  {rows[-1].get('display_name', '')}")
    # Two CIC people with the same OpenAlex author: at least one is wrong. A row can hold
    # several ids, so they are counted one by one.
    claims = Counter(author_id for row in rows for author_id in set(split_ids(row)))
    for row in rows:
        if row["status"] != REVIEWED and any(claims[i] > 1 for i in split_ids(row)):
            row["status"] = "revisar"
    with MAPPING.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["person"]))
    print(f"\nReview {MAPPING.name}: fix the ids marked 'revisar' and delete the wrong ones.")


def propose(person: str) -> dict[str, Any]:
    """The most likely OpenAlex author for a person, as a CSV row."""
    candidates = get("/authors", search=person, per_page=10)["results"]
    scored = sorted(
        candidates,
        key=lambda a: (is_ipn(a), name_score(person, a), a.get("works_count", 0)),
        reverse=True,
    )
    if not scored:
        return {"person": person, "status": "sin coincidencia"}
    best = scored[0]
    institution = (best.get("last_known_institutions") or [{}])[0].get("display_name", "")
    confident = is_ipn(best) and name_score(person, best) >= 0.75
    return {
        "person": person,
        "openalex_ids": best["id"].rsplit("/", 1)[-1],
        "display_name": best.get("display_name", ""),
        "works_count": best.get("works_count", 0),
        "institution": institution,
        "status": "auto" if confident else "revisar",
    }


def split_ids(row: dict[str, Any]) -> list[str]:
    """A row's OpenAlex ids: a person split across several profiles holds "A1|A2"."""
    return [i.strip() for i in (row.get("openalex_ids") or "").split("|") if i.strip()]


def read_mapping() -> list[dict[str, str]]:
    """The rows of openalex_authors.csv; none if it does not exist yet."""
    if not MAPPING.exists():
        return []
    with MAPPING.open(newline="") as file:
        return list(csv.DictReader(file))


def works_filter(ids: list[str]) -> str:
    """The works of these OpenAlex authors, without the hidden types (theses)."""
    return f"author.id:{'|'.join(ids)}" + "".join(f",type:!{t}" for t in HIDDEN_WORK_TYPES)


def venue_groups(ids: list[str]) -> list[tuple[str, int]]:
    """These authors' works per journal or conference: (name, works).

    A single grouped query brings up to 200 venues, from the one with most works down, and
    counts a work signed by several of these authors once. Only VENUE_TYPES count; works
    without a venue form no group.
    """
    venues_only = f",primary_location.source.type:{'|'.join(VENUE_TYPES)}"
    groups = get(
        WORKS_PATH, filter=works_filter(ids) + venues_only, group_by="primary_location.source.id"
    )
    return [
        (group["key_display_name"], group["count"])
        for group in groups["group_by"]
        if group["key_display_name"]
    ]


def venue_counts(person: str, ids: list[str]) -> list[dict[str, Any]]:
    """All their works per journal or conference, not only the most cited."""
    return [{"person": person, "venue": v, "works": n} for v, n in venue_groups(ids)]


def cic_venue_counts(mapping: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Works per venue for the whole CIC (null lab) and for each lab.

    Adding up each person's venues would count an article with two CIC authors twice; one
    query with the whole group's ids counts it once. Only current staff with a lab count:
    the CSV keeps people who left or were added by hand, and their record is not the CIC's.
    """
    people = pl.read_parquet(DATA / "people.parquet").drop_nulls("lab")
    labs = dict(people.select("person", "lab").iter_rows())
    groups: dict[str | None, list[str]] = {None: []}
    for row in mapping:
        if row["person"] not in labs:
            continue
        ids = split_ids(row)
        groups[None] += ids
        groups.setdefault(labs[row["person"]], []).extend(ids)
    rows = []
    for lab, ids in groups.items():
        unique = list(dict.fromkeys(ids))
        if len(unique) > MAX_FILTER_VALUES:
            raise SystemExit(
                f"{len(unique)} OpenAlex ids in {lab or 'the CIC'}: the filter accepts up to "
                f"{MAX_FILTER_VALUES}. The query must be split."
            )
        if unique:
            rows += [{"lab": lab, "venue": v, "works": n} for v, n in venue_groups(unique)]
    return rows


def fetch() -> None:
    """Metrics, citations per year, venues, most-cited works and abstracts of reviewed authors.

    All six tables are published together, under data/'s lock: never some from this run
    and others from the previous one.
    """
    with snapshot_lock(DATA):
        publish(fetch_tables(), DATA)


def author_row(person: str, ids: list[str], profiles: list[dict]) -> dict:
    """One openalex_authors row; a person split across several profiles is added up."""
    stats = [p.get("summary_stats") or {} for p in profiles]
    topics = [t["display_name"] for p in profiles for t in (p.get("topics") or [])[:5]]
    return {
        "person": person,
        "openalex_ids": "|".join(ids),
        "works_count": sum(p.get("works_count", 0) for p in profiles),
        "cited_by_count": sum(p.get("cited_by_count", 0) for p in profiles),
        # The h-index does not add up; the main profile's is the best approximation.
        "h_index": max((s.get("h_index", 0) for s in stats), default=0),
        "i10_index": max((s.get("i10_index", 0) for s in stats), default=0),
        "topics": " · ".join(dict.fromkeys(topics)),
    }


def year_rows(person: str, profiles: list[dict]) -> list[dict]:
    """Works and citations per year, one row per profile and year (summed later)."""
    return [
        {
            "person": person,
            "year": year["year"],
            "works": year.get("works_count", 0),
            "citations": year.get("cited_by_count", 0),
        }
        for p in profiles
        for year in p.get("counts_by_year") or []
    ]


def top_works(person: str, ids: list[str]) -> list[dict]:
    """The person's TOP_WORKS most-cited works, across all their profiles."""
    listed = get(
        WORKS_PATH,
        filter=works_filter(ids),
        sort="cited_by_count:desc",
        per_page=TOP_WORKS,
        select="title,publication_year,type,doi,cited_by_count,open_access,primary_location",
    )["results"]
    return [work_row(person, work) for work in listed]


def work_row(person: str, work: dict) -> dict:
    """One openalex_works row."""
    source = ((work.get("primary_location") or {}).get("source") or {}).get("display_name")
    return {
        "person": person,
        "title": work.get("title") or "",
        "year": work.get("publication_year"),
        "type": work.get("type") or "",
        "venue": source or "",
        "doi": work.get("doi") or "",
        "cited_by_count": work.get("cited_by_count", 0),
        "is_oa": bool((work.get("open_access") or {}).get("is_oa")),
    }


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Rebuilds plain text from OpenAlex's inverted index, dropping labels, URLs and stubs."""
    if not inverted_index:
        return ""
    pairs = [
        (position, word)
        for word, positions in inverted_index.items()
        if isinstance(word, str)
        for position in positions
    ]
    if not pairs:
        return ""
    pairs.sort(key=lambda item: item[0])
    cleaned = ABSTRACT_URL.sub("", " ".join(word for _, word in pairs))
    cleaned = ABSTRACT_PREFIX.sub("", " ".join(cleaned.split())).strip()
    return cleaned if len(cleaned.split()) >= ABSTRACT_MIN_WORDS else ""


def author_id_tail(raw: str | None) -> str:
    """The short OpenAlex author id ('A123') from a full URL or bare id."""
    return raw.rsplit("/", 1)[-1].strip() if isinstance(raw, str) and raw.strip() else ""


def abstract_row(work: dict[str, Any], people_by_id: dict[str, set[str]]) -> dict[str, Any] | None:
    """One openalex_abstracts row, or None when the work has neither abstract nor topics."""
    title = (work.get("title") or "").strip()
    if not title:
        return None
    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
    topics = [
        t["display_name"]
        for t in (work.get("topics") or [])[:ABSTRACT_TOPICS]
        if isinstance(t, dict) and t.get("display_name")
    ]
    topics_text = " · ".join(dict.fromkeys(topics))
    if not abstract and not topics_text:
        return None
    source = ((work.get("primary_location") or {}).get("source") or {}).get("display_name")
    matched_people = sorted(
        {
            person
            for authorship in work.get("authorships") or []
            if isinstance(authorship, dict)
            for person in people_by_id.get(
                author_id_tail((authorship.get("author") or {}).get("id")), ()
            )
        }
    )
    return {
        "title": title,
        "year": work.get("publication_year"),
        "type": work.get("type") or "",
        "venue": source or "",
        "doi": work.get("doi") or "",
        "cited_by_count": work.get("cited_by_count", 0),
        "abstract": abstract,
        "topics": topics_text,
        "people": matched_people,
    }


def _collect_page_abstracts(
    results: list[dict[str, Any]], people_by_id: dict[str, set[str]], seen: set[str]
) -> list[dict[str, Any]]:
    """Builds deduplicated abstract rows from one OpenAlex `/works` page."""
    rows: list[dict[str, Any]] = []
    for work in results:
        work_id = work.get("id")
        if isinstance(work_id, str) and work_id:
            if work_id in seen:
                continue
            seen.add(work_id)
        built = abstract_row(work, people_by_id)
        if built is not None:
            rows.append(built)
    return rows


def _fetch_abstract_chunk(
    chunk: list[str], people_by_id: dict[str, set[str]], seen: set[str]
) -> list[dict[str, Any]]:
    """Pages through OpenAlex works for one chunk of author ids, deduplicating by work id."""
    rows: list[dict[str, Any]] = []
    cursor: str | None = "*"
    while cursor:
        page = get(
            WORKS_PATH,
            filter=works_filter(chunk),
            per_page=ABSTRACT_PAGE_SIZE,
            cursor=cursor,
            select=ABSTRACT_SELECT,
        )
        results = page.get("results") or []
        rows.extend(_collect_page_abstracts(results, people_by_id, seen))
        next_cursor = (page.get("meta") or {}).get("next_cursor")
        if not results or not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    return rows


def fetch_abstracts(mapping: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Every non-dissertation work of the mapped authors that has an abstract or topics.

    Queries OpenAlex in chunks of MAX_FILTER_VALUES author ids with cursor pagination and
    deduplicates works across chunks by OpenAlex work id.
    """
    people_by_id: dict[str, set[str]] = {}
    for row in mapping:
        for author_id in split_ids(row):
            people_by_id.setdefault(author_id, set()).add(row["person"])
    unique_ids = list(people_by_id)
    if not unique_ids:
        return []

    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for start in range(0, len(unique_ids), MAX_FILTER_VALUES):
        rows.extend(
            _fetch_abstract_chunk(unique_ids[start : start + MAX_FILTER_VALUES], people_by_id, seen)
        )
    return rows


def fetch_tables() -> dict[str, pl.DataFrame]:
    """The six OpenAlex tables, with every query done before anything is written."""
    mapping = [row for row in read_mapping() if row["openalex_ids"].strip()]
    authors, years, works, venues = [], [], [], []
    for row in mapping:
        person = row["person"]
        # A person can be split across several OpenAlex profiles: they are added up.
        ids = split_ids(row)
        profiles = [get(f"/authors/{author_id}") for author_id in ids]
        authors.append(author_row(person, ids, profiles))
        years += year_rows(person, profiles)
        venues += venue_counts(person, ids)
        listed = top_works(person, ids)
        works += listed
        print(f"{person}: {authors[-1]['cited_by_count']:,} citations, {len(listed)} works")
    # If OpenAlex fails halfway (say, the day's budget runs out), nothing is written and
    # the previous files stay as they were.
    cic_venues = cic_venue_counts(mapping)
    abstracts = fetch_abstracts(mapping)
    with_text = sum(1 for row in abstracts if row["abstract"])
    print(f"\n{len(authors)} OpenAlex profiles and {with_text:,} abstracts ready for {DATA}")
    return {
        "openalex_authors": pl.DataFrame(authors, schema=AUTHOR_SCHEMA),
        # With a schema, an empty list still gives the columns the app reads.
        "openalex_years": pl.DataFrame(years, schema=YEAR_SCHEMA)
        .group_by("person", "year")
        .agg(pl.sum("works", "citations")),
        "openalex_works": pl.DataFrame(works, schema=WORK_SCHEMA),
        "openalex_abstracts": pl.DataFrame(abstracts, schema=ABSTRACT_SCHEMA),
        "openalex_venues": pl.DataFrame(
            venues, schema={"person": pl.String, "venue": pl.String, "works": pl.Int64}
        ),
        "openalex_cic_venues": pl.DataFrame(
            cic_venues, schema={"lab": pl.String, "venue": pl.String, "works": pl.Int64}
        ),
    }


def main(argv: list[str] | None = None) -> None:
    """Entry point of `cic-openalex match | fetch`."""
    args = sys.argv[1:] if argv is None else argv
    commands = {"match": match, "fetch": fetch}
    if len(args) != 1 or args[0] not in commands:
        sys.exit("Usage: cic-openalex match | fetch")
    commands[args[0]]()


if __name__ == "__main__":
    main()
