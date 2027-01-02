"""Lookup of OpenAlex abstracts and topics for catalog works, read from data/.

The table `openalex_abstracts.parquet` is optional: when it is absent, every lookup returns
None or an empty list so the finder and the chat work without OpenAlex data.
"""

import re
import threading
from dataclasses import dataclass

import polars as pl

from cic_dashboard import text
from cic_dashboard.snapshot.store import load_optional, table_path

# Generic 1-word titles ("Editorial", "Preface") match unrelated papers across years.
MIN_MATCH_WORDS = 2
# Formatted work labels from recommend.py ("Artículo · Título (2024)") or chat search hits.
# parse_work_label() strips outer whitespace first, so a single leading space avoids backtracking.
YEAR_SUFFIX = re.compile(r" \((\d{4})\)$")
# Work sources that can match OpenAlex records; theses and CIC projects do not live there.
NON_OPENALEX_KINDS = frozenset({"tesis", "tesis de maestría", "tesis de doctorado", "proyecto"})
# Minimum fraction of query tokens that must match for a partial lookup of >= 3 words.
MIN_TOKEN_OVERLAP = 0.6
MIN_PARTIAL_WORDS = 2
MIN_SUBSTRING_CHARS = 8


@dataclass(frozen=True)
class WorkAbstract:
    """One OpenAlex record matched to a catalog work or queried by title."""

    title: str
    year: int | None
    kind: str
    venue: str
    doi: str
    cited_by_count: int
    abstract: str
    topics: str
    people: tuple[str, ...]

    @property
    def has_abstract(self) -> bool:
        return bool(self.abstract)


@dataclass(frozen=True)
class _AbstractIndex:
    version: int
    records: tuple[WorkAbstract, ...]
    by_key: dict[str, tuple[WorkAbstract, ...]]


_cache: tuple[str, _AbstractIndex] | None = None
_lock = threading.Lock()


def title_key(raw: str | None) -> str:
    """Accent-, case-, hyphen- and punctuation-free title key for cross-source matching."""
    if not raw:
        return ""
    tokens = [token for word in text.words(raw) for token in word.split("-") if token]
    return " ".join(tokens)


def candidate_keys(raw: str | None) -> list[str]:
    """Normalized keys for `raw`, also splitting bilingual 'English; Español' titles."""
    if not raw:
        return []
    parts = [raw, *raw.split(";")] if ";" in raw else [raw]
    keys: list[str] = []
    for part in parts:
        key = title_key(part)
        if len(key.split()) >= MIN_MATCH_WORDS and key not in keys:
            keys.append(key)
    return keys


def parse_work_label(label: str) -> tuple[str | None, str, int | None]:
    """Splits a formatted label like 'Artículo · Título (2024)' into (kind, title, year)."""
    cleaned = label.strip()
    kind: str | None = None
    body = cleaned
    if " · " in cleaned:
        prefix, _, rest = cleaned.partition(" · ")
        if rest.strip():
            kind = prefix.strip()
            body = rest.strip()
    year: int | None = None
    match = YEAR_SUFFIX.search(body)
    if match and body[: match.start()].strip():
        year = int(match.group(1))
        body = body[: match.start()].strip()
    return kind, body, year


def abstracts_version() -> int | None:
    """Modification time of `openalex_abstracts.parquet`; None when the table does not exist."""
    path = table_path("openalex_abstracts")
    return path.stat().st_mtime_ns if path.exists() else None


def _load_index() -> _AbstractIndex | None:
    """Cached title-key index over `openalex_abstracts.parquet`; invalidated on file change."""
    global _cache
    path = table_path("openalex_abstracts")
    if not path.exists():
        return None
    version = path.stat().st_mtime_ns
    path_key = str(path)
    with _lock:
        if _cache is not None and _cache[0] == path_key and _cache[1].version == version:
            return _cache[1]

    frame = load_optional("openalex_abstracts")
    if frame is None:
        return None
    records = _records_from_frame(frame)
    by_key: dict[str, list[WorkAbstract]] = {}
    for record in records:
        for key in candidate_keys(record.title):
            by_key.setdefault(key, []).append(record)
    built = _AbstractIndex(
        version=version,
        records=records,
        by_key={key: tuple(items) for key, items in by_key.items()},
    )
    with _lock:
        _cache = (path_key, built)
    return built


def _records_from_frame(frame: pl.DataFrame) -> tuple[WorkAbstract, ...]:
    required = {"title", "abstract", "topics"}
    if not required.issubset(frame.columns):
        return ()
    has_people = "people" in frame.columns
    items: list[WorkAbstract] = []
    for row in frame.iter_rows(named=True):
        title = (row.get("title") or "").strip()
        if not title:
            continue
        raw_people = row.get("people") if has_people else None
        people = tuple(p for p in (raw_people or ()) if isinstance(p, str) and p.strip())
        items.append(
            WorkAbstract(
                title=title,
                year=row.get("year"),
                kind=(row.get("type") or "").strip(),
                venue=(row.get("venue") or "").strip(),
                doi=(row.get("doi") or "").strip(),
                cited_by_count=int(row.get("cited_by_count") or 0),
                abstract=(row.get("abstract") or "").strip(),
                topics=(row.get("topics") or "").strip(),
                people=people,
            )
        )
    return tuple(items)


def _rank_candidate(record: WorkAbstract, *, year: int | None) -> tuple[bool, int, int]:
    """Preference order when OpenAlex holds multiple editions of the same title."""
    year_distance = (
        -abs(year - record.year) if (year is not None and record.year is not None) else 0
    )
    return (record.has_abstract, year_distance, record.cited_by_count)


def find_abstract(
    title_or_label: str,
    *,
    person: str | None = None,
    year: int | None = None,
    require_abstract: bool = False,
) -> WorkAbstract | None:
    """Looks up the OpenAlex record matching `title_or_label` (raw title or 'Tipo · Título').

    When `person` is given, only records linked to that CIC researcher are eligible so a
    same-title paper by someone else is never attributed to them. Returns None for theses,
    projects, or when no qualifying record exists.
    """
    kind, title, parsed_year = parse_work_label(title_or_label)
    if kind is not None and kind.lower() in NON_OPENALEX_KINDS:
        return None
    index = _load_index()
    if index is None:
        return None

    target_year = year if year is not None else parsed_year
    candidates: list[WorkAbstract] = []
    for key in candidate_keys(title):
        candidates.extend(index.by_key.get(key, ()))
    if not candidates:
        return None

    # Deduplicate and filter strictly by person and abstract presence before ranking.
    unique = list(dict.fromkeys(candidates))
    if person is not None:
        unique = [item for item in unique if person in item.people]
    if require_abstract:
        unique = [item for item in unique if item.has_abstract]
    if not unique:
        return None
    return max(unique, key=lambda rec: _rank_candidate(rec, year=target_year))


def _partial_score(
    record: WorkAbstract,
    cleaned_query: str,
    query_words: set[str],
    query_tokens: set[str],
) -> tuple[bool, float, bool, int] | None:
    """Scores a partial title match, or returns None when the overlap is too weak/ambiguous."""
    rec_key = title_key(record.title)
    if not rec_key:
        return None
    substring = len(cleaned_query) >= MIN_SUBSTRING_CHARS and (
        cleaned_query in rec_key or rec_key in cleaned_query
    )
    rec_words = set(rec_key.split())
    shared_words = len(query_words & rec_words)
    word_overlap = shared_words / len(query_words)
    term_overlap = (
        len(query_tokens & set(text.terms(record.title))) / len(query_tokens)
        if query_tokens
        else 0.0
    )
    overlap = max(word_overlap, term_overlap)
    if not substring:
        if len(query_words) <= MIN_PARTIAL_WORDS:
            if word_overlap < 1.0 or shared_words < MIN_PARTIAL_WORDS:
                return None
        elif shared_words < MIN_PARTIAL_WORDS or overlap < MIN_TOKEN_OVERLAP:
            return None
    return (substring, overlap, record.has_abstract, record.cited_by_count)


def search_abstracts(
    query: str,
    *,
    person: str | None = None,
    limit: int = 5,
    require_abstract: bool = False,
) -> list[WorkAbstract]:
    """Finds OpenAlex works matching a full or partial title, optionally filtered by `person`."""
    index = _load_index()
    if index is None or limit < 1:
        return []

    exact = find_abstract(query, person=person, require_abstract=require_abstract)
    if exact is not None:
        return [exact]

    cleaned_query = title_key(query)
    query_words = set(cleaned_query.split())
    if not query_words:
        return []
    query_tokens = set(text.terms(query))

    scored: list[tuple[tuple[bool, float, bool, int], WorkAbstract]] = []
    for record in index.records:
        if person is not None and person not in record.people:
            continue
        if require_abstract and not record.has_abstract:
            continue
        score = _partial_score(record, cleaned_query, query_words, query_tokens)
        if score is not None:
            scored.append((score, record))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [record for _, record in scored[:limit]]


def truncate_abstract(abstract: str, max_chars: int) -> str:
    """Shortens `abstract` on a word boundary to at most `max_chars` characters."""
    cleaned = " ".join(abstract.split())
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[: max_chars - 1].rsplit(" ", 1)[0]
    return (cut or cleaned[: max_chars - 1]).rstrip(" ,;:") + "…"
