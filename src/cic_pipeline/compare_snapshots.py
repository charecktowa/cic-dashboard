"""Compares two data/ snapshots before publishing the new one.

After re-capturing and exporting, it compares the new snapshot with a backup of the
previous one: how many rows each table has, and which people, labs, theses, outputs and
projects come in or go out. It only reads; it writes to neither folder.

    uv run cic-compare-snapshots ~/backup/data data
    uv run --env-file .env cic-compare-snapshots ~/backup/data data --openalex

With --openalex it also audits openalex_authors.csv against the new snapshot: the share
of each person's CIC titles that appear in their OpenAlex profile. A wrong profile shares
almost no titles with the catalog (that is how one turned up in December 2026). That part
does call the OpenAlex API.
"""

import argparse
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from cic_dashboard.text import words
from cic_pipeline import openalex
from cic_pipeline.title_documents import TITLE_DOCUMENT_SCHEMA, collect_title_documents

# Below this share of CIC titles in the OpenAlex profile: review by hand.
LOW_SHARE = 0.3
# How many items coming in or going out are listed per group; the rest are only counted.
SHOWN = 15
# Without these tables there is nothing to compare.
REQUIRED = ("meta", "totals", "people", "thesis_titles", "output_titles", "project_titles")
# Per-person counts in people.parquet: if they change, the profile changed even if the name did not.
COUNTS = ("director_1", "director_2", "committee", "theses", "outputs", "projects")
# totals.parquet's columns before they were renamed: a backup may still have them.
LEGACY_TOTALS = {"metrica": "metric", "valor": "value"}


@dataclass
class Change:
    """What comes into and goes out of a group between the two snapshots."""

    label: str
    before: int
    after: int
    added: list[str]
    removed: list[str]


def diff(label: str, old: Iterable[str | None], new: Iterable[str | None]) -> Change:
    """Compares with repeats: a second thesis with the same title counts too."""
    before = Counter(item for item in old if item is not None)
    after = Counter(item for item in new if item is not None)
    return Change(
        label,
        before.total(),
        after.total(),
        sorted((after - before).elements()),
        sorted((before - after).elements()),
    )


def read(folder: Path, name: str) -> pl.DataFrame | None:
    """A snapshot table; None if it does not exist (SNII and OpenAlex are optional)."""
    path = folder / f"{name}.parquet"
    return pl.read_parquet(path) if path.exists() else None


def check(folder: Path) -> None:
    missing = [name for name in REQUIRED if not (folder / f"{name}.parquet").exists()]
    if missing:
        raise SystemExit(f"{folder} does not look like a snapshot: missing {', '.join(missing)}")


def row_counts(old: Path, new: Path) -> pl.DataFrame:
    """Rows of each table in both snapshots; null where the table does not exist."""
    names = sorted({path.stem for folder in (old, new) for path in folder.glob("*.parquet")})

    def height(folder: Path, name: str) -> int | None:
        path = folder / f"{name}.parquet"
        return pl.scan_parquet(path).select(pl.len()).collect().item() if path.exists() else None

    return pl.DataFrame(
        {
            "table": names,
            "before": [height(old, name) for name in names],
            "after": [height(new, name) for name in names],
        },
        schema={"table": pl.String, "before": pl.Int64, "after": pl.Int64},
    ).with_columns(change=pl.col("after") - pl.col("before"))


def totals(old: Path, new: Path) -> pl.DataFrame:
    """The headline figures of Inicio, before and after."""

    def read_totals(folder: Path, side: str) -> pl.DataFrame:
        frame = pl.read_parquet(folder / "totals.parquet")
        return frame.rename(LEGACY_TOTALS, strict=False).rename({"value": side})

    before, after = read_totals(old, "before"), read_totals(new, "after")
    return before.join(after, on="metric", how="full", coalesce=True).with_columns(
        change=pl.col("after") - pl.col("before")
    )


def column(folder: Path, name: str, column: str) -> list[str | None]:
    return pl.read_parquet(folder / f"{name}.parquet", columns=[column])[column].to_list()


def output_keys(folder: Path) -> list[str]:
    """One output per year, kind and title: a changed year swaps the old one for the new one."""
    outputs = pl.read_parquet(folder / "output_titles.parquet")
    # pl.format gives null when the year is missing, and diff would drop the output.
    year = pl.col("year").cast(pl.String).fill_null("no year")
    return outputs.select(pl.format("{} {}: {}", year, "kind", "title")).to_series().to_list()


def changes(old: Path, new: Path) -> list[Change]:
    """People, labs, theses, outputs and projects that come in or go out."""

    def both(label: str, name: str, field: str, *, once: bool = False) -> Change:
        """With `once`, each value counts once: the table repeats the row per person."""
        before, after = column(old, name, field), column(new, name, field)
        if once:
            before, after = list(set(before)), list(set(after))
        return diff(label, before, after)

    result = [
        both("People", "people", "person"),
        # A lab by name, not once per person it has.
        both("Labs", "people", "lab", once=True),
        # thesis_titles has one row per thesis: two with the same title are two.
        both("Theses", "thesis_titles", "title"),
        # Outputs and projects have one row per CIC author or member.
        diff("Articles and conference papers", set(output_keys(old)), set(output_keys(new))),
        both("Projects", "project_titles", "title", once=True),
    ]
    # Optional: compared only when both snapshots have them.
    for label, name in [("In the SNII", "snii"), ("With an OpenAlex profile", "openalex_authors")]:
        if all((folder / f"{name}.parquet").exists() for folder in (old, new)):
            result.append(both(label, name, "person"))
    return result


def lab_moves(old: Path, new: Path) -> list[str]:
    """People still on the dashboard who changed labs."""
    before = pl.read_parquet(old / "people.parquet").select("person", "lab")
    after = pl.read_parquet(new / "people.parquet").select("person", "lab")
    moved = before.join(after, on="person", suffix="_after").filter(
        pl.col("lab").ne_missing(pl.col("lab_after"))
    )
    return [f"{p}: {a} → {b}" for p, a, b in moved.sort("person").iter_rows()]


def count_changes(old: Path, new: Path) -> pl.DataFrame:
    """How much each count changed for the people still on the dashboard.

    It catches what titles do not show: a thesis that changes director, or an output that
    gains a CIC author without changing its title.
    """
    before = pl.read_parquet(old / "people.parquet").select("person", *COUNTS)
    after = pl.read_parquet(new / "people.parquet").select("person", *COUNTS)
    # The counts are UInt32: a negative difference would wrap around without the cast.
    return (
        before.join(after, on="person", suffix="_after")
        .select(
            "person",
            *[
                (pl.col(f"{c}_after").cast(pl.Int64) - pl.col(c).cast(pl.Int64)).alias(c)
                for c in COUNTS
            ],
        )
        .filter(pl.any_horizontal(pl.col(c) != 0 for c in COUNTS))
        .sort("person")
    )


def stale_links(new: Path, mapping: list[dict[str, str]]) -> dict[str, list[str]]:
    """Names with SNII or OpenAlex data that are no longer on the dashboard.

    It happens when the catalog fixes a name: the link keeps the old one, and the profile
    stops showing the level or the publications until it is fixed by hand.
    """
    present = set(pl.read_parquet(new / "people.parquet")["person"])
    found = {
        "openalex_authors.csv": sorted(row["person"] for row in mapping if openalex.split_ids(row))
    }
    for name in ("snii", "openalex_authors"):
        frame = read(new, name)
        if frame is not None:
            found[f"{name}.parquet"] = frame["person"].to_list()
    return {source: sorted(set(people) - present) for source, people in found.items()}


def index_status(new: Path) -> str:
    """Whether the «Encuentra tu lab» index matches this snapshot."""
    index = read(new, "title_embeddings")
    if index is None:
        return "no title_embeddings.parquet: run cic-title-index"
    snapshot = pl.read_parquet(new / "meta.parquet")["snapshot"][0]
    # The index stores each title-person-lab link with its vector. Whole rows are compared:
    # a second export on the same day keeps the date, but can drop titles or move someone
    # to another lab.
    columns = list(TITLE_DOCUMENT_SCHEMA)
    wanted = set(collect_title_documents(new).select(columns).iter_rows())
    indexed = set(index.select(columns).iter_rows())
    pending, obsolete = len(wanted - indexed), len(indexed - wanted)
    stamp = set(index["snapshot"].to_list())
    if pending or obsolete or stamp != {snapshot}:
        return (
            f"{pending} new or changed links not indexed and {obsolete} that no longer exist; "
            f"index from {sorted(map(str, stamp))}, data from {snapshot}: "
            "run cic-title-index"
        )
    return f"up to date with the {snapshot} snapshot"


def plain(title: str | None) -> str:
    """A title comparable across sources: no accents, case or punctuation."""
    return " ".join(words(title or ""))


@dataclass
class Audit:
    """How many of a person's CIC titles are in their OpenAlex profiles."""

    person: str
    status: str
    ids: list[str]
    cic: set[str]
    profile: set[str]

    @property
    def shared(self) -> int:
        return len(self.cic & self.profile)

    @property
    def share(self) -> float | None:
        return self.shared / len(self.cic) if self.cic else None

    @property
    def doubtful(self) -> bool:
        return self.share is None or self.share < LOW_SHARE


def profile_titles(author_id: str) -> set[str]:
    """Every title of an OpenAlex author, page by page."""
    titles: set[str] = set()
    cursor: str | None = "*"
    while cursor:
        page = openalex.get(
            "/works", filter=f"author.id:{author_id}", per_page=200, cursor=cursor, select="title"
        )
        titles |= {plain(work["title"]) for work in page["results"]}
        cursor = page["meta"].get("next_cursor") if page["results"] else None
    return titles - {""}


def audit_openalex(new: Path, mapping: list[dict[str, str]]) -> Iterator[Audit]:
    """One audit per person with an OpenAlex id in the CSV, as each is computed."""
    titles = pl.read_parquet(new / "output_titles.parquet")
    cic = {
        person: {plain(title) for title in group["title"]} - {""}
        for (person,), group in titles.group_by("person")
    }
    for row in mapping:
        ids = openalex.split_ids(row)
        if ids:
            profile = set().union(*map(profile_titles, ids))
            yield Audit(row["person"], row["status"], ids, cic.get(row["person"], set()), profile)


def other_profiles(audit: Audit) -> list[tuple[str, str, int]]:
    """Other IPN authors with the same name: (id, name, CIC titles in common)."""
    found = []
    for author in openalex.get("/authors", search=audit.person, per_page=10)["results"]:
        author_id = author["id"].rsplit("/", 1)[-1]
        if author_id in audit.ids or not openalex.is_ipn(author):
            continue
        shared = len(profile_titles(author_id) & audit.cic)
        found.append((author_id, author["display_name"], shared))
    return found


def show(change: Change) -> None:
    print(
        f"\n== {change.label}: {change.before} → {change.after} "
        f"(in {len(change.added)}, out {len(change.removed)})"
    )
    for sign, items in (("+", change.added), ("-", change.removed)):
        for item in items[:SHOWN]:
            print(f"  {sign} {item}")
        if len(items) > SHOWN:
            print(f"  {sign} … and {len(items) - SHOWN} more")


def report(old: Path, new: Path) -> None:
    for folder in (old, new):
        check(folder)
    meta = [pl.read_parquet(f / "meta.parquet")["snapshot"][0] for f in (old, new)]
    print(f"Snapshot {meta[0]} → {meta[1]}")
    with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True, fmt_str_lengths=60):
        print("\n== Rows per table")
        print(row_counts(old, new))
        print("\n== Headline figures")
        print(totals(old, new))
    for change in changes(old, new):
        show(change)
    counts = count_changes(old, new)
    print(f"\n== People with a changed count: {counts.height}")
    if counts.height:
        with pl.Config(tbl_rows=-1, tbl_hide_dataframe_shape=True, tbl_width_chars=140):
            print(counts)
    moves = lab_moves(old, new)
    print(f"\n== Changed labs: {len(moves)}")
    for line in moves:
        print(f"  {line}")
    print("\n== Links to names no longer on the dashboard")
    for source, people in stale_links(new, openalex.read_mapping()).items():
        print(f"  {source}: {', '.join(people) if people else 'none'}")
    print(f"\n== Semantic index: {index_status(new)}")


def report_openalex(new: Path, mapping: list[dict[str, str]]) -> None:
    print(f"\n== OpenAlex: CIC titles in each profile (review below {LOW_SHARE:.0%})")
    doubtful = []
    for audit in audit_openalex(new, mapping):
        share = f"{audit.share:.0%}" if audit.share is not None else "no CIC titles"
        flag = "  <-- REVIEW" if audit.doubtful else ""
        print(
            f"  {audit.status:<10} {audit.person:<36} CIC {len(audit.cic):>3}  "
            f"profile {len(audit.profile):>4}  shared {audit.shared:>3} ({share}){flag}",
            flush=True,
        )
        if audit.doubtful:
            doubtful.append(audit)
    print(f"\n== Other IPN profiles with the same name ({len(doubtful)} doubtful)")
    for audit in doubtful:
        print(f"\n* {audit.person} [{audit.status}] {'|'.join(audit.ids)}: {audit.shared}")
        for author_id, name, shared in other_profiles(audit):
            print(f"    candidate {author_id} {name!r}: {shared} CIC titles in common")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("old", type=Path, help="previous snapshot (a backup of data/)")
    parser.add_argument("new", type=Path, help="new snapshot, usually data/")
    parser.add_argument("--openalex", action="store_true", help="also audit the OpenAlex profiles")
    args = parser.parse_args(argv)
    old, new = args.old.expanduser(), args.new.expanduser()
    report(old, new)
    if args.openalex:
        report_openalex(new, openalex.read_mapping())


if __name__ == "__main__":
    main()
