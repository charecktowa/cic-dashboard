"""Prepares the OpenAlex enrichment table and verifies ground truth for all 45 cases.

Reads:
- var/abstracts-eval/oa_works.json (fetched once from OpenAlex API)
- data/{thesis_titles,output_titles,project_titles,people}.parquet

Writes:
- var/abstracts-eval/enrichment.parquet  (title_id -> abstract, topics_kw, match_kind)
- evals/abstracts-2026-12/ground_truth.json (per-case relevance sets)
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cases import CASES
from cic_pipeline.title_documents import collect_title_documents

OUT_VAR = REPO / "var" / "abstracts-eval"
HERE = Path(__file__).resolve().parent
PREFIX_RE = re.compile(r"^(?:abstract|resumen)\s*[:.\-–—]?\s*", re.IGNORECASE)
MIN_MATCH_WORDS = 2
MIN_ABSTRACT_WORDS = 10


def loose_norm(text: str | None) -> str:
    if not text:
        return ""
    norm = unicodedata.normalize("NFKD", text)
    plain = "".join(ch for ch in norm if not unicodedata.combining(ch)).casefold()
    return re.sub(r"[^a-z0-9]+", " ", plain).strip()


def reconstruct_abstract(inv: dict[str, list[int]] | None) -> str:
    if not inv:
        return ""
    pairs = [(pos, word) for word, positions in inv.items() for pos in positions]
    if not pairs:
        return ""
    pairs.sort(key=lambda x: x[0])
    text = " ".join(word for _, word in pairs)
    text = PREFIX_RE.sub("", text).strip()
    return text if len(text.split()) >= MIN_ABSTRACT_WORDS else ""


def format_topics_keywords(work: dict) -> str:
    topics = [t["display_name"] for t in (work.get("topics") or []) if t.get("display_name")]
    keywords = [k["display_name"] for k in (work.get("keywords") or []) if k.get("display_name")]
    parts: list[str] = []
    if topics:
        parts.append("Topics: " + ", ".join(dict.fromkeys(topics[:3])))
    if keywords:
        parts.append("Keywords: " + ", ".join(dict.fromkeys(keywords[:8])))
    return ". ".join(parts)


def candidate_keys(title: str) -> list[str]:
    keys = [loose_norm(title)]
    if ";" in title:
        for part in title.split(";"):
            k = loose_norm(part)
            if k and k not in keys:
                keys.append(k)
    return [k for k in keys if len(k.split()) >= MIN_MATCH_WORDS]


def main() -> None:
    OUT_VAR.mkdir(parents=True, exist_ok=True)
    works_path = OUT_VAR / "oa_works.json"
    if not works_path.exists():
        raise SystemExit(f"Missing {works_path}")
    works = json.loads(works_path.read_text())

    # Index OpenAlex works by loose title key; when multiple editions share a title,
    # prefer one with an abstract, then the most recent.
    oa_by_key: dict[str, list[dict]] = {}
    for w in works:
        k = loose_norm(w.get("title"))
        if len(k.split()) < MIN_MATCH_WORDS:
            continue
        oa_by_key.setdefault(k, []).append(w)

    docs = collect_title_documents(REPO / "data")
    unique_docs = docs.unique(subset="title_id", keep="first", maintain_order=True)
    # Mark title_ids that appear as Artículo or Congreso (even if also a Thesis/Project).
    output_ids = set(
        docs.filter(pl.col("source").is_in(["Artículo", "Congreso"]))["title_id"].to_list()
    )
    # Best known year per title_id for tie-breaking duplicates
    years_by_id = dict(
        docs.group_by("title_id").agg(pl.max("year").alias("year")).iter_rows()
    )

    enrichment_rows: list[dict] = []
    for row in unique_docs.iter_rows(named=True):
        tid = row["title_id"]
        title = row["title"]
        abstract = ""
        topics_kw = ""
        match_kind = "none"
        if tid in output_ids:
            matched_work = None
            for key in candidate_keys(title):
                candidates = oa_by_key.get(key)
                if candidates:
                    yr = years_by_id.get(tid) or 0
                    matched_work = sorted(
                        candidates,
                        key=lambda w: (
                            bool(reconstruct_abstract(w.get("abstract_inverted_index"))),
                            -abs(yr - (w.get("publication_year") or yr)),
                        ),
                        reverse=True,
                    )[0]
                    break
            if matched_work is not None:
                abstract = reconstruct_abstract(matched_work.get("abstract_inverted_index"))
                topics_kw = format_topics_keywords(matched_work)
                match_kind = "abstract" if abstract else ("topics_kw" if topics_kw else "empty_match")
        enrichment_rows.append(
            {
                "title_id": tid,
                "title": title,
                "abstract": abstract,
                "topics_kw": topics_kw,
                "match_kind": match_kind,
            }
        )

    enrich = pl.DataFrame(enrichment_rows)
    enrich.write_parquet(OUT_VAR / "enrichment.parquet")
    print("Enrichment summary across all unique catalog title_ids:")
    print(enrich["match_kind"].value_counts().sort("match_kind"))

    # Compute transparent silver-standard ground truth for all 45 cases
    joined = docs.join(enrich.select("title_id", "abstract", "topics_kw"), on="title_id", how="left")
    gt: dict[str, dict] = {}
    empty_cases = []
    for case in CASES:
        rx = re.compile(case.pattern, re.IGNORECASE)
        title_people: set[str] = set()
        abs_people: set[str] = set()
        person_sources: dict[str, set[str]] = {}
        for r in joined.iter_rows(named=True):
            person = r["person"]
            if not person:
                continue
            t_hit = bool(rx.search(loose_norm(r["title"])))
            a_hit = bool(r["abstract"] and rx.search(loose_norm(r["abstract"])))
            if t_hit:
                title_people.add(person)
                person_sources.setdefault(person, set()).add(r["source"])
            if a_hit:
                abs_people.add(person)
                person_sources.setdefault(person, set()).add(r["source"])

        all_rel = sorted(title_people | abs_people)
        abs_only = sorted(abs_people - title_people)
        thesis_only = sorted(
            p for p, srcs in person_sources.items() if srcs <= {"Tesis", "Proyecto"}
        )
        gt[case.id] = {
            "group": case.group,
            "query": case.query,
            "relevant_all": all_rel,
            "relevant_title": sorted(title_people),
            "abstract_only": abs_only,
            "thesis_project_only": thesis_only,
            "must_find": list(case.must_find),
        }
        if not all_rel:
            empty_cases.append(case.id)

    (HERE / "ground_truth.json").write_text(json.dumps(gt, ensure_ascii=False, indent=2))
    print(f"\nBuilt ground_truth.json for {len(gt)} cases (empty={len(empty_cases)}).")
    total_abs_only = sum(len(v["abstract_only"]) for v in gt.values())
    total_thesis_only = sum(len(v["thesis_project_only"]) for v in gt.values())
    print(
        f"Totals across {len(gt)} cases: "
        f"abstract_only pairs={total_abs_only} (in {sum(bool(v['abstract_only']) for v in gt.values())} cases), "
        f"thesis_project_only pairs={total_thesis_only} (in {sum(bool(v['thesis_project_only']) for v in gt.values())} cases)"
    )
    for cid in [c.id for c in CASES if c.group == "method_specific"]:
        v = gt[cid]
        print(
            f"  [method] {cid:26s}: total={len(v['relevant_all']):2d} "
            f"title={len(v['relevant_title']):2d} abs_only={len(v['abstract_only']):2d} "
            f"thesis_only={len(v['thesis_project_only']):2d}"
        )


if __name__ == "__main__":
    main()
