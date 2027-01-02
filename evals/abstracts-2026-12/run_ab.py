"""Runs the real DashScope A/B experiment for OpenAlex abstracts enrichment.

Caches every paid call under var/abstracts-eval/ so re-runs never pay twice.
Never touches data/ or src/.

Variants:
  V0_baseline       : title embeddings, title BM25, title reranker
  V1_emb_abs        : title+abstract embeddings (where available), title BM25, title reranker
  V2_emb_abs_kw     : V1 + title+topics/keywords embeddings (matched w/o abstract), title reranker
  V3_v1_rerank_abs  : V1 embeddings, title BM25, reranker sees title + abstract snippet (<=600 chars)
  V4_v2_rerank_all  : V2 embeddings, title BM25, reranker sees title + abstract/topics_kw (<=600 chars)
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cases import CASES
from cic_dashboard.llm.dashscope import DIMENSION, MAX_BATCH_SIZE, MAX_RERANK_DOCUMENTS, MODEL, DashScopeClient
from cic_dashboard.search import index as search_index
from cic_dashboard.search import ranking, recommend
from cic_dashboard.snapshot.titles import tidy_titles

OUT_VAR = REPO / "var" / "abstracts-eval"
HERE = Path(__file__).resolve().parent
MAX_EMBED_ABSTRACT_CHARS = 2000
MAX_RERANK_EXTRA_CHARS = 600
WORKERS = 4


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def truncate_words(text: str, max_chars: int) -> str:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0]
    return (cut or text[:max_chars]).rstrip(" ,;:") + "…"


def embed_table(
    client: DashScopeClient,
    items: list[tuple[str, str]],
    cache_path: Path,
    label: str,
) -> dict[str, list[float]]:
    cached: dict[str, list[float]] = {}
    if cache_path.exists():
        df = pl.read_parquet(cache_path)
        cached = dict(df.select("title_id", "embedding").iter_rows())

    missing = [(tid, txt) for tid, txt in items if tid not in cached]
    print(f"[{label}] total={len(items):,}, cached={len(items)-len(missing):,}, to_embed={len(missing):,}")
    if not missing:
        return cached

    batches = [missing[i : i + MAX_BATCH_SIZE] for i in range(0, len(missing), MAX_BATCH_SIZE)]

    def run_batch(batch: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[list[float]]]:
        vecs = client.embed_texts([txt for _, txt in batch], text_type="document")
        return batch, vecs

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(run_batch, b) for b in batches]
        for done_i, fut in enumerate(as_completed(futures), start=1):
            batch, vecs = fut.result()
            for (tid, _), vec in zip(batch, vecs, strict=True):
                cached[tid] = vec
            if done_i % 20 == 0 or done_i == len(batches):
                print(f"  [{label}] {done_i}/{len(batches)} batches ({time.perf_counter()-t0:.1f}s)")
                pl.DataFrame(
                    {
                        "title_id": list(cached),
                        "embedding": pl.Series(list(cached.values()), dtype=pl.List(pl.Float32)),
                    },
                    schema_overrides={"title_id": pl.String},
                ).write_parquet(cache_path)
    return cached


def replace_vectors(base_df: pl.DataFrame, overrides: dict[str, list[float]]) -> pl.DataFrame:
    if not overrides:
        return base_df
    ov = pl.DataFrame(
        {
            "title_id": list(overrides),
            "new_embedding": pl.Series(list(overrides.values()), dtype=pl.List(pl.Float32)),
        },
        schema_overrides={"title_id": pl.String},
    )
    return (
        base_df.join(ov, on="title_id", how="left")
        .with_columns(embedding=pl.coalesce("new_embedding", "embedding"))
        .drop("new_embedding")
    )


def main() -> None:
    load_dotenv(REPO / ".env")
    OUT_VAR.mkdir(parents=True, exist_ok=True)
    client = DashScopeClient.from_env()

    base_df = tidy_titles(pl.read_parquet(REPO / "data" / "title_embeddings.parquet"))
    enrich = pl.read_parquet(OUT_VAR / "enrichment.parquet")

    abs_items: list[tuple[str, str]] = []
    tkw_items: list[tuple[str, str]] = []
    abs_map: dict[str, str] = {}
    tkw_map: dict[str, str] = {}
    for row in enrich.iter_rows(named=True):
        tid, title = row["title_id"], row["title"]
        if row["match_kind"] == "abstract" and row["abstract"]:
            ab = truncate_words(row["abstract"], MAX_EMBED_ABSTRACT_CHARS)
            abs_items.append((tid, f"{title}\n\n{ab}"))
            abs_map[tid] = truncate_words(row["abstract"], MAX_RERANK_EXTRA_CHARS)
        elif row["match_kind"] == "topics_kw" and row["topics_kw"]:
            tkw = truncate_words(row["topics_kw"], MAX_EMBED_ABSTRACT_CHARS)
            tkw_items.append((tid, f"{title}\n\n{tkw}"))
            tkw_map[tid] = truncate_words(row["topics_kw"], MAX_RERANK_EXTRA_CHARS)

    # 1. Embed only enriched docs (cached!)
    vec_abs = embed_table(client, abs_items, OUT_VAR / "emb_abs.parquet", "abs")
    vec_tkw = embed_table(client, tkw_items, OUT_VAR / "emb_tkw.parquet", "topics_kw")

    # 2. Embed all 45 queries once (cached!)
    q_cache_path = OUT_VAR / "query_embeddings.json"
    q_vecs: dict[str, list[float]] = json.loads(q_cache_path.read_text()) if q_cache_path.exists() else {}
    missing_q = [c for c in CASES if c.id not in q_vecs]
    print(f"[queries] total={len(CASES)}, to_embed={len(missing_q)}")
    for c in missing_q:
        q_vecs[c.id] = client.embed_query(c.query)
    if missing_q:
        q_cache_path.write_text(json.dumps(q_vecs))

    # 3. Prepare the 3 TitleIndex objects (V0, V1, V2)
    idx_v0 = search_index.prepare_index(base_df)
    idx_v1 = search_index.prepare_index(replace_vectors(base_df, vec_abs))
    idx_v2 = search_index.prepare_index(replace_vectors(base_df, vec_abs | vec_tkw))

    variants = [
        ("V0_baseline", idx_v0, "title"),
        ("V1_emb_abs", idx_v1, "title"),
        ("V2_emb_abs_kw", idx_v2, "title"),
        ("V3_v1_rerank_abs", idx_v1, "abs"),
        ("V4_v2_rerank_all", idx_v2, "abs_kw"),
    ]

    # 4. Run hybrid + rerank + recommend for all 5 variants x 45 queries (cached!)
    rerank_cache_path = OUT_VAR / "rerank_cache.json"
    rerank_cache: dict[str, dict] = (
        json.loads(rerank_cache_path.read_text()) if rerank_cache_path.exists() else {}
    )

    def rerank_text(tid: str, title: str, mode: str) -> str:
        if mode == "abs" and tid in abs_map:
            return f"{title} — {abs_map[tid]}"
        if mode == "abs_kw":
            extra = abs_map.get(tid) or tkw_map.get(tid)
            if extra:
                return f"{title} — {extra}"
        return title

    results: dict[str, dict[str, dict]] = {}
    for vname, idx, rmode in variants:
        v_res: dict[str, dict] = {}
        t_v = time.perf_counter()
        new_calls = 0
        for case in CASES:
            hybrid = ranking.hybrid_rank_titles(idx, case.query, q_vecs[case.id])
            top100 = hybrid.head(MAX_RERANK_DOCUMENTS)
            # People reachable inside the pre-rerank top-100 window
            pre_people = (
                idx.links.join(top100.select("title_id", "rank"), on="title_id", how="inner")
                .drop_nulls("person")
                .sort("rank")
                ["person"]
                .unique(maintain_order=True)
                .to_list()
            )
            pre_rec = recommend.recommend(idx, top100, group_by="person", limit=10, pool=10)

            cache_key = f"{vname}::{case.id}"
            if cache_key in rerank_cache:
                rr_entry = rerank_cache[cache_key]
                rr_pairs = [tuple(x) for x in rr_entry["pairs"]]
                rr_ms = rr_entry["ms"]
            else:
                docs_for_rr = tuple(
                    rerank_text(tid, title, rmode)
                    for tid, title in top100.select("title_id", "title").iter_rows()
                )
                t0 = time.perf_counter()
                rr_pairs = client.rerank_titles(case.query, docs_for_rr)
                rr_ms = round((time.perf_counter() - t0) * 1000, 1)
                rerank_cache[cache_key] = {"pairs": rr_pairs, "ms": rr_ms}
                new_calls += 1

            reranked = ranking.apply_rerank(top100, rr_pairs)
            rec_people = recommend.recommend(idx, reranked, group_by="person", limit=10, pool=10)
            rec_labs = recommend.recommend(idx, reranked, group_by="lab", limit=5)

            v_res[case.id] = {
                "rerank_ms": rr_ms,
                "pre_top100_people": pre_people,
                "pre_top10": pre_rec["person"].to_list(),
                "top10": [
                    {
                        "person": r["person"],
                        "lab": r["lab"],
                        "affinity": r["affinity"],
                        "evidence_source": r["evidence_source"],
                        "evidence_title": r["evidence_title"],
                        "evidence_count": r["evidence_count"],
                    }
                    for r in rec_people.iter_rows(named=True)
                ],
                "top5_labs": rec_labs["lab"].to_list(),
            }
        if new_calls:
            rerank_cache_path.write_text(json.dumps(rerank_cache))
        results[vname] = v_res
        print(f"[{vname}] done ({new_calls} new rerank calls, {time.perf_counter()-t_v:.1f}s)")

    out_path = HERE / "results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Saved results -> {out_path}")


if __name__ == "__main__":
    main()
