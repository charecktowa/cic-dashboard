"""Quick 5-query probe: is qwen3-rerank's -0.07 penalty caused by RERANK_INSTRUCTION?

Tests the 5 method_specific cases with a length-neutral instruction vs the default
title-only instruction on the exact same V1 top-100 candidates.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cases import CASES
from cic_dashboard.llm import dashscope
from cic_dashboard.search import index as search_index
from cic_dashboard.search import ranking, recommend
from cic_dashboard.snapshot.titles import tidy_titles

OUT_VAR = REPO / "var" / "abstracts-eval"
HERE = Path(__file__).resolve().parent
NEUTRAL_INSTRUCTION = (
    "Rank research works by how directly they address the user's research idea. "
    "Some works include an abstract after the title and others only have a title; "
    "judge solely by relevance to the task, method, or subject without favoring shorter or longer entries."
)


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


def main() -> None:
    load_dotenv(REPO / ".env")
    client = dashscope.DashScopeClient.from_env()

    base_df = tidy_titles(pl.read_parquet(REPO / "data" / "title_embeddings.parquet"))
    enrich = pl.read_parquet(OUT_VAR / "enrichment.parquet")
    mk_map = dict(enrich.select("title_id", "match_kind").iter_rows())
    abs_map = {
        tid: truncate_words(ab, 600)
        for tid, mk, ab in enrich.select("title_id", "match_kind", "abstract").iter_rows()
        if mk == "abstract" and ab
    }
    vec_abs = dict(pl.read_parquet(OUT_VAR / "emb_abs.parquet").select("title_id", "embedding").iter_rows())
    ov = pl.DataFrame(
        {"title_id": list(vec_abs), "ne": pl.Series(list(vec_abs.values()), dtype=pl.List(pl.Float32))}
    )
    v1_df = base_df.join(ov, on="title_id", how="left").with_columns(
        embedding=pl.coalesce("ne", "embedding")
    ).drop("ne")
    idx_v1 = search_index.prepare_index(v1_df)

    q_vecs = json.loads((OUT_VAR / "query_embeddings.json").read_text())
    rr_cache = json.loads((OUT_VAR / "rerank_cache.json").read_text())
    gt = json.loads((HERE / "ground_truth.json").read_text())

    # Override module instruction for this probe
    dashscope.RERANK_INSTRUCTION = NEUTRAL_INSTRUCTION

    method_cases = [c for c in CASES if c.group == "method_specific"]
    deltas_abs, deltas_non = [], []
    r5_v1, r5_v3, r5_v3n = [], [], []
    probe_out: dict[str, dict] = {}

    for case in method_cases:
        top100 = ranking.hybrid_rank_titles(idx_v1, case.query, q_vecs[case.id]).head(
            dashscope.MAX_RERANK_DOCUMENTS
        )
        tids = top100["title_id"].to_list()
        titles = top100["title"].to_list()
        docs = tuple(
            f"{t} — {abs_map[tid]}" if tid in abs_map else t
            for tid, t in zip(tids, titles, strict=True)
        )
        pairs_new = client.rerank_titles(case.query, docs)
        s_v1 = dict(rr_cache[f"V1_emb_abs::{case.id}"]["pairs"])
        s_v3 = dict(rr_cache[f"V3_v1_rerank_abs::{case.id}"]["pairs"])
        s_new = dict(pairs_new)

        for i, tid in enumerate(tids):
            d = s_new[i] - s_v1[i]
            if mk_map.get(tid) == "abstract":
                deltas_abs.append(d)
            else:
                deltas_non.append(d)

        rel = set(gt[case.id]["relevant_all"])
        denom = min(5, len(rel))
        def cap_r5(pairs: list[tuple[int, float]]) -> tuple[float, list[str]]:
            rr = ranking.apply_rerank(top100, pairs)
            top5 = recommend.recommend(idx_v1, rr, group_by="person", limit=5, pool=10)["person"].to_list()
            return len(set(top5) & rel) / denom, top5

        c1, t1 = cap_r5([tuple(x) for x in rr_cache[f"V1_emb_abs::{case.id}"]["pairs"]])
        c3, t3 = cap_r5([tuple(x) for x in rr_cache[f"V3_v1_rerank_abs::{case.id}"]["pairs"]])
        cn, tn = cap_r5(pairs_new)
        r5_v1.append(c1)
        r5_v3.append(c3)
        r5_v3n.append(cn)
        probe_out[case.id] = {"v1": c1, "v3_title_inst": c3, "v3_neutral_inst": cn, "top5_neutral": tn}
        print(f"{case.id:26s} | V1={c1*100:5.1f}% | V3(title_inst)={c3*100:5.1f}% | V3(neutral_inst)={cn*100:5.1f}%")
        if case.id == "yolo-object-detection":
            for i in sorted(range(len(tids)), key=lambda x: -s_v1[x])[:5]:
                print(
                    f"   v1={s_v1[i]:.3f} v3={s_v3[i]:.3f} v3n={s_new[i]:.3f} mk={mk_map.get(tids[i]):9s} | {titles[i][:65]}"
                )

    print(f"\nMethod-specific mean CapR@5: V1={statistics.mean(r5_v1)*100:.1f}%, V3(title)={statistics.mean(r5_v3)*100:.1f}%, V3(neutral)={statistics.mean(r5_v3n)*100:.1f}%")
    print(f"Score delta (V3_neutral - V1) on abstract docs (n={len(deltas_abs)}): mean={statistics.mean(deltas_abs):+.4f}, median={statistics.median(deltas_abs):+.4f}")
    print(f"Score delta (V3_neutral - V1) on title-only   (n={len(deltas_non)}): mean={statistics.mean(deltas_non):+.4f}, median={statistics.median(deltas_non):+.4f}")
    (HERE / "rerank_instruction_probe.json").write_text(json.dumps(probe_out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
