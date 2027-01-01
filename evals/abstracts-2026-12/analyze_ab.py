"""Analyzes evals/abstracts-2026-12/results.json against ground_truth.json."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def metrics_for(variant_res: dict[str, dict], gt: dict[str, dict], group: str | None = None) -> dict:
    case_ids = [cid for cid, g in gt.items() if group is None or g["group"] == group]

    p5_list, r5_list, p10_list, r10_list = [], [], [], []
    pre_r100_all, pre_r100_abs, pre_r100_th = [], [], []
    pre_r5_list = []
    abs_found_5, abs_found_10, abs_total = 0, 0, 0
    th_found_5, th_found_10, th_total = 0, 0, 0
    must_hit, must_total = 0, 0
    evidence_sources_top5: dict[str, int] = {}
    latencies: list[float] = []

    for cid in case_ids:
        g = gt[cid]
        res = variant_res[cid]
        rel = set(g["relevant_all"])
        abs_only = set(g["abstract_only"])
        th_only = set(g["thesis_project_only"])
        must = set(g["must_find"])

        top10 = [r["person"] for r in res["top10"]]
        top5 = top10[:5]
        pre_top5 = res["pre_top10"][:5]
        pre_100 = set(res["pre_top100_people"])

        latencies.append(res["rerank_ms"])
        for r in res["top10"][:5]:
            s = r["evidence_source"]
            evidence_sources_top5[s] = evidence_sources_top5.get(s, 0) + 1

        if rel:
            hit5 = len(set(top5) & rel)
            hit10 = len(set(top10) & rel)
            p5_list.append(hit5 / max(len(top5), 1))
            r5_list.append(hit5 / min(5, len(rel)))
            p10_list.append(hit10 / max(len(top10), 1))
            r10_list.append(hit10 / min(10, len(rel)))
            pre_r5_list.append(len(set(pre_top5) & rel) / min(5, len(rel)))
            pre_r100_all.append(len(pre_100 & rel) / len(rel))
        if abs_only:
            abs_total += len(abs_only)
            abs_found_5 += len(set(top5) & abs_only)
            abs_found_10 += len(set(top10) & abs_only)
            pre_r100_abs.append(len(pre_100 & abs_only) / len(abs_only))
        if th_only:
            th_total += len(th_only)
            th_found_5 += len(set(top5) & th_only)
            th_found_10 += len(set(top10) & th_only)
            pre_r100_th.append(len(pre_100 & th_only) / len(th_only))
        if must:
            must_total += len(must)
            must_hit += len(set(top5) & must)

    def avg(xs: list[float]) -> float:
        return sum(xs) / len(xs) * 100 if xs else 0.0

    return {
        "n_cases": len(case_ids),
        "P@5": avg(p5_list),
        "CapRecall@5": avg(r5_list),
        "P@10": avg(p10_list),
        "CapRecall@10": avg(r10_list),
        "PreRerank_CapR@5": avg(pre_r5_list),
        "PreRerank_R@100": avg(pre_r100_all),
        "PreRerank_AbsOnly_R@100": avg(pre_r100_abs),
        "PreRerank_ThesisOnly_R@100": avg(pre_r100_th),
        "AbsOnly_top5": f"{abs_found_5}/{abs_total}",
        "AbsOnly_top10": f"{abs_found_10}/{abs_total}",
        "ThesisOnly_top5": f"{th_found_5}/{th_total}",
        "ThesisOnly_top10": f"{th_found_10}/{th_total}",
        "MustFind_top5": f"{must_hit}/{must_total}",
        "ThesisEvidence_top5": evidence_sources_top5.get("Tesis", 0),
        "ProjectEvidence_top5": evidence_sources_top5.get("Proyecto", 0),
        "ArticleEvidence_top5": evidence_sources_top5.get("Artículo", 0),
        "ConfEvidence_top5": evidence_sources_top5.get("Congreso", 0),
        "Rerank_med_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
    }


def main() -> None:
    gt = json.loads((HERE / "ground_truth.json").read_text())
    results = json.loads((HERE / "results.json").read_text())

    print("=== OVERALL (all 45 cases) ===")
    header = (
        f"{'Variant':18s} | {'CapR@5':>6s} | {'CapR@10':>7s} | {'PreR@5':>6s} | "
        f"{'W100':>5s} | {'Abs@5':>7s} | {'Abs@10':>7s} | {'Th@5':>7s} | {'Th@10':>7s} | "
        f"{'Must':>5s} | {'EvTh':>4s} | {'ms':>6s}"
    )
    print(header)
    print("-" * len(header))
    for vname, vres in results.items():
        m = metrics_for(vres, gt)
        print(
            f"{vname:18s} | {m['CapRecall@5']:5.1f}% | {m['CapRecall@10']:6.1f}% | "
            f"{m['PreRerank_CapR@5']:5.1f}% | {m['PreRerank_R@100']:4.1f}% | "
            f"{m['AbsOnly_top5']:>7s} | {m['AbsOnly_top10']:>7s} | "
            f"{m['ThesisOnly_top5']:>7s} | {m['ThesisOnly_top10']:>7s} | "
            f"{m['MustFind_top5']:>5s} | {m['ThesisEvidence_top5']:4d} | {m['Rerank_med_ms']:6.1f}"
        )

    for grp in ("cases_toml", "domain", "method_specific"):
        print(f"\n=== GROUP: {grp} ===")
        for vname, vres in results.items():
            m = metrics_for(vres, gt, group=grp)
            print(
                f"{vname:18s} | CapR@5={m['CapRecall@5']:5.1f}% | CapR@10={m['CapRecall@10']:5.1f}% | "
                f"PreR@5={m['PreRerank_CapR@5']:5.1f}% | Abs@5={m['AbsOnly_top5']:>6s} | "
                f"Abs@10={m['AbsOnly_top10']:>6s} | Th@5={m['ThesisOnly_top5']:>6s}"
            )

    # Per-case diffs between V0 and each variant
    v0 = results["V0_baseline"]
    for vname in list(results)[1:]:
        vr = results[vname]
        wins, losses = [], []
        for cid, g in gt.items():
            rel = set(g["relevant_all"])
            denom = min(5, len(rel))
            if not denom:
                continue
            r0 = len(set(r["person"] for r in v0[cid]["top10"][:5]) & rel) / denom
            r1 = len(set(r["person"] for r in vr[cid]["top10"][:5]) & rel) / denom
            if r1 > r0 + 1e-9:
                wins.append((r1 - r0, cid, r0, r1))
            elif r1 < r0 - 1e-9:
                losses.append((r0 - r1, cid, r0, r1))
        print(f"\n=== {vname} vs V0_baseline (CapRecall@5): {len(wins)} wins, {len(losses)} losses ===")
        for _, cid, r0, r1 in sorted(wins, reverse=True)[:8]:
            print(f"  + {cid:26s}: {r0*100:5.1f}% -> {r1*100:5.1f}%")
        for _, cid, r0, r1 in sorted(losses, reverse=True)[:8]:
            print(f"  - {cid:26s}: {r0*100:5.1f}% -> {r1*100:5.1f}%")


if __name__ == "__main__":
    main()
