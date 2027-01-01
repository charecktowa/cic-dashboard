"""Live end-to-end validation of OpenAlex abstracts in advisor_summary() and ChatService.

Tests:
1. advisor_summary() side-by-side (titles only vs titles + OpenAlex abstracts) on 3 real pairs.
2. Multi-turn ChatService Mix A+B:
   - Turn 1: topic search -> Select-then-Render + deterministic abstract offer note
   - Turn 2: follow-up asking what a cited article is about -> work_abstract + grounded summary
3. Direct work_abstract question on a specific paper.
4. Honest gap when asking for the abstract of a thesis (no abstract in OpenAlex).
5. Regression check on a known topic query from cases.toml (Náhuatl).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from cic_dashboard.chat import agent, tools
from cic_dashboard.chat.limits import ChatLimiter, MonthlyBudget
from cic_dashboard.chat.telemetry import Telemetry
from cic_dashboard.llm.assistant import advisor_summary
from cic_dashboard.llm.dashscope import DashScopeClient
from cic_dashboard.search import index as search_index
from cic_dashboard.search import ranking, recommend
from cic_dashboard.search.service import Results
from cic_dashboard.snapshot import abstracts
from cic_dashboard.snapshot.store import load
from cic_dashboard.snapshot.titles import tidy_titles

HERE = Path(__file__).resolve().parent


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def make_live_search(client: DashScopeClient):
    frame = tidy_titles(pl.read_parquet(REPO / "data" / "title_embeddings.parquet"))
    idx = search_index.prepare_index(frame)

    def search(query: str) -> Results:
        qvec = client.embed_query(query)
        hybrid = ranking.hybrid_rank_titles(idx, query, qvec).head(100)
        rr = client.rerank_titles(query, tuple(hybrid["title"].to_list()))
        ranked = ranking.apply_rerank(hybrid, rr)
        labs = recommend.recommend(idx, ranked, group_by="lab")
        people = recommend.recommend(idx, ranked, group_by="person", limit=10, pool=10)
        return Results(query, [], labs, people)

    return search


def main() -> None:
    load_dotenv(REPO / ".env")
    client = DashScopeClient.from_env()
    live_search = make_live_search(client)

    report: dict = {"advisor_summary": [], "chat": []}

    print("=== 1. ADVISOR SUMMARY: TITLE-ONLY VS WITH ABSTRACTS ===")
    summary_probes = [
        ("detección de objetos en tiempo real con YOLO", "Amadeo José Argüelles Cruz"),
        ("detección de depresión y salud mental en redes sociales", "Grigori Sidorov"),
        ("análisis de señales sísmicas con aprendizaje automático", "Jesús Alberto Martínez Castro"),
    ]
    for idea, person in summary_probes:
        res = live_search(idea)
        row = res.people.filter(pl.col("person") == person)
        if row.is_empty():
            row = res.people.head(1)
            person = row["person"][0]
        works = list(row["related"][0])
        work_abs = [
            hit.abstract
            if (hit := abstracts.find_abstract(w, person=person, require_abstract=True)) is not None
            else None
            for w in works
        ]
        s_plain = advisor_summary(client.chat_json, idea, person, works)
        s_rich = advisor_summary(client.chat_json, idea, person, works, work_abstracts=work_abs)
        entry = {
            "idea": idea,
            "person": person,
            "works_count": len(works),
            "abstracts_found": sum(bool(a) for a in work_abs),
            "title_only": s_plain.text if s_plain else None,
            "with_abstracts": s_rich.text if s_rich else None,
        }
        report["advisor_summary"].append(entry)
        print(f"\n[{person}] idea={idea!r} (abstracts={entry['abstracts_found']}/{len(works)})")
        print(f"  Title only:     {entry['title_only']}")
        print(f"  With abstracts: {entry['with_abstracts']}")

    print("\n=== 2. CHAT SERVICE END-TO-END (MIX A + B) ===")
    roster = load("people")["person"].to_list()
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "chat.sqlite"
        tel = Telemetry(db)
        chat = agent.ChatService(
            client,
            tools.ChatTools(live_search),
            roster=lambda: roster,
            limiter=ChatLimiter(),
            budget=MonthlyBudget(tel),
            telemetry=tel,
        )

        def run_turn(session: str, history: list[dict[str, str]], msg: str, label: str):
            turn = chat.turn(session, "127.0.0.1", history, msg, number=len(history) // 2 + 1)
            body = "\n".join(p.text for p in turn.paragraphs) if turn.paragraphs else (turn.fixed or "")
            rec = {
                "label": label,
                "question": msg,
                "outcome": str(turn.outcome),
                "body": body,
                "sources": [
                    {"n": s.n, "label": s.label, "person": s.person, "doi": s.doi}
                    for s in turn.sources
                ],
                "notes": list(turn.notes),
            }
            report["chat"].append(rec)
            print(f"\n[{label}] Q: {msg}")
            print(f"  Outcome: {turn.outcome}")
            print(f"  Body:    {body}")
            print(f"  Sources: {[(s.n, s.label[:50], s.doi) for s in turn.sources]}")
            print(f"  Notes:   {list(turn.notes)}")
            if turn.fixed is None:
                history.append({"role": "user", "content": msg})
                history.append({"role": "assistant", "content": body})
            return turn

        # Multi-turn Mix A+B conversation
        hist: list[dict[str, str]] = []
        run_turn("s-mix", hist, "¿Quién trabaja en detección de objetos con YOLO?", "mix-turn1-search")
        run_turn(
            "s-mix",
            hist,
            "¿De qué trata el artículo sobre YOLO de Amadeo José Argüelles Cruz?",
            "mix-turn2-abstract",
        )

        # Direct work_abstract question
        run_turn(
            "s-direct",
            [],
            "¿Qué métodos usa el artículo «Detection of Depression Severity in Social Media Text Using Transformer-Based Models»?",
            "direct-work-abstract",
        )

        # Honest gap: thesis without abstract
        run_turn(
            "s-thesis",
            [],
            "¿Tienes el resumen de la tesis sobre lengua de señas de Sergio Sandoval Reyes?",
            "thesis-no-abstract",
        )

        # Regression: known cases.toml topic search
        run_turn(
            "s-reg",
            [],
            "Quiero hacer algo con náhuatl y computación, ¿con quién me acerco?",
            "regression-nahuatl",
        )

    out = HERE / "live_validation.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved live validation -> {out}")


if __name__ == "__main__":
    main()
