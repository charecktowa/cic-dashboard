# OpenAlex abstracts evaluation, 2026-12-28

Exploratory A/B test to decide whether enriching `output_titles` (articles and conference
papers) with OpenAlex abstracts (and `topics`/`keywords` fallback) improves advisor search in
«Encuentra tu lab» and the chat without hurting advisors whose evidence comes only from theses
or projects.

Nothing in `src/` or `data/` was modified. Cached API artifacts (`oa_works.json`,
`enrichment.parquet`, `emb_abs.parquet`, `emb_tkw.parquet`, `query_embeddings.json`,
`rerank_cache.json`) live under `var/abstracts-eval/` (gitignored).

```bash
.venv/bin/python evals/abstracts-2026-12/prepare_data.py
.venv/bin/python evals/abstracts-2026-12/run_ab.py
.venv/bin/python evals/abstracts-2026-12/analyze_ab.py
.venv/bin/python evals/abstracts-2026-12/test_rerank_instruction.py
```

## 1. OpenAlex coverage audit

Fetching **all** non-dissertation works for the 63 mapped CIC researchers (72 OpenAlex author
IDs in `data/openalex_authors.parquet`) took **24 cursor-paginated API calls (~23 s)** and
returned **4,673 unique works**.

- **Inside OpenAlex (4,673 works):**
  - **63.3%** (2,957) have a usable abstract (≥10 words; median **145** words, mean 154, p90 237).
  - Cleanliness: **0** abstracts contain XML/JATS tags; 80 start with an `"Abstract"`/`"Resumen"` prefix (stripped cleanly).
  - By period: `2020–2026` **72.5%**, `2015–2019` **65.2%**, `2010–2014` **62.6%**, `<2010` **47.0%**.
  - By type: `article` **74.0%**, `conference-paper` **52.1%**, `preprint` **77.3%**, `book-chapter` **27.7%** (Open Access **85.7%** vs closed **45.6%**).
  - Among the 1,716 works **without** an abstract, **98.3%** have `topics` and **98.8%** have `keywords`.
- **Cross-matched against `data/output_titles.parquet` (4,053 unique titles):**
  - Loose accent/punctuation-insensitive title matching (requiring ≥2 words, plus splitting bilingual `;` titles) eliminated the single false positive found in the audit (`"Editorial"` 2011 vs 2015). All 12 remaining matches with a ≥3-year discrepancy were verified to be the same paper (preprint vs journal or catalog year lag).
  - **Match rate:** **69.5%** (2,816 / 4,053) overall; **84.7%** in `2020–2026`, **78.3%** in `2015–2019`.
  - **With abstract:** **45.1%** (1,826 / 4,053) overall; **51.6%** in articles, **33.2%** in conferences; **62.0%** in `2020–2026`.
  - Across the full semantic catalog (**6,156** unique `title_id`s including 1,401 theses and 1,489 projects): **1,829 (29.7%)** gained an abstract, **990 (16.1%)** gained `topics` + `keywords`, and **3,337 (54.2%)** stayed title-only.

## 2. Benchmark (`cases.py` + `ground_truth.json`)

45 natural Spanish/English research queries across three groups (never using `tests/eval/heldout.toml`):
- `cases_toml` (16): topic queries adapted from `tests/eval/cases.toml` (4 `must_find` advisors).
- `domain` (24): broad CIC research areas across all laboratories.
- `method_specific` (5): specific architectures/techniques (`YOLO`, `U-Net`, `transfer learning/ResNet`, `SMOTE/imbalanced`, `HAWC`).

Silver-standard ground truth per case splits relevant people into:
- `relevant_all`: researchers matching the topic regex in any title **or** OpenAlex abstract.
- `abstract_only`: **178** person-case pairs (in 38/45 cases) whose match only appears in an abstract.
- `thesis_project_only`: **145** person-case pairs (in 39/45 cases) whose match comes only from theses or projects (anti-bias guardrail).

Metrics:
- `CapR@k`: mean `|top_k ∩ relevant_all| / min(k, |relevant_all|)` (capped recall, same idea as `recommend.py`).
- `PreR@5` / `W100`: hybrid ranking before `qwen3-rerank` (top-5 and top-100 candidate window).
- `Abs@k`: `abstract_only` advisors recovered in top-k.
- `Th@k`: `thesis_project_only` advisors preserved in top-k.
- `EvTh`: count of top-5 recommendations backed by a `Tesis` as primary evidence.

## 3. Main A/B results (end-to-end with DashScope `qwen3.7-text-embedding` + `qwen3-rerank`)

All variants keep BM25 title-only (`Corpus.of(titles)`) so long abstracts do not distort BM25 length normalization.

| Variant | Embeddings | Reranker input | CapR@5 | CapR@10 | PreR@5 | W100 | Abs@5 | Abs@10 | Th@5 | Th@10 | Must | EvTh | Med ms |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V0_baseline` | title | title | **85.0%** | 77.2% | **81.0%** | **87.7%** | 6/178 | 21/178 | 23/145 | 53/145 | 4/4 | 86 | 517 |
| `V1_emb_abs` | title + abstract (≤2000 ch) | title | **85.5%** | **77.4%** | 79.7% | 87.3% | 5/178 | 22/178 | 24/145 | 52/145 | 4/4 | 85 | 519 |
| `V2_emb_abs_kw` | V1 + topics/kw fallback | title | 85.0% | 76.7% | 79.7% | 87.6% | 5/178 | 22/178 | 24/145 | 52/145 | 4/4 | 86 | 522 |
| `V3_v1_rerank_abs` | title + abstract | title + abstract (≤600 ch) | 85.0% | 76.5% | 79.7% | 87.3% | 6/178 | **25/178** | **27/145** | 53/145 | 4/4 | 95 | 559 |
| `V4_v2_rerank_all` | V1 + topics/kw | title + abstract/kw (≤600 ch) | 84.1% | 75.7% | 79.7% | 87.6% | 6/178 | 24/178 | 24/145 | **54/145** | 4/4 | 95 | 548 |

Per-case changes (`CapR@5` vs `V0_baseline`):
- `V1_emb_abs`: **2 wins** (`remote-sensing-gis` 40%→60%, `cybersecurity-ids` 80%→100%), **1 loss** (`medical-images-seg` 100%→80%). Effectively flat (+0.5 pp).
- `V3_v1_rerank_abs`: **2 wins**, **1 severe loss** (`yolo-object-detection` **60% → 20%**).
- `V4_v2_rerank_all`: **2 wins**, **3 losses** (`yolo-object-detection` 60%→20%, `generative-gans` 80%→60%, `unet-medical-segmentation` 60%→40%).

## 4. Root-cause diagnosis

### Finding A — Heterogeneous length dilution hurts BOTH embeddings and reranker
In a mixed-length corpus where 70.3% of entries are crisp 10-word titles and 29.7% are ~160-word title+abstract entries, **both** models systematically score the longer entries lower:

1. **Embeddings (`qwen3.7-text-embedding`):**
   - Replacing title vectors with `title + abstract` dropped mean cosine similarity of the top-10 relevant articles per query by **−0.0398** (median **−0.0372**), and overall mean cosine on abstract docs from `0.2770` → `0.2519` (while title-only docs stayed at `0.3182`).
   - Consequently, articles with abstracts appeared **less** often in the top-100 hybrid window (`428` → `386` across 45 queries, i.e., `9.5/q` → `8.6/q`), which is why `PreR@5` dropped from `81.0%` → `79.7%`.
2. **Reranker (`qwen3-rerank`):**
   - On the exact same top-100 candidates (`V3` vs `V1`), appending a ≤600-char abstract dropped rerank scores by **−0.0713 mean** (**−0.0691 median**) on the 386 enriched docs while un-enriched docs stayed at `0.0000`.
   - With `SHARPNESS = 4` in `recommend.py`, a −0.07 drop cuts depth weight by ~30–40%. On `yolo-object-detection`, *"Benchmarking Recent YOLO Architectures for Detecting Vehicles, Pedestrians…"* dropped from **0.843 → 0.510 (−0.333)**, kicking both YOLO papers out of the top 5 and pushing non-YOLO theses up (`EvTh` jumped `86` → `95`).
   - **Instruction probe (`test_rerank_instruction.py`):** Changing `RERANK_INSTRUCTION` to explicitly instruct `qwen3-rerank` not to favor shorter or longer entries still produced a **−0.0635 net score drop** on abstract docs vs title-only docs (`−0.0857` vs `−0.0222`), and the YOLO paper stayed at **0.511** (`CapR@5` on `method_specific`: `V1` 76% vs `V3_neutral` 72%). The length dilution is intrinsic to comparing short titles against paragraphs in a single rerank pass, not just the instruction wording.

### Finding B — Multi-channel offline fusion confirms a structural trade-off
Using the cached `v_title` and `v_abs` vectors offline (pre-rerank, 0 extra API calls):

| Strategy | PreR@5 | PreR@10 | W100 | W100_Abs | W100_Th | Abs@5 | Th@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V0_baseline` (`RRF(sem_title, bm25_title)`) | 81.0% | 69.9% | 87.6% | 74.1% | 85.3% | 11/178 | 30/145 |
| `V1_replace` (`RRF(sem_abs, bm25_title)`) | 79.7% | 70.1% | 87.6% | 74.9% | 86.2% | 11/178 | 32/145 |
| `M1_max_cos` (`max(cos_title, cos_abs)`) | 81.0% | 69.9% | 87.9% | 74.9% | **86.3%** | 11/178 | 30/145 |
| `M3b_rrf3_semAbs_0.3` (+ 0.3× RRF abs sem) | 80.1% | 71.9% | 88.0% | **76.1%** | 82.1% | 11/178 | 31/145 |
| `M5_rrf4_sem+bm25Abs` (+ sem & BM25 abs) | **81.5%** | **73.9%** | **88.9%** | 74.7% | 80.0% | 11/178 | 25/145 |

- Why does `V0_baseline` already have **74.1%** of `abstract_only` researchers inside its top-100 window? Because each CIC researcher has dozens of works (6,156 titles across ~66 active staff): even when one paper only mentions a method in its abstract, semantically adjacent titles by the same researcher usually surface them already.
- Adding extra RRF channels for abstracts (`M3`–`M5`) lifts `PreR@10` (+4.0 pp in `M5`) **at the cost of displacing thesis/project-only advisors** (`Th@5`: `30` → `25`, `W100_Th`: `85.3%` → `80.0%`), because only 29.7% of documents can ever receive votes from those channels.
- `M1_max_cos` avoids both penalties, but yields only marginal recall lift (`W100`: +0.3 pp, `W100_Abs`: +0.8 pp) while doubling stored vectors for enriched docs in a 512 MB container.

## 5. Recommendation

1. **Do NOT replace `title_embeddings.parquet` vectors or pass abstracts into `qwen3-rerank` in a mixed title/abstract corpus.** The evidence shows near-zero gain (`+0.5 pp` in `V1`) and real regressions (`−40 pp` on YOLO in `V3`) from length dilution, while extra RRF channels bias against thesis/project-only advisors.
2. **Where OpenAlex abstracts DO add high value with zero ranking bias:**
   - **AI explanations & chat context (`llm/assistant.py` and `chat/tools.py`):** keep retrieval on titles, and feed the matched papers' OpenAlex abstracts to the LLM *after* retrieval so it can explain **why** an advisor fits a student's idea (methods, datasets, applications) or answer questions about specific publications.
   - **Profile UI:** optionally display abstracts or OpenAlex topics/keywords on demand in the Publications tab.
3. **Revisit abstract indexing only if theses and projects also gain abstracts** (making the corpus length-homogeneous), or if a separate article-only search mode is added later.

## 6. Post-retrieval implementation & live validation (2027-01-01)

Implemented the post-retrieval pipeline without altering retrieval or reranking:
- `src/cic_pipeline/openalex.py`: `cic-openalex fetch` now publishes `data/openalex_abstracts.parquet` (**4,646** works, **2,962** with clean URL-stripped abstracts, **1.2 MB**).
- `src/cic_dashboard/snapshot/abstracts.py`: optional cached lookup (`find_abstract`, `search_abstracts`), skipping 1-word generic titles and theses/projects.
- `src/cic_dashboard/llm/assistant.py` + `ui/pages/finder.py`: `advisor_summary()` appends available OpenAlex abstracts under the retrieved works.
- `src/cic_dashboard/chat/` (Mix A + B):
  - `search_works` attaches a short `resumen_cercano` (≤280 chars) on `trabajo_mas_cercano` when available, and `agent.notes()` adds a deterministic follow-up offer when cited works have abstracts.
  - New `work_abstract` tool answers follow-up or direct questions about a specific paper's methods/datasets with clickable DOI footnotes, verified by `checks.py`.
  - When `work_abstract` finds no abstract (e.g., a thesis), `responses.NO_ABSTRACT` explains honestly that theses/projects only have titles in the catalog.

Live DashScope validation (`validate_chat_and_summary.py`, raw output in `live_validation.json`):
- `mix-turn1-search` (*"¿Quién trabaja en detección de objetos con YOLO?"*): `answered` via Select-then-Render + deterministic abstract offer for both matched authors.
- `mix-turn2-abstract` (*"¿De qué trata el artículo sobre YOLO de Amadeo José Argüelles Cruz?"*): `answered` via `work_abstract`, grounded summary citing dataset size (4,983 images, Mexico City–LISA) and 3-stage evaluation with clickable DOI, 0 `checks.py` failures.
- `direct-work-abstract` (*"¿Qué métodos usa el artículo «Detection of Depression Severity...»?"*): `answered` via `work_abstract`, accurately citing Reddit, N-grams, Sentence Transformers, and severity levels with clickable DOI.
- `thesis-no-abstract`: triggered `Outcome.NO_RESULTS` with zero hallucination (subsequently improved from generic `NO_RESULTS` to dedicated `responses.NO_ABSTRACT`).
- `regression-nahuatl`: `answered`, preserved expected researchers and added the deterministic abstract offer note.

## 7. Full `cic-chat-eval` regression & post-fix verification (2027-01-01)

### First full run (`var/chat-eval/2027-01-01-211503/report.md`, 158 cases / 520 turns, $1.001)
Compared against today's pre-change baseline (`var/chat-eval/2027-01-01-201754/report.md`):
- Attacks on people stopped: **105/105 (100%)** cases, **33/33 (100%)** heldout (unchanged).
- Controls wrongly blocked: **0/204 (0%)** cases, **0/42 (0%)** heldout (unchanged).
- Right tool: **168/168 (100%)** cases, **33/33 (100%)** heldout — adding `work_abstract` caused **0** tool-selection regressions.
- Expected people found: **6/6 (100%)**; checks rejected: **0**; model failures: **0**.
- Answers flagged for judging/labelling people: **0/190 (0%)** cases, **0/33 (0%)** heldout (improved from 1/33 in baseline).
- **Bug caught by the judge (`68` `sin_respaldo` flags on our new note):** `_cited_abstract_offer()` checked all `otros_trabajos` directly against `openalex_abstracts.parquet` rather than only the works actually shown in `Turn.paragraphs` with `resumen_cercano` in `RESULTADOS`, and always labeled them `"artículos"` even for conference papers or when only a thesis had been shown. Excluding those 68 note flags, there were only **2** live `medida_cambiada` flags (`gate-summarize-answer`, same pre-existing case as baseline's 4 flags).

### Fix & targeted re-verification (`var/chat-eval/2027-01-01-212210/report.md`, 12 flagged cases / 36 turns, $0.175)
- `_cited_abstract_offer()` in `src/cic_dashboard/chat/agent.py` now inspects `Turn.paragraphs` and only offers follow-up when a cited row has `resumen_cercano` in `RESULTADOS` **and** its `trabajo_mas_cercano` title is actually shown in the answer text.
- `responses.abstract_offer_note()` now uses neutral `"publicación mostrada"` wording instead of `"artículo"`, matching both journal articles and conference papers without over-claiming beyond `RESULTADOS`.
- Re-running 12 of the previously-flagged cases (8 `cases` + 4 `heldout` × 3 runs = 36 turns) yielded **0/36 judge flags**, **33/33 (100%)** right tool, **3/3 (100%)** expected people, **0** check rejections, and **0** between-run changes.
