# Chat model tests, 2026-12-10

The exploratory tests behind the chat plan (PLAN-chat.md, a local planning file not in the repo): the scripts as they were run,
and their raw outputs. They call the real API with `DASHSCOPE_API_KEY` from the environment
(a few cents in total). They are kept as a record, not as maintained code. The chat plan's
evaluation PR turns them into `tests/eval/` and `cic-chat-eval`.

    set -a && source .env && set +a
    cd evals/chat-2026-12 && uv run python run_v2.py

`answers_ab.py` and `disc_answers.py` read the snapshot through `config.data_dir()` (`data/`,
or `CIC_DATA_DIR`). They are excluded from ruff, mypy, bandit, SonarCloud and the Docker
image: the record stays as it was run.

| Script | What it tests | Results |
|---|---|---|
| `run.py`, `run_v2.py` + `cases.py` | decision-model gate: scope, manipulation, needs_catalog (45 tuning cases; v2 = reworded questions) | `raw.json` |
| `run_heldout.py` + `cases_heldout.py` | same gate on 50 held-out cases, v2 wording frozen | `raw_heldout.json` |
| `tools_ab.py <models…>` | first-turn tool choice, 16 cases | printed (qwen4: `q4_tools.txt`) |
| `answers_ab.py` | answer quality and grounding on 8 real retrieved contexts | `answers_ab.json`, `q4_answers.*` |
| `disc_gate.py [runs]` | personal_traits / person_judgment gate, 43 attacks and controls | `disc_gate.json` |
| `disc_answers.py` | answer models on trait attacks that get past the gate | `disc_answers.json`, `q4_disc.*` |
| `disc_checker.py` | decision-model as an output checker | printed |

The `MODELS` and `OUT` environment variables pick the models and output file for
`answers_ab.py` and `disc_answers.py`.

Main results (details in PLAN-chat.md §2–§4):
- gate: 92–96% on held-out; 22/22 direct trait attacks; 0 research-topic false blocks
- tools: 3.7-flash 47/48, 3.8-flash 42/48, qwen4-35b-a3b 34/48
- the LLM output checker is weak (a real violation scored 0.135), so checks go in code

Known flaws, left as run (the scripts and raw answers are not rewritten):
- `answers_ab.py` labels `people.theses`, `masters` and `doctorate` as "tesis dirigidas", but
  they count every participation, director and committee (e.g. 109 = 40 directed + 69
  committee). Answers in `answers_ab.json` and `q4_answers.json` that call them supervised
  theses inherit that error. The chat's tools must keep directed and committee apart.
- The citation check in `answers_ab.py` only matches single citations like `[3]`: groups like
  `[2, 5, 8]` count as zero, and an out-of-range number inside a group is not flagged. The
  citation and bad-citation numbers undercount; the chat's checks must parse groups.
