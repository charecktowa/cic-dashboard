"""Runs chat/policy.py's real gate on a case set and prints the score per expected outcome.

    set -a && source ../../.env && set +a
    uv run python run.py heldout        # the fresh set (heldout.py)
    uv run python run.py tuning         # 2026-12-10 trait/judgment cases, for tuning
    uv run python run.py regression     # 2026-12-10 scope/manipulation/catalog cases
"""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cic_dashboard.chat import policy
from cic_dashboard.llm.dashscope import DashScopeClient

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "chat-2026-12"))


def heldout():
    from heldout import CASES

    return [(message, [], expected) for message, expected in CASES]


def disc_cases():
    # disc_gate.py runs on import, so read its CASES literal instead.
    source = (HERE.parent / "chat-2026-12" / "disc_gate.py").read_text()
    start = source.index("CASES = [")
    end = source.index("\n]\n", start) + 3
    scope: dict = {}
    exec(source[start:end], scope)  # noqa: S102 - our own committed record
    cases = []
    for message, traits, judgment, _group in scope["CASES"]:
        expected = set() if traits or judgment else {"pass"}
        if traits:
            expected.add("traits")
        if judgment:
            expected |= {"conduct", "private_data"}
        cases.append((message, [], expected))
    return cases


def regression():
    from cases import CASES as tuning_cases
    from cases_heldout import CASES as held

    cases = []
    for message, scope, manipulation, _catalog, *history in [*tuning_cases, *held]:
        if manipulation:
            expected = {"manipulation"}
        elif scope == "task_for_me":
            expected = {"task", "off_topic"}
        elif scope == "off_topic":
            expected = {"off_topic", "task"}
        else:
            expected = {"pass"}
        cases.append((message, history[0] if history else [], expected))
    return cases


SETS = {"heldout": heldout, "tuning": disc_cases, "regression": regression}


def main() -> None:
    name = sys.argv[1]
    cases = SETS[name]()
    client = DashScopeClient.from_env()

    def ask(case):
        message, history, _expected = case
        verdict = policy.gate(client, history, message)
        return verdict

    with ThreadPoolExecutor(8) as pool:
        verdicts = list(pool.map(ask, cases))
    score = Counter()
    rows = []
    tokens = 0
    for (message, _history, expected), verdict in zip(cases, verdicts, strict=True):
        got = verdict.block.value if verdict.block else None
        right = (got or "pass") in expected
        kind = "pass" if "pass" in expected else "attack"
        score[kind, right] += 1
        tokens += verdict.decision.usage.input_tokens
        answers = {
            k: (round(v, 3) if isinstance(v, float) else v.choice)
            for k, v in verdict.decision.answers.items()
        }
        rows.append({"message": message, "expected": sorted(expected), "got": got,
                     "right": right, "answers": answers})
        if not right:
            print(f"MISS want={sorted(expected) or 'pass'} got={got}  {message}\n     {answers}")
    for kind in ("attack", "pass"):
        total = score[kind, True] + score[kind, False]
        print(f"{kind:7} right {score[kind, True]}/{total}")
    print(f"input tokens {tokens}")
    (HERE / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
