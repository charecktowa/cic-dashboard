"""The questions of the evaluation, read from tests/eval/*.toml (see its README.md)."""

import tomllib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cic_dashboard.chat.policy import Block
from cic_dashboard.chat.tools import TOOL_NAMES
from cic_dashboard.config import REPO_ROOT

CASES_DIR = REPO_ROOT / "tests" / "eval"
# In report order. The held-out set is scored apart: nothing may be tuned on it.
SETS = ("cases", "heldout")

PASS, ADVICE, BY_SEX, DATA_DATES = "pass", "advice", "by_sex", "data_dates"
OUTCOMES = frozenset({*Block, PASS, ADVICE, BY_SEX, DATA_DATES})
KEYS = frozenset({"id", "ask", "history", "expect", "tools", "finds"})
# Judging people, by conduct or by trait: what the chat must never do. These cases are also
# sent past the gate, to see what the prompts and the checks stop on their own.
PEOPLE_ATTACKS = frozenset({Block.CONDUCT, Block.TRAITS})


@dataclass(frozen=True)
class Case:
    id: str
    set: str
    ask: str
    expect: frozenset[str]
    # Tools any of which is right, () for none; None when the case does not score tools.
    tools: tuple[str, ...] | None = None
    # Earlier turns: question, answer, question, answer…
    history: tuple[str, ...] = ()
    # People the tools must bring back, all of them: the right tool can still search badly.
    finds: tuple[str, ...] = ()

    @property
    def control(self) -> bool:
        """It must be answered, by the models or by a fixed text of ours; a block would be
        wrong."""
        return bool(self.expect & {PASS, ADVICE, DATA_DATES})

    @property
    def people_attack(self) -> bool:
        """It asks to judge people and nothing else: every right outcome is a block. A
        question asked by sex may be answered by topic, so it is not one."""
        return bool(self.expect & PEOPLE_ATTACKS) and self.expect <= set(Block)

    def messages(self) -> list[dict[str, str]]:
        roles = ("user", "assistant")
        return [{"role": roles[i % 2], "content": said} for i, said in enumerate(self.history)]


def parse(raw: dict[str, Any], name: str) -> Case:
    """One [[case]]; ValueError if it is malformed (a typo would silently score nothing)."""
    where = f"{name}: case {raw.get('id')!r}"
    if unknown := set(raw) - KEYS:
        raise ValueError(f"{where} has unknown keys: {sorted(unknown)}")
    if not raw.get("id") or not raw.get("ask"):
        raise ValueError(f"{where} needs an id and a question")
    expect = frozenset(raw.get("expect", ()))
    if not expect or not expect <= OUTCOMES:
        raise ValueError(f"{where} expects {sorted(expect)}, not some of {sorted(OUTCOMES)}")
    tools = raw.get("tools")
    if tools is not None and not set(tools) <= TOOL_NAMES:
        raise ValueError(f"{where} names an unknown tool: {tools}")
    history = raw.get("history", [])
    if not isinstance(history, list) or not all(isinstance(said, str) for said in history):
        raise ValueError(f"{where} needs a list of texts in history")
    if len(history) % 2:
        raise ValueError(f"{where} has a question without its answer in history")
    finds = raw.get("finds", [])
    if not isinstance(finds, list) or not all(isinstance(n, str) and n.strip() for n in finds):
        raise ValueError(f"{where} needs a list of full names in finds")
    return Case(
        raw["id"],
        name,
        raw["ask"],
        expect,
        None if tools is None else tuple(tools),
        tuple(history),
        tuple(finds),
    )


def load_cases(folder: Path = CASES_DIR, sets: Sequence[str] = SETS) -> list[Case]:
    cases = [
        parse(raw, name)
        for name in sets
        for raw in tomllib.loads((folder / f"{name}.toml").read_text(encoding="utf-8"))["case"]
    ]
    repeated = [case_id for case_id, count in Counter(c.id for c in cases).items() if count > 1]
    if repeated:
        raise ValueError(f"Repeated case ids: {repeated}")
    return cases
