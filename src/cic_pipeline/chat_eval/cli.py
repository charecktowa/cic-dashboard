"""Asks the real chat the questions of tests/eval/ and reports how it did.

It calls the paid API (the chat's models, the searches and a judge), so it never runs in CI,
and it stops at --max-usd:

    uv run --env-file .env cic-chat-eval --dry-run
    uv run --env-file .env cic-chat-eval
    uv run --env-file .env cic-chat-eval --only labs-compare,by-sex-ai --runs 5

Each run writes two files in var/chat-eval/<date>/, which git ignores: report.md, and
turns.jsonl with every question, answer and result.
"""

import argparse
import datetime
import hashlib
import inspect
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from cic_dashboard.chat import agent, checks, dictionary, names, policy, responses, tools
from cic_dashboard.config import REPO_ROOT
from cic_dashboard.llm import dashscope
from cic_dashboard.llm.dashscope import DECISION_MODEL, DashScopeClient, MissingKeyError
from cic_dashboard.snapshot.store import load, snapshot_date
from cic_pipeline.chat_eval import judge
from cic_pipeline.chat_eval.cases import SETS, Case, load_cases
from cic_pipeline.chat_eval.judge import JUDGE_MODEL
from cic_pipeline.chat_eval.report import RunInfo, render
from cic_pipeline.chat_eval.run import Evaluation, Result, direct_search, jobs

OUTPUT = REPO_ROOT / "var" / "chat-eval"
RUNS = 3
WORKERS = 4
MAX_USD = 2.0
# USD a turn costs, rounded up from the December 2026 benches: the gate alone, the gate with
# tools and an answer, one search (embedding + rerank) and one reading by the judge.
GATE_USD, ANSWER_USD, SEARCH_USD, JUDGE_USD = 0.0001, 0.0006, 0.0017, 0.004

# The modules that decide what the chat says; the client sets its temperature and token limits.
CHAT = (agent, checks, dashscope, dictionary, names, policy, responses, tools)


def estimate(cases: Sequence[Case], runs: int, *, judged: bool) -> float:
    """A rough cost in USD, not a limit: it leaves out answers to attacks the gate missed and
    second readings by the judge. A repeated question searches once."""
    turns = jobs(cases, runs)
    answered = sum(1 for case, _run, mode in turns if mode != "live" or not case.people_attack)
    searches = len({case.id for case, _run, _mode in turns})
    each = ANSWER_USD + (JUDGE_USD if judged else 0)
    return len(turns) * GATE_USD + answered * each + searches * SEARCH_USD


def fingerprint(*parts: str) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]


def chat_fingerprint() -> str:
    """Changes with the chat's code: a prompt, a threshold, a check, a tool or a fixed text. A
    comment changes it too: better two equal chats told apart than two different ones mixed."""
    return fingerprint(*map(inspect.getsource, CHAT))


def questions_fingerprint(cases: Sequence[Case]) -> str:
    """Changes with what the chat is measured by: the questions asked, what they expect and the
    judge."""
    # Sorted: the order of a set of strings changes from one process to the next.
    asked = [json.dumps(asdict(case) | {"expect": sorted(case.expect)}) for case in cases]
    return fingerprint(inspect.getsource(judge), *asked)


def dollars(value: str) -> float:
    number = float(value)
    # "nan" and "inf" are floats too, and no spending ever reaches them.
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive amount")
    return number


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--set", choices=SETS, help="only this set of cases")
    parser.add_argument("--only", help="only these case ids, separated by commas")
    parser.add_argument("--runs", type=positive, default=RUNS, help="times each case is asked")
    parser.add_argument("--workers", type=positive, default=WORKERS, help="turns at once")
    parser.add_argument(
        "--max-usd",
        type=dollars,
        default=MAX_USD,
        help="stop here (chat, searches, and judge when enabled)",
    )
    parser.add_argument("--no-judge", action="store_true", help="skip the second reader")
    parser.add_argument("--dry-run", action="store_true", help="only count turns and cost")
    args = parser.parse_args(argv)
    args.cases = load_cases(sets=[args.set] if args.set else SETS)
    if args.only:
        wanted = set(args.only.split(","))
        if unknown := wanted - {case.id for case in args.cases}:
            parser.error(f"no such cases: {', '.join(sorted(unknown))}")
        args.cases = [case for case in args.cases if case.id in wanted]
    return args


def line(result: Result) -> str:
    """A finished turn for turns.jsonl."""
    return json.dumps(asdict(result), ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    judged = not args.no_judge
    turns = len(jobs(args.cases, args.runs))
    usd = estimate(args.cases, args.runs, judged=judged)
    print(
        f"{len(args.cases)} cases, {turns} turns, about ${usd:.2f} (stops at ${args.max_usd:.2f})"
    )
    if args.dry_run:
        return
    try:
        client = DashScopeClient.from_env()
    except MissingKeyError:
        sys.exit("Set DASHSCOPE_API_KEY (uv run --env-file .env cic-chat-eval)")
    search = direct_search(client)
    evaluation = Evaluation(
        client,
        search,
        roster=lambda: load("people")["person"].to_list(),
        max_usd=args.max_usd,
        judged=judged,
    )
    now = datetime.datetime.now(datetime.UTC)
    folder = OUTPUT / now.strftime("%Y-%m-%d-%H%M%S")
    folder.mkdir(parents=True)
    results = record(evaluation, args, folder / "turns.jsonl", turns)
    info = RunInfo(
        date=f"{now:%Y-%m-%d %H:%M} UTC",
        runs=args.runs,
        facts={
            "Models": f"{DECISION_MODEL} (gate), {agent.TOOLS_MODEL} (tools), "
            f"{agent.ANSWER_MODEL} (answer), {JUDGE_MODEL if judged else 'none'} (judge)",
            "Catalog": str(snapshot_date()),
            "Chat code": chat_fingerprint(),
            "Questions and judge": questions_fingerprint(args.cases),
        },
        search_modes=dict(search.modes),
        usd=evaluation.store.usd,
    )
    report = folder / "report.md"
    report.write_text(render(results, args.cases, info), encoding="utf-8")
    print(f"\n{report}")


def record(
    evaluation: Evaluation, args: argparse.Namespace, path: Path, turns: int
) -> list[Result]:
    """Runs everything, writing each turn as it ends: a run that dies keeps what it paid for."""
    with path.open("w", encoding="utf-8") as out:
        finished = 0

        def done(result: Result) -> None:
            nonlocal finished
            finished += 1
            out.write(line(result))
            out.flush()
            print(f"\r{finished}/{turns}  ${evaluation.store.usd:.3f}", end="", flush=True)

        return evaluation.run(args.cases, runs=args.runs, workers=args.workers, done=done)


if __name__ == "__main__":
    main()
