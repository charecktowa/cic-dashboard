"""Chat totals from the telemetry file, for the server's operator.

    docker exec cic-dashboard python -m cic_dashboard.chat.stats --days 7

(The image installs no console scripts.) Prints, per day and for the whole period: messages,
cost, outcomes and block reasons, p50/p95 latency, tool use, failed checks and the 👎 rate.
Nothing it prints comes from what a visitor wrote.
"""

import argparse
import datetime
import time
from collections import Counter
from collections.abc import Sequence
from typing import Any

from cic_dashboard.chat.limits import this_month
from cic_dashboard.chat.telemetry import Telemetry, percentile
from cic_dashboard.config import chat_db_path


def summary(turns: Sequence[dict[str, Any]]) -> list[str]:
    """The lines for a group of turns."""
    outcomes = Counter(
        f"{t['outcome']}:{t['reason']}" if t["reason"] else t["outcome"] for t in turns
    )
    tools = Counter(call["name"] for t in turns for call in t["tools"] or [])
    checks = Counter(rule for t in turns for rule in t["failed_checks"] or [])
    answered = [t["total_ms"] for t in turns if t["outcome"] == "answered"]
    rated = [t["feedback"] for t in turns if t["feedback"] is not None]
    cost = sum(t["cost_usd"] or 0 for t in turns)
    # Exclude pre-migration rows (cached_tokens IS NULL) from both numerator and denominator.
    measured_cache = [t for t in turns if t.get("cached_tokens") is not None]
    total_input = sum(t["input_tokens"] or 0 for t in measured_cache)
    total_cached = sum(t["cached_tokens"] for t in measured_cache)
    lines = [
        f"  mensajes {len(turns)}  costo ${cost:.4f}",
        "  resultados " + ", ".join(f"{k} {v}" for k, v in outcomes.most_common()),
        f"  latencia de respuestas p50 {percentile(answered, 0.5) / 1000:.1f} s  "
        f"p95 {percentile(answered, 0.95) / 1000:.1f} s",
    ]
    if total_input > 0 and total_cached > 0:
        lines.append(
            f"  caché de entrada {total_cached:,}/{total_input:,} "
            f"({total_cached / total_input:.0%})"
        )
    if tools:
        lines.append("  herramientas " + ", ".join(f"{k} {v}" for k, v in tools.most_common()))
    if checks:
        lines.append("  revisiones fallidas " + ", ".join(f"{k} {v}" for k, v in checks.items()))
    if rated:
        lines.append(f"  👎 {rated.count(0)}/{len(rated)} valoraciones")
    return lines


def report(telemetry: Telemetry, days: int, now: float | None = None) -> str:
    """The printed report for the last `days` days, by local day."""
    now = time.time() if now is None else now
    turns = telemetry.turns_since(now - days * 86400)
    by_day: dict[str, list[dict[str, Any]]] = {}
    for turn in turns:
        day = datetime.datetime.fromtimestamp(turn["ts"]).date().isoformat()
        by_day.setdefault(day, []).append(turn)
    lines = [f"Chat, últimos {days} días ({telemetry.path})"]
    for day, group in by_day.items():
        lines += [day, *summary(group)]
    lines += ["Total", *summary(turns)] if turns else ["Sin mensajes."]
    month = this_month()
    lines.append(f"Gasto del mes {month}: ${telemetry.spent(month):.4f}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args(argv)
    print(report(Telemetry(chat_db_path()), args.days))  # noqa: T201 - a CLI's output


if __name__ == "__main__":
    main()
