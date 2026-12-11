"""Numbers and counts as the visitor reads them."""

import math
from typing import SupportsFloat, cast


def number(value: object) -> float:
    """Polars types its aggregates as any scalar; in these tables they are numbers."""
    return float(cast(SupportsFloat, value))


def ratio(part: object, whole: object) -> float:
    """part / whole, without dividing by zero when there is nothing."""
    return number(part) / max(number(whole), 1)


def count_label(n: int, noun: str) -> str:
    """'1 título', '2 títulos': the noun agrees with the count."""
    return f"{n:,} {noun}" if n == 1 else f"{n:,} {noun}s"


def fmt_share(value: float | None) -> str:
    return "—" if value is None or math.isnan(value) else f"{value:.0%}"
