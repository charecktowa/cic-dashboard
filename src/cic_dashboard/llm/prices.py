"""What each call costs, computed locally from the tokens the API reports.

The chat's monthly budget adds these up, so a model without a price is an error rather than
a free call: switching models must not switch the budget off.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

PER_MILLION = 1_000_000


@dataclass(frozen=True)
class Price:
    """USD per million tokens for calls of up to `up_to` input tokens (None: no limit).

    Cached input falls back to the full input price.
    """

    input: float
    output: float
    cached_input: float | None = None
    up_to: int | None = None


@dataclass(frozen=True)
class Usage:
    """The tokens one call used, as the API reported them."""

    model: str
    input_tokens: int
    output_tokens: int = 0
    # Part of input_tokens that hit the prompt cache, billed at a lower price.
    cached_tokens: int = 0

    def __post_init__(self) -> None:
        # The budget adds these up: a negative count, or more cached tokens than input
        # tokens, would subtract from what was spent.
        counts = (self.input_tokens, self.output_tokens, self.cached_tokens)
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("Token counts must be non-negative integers")
        if self.cached_tokens > self.input_tokens:
            raise ValueError("Cached tokens cannot exceed input tokens")


# International prices (ap-southeast-1), checked on 2026-12-11. Each model lists its tiers in
# order. A tier covers the WHOLE call: one with 40K input tokens pays the second tier's price
# for all of them, input and output alike. Implicit-cache hits cost about 20% of the input
# price (qwen3.8-flash publishes its own).
K = 1_000
PRICES: dict[str, tuple[Price, ...]] = {
    "decision-model": (Price(input=0.042, output=0.0),),
    "qwen3.7-text-embedding": (Price(input=0.07, output=0.0),),
    "qwen3-rerank": (Price(input=0.10, output=0.0),),
    "qwen3.7-flash": (
        Price(input=0.03, output=0.13, cached_input=0.006, up_to=32 * K),
        Price(input=0.10, output=0.40, cached_input=0.02, up_to=256 * K),
        Price(input=0.20, output=0.80, cached_input=0.04),
    ),
    "qwen3.8-flash": (Price(input=0.15, output=0.47, cached_input=0.016),),
    # Only the evaluation's judge (cic-chat-eval) uses it, never the chat.
    "qwen4-max": (Price(input=1.50, output=4.50),),
}

# Active collector for the current execution context (thread/task); None outside collect_usage().
_USAGE_COLLECTOR: ContextVar[list[Usage] | None] = ContextVar("cic_usage_collector", default=None)


@contextmanager
def collect_usage() -> Iterator[list[Usage]]:
    """Collects Usage records reported via report_usage() in the current execution context.

    Paid search backends report token usage only on cache misses, so wrapping a tool run
    in collect_usage() captures real embedding/rerank spend without double-billing cache hits.
    """
    collected: list[Usage] = []
    token = _USAGE_COLLECTOR.set(collected)
    try:
        yield collected
    finally:
        _USAGE_COLLECTOR.reset(token)


def report_usage(usage: Usage | None) -> None:
    """Appends `usage` to the active collect_usage() list, if any; a no-op otherwise."""
    if usage is None:
        return
    collector = _USAGE_COLLECTOR.get()
    if collector is not None:
        collector.append(usage)


class UnknownModelError(KeyError):
    """A model with no price: its calls cannot be counted against the budget."""


def price_of(model: str, input_tokens: int = 0) -> Price:
    """The model's price for a call of `input_tokens`; UnknownModelError if it has none.

    The client checks it before a billable call, so no call is made that cost() could not
    count afterwards.
    """
    tiers = PRICES.get(model)
    if tiers is None:
        raise UnknownModelError(f"No price for model {model!r}")
    return next(tier for tier in tiers if tier.up_to is None or input_tokens <= tier.up_to)


def cost(usage: Usage) -> float:
    """The call's cost in USD, at the tier its input length falls in."""
    price = price_of(usage.model, usage.input_tokens)
    cached_price = price.input if price.cached_input is None else price.cached_input
    fresh = usage.input_tokens - usage.cached_tokens
    cached = usage.cached_tokens * cached_price
    return (fresh * price.input + cached + usage.output_tokens * price.output) / PER_MILLION
