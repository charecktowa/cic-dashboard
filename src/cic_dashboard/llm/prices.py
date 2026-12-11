"""What each call costs, computed locally from the tokens the API reports.

The chat's monthly budget adds these up, so a model without a price is an error rather than
a free call: switching models must not switch the budget off.
"""

from dataclasses import dataclass

PER_MILLION = 1_000_000


@dataclass(frozen=True)
class Price:
    """USD per million tokens. Cached input falls back to the full input price."""

    input: float
    output: float
    cached_input: float | None = None


@dataclass(frozen=True)
class Usage:
    """The tokens one call used, as the API reported them."""

    model: str
    input_tokens: int
    output_tokens: int = 0
    # Part of input_tokens that hit the prompt cache, billed at a lower price.
    cached_tokens: int = 0


# International prices (ap-southeast-1), checked on 2026-12-10.
PRICES = {
    "decision-model": Price(input=0.042, output=0.0),
    "qwen3.7-flash": Price(input=0.03, output=0.13),
    "qwen3.8-flash": Price(input=0.15, output=0.47, cached_input=0.016),
}


class UnknownModelError(KeyError):
    """A model with no price: its calls cannot be counted against the budget."""


def cost(usage: Usage) -> float:
    """The call's cost in USD."""
    price = PRICES.get(usage.model)
    if price is None:
        raise UnknownModelError(f"No price for model {usage.model!r}")
    cached_price = price.input if price.cached_input is None else price.cached_input
    fresh = usage.input_tokens - usage.cached_tokens
    cached = usage.cached_tokens * cached_price
    return (fresh * price.input + cached + usage.output_tokens * price.output) / PER_MILLION
