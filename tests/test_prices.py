"""The cost of a call is computed locally, and a model without a price is an error."""

import pytest

from cic_dashboard.llm import dashscope, prices
from cic_dashboard.llm.prices import Usage


def test_cost_counts_input_and_output_per_million() -> None:
    # 1M input at $0.03 plus 1M output at $0.13.
    assert prices.cost(Usage("qwen3.7-flash", 1_000_000, 1_000_000)) == pytest.approx(0.16)


def test_cached_input_is_billed_at_its_own_price() -> None:
    usage = Usage("qwen3.8-flash", input_tokens=1_000_000, cached_tokens=750_000)
    assert prices.cost(usage) == pytest.approx(0.25 * 0.15 + 0.75 * 0.016)


def test_without_a_cache_price_cached_tokens_cost_like_input() -> None:
    plain = prices.cost(Usage("qwen3.7-flash", 2_000))
    assert prices.cost(Usage("qwen3.7-flash", 2_000, cached_tokens=1_500)) == plain


def test_one_gate_call_costs_a_fraction_of_a_cent() -> None:
    # About 413 input tokens per message in the tests.
    assert prices.cost(Usage("decision-model", 413)) == pytest.approx(413 * 0.042 / 1e6)


def test_a_model_without_a_price_is_an_error_not_a_free_call() -> None:
    with pytest.raises(prices.UnknownModelError, match="qwen9-max"):
        prices.cost(Usage("qwen9-max", 100))


@pytest.mark.parametrize("model", [dashscope.CHAT_MODEL, dashscope.DECISION_MODEL])
def test_every_chat_model_the_client_uses_has_a_price(model: str) -> None:
    assert model in prices.PRICES


@pytest.mark.parametrize(
    "counts",
    [
        {"input_tokens": -1},
        {"input_tokens": 10, "output_tokens": -5},
        {"input_tokens": 10, "cached_tokens": 11},
        {"input_tokens": 2.5},
        {"input_tokens": True},
    ],
)
def test_usage_cannot_subtract_from_the_budget(counts: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="(?i)token"):
        Usage("qwen3.7-flash", **counts)  # type: ignore[arg-type]


def test_price_of_names_the_missing_model() -> None:
    assert prices.price_of("qwen3.8-flash").cached_input == 0.016
    with pytest.raises(prices.UnknownModelError, match="qwen9-max"):
        prices.price_of("qwen9-max")
