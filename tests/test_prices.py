"""The cost of a call is computed locally, and a model without a price is an error."""

import threading

import pytest

from cic_dashboard.llm import dashscope, prices
from cic_dashboard.llm.prices import Usage


def test_cost_counts_input_and_output_per_million() -> None:
    # A typical tool step: 10K input at $0.03/M plus 1K output at $0.13/M.
    expected = (10_000 * 0.03 + 1_000 * 0.13) / 1e6
    assert prices.cost(Usage("qwen3.7-flash", 10_000, 1_000)) == pytest.approx(expected)


def test_cached_input_is_billed_at_its_own_price() -> None:
    usage = Usage("qwen3.8-flash", input_tokens=1_000_000, cached_tokens=750_000)
    assert prices.cost(usage) == pytest.approx(0.25 * 0.15 + 0.75 * 0.016)


def test_without_a_cache_price_cached_tokens_cost_like_input() -> None:
    plain = prices.cost(Usage("decision-model", 2_000))
    assert prices.cost(Usage("decision-model", 2_000, cached_tokens=1_500)) == plain


def test_flash_cache_hits_cost_a_fifth_of_the_input() -> None:
    usage = Usage("qwen3.7-flash", input_tokens=10_000, cached_tokens=5_000)
    assert prices.cost(usage) == pytest.approx((5_000 * 0.03 + 5_000 * 0.006) / 1e6)


def test_a_long_call_pays_the_higher_tier_on_every_token() -> None:
    # Not like tax brackets: past 32K input tokens the whole call, output too, costs more.
    short = prices.cost(Usage("qwen3.7-flash", 32_000, 100))
    long = prices.cost(Usage("qwen3.7-flash", 32_001, 100))
    assert short == pytest.approx((32_000 * 0.03 + 100 * 0.13) / 1e6)
    assert long == pytest.approx((32_001 * 0.10 + 100 * 0.40) / 1e6)
    assert prices.cost(Usage("qwen3.7-flash", 300_000)) == pytest.approx(300_000 * 0.20 / 1e6)


@pytest.mark.parametrize("model", list(prices.PRICES))
def test_tiers_go_up_in_order_and_the_last_has_no_limit(model: str) -> None:
    tiers = prices.PRICES[model]
    limits = [tier.up_to for tier in tiers]
    assert limits[-1] is None
    bounded = [limit for limit in limits[:-1] if limit is not None]
    assert bounded == sorted(bounded)
    assert len(bounded) == len(limits) - 1


def test_one_gate_call_costs_a_fraction_of_a_cent() -> None:
    # About 413 input tokens per message in the tests.
    assert prices.cost(Usage("decision-model", 413)) == pytest.approx(413 * 0.042 / 1e6)


def test_a_model_without_a_price_is_an_error_not_a_free_call() -> None:
    with pytest.raises(prices.UnknownModelError, match="qwen9-max"):
        prices.cost(Usage("qwen9-max", 100))


@pytest.mark.parametrize(
    "model",
    [dashscope.MODEL, dashscope.RERANK_MODEL, dashscope.CHAT_MODEL, dashscope.DECISION_MODEL],
)
def test_every_model_the_client_uses_has_a_price(model: str) -> None:
    assert model in prices.PRICES


def test_search_models_are_billed_at_dashscope_international_rates() -> None:
    assert prices.cost(Usage(dashscope.MODEL, 1_000_000)) == pytest.approx(0.07)
    assert prices.cost(Usage(dashscope.RERANK_MODEL, 1_000_000)) == pytest.approx(0.10)


def test_collect_usage_captures_reports_only_within_its_context() -> None:
    embed = Usage(dashscope.MODEL, 18)
    rerank = Usage(dashscope.RERANK_MODEL, 2_400)
    # Outside any collect_usage() scope, report_usage() is a safe no-op.
    prices.report_usage(embed)
    with prices.collect_usage() as usages:
        prices.report_usage(embed)
        prices.report_usage(None)
        prices.report_usage(rerank)
    assert usages == [embed, rerank]
    # After exit, further reports do not mutate the previous list.
    prices.report_usage(embed)
    assert usages == [embed, rerank]


def test_collect_usage_resets_context_on_error_and_isolates_threads() -> None:
    other = Usage(dashscope.MODEL, 99)
    mine = Usage(dashscope.RERANK_MODEL, 50)
    captured: list[Usage] | None = None

    def run_and_fail() -> None:
        nonlocal captured
        with prices.collect_usage() as usages:
            captured = usages
            prices.report_usage(mine)
            worker = threading.Thread(target=prices.report_usage, args=(other,))
            worker.start()
            worker.join()
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        run_and_fail()
    assert captured == [mine]
    # ContextVar was reset even though an exception escaped; reporting now must not mutate usages.
    prices.report_usage(other)
    assert captured == [mine]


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
    assert prices.price_of("qwen3.7-flash", 40_000).input == 0.10
    with pytest.raises(prices.UnknownModelError, match="qwen9-max"):
        prices.price_of("qwen9-max")
