import numpy as np
import pytest

from mcpricer.black_scholes import bs_price
from mcpricer.monte_carlo import METHODS, price_european

S0, r, sigma, T = 100.0, 0.05, 0.20, 1.0


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("K", [90.0, 100.0, 110.0])
def test_mc_within_3_standard_errors_of_bs(K, kind, method):
    res = price_european(S0, K, r, sigma, T, 200_000, kind, method, seed=123)
    bs = bs_price(S0, K, r, sigma, T, kind)
    assert abs(res.price - bs) < 3 * res.std_error
    assert res.ci_low < res.price < res.ci_high


@pytest.mark.parametrize("method", METHODS)
def test_ci_coverage_is_about_95_percent(method):
    """The reported SE is honest: across 400 independent seeds roughly 95% of the
    95% CIs should contain the true price (binomial sd ~1.1%, so allow 91-99%)."""
    bs = bs_price(S0, 100.0, r, sigma, T, "call")
    hits = [price_european(S0, 100.0, r, sigma, T, 10_000, "call", method, seed=s).ci_low <= bs
            <= price_european(S0, 100.0, r, sigma, T, 10_000, "call", method, seed=s).ci_high
            for s in range(400)]
    assert 0.91 <= np.mean(hits) <= 0.99


def test_mc_put_call_parity():
    c = price_european(S0, 100.0, r, sigma, T, 500_000, "call", seed=7)
    p = price_european(S0, 100.0, r, sigma, T, 500_000, "put", seed=7)
    # Same seed -> same paths, so C - P = mean(disc*S_T) - K e^{-rT}; within MC noise of S0 - K e^{-rT}.
    assert c.price - p.price == pytest.approx(S0 - 100.0 * np.exp(-r * T), abs=0.1)


def test_seed_is_reproducible():
    a = price_european(S0, 100.0, r, sigma, T, 10_000, seed=1)
    b = price_european(S0, 100.0, r, sigma, T, 10_000, seed=1)
    assert a == b


def test_variance_reduction_actually_reduces_variance():
    se = {m: price_european(S0, 100.0, r, sigma, T, 200_000, "call", m, seed=5).std_error
          for m in METHODS}
    assert se["antithetic"] < se["plain"]
    assert se["control"] < se["antithetic"]


def test_input_validation():
    with pytest.raises(ValueError):
        price_european(S0, 100.0, r, sigma, T, 1001, method="antithetic", seed=0)
    with pytest.raises(ValueError):
        price_european(S0, 100.0, r, sigma, T, 1000, method="quasi", seed=0)
