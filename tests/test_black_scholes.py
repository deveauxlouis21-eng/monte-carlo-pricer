import numpy as np
import pytest

from mcpricer.black_scholes import bs_delta, bs_gamma, bs_price, bs_vega

BASE = dict(S=100.0, K=100.0, r=0.05, sigma=0.20, T=1.0)


def test_hull_textbook_example():
    # Hull, Options, Futures & Other Derivatives, Example 15.6: c = 4.76, p = 0.81
    assert bs_price(42, 40, 0.10, 0.20, 0.5, "call") == pytest.approx(4.76, abs=5e-3)
    assert bs_price(42, 40, 0.10, 0.20, 0.5, "put") == pytest.approx(0.81, abs=5e-3)


def test_base_case_reference_values():
    # Widely quoted values for S=K=100, r=5%, sigma=20%, T=1
    assert bs_price(**BASE, kind="call") == pytest.approx(10.4506, abs=1e-4)
    assert bs_price(**BASE, kind="put") == pytest.approx(5.5735, abs=1e-4)
    assert bs_delta(**BASE, kind="call") == pytest.approx(0.6368, abs=1e-4)
    assert bs_delta(**BASE, kind="put") == pytest.approx(-0.3632, abs=1e-4)
    assert bs_gamma(**BASE) == pytest.approx(0.018762, abs=1e-6)
    assert bs_vega(**BASE) == pytest.approx(37.524, abs=1e-3)


@pytest.mark.parametrize("K", [70, 90, 100, 110, 130])
@pytest.mark.parametrize("T", [0.1, 1.0, 3.0])
def test_put_call_parity(K, T):
    S, r, sigma = 100.0, 0.05, 0.2
    c = bs_price(S, K, r, sigma, T, "call")
    p = bs_price(S, K, r, sigma, T, "put")
    assert c - p == pytest.approx(S - K * np.exp(-r * T), abs=1e-10)


@pytest.mark.parametrize("K", [80, 100, 120])
def test_greeks_match_finite_differences(K):
    S, r, sigma, T, h = 100.0, 0.05, 0.2, 1.0, 1e-3
    for kind in ("call", "put"):
        up, mid, dn = (bs_price(S + d, K, r, sigma, T, kind) for d in (h, 0, -h))
        assert bs_delta(S, K, r, sigma, T, kind) == pytest.approx((up - dn) / (2 * h), rel=1e-6)
        assert bs_gamma(S, K, r, sigma, T) == pytest.approx((up - 2 * mid + dn) / h**2, rel=1e-4)
        vu = bs_price(S, K, r, sigma + h, T, kind)
        vd = bs_price(S, K, r, sigma - h, T, kind)
        assert bs_vega(S, K, r, sigma, T) == pytest.approx((vu - vd) / (2 * h), rel=1e-4)


def test_vectorised_and_bad_kind():
    K = np.array([90.0, 100.0, 110.0])
    prices = bs_price(100.0, K, 0.05, 0.2, 1.0)
    assert prices.shape == (3,) and np.all(np.diff(prices) < 0)  # call value falls with strike
    with pytest.raises(ValueError):
        bs_price(100, 100, 0.05, 0.2, 1.0, "straddle")
