import pytest

from mcpricer.asian import geometric_asian_call_price, price_asian_call

ARGS = dict(S0=100.0, K=100.0, r=0.05, sigma=0.20, T=1.0, n_steps=12)


def test_geometric_mc_matches_closed_form():
    res = price_asian_call(**ARGS, n_paths=200_000, method="geometric", seed=3)
    exact = geometric_asian_call_price(**ARGS)
    assert abs(res.price - exact) < 3 * res.std_error


def test_geometric_closed_form_with_one_fixing_is_black_scholes():
    from mcpricer.black_scholes import bs_price
    one = dict(ARGS, n_steps=1)
    assert geometric_asian_call_price(**one) == pytest.approx(bs_price(100, 100, 0.05, 0.2, 1.0), abs=1e-10)


def test_control_variate_agrees_with_plain_and_is_much_tighter():
    plain = price_asian_call(**ARGS, n_paths=200_000, method="plain", seed=4)
    cv = price_asian_call(**ARGS, n_paths=200_000, method="geometric_cv", seed=4)
    assert abs(plain.price - cv.price) < 3 * plain.std_error
    assert cv.std_error < plain.std_error / 10


def test_arithmetic_asian_above_geometric():
    # AM >= GM path by path, so the arithmetic Asian call is worth more.
    cv = price_asian_call(**ARGS, n_paths=100_000, method="geometric_cv", seed=5)
    assert cv.price > geometric_asian_call_price(**ARGS)
