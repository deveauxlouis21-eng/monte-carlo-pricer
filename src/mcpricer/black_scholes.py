"""Closed-form Black-Scholes prices and Greeks for a non-dividend-paying stock.

All functions are vectorised: S, K, r, sigma, T may be floats or NumPy arrays.
Vega is returned per 1.00 change in volatility (divide by 100 for "per vol point").
"""
import numpy as np
from scipy.stats import norm


def _d1_d2(S, K, r, sigma, T):
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def _check_kind(kind):
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def bs_price(S, K, r, sigma, T, kind="call"):
    """Black-Scholes price of a European call or put."""
    _check_kind(kind)
    d1, d2 = _d1_d2(S, K, r, sigma, T)
    disc_k = K * np.exp(-r * T)
    if kind == "call":
        return S * norm.cdf(d1) - disc_k * norm.cdf(d2)
    return disc_k * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_delta(S, K, r, sigma, T, kind="call"):
    """dV/dS. Call: N(d1); put: N(d1) - 1."""
    _check_kind(kind)
    d1, _ = _d1_d2(S, K, r, sigma, T)
    return norm.cdf(d1) if kind == "call" else norm.cdf(d1) - 1.0


def bs_gamma(S, K, r, sigma, T):
    """d2V/dS2 (identical for calls and puts)."""
    d1, _ = _d1_d2(S, K, r, sigma, T)
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def bs_vega(S, K, r, sigma, T):
    """dV/dsigma (identical for calls and puts), per 1.00 of volatility."""
    d1, _ = _d1_d2(S, K, r, sigma, T)
    return S * norm.pdf(d1) * np.sqrt(T)
