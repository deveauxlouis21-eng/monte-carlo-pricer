"""Stretch goal: arithmetic-average Asian call by Monte Carlo.

The arithmetic average of lognormals is not lognormal, so there is no simple
closed form. The *geometric* average IS lognormal and has an exact price, so it
makes an excellent control variate (Kemna & Vorst, 1990): the two averages are
almost perfectly correlated.

Averaging is over n_steps equally spaced fixing dates t_i = i T / n_steps, i = 1..n.
"""
import numpy as np
from scipy.stats import norm

from .monte_carlo import MCResult, _summarise


def geometric_asian_call_price(S0, K, r, sigma, T, n_steps):
    """Exact price of a discretely monitored geometric-average Asian call."""
    n = n_steps
    mu = np.log(S0) + (r - 0.5 * sigma**2) * T * (n + 1) / (2 * n)
    var = sigma**2 * T * (n + 1) * (2 * n + 1) / (6 * n**2)
    sd = np.sqrt(var)
    d2 = (mu - np.log(K)) / sd
    d1 = d2 + sd
    return float(np.exp(-r * T) * (np.exp(mu + 0.5 * var) * norm.cdf(d1) - K * norm.cdf(d2)))


def simulate_paths(S0, r, sigma, T, n_steps, n_paths, rng):
    """GBM paths at the fixing dates, shape (n_paths, n_steps). Exact log-increments."""
    dt = T / n_steps
    incr = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
    return S0 * np.exp(np.cumsum(incr, axis=1))


def price_asian_call(S0, K, r, sigma, T, n_steps, n_paths, method="plain",
                     seed=None, batch_size=100_000):
    """Arithmetic Asian call. method: "plain", "geometric_cv", or "geometric" (validation).

    Paths are generated in batches so memory stays bounded at n_paths x n_steps.
    """
    rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)
    ys, xs = [], []
    remaining = n_paths
    while remaining > 0:
        m = min(batch_size, remaining)
        S = simulate_paths(S0, r, sigma, T, n_steps, m, rng)
        ys.append(disc * np.maximum(S.mean(axis=1) - K, 0.0))
        xs.append(disc * np.maximum(np.exp(np.log(S).mean(axis=1)) - K, 0.0))
        remaining -= m
    y, x = np.concatenate(ys), np.concatenate(xs)

    if method == "plain":
        return _summarise(y, n_paths, method)
    if method == "geometric":
        return _summarise(x, n_paths, method)
    if method == "geometric_cv":
        x_c = x - geometric_asian_call_price(S0, K, r, sigma, T, n_steps)
        dx = x_c - x_c.mean()
        beta = np.dot(y - y.mean(), dx) / np.dot(dx, dx)
        return _summarise(y - beta * x_c, n_paths, method)
    raise ValueError(f"unknown method {method!r}")
