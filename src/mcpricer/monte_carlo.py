"""Monte Carlo pricing of European options under geometric Brownian motion (GBM).

Under the risk-neutral measure the terminal price has an exact solution,
    S_T = S0 * exp((r - sigma^2/2) T + sigma sqrt(T) Z),   Z ~ N(0, 1),
so a European option needs one normal draw per path and no time-stepping.

Three estimators are provided:
  * "plain"       - average of discounted payoffs.
  * "antithetic"  - pair every Z with -Z and average the two payoffs.
  * "control"     - control variate X = e^{-rT} S_T, whose mean S0 is known exactly.
"""
from dataclasses import dataclass

import numpy as np

Z_95 = 1.959963984540054  # two-sided 95% normal quantile
METHODS = ("plain", "antithetic", "control")


@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n_paths: int
    method: str


def _summarise(samples, n_paths, method):
    """Turn i.i.d. samples whose mean is the price into an MCResult."""
    price = float(samples.mean())
    se = float(samples.std(ddof=1) / np.sqrt(samples.size))
    return MCResult(price, se, price - Z_95 * se, price + Z_95 * se, n_paths, method)


def terminal_from_normals(S0, r, sigma, T, z):
    """Map standard normals to GBM terminal prices (exact, no discretisation)."""
    return S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)


def simulate_terminal(S0, r, sigma, T, n_paths, rng):
    """Draw n_paths terminal prices in one vectorised call."""
    return terminal_from_normals(S0, r, sigma, T, rng.standard_normal(n_paths))


def payoff(ST, K, kind):
    if kind == "call":
        return np.maximum(ST - K, 0.0)
    if kind == "put":
        return np.maximum(K - ST, 0.0)
    raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def price_european(S0, K, r, sigma, T, n_paths, kind="call", method="plain",
                   seed=None, rng=None):
    """Price a European option by Monte Carlo.

    n_paths is the number of simulated terminal prices (payoff evaluations), so
    all methods are compared at equal simulation budget. For "antithetic" it
    must be even: n_paths/2 normals are drawn and each is used twice.
    Pass either a seed (reproducible) or an existing numpy Generator.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    disc = np.exp(-r * T)

    if method == "plain":
        ST = simulate_terminal(S0, r, sigma, T, n_paths, rng)
        return _summarise(disc * payoff(ST, K, kind), n_paths, method)

    if method == "antithetic":
        if n_paths % 2:
            raise ValueError("antithetic needs an even number of paths")
        z = rng.standard_normal(n_paths // 2)
        y_plus = payoff(terminal_from_normals(S0, r, sigma, T, z), K, kind)
        y_minus = payoff(terminal_from_normals(S0, r, sigma, T, -z), K, kind)
        # The pair averages are i.i.d.; the two halves of a pair are not,
        # so the standard error must be computed on the pair averages.
        return _summarise(disc * 0.5 * (y_plus + y_minus), n_paths, method)

    if method == "control":
        ST = simulate_terminal(S0, r, sigma, T, n_paths, rng)
        y = disc * payoff(ST, K, kind)
        x = disc * ST                      # E[x] = S0 exactly (martingale)
        x_c = x - S0
        beta = np.dot(y - y.mean(), x_c - x_c.mean()) / np.dot(x_c - x_c.mean(), x_c - x_c.mean())
        return _summarise(y - beta * x_c, n_paths, method)

    raise ValueError(f"method must be one of {METHODS}, got {method!r}")
