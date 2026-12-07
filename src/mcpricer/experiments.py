"""Experiments: convergence study, strike comparison and Asian pricing. Return lists of dict rows."""
import time

import numpy as np

from .asian import geometric_asian_call_price, price_asian_call
from .black_scholes import bs_price
from .monte_carlo import METHODS, price_european


def path_grid(lo_exp=2, hi_exp=7, points_per_decade=2):
    """Log-spaced N from 10^lo to 10^hi, rounded to even integers (antithetic needs pairs)."""
    exps = np.linspace(lo_exp, hi_exp, (hi_exp - lo_exp) * points_per_decade + 1)
    return [int(2 * round(10**e / 2)) for e in exps]


def _timed(fn, repeats):
    """Run fn `repeats` times; return (last result, fastest wall time).
    Taking the minimum filters out OS noise, which dominates for small N."""
    best, out = np.inf, None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


def convergence_study(S0, K, r, sigma, T, kind, grid, seed):
    bs = float(bs_price(S0, K, r, sigma, T, kind))
    rows = []
    for method in METHODS:
        for n in grid:
            res, secs = _timed(
                lambda: price_european(S0, K, r, sigma, T, n, kind, method, seed=seed),
                repeats=5 if n <= 100_000 else 1)
            err = res.price - bs
            rows.append(dict(
                strike=K, kind=kind, method=method, n_paths=n,
                mc_price=res.price, bs_price=bs, abs_error=abs(err),
                pct_error=100 * abs(err) / bs, std_error=res.std_error,
                ci_low=res.ci_low, ci_high=res.ci_high,
                within_ci=bool(res.ci_low <= bs <= res.ci_high),
                runtime_s=secs))
    return rows


def strike_comparison(S0, strikes, r, sigma, T, n_paths, seed):
    """All strikes x {call, put} x methods at one N, with variance-reduction factors.

    VRF = Var(plain) / Var(method) at the same number of paths = (SE_plain / SE_method)^2.
    Efficiency gain also charges for runtime: (SE^2 * time)_plain / (SE^2 * time)_method.
    """
    rows = []
    for K in strikes:
        for kind in ("call", "put"):
            bs = float(bs_price(S0, K, r, sigma, T, kind))
            base = {}
            for method in METHODS:
                res, secs = _timed(
                    lambda: price_european(S0, K, r, sigma, T, n_paths, kind, method, seed=seed),
                    repeats=3)
                if method == "plain":
                    base = dict(se=res.std_error, t=secs)
                rows.append(dict(
                    strike=K, moneyness=("ATM" if K == S0 else
                                         ("ITM" if (K < S0) == (kind == "call") else "OTM")),
                    kind=kind, method=method, n_paths=n_paths, mc_price=res.price,
                    bs_price=bs, pct_error=100 * abs(res.price - bs) / bs,
                    std_error=res.std_error, errors_in_se=abs(res.price - bs) / res.std_error,
                    vrf=(base["se"] / res.std_error) ** 2,
                    efficiency_gain=(base["se"] ** 2 * base["t"]) / (res.std_error ** 2 * secs),
                    runtime_s=secs))
    return rows


def asian_study(S0, K, r, sigma, T, n_steps, n_paths, seed):
    geo_exact = geometric_asian_call_price(S0, K, r, sigma, T, n_steps)
    rows = []
    for method in ("geometric", "plain", "geometric_cv"):
        res, secs = _timed(
            lambda: price_asian_call(S0, K, r, sigma, T, n_steps, n_paths, method, seed=seed), 1)
        rows.append(dict(method=method, n_steps=n_steps, n_paths=n_paths,
                         mc_price=res.price, std_error=res.std_error,
                         ci_low=res.ci_low, ci_high=res.ci_high,
                         geometric_exact=geo_exact, runtime_s=secs))
    se_plain = rows[1]["std_error"]
    for row in rows:
        row["vrf_vs_plain"] = (se_plain / row["std_error"]) ** 2
    return rows
