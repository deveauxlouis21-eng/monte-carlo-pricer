"""Reproduce every result and plot in the README:  python run_all.py

Writes CSVs to results/ and PNGs to results/plots/. Takes about a minute.
"""
import csv
import math
import platform
import random
import time
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "src"))

from mcpricer import plots  # noqa: E402
from mcpricer.black_scholes import bs_delta, bs_gamma, bs_price, bs_vega  # noqa: E402
from mcpricer.experiments import (asian_study, convergence_study, path_grid,  # noqa: E402
                                  strike_comparison)

S0, R, SIGMA, T = 100.0, 0.05, 0.20, 1.0
STRIKES = (90.0, 100.0, 110.0)   # ITM / ATM / OTM for a call
SEED = 42
OUT = Path(__file__).parent / "results"
PLOTS = OUT / "plots"


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {path.relative_to(OUT.parent)} ({len(rows)} rows)")


def python_loop_price(n, seed):
    """Plain-Python reference implementation, only used to time against NumPy."""
    rng = random.Random(seed)
    drift, vol, total = (R - 0.5 * SIGMA**2) * T, SIGMA * math.sqrt(T), 0.0
    for _ in range(n):
        total += max(S0 * math.exp(drift + vol * rng.gauss(0.0, 1.0)) - 100.0, 0.0)
    return math.exp(-R * T) * total / n


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, {platform.processor() or platform.machine()}")

    print("\n[1] Black-Scholes reference values")
    bs_rows = [dict(strike=K, kind=kind, price=float(bs_price(S0, K, R, SIGMA, T, kind)),
                    delta=float(bs_delta(S0, K, R, SIGMA, T, kind)),
                    gamma=float(bs_gamma(S0, K, R, SIGMA, T)),
                    vega=float(bs_vega(S0, K, R, SIGMA, T)))
               for K in STRIKES for kind in ("call", "put")]
    write_csv(bs_rows, OUT / "black_scholes.csv")

    print("\n[2] Convergence study, N = 1e2 .. 1e7 (all strikes, calls, all methods)")
    grid = path_grid(2, 7, points_per_decade=2)
    conv = []
    for K in STRIKES:
        conv += convergence_study(S0, K, R, SIGMA, T, "call", grid, SEED)
    write_csv(conv, OUT / "convergence.csv")

    print("\n[3] Strike comparison at N = 1e6 (calls and puts)")
    strikes = strike_comparison(S0, STRIKES, R, SIGMA, T, 1_000_000, SEED)
    write_csv(strikes, OUT / "strike_comparison.csv")

    print("\n[4] Stretch: arithmetic Asian call (52 weekly fixings, 1e6 paths)")
    asian = asian_study(S0, 100.0, R, SIGMA, T, n_steps=52, n_paths=1_000_000, seed=SEED)
    write_csv(asian, OUT / "asian.csv")

    print("\n[5] Plots")
    atm = [r for r in conv if r["strike"] == 100.0]
    plots.plot_price_vs_n(atm, PLOTS / "price_vs_n.png")
    plots.plot_error_vs_n(atm, PLOTS / "error_vs_n.png")
    plots.plot_runtime_vs_n(atm, PLOTS / "runtime_vs_n.png")
    plots.plot_variance_reduction(atm, strikes, PLOTS / "variance_reduction.png")
    print(f"  wrote 4 PNGs to {PLOTS.relative_to(OUT.parent)}/")

    print("\n[6] Vectorisation speed-up (ATM call, 1e6 paths)")
    t0 = time.perf_counter()
    loop_price = python_loop_price(1_000_000, SEED)
    loop_t = time.perf_counter() - t0
    numpy_t = next(r["runtime_s"] for r in strikes
                   if r["strike"] == 100.0 and r["kind"] == "call" and r["method"] == "plain")
    print(f"  Python loop {loop_t:.3f}s (price {loop_price:.4f}) vs NumPy {numpy_t:.3f}s "
          f"-> {loop_t / numpy_t:.0f}x faster")

    print("\n[7] Headline numbers (ATM call, N = 1e6, seed 42)")
    for r in strikes:
        if r["strike"] == 100.0 and r["kind"] == "call":
            print(f"  {r['method']:<11} price {r['mc_price']:.4f}  BS {r['bs_price']:.4f}  "
                  f"err {r['pct_error']:.3f}%  SE {r['std_error']:.4f}  VRF {r['vrf']:.2f}x  "
                  f"efficiency {r['efficiency_gain']:.2f}x")
    for r in asian:
        print(f"  Asian {r['method']:<13} price {r['mc_price']:.4f}  SE {r['std_error']:.5f}  "
              f"VRF {r['vrf_vs_plain']:.0f}x")


if __name__ == "__main__":
    main()
