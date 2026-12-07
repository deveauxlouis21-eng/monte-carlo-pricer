"""Matplotlib figures for the convergence study. Each function saves one PNG."""
import matplotlib

matplotlib.use("Agg")  # headless: render straight to file
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"plain": "#257de0", "antithetic": "#f47230", "control": "#00b894"}
LABELS = {"plain": "Plain MC", "antithetic": "Antithetic", "control": "Control variate"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False,
})


def _select(rows, method):
    sub = sorted((r for r in rows if r["method"] == method), key=lambda r: r["n_paths"])
    return {k: np.array([r[k] for r in sub]) for k in sub[0]}


def plot_price_vs_n(rows, path, method="plain"):
    d = _select(rows, method)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.fill_between(d["n_paths"], d["ci_low"], d["ci_high"], color=COLORS[method],
                    alpha=0.18, linewidth=0, label="95% confidence interval")
    ax.plot(d["n_paths"], d["mc_price"], "o-", color=COLORS[method], ms=4, label=f"{LABELS[method]} estimate")
    ax.axhline(d["bs_price"][0], color=TEXT, lw=1.2, ls="--",
               label=f"Black–Scholes = {d['bs_price'][0]:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("Number of simulated paths N")
    ax.set_ylabel("Option price")
    ax.set_title("ATM European call: Monte Carlo price converges to Black–Scholes", loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_error_vs_n(rows, path, method="plain"):
    d = _select(rows, method)
    n = d["n_paths"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(n, d["abs_error"], "o", color=COLORS[method], ms=5, label="|MC − BS| (one run)")
    ax.plot(n, d["std_error"], "-", color=COLORS[method], label="Standard error")
    ref = d["std_error"][0] * np.sqrt(n[0] / n)
    ax.plot(n, ref, ":", color=TEXT, lw=1.5, label=r"$\propto 1/\sqrt{N}$ reference")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of simulated paths N")
    ax.set_ylabel("Error (price units)")
    ax.set_title("Error shrinks like 1/√N (10× accuracy costs 100× paths)", loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_runtime_vs_n(rows, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in COLORS:
        d = _select(rows, m)
        ax.plot(d["n_paths"], d["runtime_s"], "o-", color=COLORS[m], ms=4, label=LABELS[m])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of simulated paths N")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("Runtime is flat for small N (overhead), then linear in N", loc="left")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_variance_reduction(conv_rows, strike_rows, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for m in COLORS:
        d = _select(conv_rows, m)
        ax1.plot(d["n_paths"], d["std_error"], "o-", color=COLORS[m], ms=4, label=LABELS[m])
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Number of simulated paths N")
    ax1.set_ylabel("Standard error")
    ax1.set_title("(a) ATM call: standard error vs N", loc="left")
    ax1.legend()

    calls = [r for r in strike_rows if r["kind"] == "call"]
    groups = [f"K={int(k)} ({mny})" for k, mny in dict.fromkeys((r["strike"], r["moneyness"]) for r in calls)]
    x = np.arange(len(groups))
    width = 0.36
    for i, m in enumerate(("antithetic", "control")):
        vals = [r["vrf"] for r in calls if r["method"] == m]
        bars = ax2.bar(x + (i - 0.5) * (width + 0.02), vals, width, color=COLORS[m], label=LABELS[m])
        ax2.bar_label(bars, fmt="%.1f×", padding=2, color=TEXT, fontsize=9)
    ax2.axhline(1, color=MUTED, lw=1)
    ax2.set_xticks(x, groups)
    ax2.set_ylabel("Variance reduction factor vs plain MC")
    ax2.set_title(f"(b) Calls at N = {calls[0]['n_paths']:,}", loc="left")
    ax2.grid(axis="x", visible=False)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
