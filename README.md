# Monte Carlo Option Pricer

A small, tested Python project that prices European options by Monte Carlo simulation and checks every number against the Black–Scholes closed form. It also measures how much two variance reduction techniques help, and (as a stretch) prices an arithmetic Asian option, where no simple closed form exists.

All numbers below come from one run of `python run\_all.py` (seed 42, Python 3.13, NumPy 2.5, 4-core x86-64 cloud VM). Runtimes will differ on your machine. Prices and errors will not, because the seed is fixed.

## What it does

|Module|Contents|
|-|-|
|`src/mcpricer/black\_scholes.py`|Analytic call/put price, delta, gamma, vega (non-dividend stock)|
|`src/mcpricer/monte\_carlo.py`|Vectorised GBM terminal prices; plain, antithetic and control-variate estimators; returns price, standard error and 95% CI|
|`src/mcpricer/asian.py`|Arithmetic-average Asian call, with the geometric-average Asian as a control variate|
|`src/mcpricer/experiments.py`|Convergence study, strike comparison, Asian study|
|`src/mcpricer/plots.py`|The four figures|
|`run\_all.py`|Reproduces every CSV and plot|
|`tests/`|50 pytest tests|

## How to run

```bash
pip install -r requirements.txt
python run\_all.py        # \~15 s; writes results/\*.csv and results/plots/\*.png
python -m pytest         # 50 tests, \~2 s
```

Base case: S0 = 100, K = 100, r = 5%, σ = 20%, T = 1 year. ITM and OTM strikes are K = 90 and K = 110 (for a call).

## Results

### Accuracy at 1,000,000 paths

Black–Scholes ATM call = **10.4506**, put = **5.5735**.

|Option|Method|MC price|BS price|% error|Std error|Error / SE|Variance reduction|
|-|-|-|-|-|-|-|-|
|ATM call (K=100)|Plain|10.4532|10.4506|0.025%|0.0147|0.18|1.0×|
||Antithetic|10.4565|10.4506|0.057%|0.0104|0.57|2.0×|
||Control variate|10.4506|10.4506|0.000%|0.0056|0.01|6.9×|
|ITM call (K=90)|Plain|16.7034|16.6994|0.023%|0.0174|0.23|1.0×|
||Antithetic|16.7060|16.6994|0.039%|0.0088|0.75|3.9×|
||Control variate|16.7002|16.6994|0.004%|0.0042|0.18|17.2×|
|OTM call (K=110)|Plain|6.0440|6.0401|0.065%|0.0116|0.34|1.0×|
||Antithetic|6.0460|6.0401|0.097%|0.0100|0.59|1.4×|
||Control variate|6.0422|6.0401|0.035%|0.0061|0.34|3.6×|
|ATM put (K=100)|Plain|5.5723|5.5735|0.021%|0.0087|0.14|1.0×|
||Antithetic|5.5762|5.5735|0.049%|0.0066|0.41|1.7×|
||Control variate|5.5736|5.5735|0.001%|0.0056|0.01|2.4×|

All 18 cases (3 strikes × call/put × 3 methods, full list in `results/strike\_comparison.csv`) land within **0.75 standard errors** of Black–Scholes. "Variance reduction" is (SE\_plain / SE\_method)² at the same number of paths, i.e. how many times fewer paths the method needs for the same accuracy.

**Accounting for runtime.** The control variate does extra array work, so it is about 1.4–1.7× slower than plain MC at the same N; antithetic is about 1.5–1.7× *faster*, because it only draws half as many random normals. Charging for time, the ATM call efficiency gain is 5.0× for the control variate and 3.4× for antithetic (`efficiency\_gain` column). Runtimes vary a little between runs; the variance reduction factors do not.

**Which method wins depends on the option.** The control variate (the discounted stock price) works best for the ITM call (17×), whose payoff moves almost one-for-one with the stock. It is weakest for the OTM put (1.6×, see the CSV), whose payoff is zero on most paths and barely correlated with the stock. Antithetic variates help most when the payoff is close to linear in the random shock (ITM), and least when it is very one-sided (OTM).

### Convergence, N = 10² to 10⁷ (ATM call, plain MC)

|N|MC price|% error|Std error|Runtime|
|-|-|-|-|-|
|100|7.8258|25.1%|1.0120|0.04 ms|
|1,000|9.9120|5.15%|0.4484|0.04 ms|
|10,000|10.3452|1.01%|0.1477|0.17 ms|
|100,000|10.4205|0.29%|0.0468|1.7 ms|
|1,000,000|10.4532|0.025%|0.0147|21 ms|
|10,000,000|10.4482|0.023%|0.0047|277 ms|

The standard error falls by √10 ≈ 3.2× per decade of N, exactly the 1/√N law. Full table (11 values of N, 3 strikes, 3 methods, 99 rows) is in `results/convergence.csv`.

Honest caveats:

* The absolute error from a single run is noisy. At 10⁶ paths it happens to be 0.025%, at 10⁷ it is 0.023%: more paths shrink the *expected* error (the SE), not every individual error.
* 11 of 99 convergence runs miss the 95% CI, all at N ≤ 316. Every run reuses seed 42, so they all start from the same unlucky first 100 draws, and the normal approximation behind the CI is weak at such small N. A separate test re-runs 400 independent seeds at N = 10,000 and finds coverage of 93.0% (plain), 93.0% (antithetic) and 94.25% (control), consistent with 95%.

### Stretch goal: arithmetic Asian call (52 weekly fixings, 10⁶ paths)

|Method|Price|Std error|Variance reduction|
|-|-|-|-|
|Geometric Asian, MC (validation)|5.6426|0.0078|–|
|Geometric Asian, closed form|5.6374|–|–|
|Arithmetic Asian, plain MC|5.8591|0.0081|1×|
|Arithmetic Asian, geometric control variate|**5.8537**|**0.00022**|**1,317×**|

The geometric-average Asian has an exact price, and the MC estimate of it lands 0.66 SE from that price, which validates the path simulator. Using it as a control variate for the arithmetic Asian cuts the variance by about 1,300×, because the arithmetic and geometric averages of the same path are almost perfectly correlated.

## Plots

**Price vs N** with the 95% confidence band and the Black–Scholes line:
!\[price vs N](results/plots/price\_vs\_n.png)

**Error vs N** on log-log axes, with a 1/√N reference line:
!\[error vs N](results/plots/error\_vs\_n.png)

**Runtime vs N**: flat below \~10⁴ paths (Python call overhead dominates), then linear:
!\[runtime vs N](results/plots/runtime\_vs\_n.png)

**Variance reduction**: standard error vs N for each method, and the variance reduction factor by strike:
!\[variance reduction](results/plots/variance\_reduction.png)

## Tests

`python -m pytest` runs 50 tests, all passing:

* **Black–Scholes vs textbook values**: Hull's Example 15.6 (S=42, K=40, r=10%, σ=20%, T=0.5 gives c = 4.76, p = 0.81) and the standard ATM values (10.4506 / 5.5735, Δ = 0.6368, Γ = 0.01876, vega = 37.52).
* **Put–call parity**: C − P = S − K·e^(−rT) to 10⁻¹⁰ across 15 strike/maturity pairs, and within MC noise for simulated prices.
* **Greeks**: delta, gamma and vega match finite differences of the price.
* **MC vs BS**: every strike × call/put × method is within 3 standard errors at 200,000 paths.
* **Honest standard errors**: 95% CI coverage across 400 seeds is between 91% and 99%.
* **Variance reduction works**, the seed is reproducible, bad inputs raise errors, and the Asian pricer checks above hold.

## Key design choices

1. **Exact terminal sampling, no time-stepping.** Under GBM, S\_T = S0·exp((r − σ²/2)T + σ√T·Z) holds exactly, so a European option needs one normal draw per path and has no discretisation error. Any error left is pure Monte Carlo noise, which makes the comparison with Black–Scholes clean.
2. **Fully vectorised NumPy.** One call draws all N normals and computes all payoffs as array operations. 10⁷ paths take about 0.3 s. `run\_all.py` times a plain-Python loop doing the same 10⁶-path calculation: NumPy was 14× faster on this run.
3. **Fixed seed via `np.random.default\_rng(seed)`.** Results are reproducible, and the README numbers match what anyone gets from `run\_all.py`. Each function takes its own generator instead of using global random state.
4. **Every price comes with an error bar.** The pricer returns the standard error and 95% CI, because an MC price without its uncertainty is meaningless. The tests check that the error bars are honest (coverage), not only that prices are close.
5. **Antithetic SE is computed on pair averages.** Z and −Z are not independent, so treating the 2N payoffs as i.i.d. would understate the error. Averaging each pair first gives N/2 genuinely independent samples.
6. **Control variate = discounted stock price.** Its expectation is exactly S0 under the risk-neutral measure (it is a martingale), it costs nothing extra to simulate, and it is correlated with any vanilla payoff. The optimal coefficient β = Cov(Y, X)/Var(X) is estimated from the same sample; this adds a bias of order 1/N, which is negligible here.
7. **Fair comparison at equal budget.** All methods use the same number of payoff evaluations N, and the efficiency figure also charges for runtime.
8. **`src/` layout plus tests.** The pricing code is a package with no plotting or I/O, so it can be tested and reused. `run\_all.py` is the only script that writes files.

## Limitations

* Black–Scholes assumptions: constant volatility and rate, no dividends, lognormal prices. The MC engine reproduces that model; it says nothing about whether the model fits the market.
* Plain pseudo-random numbers. Quasi-Monte Carlo (Sobol sequences) or combining antithetic with the control variate would improve accuracy further.
* Runtimes are wall-clock times on one shared cloud VM and are noisy below \~10⁴ paths (the fastest of 5 repeats is reported).

