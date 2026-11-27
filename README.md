# Monte Carlo option pricer: variance reduction and barrier bias

[![CI](https://github.com/Virinchi8/monte-carlo-option-pricer/actions/workflows/ci.yml/badge.svg)](https://github.com/Virinchi8/monte-carlo-option-pricer/actions/workflows/ci.yml)

**[Live demo](https://monte-carlo-option-pricer-virinchi8.vercel.app)**: run the simulation in your browser and watch it converge to the closed form.

A Monte Carlo pricer for **European**, **arithmetic-average Asian** and **single-barrier** options under geometric Brownian motion, written in Python (NumPy) and ported to JavaScript for an interactive in-browser demo. The point of the project is not just to get a price but to know how much to trust it:

- **Variance reduction** with antithetic variates and control variates, measured at equal path count and equal compute time.
- **Barrier monitoring bias**, measured three ways: naive discrete monitoring, the Broadie-Glasserman-Kou barrier shift, and Brownian-bridge weights (unbiased for a continuously monitored barrier at *any* number of dates).
- **Honest error bars**: every estimate carries a standard error, and the tests check that the 95% intervals cover the truth about 95% of the time.
- **Closed-form benchmarks** for everything that has one: Black-Scholes, geometric-average Asian, and all eight single-barrier types (checked against 50-digit mpmath values).

This is the second project in a series on quantitative finance. Every number and figure below is reproduced by a script in this repo.

## Quick start

```bash
cd python
pip install -e ".[dev]"
pytest -q                          # 56 tests, about 15 s
python scripts/make_results.py     # regenerates docs/*.png and docs/results.json (about 1 minute)
```

```python
from mcopt import price_asian, price_barrier, price_european

# Arithmetic Asian call, 12 monthly fixings, antithetic + control variate
res = price_asian("call", S=100, K=100, T=1, r=0.05, sigma=0.2, q=0.02,
                  steps=12, n_paths=200_000, antithetic=True, control_variate=True, seed=1)
print(res.price, res.stderr, res.ci95, res.variance_ratio)   # 5.5206 +- 0.0005, ~1,300x less variance than plain MC

# Down-and-out call, barrier 90, unbiased for continuous monitoring
res = price_barrier("call", "down", "out", S=100, K=100, H=90, T=1, r=0.05, sigma=0.2, q=0.02,
                    steps=20, monitoring="bridge", n_paths=200_000, antithetic=True, control_variate=True, seed=1)
```

Web demo: `cd web && python3 -m http.server 8080`, then open http://localhost:8080 (no build step, no dependencies). `npm test` in `web/` runs the JavaScript tests.

## Method

Paths use the **exact** GBM transition `S(t+dt) = S(t) exp((r - q - sigma^2/2) dt + sigma sqrt(dt) Z)`, so there is no time-stepping error in the path itself. The only discretisation is how many dates (`steps`) a path-dependent payoff looks at.

| Product | Payoff | Control variate (known mean) | Benchmark |
|---|---|---|---|
| European | `max(phi (S_T - K), 0)` | discounted terminal price `e^{-rT} S_T`, mean `S e^{-qT}` | Black-Scholes |
| Asian (arithmetic) | `max(phi (mean(S_t1..S_tm) - K), 0)` | the **geometric**-average Asian payoff, whose price is exact (Kemna-Vorst) | none exists; precise reference run |
| Single barrier | vanilla payoff, killed or activated by the barrier | the vanilla option (Black-Scholes) | Reiner-Rubinstein, continuous monitoring |

- **Antithetic variates:** each normal vector `Z` is paired with `-Z` and the *pair average* is the i.i.d. sample. The standard error is computed from pair averages; treating the `2N` paths as independent would overstate the precision.
- **Control variates:** `Y - beta (X - E[X])` with `beta = Cov(Y, X) / Var(X)` estimated from the same sample. This makes the estimator biased by O(1/N), negligible next to the standard error (the coverage test below would show it otherwise).
- **Variance reduction factor** (`MCResult.variance_ratio`): the variance of a plain estimator using the *same total number of paths* divided by the variance of this estimator, estimated from the same run.
- **Barrier monitoring** (`monitoring=`): `'discrete'` checks the barrier only at the `steps` dates; `'bgk'` moves the barrier towards the spot by `exp(+-0.5826 sigma sqrt(dt))`; `'bridge'` multiplies each step by the exact probability that a Brownian bridge between the two endpoints did not touch the barrier, `1 - exp(-2 ln(S_i/H) ln(S_{i+1}/H) / (sigma^2 dt))`.
- **Reproducibility:** one `numpy` generator is consumed sequentially in batches, so results depend only on `seed`, never on `batch_size` (tested). Memory is one batch regardless of `n_paths`; running statistics are merged with Chan's update.

## Results

All numbers: S = 100, K = 100, T = 1, r = 5%, sigma = 20%, q = 2%, 12 Asian fixings, down barrier H = 90 with 50 monitoring dates (except where the number of dates is varied). Seeds are fixed in `scripts/make_results.py`.

### Variance reduction

![Variance reduction](docs/fig_variance_reduction.png)

| Product | Antithetic | Control variate | Both |
|---|---|---|---|
| European call | 1.8x | 5.9x | 23.5x |
| Asian call (12 fixings) | 1.9x | **1,351x** | 1,302x |
| Down-and-out call (bridge) | 1.5x | 7.2x | 7.5x |

Variance ratio at equal path count (n = 400,000, mean of 3 runs). Divided by relative run time the "efficiency" gains are 24.5x, 1,854x and 9.1x for the combined method (`docs/results.json`). The Asian control variate is the headline: the geometric and arithmetic averages are almost perfectly correlated, so a 200,000-path run gets a standard error of about 0.0005 where plain Monte Carlo needs roughly 260 million paths.

![Standard error against paths](docs/fig_se_vs_n.png)

Every method converges at the usual `1/sqrt(n)` rate (dotted line); variance reduction moves the curve down, it does not change its slope.

### Convergence and honest error bars

![Running estimate with 95% confidence band](docs/fig_convergence.png)

![z-scores](docs/fig_zscores.png)

Over 1,000 independent runs of 4,000 paths (antithetic + control variate), the 95% interval contained the exact price **94.5%** (European), **95.0%** (Asian, against an 8-million-path reference with standard error 8e-5) and **94.9%** (barrier) of the time, and the z-scores have standard deviation 1.04, 1.00 and 0.97.

### Barrier monitoring bias

![Barrier bias](docs/fig_barrier_bias.png)

Down-and-out call, K = 100, H = 90, continuous-monitoring price 7.5870 (closed form). One million antithetic paths per point, error bars are 95% intervals.

| Monitoring dates m | 2 | 8 | 32 | 128 |
|---|---|---|---|---|
| Naive discrete | +1.443 | +0.942 | +0.581 | +0.304 |
| Discrete + BGK shift | +0.743 | +0.023 | +0.015 | -0.005 |
| Brownian-bridge weights | -0.004 | -0.005 | +0.018 | -0.005 |

- Naive discrete monitoring **overprices a knock-out** (it misses crossings between dates) and underprices a knock-in. Its bias shrinks only like `1/sqrt(m)`: monitoring 64 times more often (2 to 128 dates) cuts it by under a factor of 5. The dotted `1/sqrt(m)` line is an asymptotic rate; at small m the bias decays more slowly than it.
- The BGK shift removes most of the bias once there are about 8 dates, but not at 2 to 4 dates.
- **The bridge estimator is unbiased for every m, even m = 1**, because the GBM transition is exact and the bridge crossing probability is exact. The number of dates then only affects variance, so for a vanilla-payoff barrier option you do not need a fine time grid at all. (This stops being true for payoffs that depend on the path at the monitoring dates, such as the Asian.)

## Testing

`pytest` runs 56 tests (about 15 s); the JavaScript port has 34 (`cd web && npm test`). Both run in CI.

| Check | What it guards against |
|---|---|
| Closed forms against 50-digit mpmath values (440 contracts), in Python and JavaScript | floating-point error in the benchmarks |
| In + out = vanilla for all barrier types; limits (barrier to 0 or infinity, breached at inception) | structural errors in the barrier formulas |
| Geometric Asian with one fixing = Black-Scholes; simulated geometric payoff mean = closed form | wrong Asian moments |
| Simulated mean of every control variate = its analytic mean | wrong known-mean formulas (they would silently bias the estimate) |
| Arithmetic payoff >= geometric payoff on every path | payoff or averaging bugs |
| Every method and option type within 4.5 standard errors of the closed form | biased estimators |
| Bridge estimator vs the continuous closed form for all 8 barrier types, K above and below H, at 1 and 5 dates | wrong crossing probability or knock-in/out logic |
| Naive discrete bias is positive and >10 standard errors; BGK removes most of it; correct sign for up barriers | wrong BGK direction |
| 95% interval coverage and z-score mean/sd over 400 replications (3 products) | wrong standard errors (antithetic, control variate) |
| Reported variance ratio vs the ratio observed over 300 replications | wrong variance-reduction accounting |
| Identical results for batch sizes 1 to 10^7; same seed same answer | batching and reproducibility bugs |
| Input validation | silent garbage on bad inputs |

I also deliberately broke the code to check the tests have teeth: flipping the BGK sign, computing the antithetic standard error as if all `2N` paths were independent, using the wrong bridge exponent, and nudging the geometric-Asian variance by 1% each made at least one test fail.

## What the results do not show, and caveats

- **Antithetic variates are weak here** (1.5x to 1.9x), and once a control variate is applied they do not improve on it for the Asian (1,302x with both against 1,351x for the control variate alone) and add little for the barrier (7.5x against 7.2x). On the European the two techniques combine better than their separate gains suggest (23.5x together against 1.8x and 5.9x alone); I did not investigate why.
- **The barrier control variate is modest (7x).** The knock-out payoff correlates only moderately with the vanilla payoff when the barrier is close, and I did not look for a better one.
- **There is no exact price for the arithmetic Asian.** The reference value (5.52037) is an 8-million-path control-variate run with standard error 8e-5, so statements about Asian accuracy are relative to that, not to a closed form.
- **Timing numbers are single-machine wall-clock** (median of 3, single process in a 2-core sandbox) and the efficiency column inherits that noise; the variance ratios do not.
- The control-variate coefficient is estimated from the same sample, so the estimator is biased at O(1/n). Coverage at n = 4,000 shows no visible effect; at very small n it would.
- Scope: constant volatility, rate and yield (GBM); European exercise; zero barrier rebate; no Greeks. Quasi-Monte Carlo (Sobol), importance sampling, stochastic volatility and American exercise (Longstaff-Schwartz) are the natural next steps and are not implemented. The next projects in the series price options with trees and PDEs and compare them with Monte Carlo.

## Repository layout

```
python/mcopt/     analytic.py (closed forms), engine.py (simulation, estimators), tests in python/tests
python/scripts/   make_reference.py (50-digit references), make_results.py (figures + results.json)
web/              interactive demo: index.html, src/mc.js, src/analytic.js, tests/
data/             analytic_reference.csv: 440 contracts, 50-digit ground truth
docs/             figures and results.json produced by make_results.py
.github/          CI (Python tests on 3.10 and 3.12, JavaScript tests)
```

## References

- Kemna and Vorst (1990), "A pricing method for options based on average asset values", *Journal of Banking and Finance*.
- Reiner and Rubinstein (1991), "Breaking down the barriers", *Risk*.
- Broadie, Glasserman and Kou (1997), "A continuity correction for discrete barrier options", *Mathematical Finance*.
- Glasserman (2004), *Monte Carlo Methods in Financial Engineering*, Springer.

## License

MIT, see [LICENSE](LICENSE).
