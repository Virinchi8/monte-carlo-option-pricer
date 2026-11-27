"""Reproduce every figure and number in the README: writes docs/*.png and docs/results.json.

Run from the python/ directory:  python scripts/make_results.py   (about 2-3 minutes)
All randomness is seeded, so a rerun gives the same numbers.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mcopt import analytic as an
from mcopt import price_asian, price_barrier, price_european, running_estimates

DOCS = Path(__file__).resolve().parents[2] / "docs"
DOCS.mkdir(exist_ok=True)

S, K, T, R, SIG, Q = 100.0, 100.0, 1.0, 0.05, 0.2, 0.02
H_DOWN = 90.0
ASIAN_STEPS, BARRIER_STEPS = 12, 50
BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919"
METHODS = [("Plain", False, False, BLUE, "o", "-"), ("Antithetic", True, False, ORANGE, "s", "--"),
           ("Control variate", False, True, AQUA, "^", "-."), ("Both", True, True, INK, "D", ":")]

plt.rcParams.update({
    "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b9b9b4",
    "axes.grid": True, "grid.color": "#ececea", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 130, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

PRODUCTS = {
    "European call (K=100)": lambda **kw: price_european("call", S, K, T, R, SIG, Q, **kw),
    f"Asian call ({ASIAN_STEPS} fixings)": lambda **kw: price_asian("call", S, K, T, R, SIG, Q, steps=ASIAN_STEPS, **kw),
    f"Down-and-out call (H={H_DOWN:g}, bridge)": lambda **kw: price_barrier(
        "call", "down", "out", S, K, H_DOWN, T, R, SIG, Q, steps=BARRIER_STEPS, monitoring="bridge", **kw),
}
results: dict = {"parameters": dict(S=S, K=K, T=T, r=R, sigma=SIG, q=Q, asian_fixings=ASIAN_STEPS,
                                    barrier=H_DOWN, barrier_steps=BARRIER_STEPS)}

EXACT = {
    "European call (K=100)": an.bs_price("call", S, K, T, R, SIG, Q),
    f"Down-and-out call (H={H_DOWN:g}, bridge)": an.barrier_price("call", "down", "out", S, K, H_DOWN, T, R, SIG, Q),
}
ASIAN_NAME = f"Asian call ({ASIAN_STEPS} fixings)"
t0 = time.time()
ref = price_asian("call", S, K, T, R, SIG, Q, steps=ASIAN_STEPS, n_paths=8_000_000, antithetic=True, control_variate=True, seed=2026)
EXACT[ASIAN_NAME] = ref.price
results["reference_prices"] = {k: v for k, v in EXACT.items()}
results["asian_reference_stderr"] = ref.stderr
print(f"reference prices ({time.time()-t0:.0f}s):", EXACT, "asian SE", ref.stderr)


# ---------------------------------------------------------------- 1. standard error vs n
ns = [10**3, 3 * 10**3, 10**4, 3 * 10**4, 10**5, 3 * 10**5, 10**6]
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=False)
se_table = {}
for ax, (name, fn) in zip(axes, PRODUCTS.items()):
    se_table[name] = {}
    for label, anti, cv, color, marker, ls in METHODS:
        ses = [fn(n_paths=n, antithetic=anti, control_variate=cv, seed=1000 + i).stderr for i, n in enumerate(ns)]
        se_table[name][label] = ses
        ax.loglog(ns, ses, color=color, marker=marker, ls=ls, lw=1.8, ms=5, label=label)
    plain = np.array(se_table[name]["Plain"])
    ax.loglog(ns, plain[0] * np.sqrt(ns[0] / np.array(ns)), color=GREY, lw=1.2, ls=(0, (1, 3)), label=r"$\propto 1/\sqrt{n}$")
    ax.set_title(name, fontsize=11)
    ax.set_xlabel("paths n")
axes[0].set_ylabel("standard error of the price")
axes[0].legend(loc="lower left")
fig.suptitle("Standard error against number of paths (each point is an independent run)", y=1.02, fontsize=12)
fig.savefig(DOCS / "fig_se_vs_n.png")
plt.close(fig)
results["stderr_vs_n"] = {"n": ns, **{k: v for k, v in se_table.items()}}

# ---------------------------------------------------------------- 2. convergence of the running estimate
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
conv = {}
checks = np.unique(np.logspace(2.3, 6, 60).astype(int))
for ax, name in zip(axes, [list(PRODUCTS)[0], ASIAN_NAME]):
    exact = EXACT[name]
    fn = PRODUCTS[name]
    for label, anti, cv, color, _, ls in [METHODS[0], METHODS[3]]:
        npaths = 2_000_000 if anti else 1_000_000
        res = fn(n_paths=npaths, antithetic=anti, control_variate=cv, seed=77, return_samples=True)
        y, x = res.samples
        mu = {"European call (K=100)": S * np.exp(-Q * T), ASIAN_NAME: an.geometric_asian_price("call", S, K, T, R, SIG, Q, ASIAN_STEPS)}[name]
        sizes = checks[checks < y.size]
        est, se = running_estimates(y, x, mu, sizes, cv)
        paths = sizes * (2 if anti else 1)  # x-axis counts simulated paths, not pairs
        ax.plot(paths, est - exact, color=color, lw=1.6, label=f"{label} estimate minus exact")
        ax.fill_between(paths, est - exact - 1.96 * se, est - exact + 1.96 * se, color=color, alpha=0.18, lw=0, label=f"{label} 95% CI")
    ax.axhline(0, color=GREY, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("paths n")
    ax.set_title(name + (" (reference: 8M-path run)" if name == ASIAN_NAME else " (exact: Black-Scholes)"), fontsize=11)
    lim = 4.0 * np.std(res.samples[0]) / np.sqrt(300)
    ax.set_ylim(-lim, lim)
axes[0].set_ylabel("running estimate minus exact price")
axes[0].legend(loc="upper right", fontsize=9)
fig.savefig(DOCS / "fig_convergence.png")
plt.close(fig)

# ---------------------------------------------------------------- 3. barrier discretisation bias
exact_out = EXACT[f"Down-and-out call (H={H_DOWN:g}, bridge)"]
steps_list = [2, 4, 8, 16, 32, 64, 128]
bias = {}
fig, ax = plt.subplots(figsize=(7.4, 4.6))
for label, mon, color, marker in [("Discrete monitoring", "discrete", ORANGE, "s"),
                                  ("Discrete + BGK barrier shift", "bgk", AQUA, "^"),
                                  ("Brownian-bridge weights", "bridge", BLUE, "o")]:
    out = [price_barrier("call", "down", "out", S, K, H_DOWN, T, R, SIG, Q, steps=m, monitoring=mon, n_paths=1_000_000,
                         antithetic=True, seed=500 + i) for i, m in enumerate(steps_list)]
    b = np.array([o.price - exact_out for o in out])
    e = np.array([1.96 * o.stderr for o in out])
    bias[mon] = {"steps": steps_list, "bias": b.tolist(), "ci95_halfwidth": e.tolist()}
    ax.errorbar(steps_list, b, yerr=e, color=color, marker=marker, lw=1.7, ms=5, capsize=3, label=label)
d0 = bias["discrete"]["bias"][0]
ax.plot(steps_list, d0 * np.sqrt(steps_list[0] / np.array(steps_list)), color=GREY, lw=1.2, ls=(0, (1, 3)), label=r"$\propto 1/\sqrt{m}$")
ax.axhline(0, color=INK, lw=0.8)
ax.set_xscale("log", base=2)
ax.set_xticks(steps_list)
ax.set_xticklabels([str(m) for m in steps_list])
ax.set_xlabel("monitoring dates m")
ax.set_ylabel("price minus continuous-monitoring closed form")
ax.set_title(f"Down-and-out call (K=100, H={H_DOWN:g}): bias of the three monitoring schemes", fontsize=11)
ax.legend(loc="upper right")
fig.savefig(DOCS / "fig_barrier_bias.png")
plt.close(fig)
results["barrier_bias"] = {"exact_continuous": exact_out, **bias}

# ---------------------------------------------------------------- 4. variance reduction and cost
n_eff = 400_000
vr_table = {}
fig, ax = plt.subplots(figsize=(8.6, 4.4))
width = 0.2
for i, (label, anti, cv, color, _, _) in enumerate(METHODS):
    vals = []
    for name, fn in PRODUCTS.items():
        times, ratios = [], []
        for rep in range(3):
            t = time.perf_counter()
            res = fn(n_paths=n_eff, antithetic=anti, control_variate=cv, seed=9000 + rep)
            times.append(time.perf_counter() - t)
            ratios.append(res.variance_ratio)
        vr_table.setdefault(name, {})[label] = {"variance_ratio": float(np.mean(ratios)), "seconds": float(np.median(times))}
        vals.append(np.mean(ratios))
    ax.bar(np.arange(3) + (i - 1.5) * width, vals, width * 0.92, color=color, label=label)
for name in vr_table:
    base = vr_table[name]["Plain"]["seconds"]
    for label in vr_table[name]:
        v = vr_table[name][label]
        v["efficiency_vs_plain"] = v["variance_ratio"] * base / v["seconds"]  # variance reduction per unit compute time
ax.set_yscale("log")
ax.set_xticks(range(3))
ax.set_xticklabels([n.replace(" (", "\n(") for n in PRODUCTS], fontsize=9.5)
ax.set_ylabel("variance reduction factor (plain = 1)")
ax.set_title(f"Variance reduction at equal path count (n = {n_eff:,})", fontsize=11)
ax.legend(loc="upper left")
fig.savefig(DOCS / "fig_variance_reduction.png")
plt.close(fig)
results["variance_reduction"] = vr_table

# ---------------------------------------------------------------- 5. are the error bars honest?
reps, n = 1000, 4000
zs = {}
coverage = {}
for name in PRODUCTS:
    fn = PRODUCTS[name]
    exact = EXACT[name]
    z = np.array([(r.price - exact) / r.stderr for r in (fn(n_paths=n, antithetic=True, control_variate=True, seed=20000 + s) for s in range(reps))])
    zs[name] = z
    coverage[name] = {"coverage_95": float(np.mean(np.abs(z) <= 1.96)), "mean_z": float(z.mean()), "std_z": float(z.std())}
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), sharey=True)
grid = np.linspace(-4, 4, 200)
for ax, (name, z) in zip(axes, zs.items()):
    ax.hist(z, bins=30, range=(-4, 4), density=True, color=BLUE, alpha=0.55, label="observed")
    ax.plot(grid, np.exp(-grid**2 / 2) / np.sqrt(2 * np.pi), color=ORANGE, lw=1.8, label="N(0, 1)")
    ax.set_title(f"{name}\ncoverage of 95% CI: {coverage[name]['coverage_95']:.1%}", fontsize=10)
    ax.set_xlabel("(estimate - exact) / standard error")
axes[0].legend(loc="upper left", fontsize=9)
axes[0].set_ylabel("density")
fig.suptitle(f"Error bars are honest: z-scores over {reps} independent runs of {n:,} paths (antithetic + control variate)", y=1.04, fontsize=11.5)
fig.savefig(DOCS / "fig_zscores.png")
plt.close(fig)
results["calibration"] = {"replications": reps, "paths_per_run": n, **coverage}

(DOCS / "results.json").write_text(json.dumps(results, indent=2))
print("done")
