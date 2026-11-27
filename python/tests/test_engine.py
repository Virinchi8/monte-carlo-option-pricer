import math

import numpy as np
import pytest

from mcopt import analytic as a
from mcopt import engine, price_asian, price_barrier, price_european, running_estimates

S, K, T, R, SIG, Q = 100.0, 100.0, 1.0, 0.05, 0.2, 0.02
VR_COMBOS = [(False, False), (True, False), (False, True), (True, True)]


def z_score(res, exact):
    return (res.price - exact) / res.stderr


# ------------------------------------------------------------------ simulation primitives
def test_gbm_log_returns_have_the_right_moments():
    g = engine._Gbm(S, 2.0, R, SIG, Q, 8)
    Z = np.random.default_rng(0).standard_normal((200_000, 8))
    lr = g.log_paths(Z)[:, -1] - math.log(S)
    n = lr.size
    assert abs(lr.mean() - (R - Q - 0.5 * SIG**2) * 2.0) < 4 * lr.std() / math.sqrt(n)
    assert lr.var() == pytest.approx(SIG**2 * 2.0, rel=0.02)


def test_control_variate_means_are_right():
    # E[x] from simulation must match the analytic mean used as mu_x: independently checks the
    # known-mean formulas (terminal price, geometric Asian, vanilla inside the barrier product).
    cases = [
        price_european("call", S, K, T, R, SIG, Q, n_paths=400_000, seed=1, return_samples=True),
        price_asian("call", S, K, T, R, SIG, Q, steps=12, n_paths=400_000, seed=2, return_samples=True),
        price_asian("put", S, 95.0, T, R, SIG, Q, steps=52, n_paths=400_000, seed=3, return_samples=True),
        price_barrier("call", "down", "out", S, K, 90.0, T, R, SIG, Q, steps=4, n_paths=400_000, seed=4, return_samples=True),
    ]
    mus = [S * math.exp(-Q * T),
           a.geometric_asian_price("call", S, K, T, R, SIG, Q, 12),
           a.geometric_asian_price("put", S, 95.0, T, R, SIG, Q, 52),
           a.bs_price("call", S, K, T, R, SIG, Q)]
    for res, mu in zip(cases, mus):
        x = res.samples[1]
        assert abs(x.mean() - mu) < 4.5 * x.std() / math.sqrt(x.size)


# ------------------------------------------------------------------ reproducibility
def test_same_seed_same_answer_different_seed_different_answer():
    kw = dict(steps=12, n_paths=20_000, antithetic=True, control_variate=True)
    r1 = price_asian("call", S, K, T, R, SIG, Q, seed=7, **kw)
    r2 = price_asian("call", S, K, T, R, SIG, Q, seed=7, **kw)
    r3 = price_asian("call", S, K, T, R, SIG, Q, seed=8, **kw)
    assert r1.price == r2.price and r1.stderr == r2.stderr
    assert r1.price != r3.price


@pytest.mark.parametrize("anti,cv", VR_COMBOS)
def test_result_does_not_depend_on_batch_size(anti, cv):
    kw = dict(steps=12, n_paths=30_000, antithetic=anti, control_variate=cv, seed=11)
    ref = price_asian("call", S, K, T, R, SIG, Q, **kw)
    for bs in (1, 7, 999, 10_000, 10**7):
        res = price_asian("call", S, K, T, R, SIG, Q, batch_size=bs, **kw)
        assert res.price == pytest.approx(ref.price, rel=1e-10)
        assert res.stderr == pytest.approx(ref.stderr, rel=1e-8)
        assert res.variance_ratio == pytest.approx(ref.variance_ratio, rel=1e-8)


# ------------------------------------------------------------------ agreement with closed forms
@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("anti,cv", VR_COMBOS)
def test_european_matches_black_scholes(kind, anti, cv):
    exact = a.bs_price(kind, S, 105.0, T, R, SIG, Q)
    res = price_european(kind, S, 105.0, T, R, SIG, Q, n_paths=400_000, antithetic=anti, control_variate=cv, seed=21)
    assert abs(z_score(res, exact)) < 4.0
    assert res.ci95[0] < res.price < res.ci95[1]


def test_geometric_asian_mc_matches_closed_form():
    # simulate the geometric payoff itself and compare with the closed form
    for kind, strike, m in (("call", 100.0, 12), ("put", 105.0, 52), ("call", 90.0, 4)):
        res = price_asian(kind, S, strike, T, R, SIG, Q, steps=m, n_paths=500_000, seed=31, return_samples=True)
        x = res.samples[1]
        exact = a.geometric_asian_price(kind, S, strike, T, R, SIG, Q, m)
        assert abs(x.mean() - exact) < 4.5 * x.std() / math.sqrt(x.size)


def test_arithmetic_asian_dominates_geometric_pathwise():
    # AM >= GM on every path, so call payoffs satisfy y >= x and put payoffs y <= x
    call = price_asian("call", S, K, T, R, SIG, Q, steps=12, n_paths=50_000, seed=1, return_samples=True).samples
    put = price_asian("put", S, K, T, R, SIG, Q, steps=12, n_paths=50_000, seed=1, return_samples=True).samples
    assert np.all(call[0] >= call[1] - 1e-12)
    assert np.all(put[0] <= put[1] + 1e-12)


def test_asian_with_one_fixing_is_european_and_barrier_in_plus_out_is_vanilla():
    kw = dict(n_paths=50_000, seed=5)
    eu = price_european("call", S, K, T, R, SIG, Q, **kw)
    asian = price_asian("call", S, K, T, R, SIG, Q, steps=1, **kw)
    assert asian.price == pytest.approx(eu.price, rel=1e-12)
    for method in ("discrete", "bridge"):
        i = price_barrier("call", "down", "in", S, K, 90.0, T, R, SIG, Q, steps=1, monitoring=method, **kw)
        o = price_barrier("call", "down", "out", S, K, 90.0, T, R, SIG, Q, steps=1, monitoring=method, **kw)
        assert i.price + o.price == pytest.approx(eu.price, rel=1e-11)


def test_arithmetic_asian_estimators_agree_with_each_other():
    # plain, antithetic and control-variate estimates of the same quantity must be statistically consistent
    ref = price_asian("call", S, K, T, R, SIG, Q, steps=12, n_paths=400_000, antithetic=True, control_variate=True, seed=41)
    for anti, cv in VR_COMBOS:
        res = price_asian("call", S, K, T, R, SIG, Q, steps=12, n_paths=400_000, antithetic=anti, control_variate=cv, seed=42)
        assert abs(res.price - ref.price) < 4.5 * math.hypot(res.stderr, ref.stderr)


# ------------------------------------------------------------------ barriers
BRIDGE_CASES = [
    # kind, direction, knock, K, H  (K above and below the barrier for each of the eight types)
    ("call", "down", "out", 100, 90), ("call", "down", "out", 85, 90),
    ("call", "down", "in", 100, 90), ("call", "down", "in", 85, 90),
    ("call", "up", "out", 100, 120), ("call", "up", "out", 125, 120),
    ("call", "up", "in", 100, 120), ("call", "up", "in", 125, 120),
    ("put", "down", "out", 100, 90), ("put", "down", "out", 85, 90),
    ("put", "down", "in", 100, 90), ("put", "down", "in", 85, 90),
    ("put", "up", "out", 100, 120), ("put", "up", "out", 125, 120),
    ("put", "up", "in", 100, 120), ("put", "up", "in", 125, 120),
]


@pytest.mark.parametrize("kind,direction,knock,strike,H", BRIDGE_CASES)
def test_bridge_barrier_matches_continuous_closed_form(kind, direction, knock, strike, H):
    exact = a.barrier_price(kind, direction, knock, S, strike, H, T, R, SIG, Q)
    for steps in (1, 5):  # the bridge estimator is unbiased for continuous monitoring at ANY step count
        res = price_barrier(kind, direction, knock, S, strike, H, T, R, SIG, Q, steps=steps, monitoring="bridge",
                            n_paths=400_000, antithetic=True, control_variate=True, seed=51 + steps)
        tol = 4.5 * res.stderr + 1e-12
        assert abs(res.price - exact) < tol, (res.price, exact, res.stderr)


def test_discrete_monitoring_is_biased_and_bgk_fixes_most_of_it():
    exact_out = a.barrier_price("call", "down", "out", S, K, 90.0, T, R, SIG, Q)
    exact_in = a.barrier_price("call", "down", "in", S, K, 90.0, T, R, SIG, Q)
    kw = dict(n_paths=600_000, antithetic=True, seed=61)
    bias = {}
    for steps in (10, 40, 160):
        d = price_barrier("call", "down", "out", S, K, 90.0, T, R, SIG, Q, steps=steps, monitoring="discrete", **kw)
        b = price_barrier("call", "down", "out", S, K, 90.0, T, R, SIG, Q, steps=steps, monitoring="bgk", **kw)
        bias[steps] = (d.price - exact_out, b.price - exact_out, d.stderr)
        assert d.price - exact_out > 10 * d.stderr  # knock-out is overpriced: discrete monitoring misses crossings
        assert abs(b.price - exact_out) < 0.25 * (d.price - exact_out)
    assert bias[10][0] > bias[40][0] > bias[160][0] > 0  # bias shrinks as monitoring gets denser (~ 1/sqrt(steps))
    ratio = bias[10][0] / bias[160][0]
    assert 2.5 < ratio < 6.0  # sqrt(16) = 4
    d_in = price_barrier("call", "down", "in", S, K, 90.0, T, R, SIG, Q, steps=10, monitoring="discrete", **kw)
    assert d_in.price < exact_in - 10 * d_in.stderr  # and knock-in is underpriced by the same amount


def test_bgk_correction_has_the_right_sign_for_up_barriers():
    exact = a.barrier_price("put", "up", "out", S, 105.0, 115.0, T, R, SIG, Q)
    kw = dict(steps=20, n_paths=600_000, antithetic=True, seed=71)
    d = price_barrier("put", "up", "out", S, 105.0, 115.0, T, R, SIG, Q, monitoring="discrete", **kw)
    b = price_barrier("put", "up", "out", S, 105.0, 115.0, T, R, SIG, Q, monitoring="bgk", **kw)
    assert d.price - exact > 5 * d.stderr
    assert abs(b.price - exact) < 0.3 * (d.price - exact)


# ------------------------------------------------------------------ statistics
def test_variance_reduction_actually_reduces_variance():
    kw = dict(n_paths=200_000, seed=81)
    plain = price_european("call", S, K, T, R, SIG, Q, **kw)
    assert plain.variance_ratio == pytest.approx(1.0, rel=1e-9)
    anti = price_european("call", S, K, T, R, SIG, Q, antithetic=True, **kw)
    cv = price_european("call", S, K, T, R, SIG, Q, control_variate=True, **kw)
    both = price_european("call", S, K, T, R, SIG, Q, antithetic=True, control_variate=True, **kw)
    assert anti.variance_ratio > 1.4 and cv.variance_ratio > 3.0 and both.variance_ratio > anti.variance_ratio
    asian = price_asian("call", S, K, T, R, SIG, Q, steps=12, control_variate=True, **kw)
    assert asian.variance_ratio > 300
    assert asian.beta == pytest.approx(1.0, abs=0.1)  # arithmetic payoff ~ geometric payoff


def _replicate(fn, reps, exact):
    out = [fn(seed) for seed in range(reps)]
    z = np.array([(r.price - exact) / r.stderr for r in out])
    est = np.array([r.price for r in out])
    ratios = np.array([r.variance_ratio for r in out])
    return z, est, ratios


@pytest.mark.parametrize("name,fn,exact", [
    ("european", lambda s: price_european("call", S, 105.0, T, R, SIG, Q, n_paths=4000, antithetic=True, control_variate=True, seed=s),
     a.bs_price("call", S, 105.0, T, R, SIG, Q)),
    ("asian", lambda s: price_asian("put", S, 100.0, T, R, SIG, Q, steps=12, n_paths=4000, antithetic=True, control_variate=True, seed=s),
     None),
    ("barrier", lambda s: price_barrier("call", "down", "out", S, K, 90.0, T, R, SIG, Q, steps=4, monitoring="bridge",
                                        n_paths=4000, antithetic=True, control_variate=True, seed=s),
     a.barrier_price("call", "down", "out", S, K, 90.0, T, R, SIG, Q)),
])
def test_confidence_intervals_cover_the_truth_and_unbiased(name, fn, exact):
    reps = 400
    if exact is None:  # arithmetic Asian has no closed form: use a precise reference run
        exact = price_asian("put", S, 100.0, T, R, SIG, Q, steps=12, n_paths=4_000_000, antithetic=True,
                            control_variate=True, seed=10**6).price
    z, est, _ = _replicate(fn, reps, exact)
    cover = np.mean(np.abs(z) <= 1.959963984540054)
    assert 0.913 <= cover <= 0.987, f"{name}: coverage {cover:.3f}"  # 0.95 +- 3.5 binomial sd
    assert abs(z.mean()) < 4.0 / math.sqrt(reps)  # no visible bias
    assert 0.85 < z.std() < 1.15  # standard error is neither under- nor over-stated


def test_reported_variance_ratio_matches_observed_variance_ratio():
    reps, n = 300, 4000
    plain = np.array([price_asian("call", S, K, T, R, SIG, Q, steps=12, n_paths=n, seed=s).price for s in range(reps)])
    vr = [price_asian("call", S, K, T, R, SIG, Q, steps=12, n_paths=n, antithetic=True, control_variate=True, seed=10_000 + s) for s in range(reps)]
    observed = plain.var(ddof=1) / np.var([r.price for r in vr], ddof=1)
    reported = np.mean([r.variance_ratio for r in vr])
    assert 0.6 < observed / reported < 1.6, (observed, reported)


def test_running_estimates_match_final_result():
    res = price_asian("call", S, K, T, R, SIG, Q, steps=12, n_paths=60_000, antithetic=True, control_variate=True, seed=3, return_samples=True)
    mu = a.geometric_asian_price("call", S, K, T, R, SIG, Q, 12)
    y, x = res.samples
    est, se = running_estimates(y, x, mu, [100, 1000, y.size], True)
    assert est[-1] == pytest.approx(res.price, rel=1e-9) and se[-1] == pytest.approx(res.stderr, rel=1e-8)
    # prefix estimates behave like independent runs of that length
    est0, se0 = running_estimates(y, None, None, [y.size], False)
    assert est0[0] == pytest.approx(res.plain_price, rel=1e-12)
    assert se[1] > se[2]  # standard error shrinks with n


# ------------------------------------------------------------------ input validation
def test_input_validation():
    with pytest.raises(ValueError):
        price_european("call", S, K, T, R, SIG, Q, n_paths=1)
    with pytest.raises(ValueError):
        price_european("call", S, K, T, R, SIG, Q, n_paths=1001, antithetic=True)
    with pytest.raises(ValueError):
        price_european("call", S, K, T, R, 0.0, Q)
    with pytest.raises(ValueError):
        price_asian("call", S, K, T, R, SIG, Q, steps=0)
    with pytest.raises(ValueError):
        price_barrier("call", "down", "out", S, K, 110.0, T, R, SIG, Q)  # already breached
    with pytest.raises(ValueError):
        price_barrier("call", "down", "out", S, K, 90.0, T, R, SIG, Q, monitoring="continuous")
    with pytest.raises(ValueError):
        price_barrier("call", "sideways", "out", S, K, 90.0, T, R, SIG, Q)
