"""Monte Carlo engine for European, arithmetic-Asian and barrier options under geometric Brownian motion.

Design notes
------------
* Paths use the *exact* GBM transition, so there is no time-discretisation error in the path itself;
  the only discretisation is how many dates a path-dependent payoff looks at (``steps``).
* One ``numpy.random.Generator`` is consumed sequentially in row-major batches, so the result does not
  depend on ``batch_size`` (tested), only on ``seed``.
* Statistics are accumulated per batch and merged with Chan's parallel update, so the memory footprint
  is one batch regardless of the number of paths and there is no sum-of-squares cancellation.
* Antithetic variates: each normal vector Z is paired with -Z and the *pair average* is the i.i.d.
  sample. The standard error is computed from pair averages (treating the 2N paths as independent
  would overstate the precision).
* Control variates: ``Y - beta (X - E[X])`` with ``X`` a correlated payoff of known mean and ``beta``
  estimated from the same sample. That makes the estimator very slightly biased, O(1/N), which is
  negligible against the standard error (the coverage test in ``tests/`` checks it).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

from . import analytic

BGK_BETA = 0.5825971579390106  # -zeta(1/2)/sqrt(2 pi), Broadie-Glasserman-Kou continuity-correction constant


# --------------------------------------------------------------------------------------------------
# Result type and running moments
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MCResult:
    """Outcome of a Monte Carlo run.

    price           point estimate (with control variate if requested)
    stderr          standard error of ``price`` (from i.i.d. samples: paths, or antithetic pairs)
    n_paths         total number of simulated paths (2 per sample when antithetic)
    plain_price     estimate from the same samples before applying the control variate
    variance_ratio  variance of a plain MC estimator with the same number of paths divided by the
                    variance of this estimator (>1 means the variance-reduction techniques helped)
    beta            control-variate coefficient used (None if no control variate)
    samples         (y, x) i.i.d. sample arrays if ``return_samples=True`` else None
    """

    price: float
    stderr: float
    n_paths: int
    plain_price: float
    variance_ratio: float
    beta: Optional[float] = None
    samples: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = field(default=None, repr=False, compare=False)

    @property
    def ci95(self) -> Tuple[float, float]:
        return (self.price - 1.959963984540054 * self.stderr, self.price + 1.959963984540054 * self.stderr)


class _Moments:
    """Running count, means and centred (co)sums of squares for (y, x); merges batches (Chan et al.)."""

    __slots__ = ("n", "my", "mx", "syy", "sxx", "sxy")

    def __init__(self):
        self.n = 0
        self.my = self.mx = self.syy = self.sxx = self.sxy = 0.0

    def add(self, y: np.ndarray, x: Optional[np.ndarray] = None) -> None:
        nb = y.size
        by = float(y.mean())
        dy = y - by
        syy_b = float(dy @ dy)
        if x is None:
            bx, sxx_b, sxy_b = 0.0, 0.0, 0.0
        else:
            bx = float(x.mean())
            dx = x - bx
            sxx_b, sxy_b = float(dx @ dx), float(dx @ dy)
        tot = self.n + nb
        d_y, d_x = by - self.my, bx - self.mx
        w = self.n * nb / tot
        self.syy += syy_b + d_y * d_y * w
        self.sxx += sxx_b + d_x * d_x * w
        self.sxy += sxy_b + d_x * d_y * w
        self.my += d_y * nb / tot
        self.mx += d_x * nb / tot
        self.n = tot


def _estimate(mom: _Moments, mu_x: Optional[float], use_cv: bool):
    n = mom.n
    if use_cv and mu_x is not None and mom.sxx > 0.0:
        beta = mom.sxy / mom.sxx
        est = mom.my - beta * (mom.mx - mu_x)
        resid = max(mom.syy - mom.sxy * mom.sxy / mom.sxx, 0.0)
        return est, math.sqrt(resid / (n - 1) / n), beta
    return mom.my, math.sqrt(mom.syy / (n - 1) / n), None


# --------------------------------------------------------------------------------------------------
# Products: map a block of standard normals Z (rows = paths, cols = dates) to discounted payoffs
# --------------------------------------------------------------------------------------------------
class _Product:
    steps: int
    mu_x: Optional[float]  # known mean of the control variate, None if the product has none

    def sample(self, Z: np.ndarray):  # -> (y, x or None)
        raise NotImplementedError


class _Gbm:
    def __init__(self, S, T, r, sigma, q, steps):
        if not (S > 0 and T > 0 and sigma > 0):
            raise ValueError("S, T and sigma must be positive")
        if steps < 1 or int(steps) != steps:
            raise ValueError("steps must be a positive integer")
        self.S, self.T, self.r, self.sigma, self.q, self.steps = float(S), float(T), float(r), float(sigma), float(q), int(steps)
        self.dt = self.T / self.steps
        self.drift = (self.r - self.q - 0.5 * self.sigma**2) * self.dt
        self.vol = self.sigma * math.sqrt(self.dt)
        self.disc = math.exp(-self.r * self.T)

    def log_paths(self, Z: np.ndarray, include_start: bool = False) -> np.ndarray:
        inc = self.drift + self.vol * Z
        lp = math.log(self.S) + np.cumsum(inc, axis=1)
        if include_start:
            lp = np.concatenate([np.full((Z.shape[0], 1), math.log(self.S)), lp], axis=1)
        return lp


def _payoff(phi: int, X: np.ndarray, K: float) -> np.ndarray:
    return np.maximum(phi * (X - K), 0.0)


class _European(_Product):
    def __init__(self, kind, S, K, T, r, sigma, q):
        self.g = _Gbm(S, T, r, sigma, q, 1)
        self.steps, self.phi, self.K = 1, analytic._phi(kind), float(K)
        self.mu_x = self.g.S * math.exp(-self.g.q * self.g.T)  # E[e^{-rT} S_T]

    def sample(self, Z):
        ST = np.exp(self.g.log_paths(Z)[:, -1])
        return self.g.disc * _payoff(self.phi, ST, self.K), self.g.disc * ST


class _Asian(_Product):
    """Fixed-strike arithmetic-average Asian; control variate is the geometric-average Asian (exact price known)."""

    def __init__(self, kind, S, K, T, r, sigma, q, steps):
        self.g = _Gbm(S, T, r, sigma, q, steps)
        self.steps, self.phi, self.K, self.kind = self.g.steps, analytic._phi(kind), float(K), kind
        self.mu_x = analytic.geometric_asian_price(kind, S, K, T, r, sigma, q, self.steps)

    def sample(self, Z):
        lp = self.g.log_paths(Z)
        A = np.exp(lp).mean(axis=1)
        G = np.exp(lp.mean(axis=1))
        return self.g.disc * _payoff(self.phi, A, self.K), self.g.disc * _payoff(self.phi, G, self.K)


class _Barrier(_Product):
    """Single-barrier option, zero rebate. Control variate: the vanilla option of the same strike.

    monitoring:
      'discrete'  barrier checked only at the ``steps`` dates (biased vs the continuous-monitoring price)
      'bgk'       discrete check with the barrier moved towards the spot by exp(+-0.5826 sigma sqrt(dt))
                  (Broadie-Glasserman-Kou continuity correction, removes the leading O(1/sqrt(steps)) bias)
      'bridge'    each step's survival probability from the Brownian-bridge crossing probability,
                  P(no cross) = 1 - exp(-2 ln(S_i/H) ln(S_{i+1}/H) / (sigma^2 dt)), multiplied along the path
                  (conditional MC, unbiased for continuous monitoring)
    """

    def __init__(self, kind, direction, knock, S, K, H, T, r, sigma, q, steps, monitoring):
        if direction not in ("down", "up") or knock not in ("in", "out"):
            raise ValueError("direction must be 'down'/'up' and knock must be 'in'/'out'")
        if monitoring not in ("discrete", "bgk", "bridge"):
            raise ValueError("monitoring must be 'discrete', 'bgk' or 'bridge'")
        if H <= 0 or K <= 0:
            raise ValueError("H and K must be positive")
        if (direction == "down" and S <= H) or (direction == "up" and S >= H):
            raise ValueError("barrier already breached at inception; use analytic.barrier_price for that degenerate case")
        self.g = _Gbm(S, T, r, sigma, q, steps)
        self.steps, self.phi, self.K, self.kind = self.g.steps, analytic._phi(kind), float(K), kind
        self.direction, self.knock, self.H, self.monitoring = direction, knock, float(H), monitoring
        self.mu_x = analytic.bs_price(kind, S, K, T, r, sigma, q)
        sgn = 1.0 if direction == "down" else -1.0
        # BGK: continuous barrier H is mimicked by a discrete barrier moved towards the spot.
        self.H_eff = self.H * math.exp(sgn * BGK_BETA * self.g.vol) if monitoring == "bgk" else self.H

    def sample(self, Z):
        g = self.g
        vanilla = g.disc * _payoff(self.phi, np.exp(g.log_paths(Z)[:, -1]), self.K)
        if self.monitoring == "bridge":
            lp = g.log_paths(Z, include_start=True)
            a = lp - math.log(self.H) if self.direction == "down" else math.log(self.H) - lp
            a = np.maximum(a, 0.0)  # an endpoint beyond the barrier gives survival probability 0
            surv = np.prod(1.0 - np.exp(-2.0 * a[:, :-1] * a[:, 1:] / (g.sigma**2 * g.dt)), axis=1)
        else:
            lp = g.log_paths(Z)
            hit = (lp.min(axis=1) <= math.log(self.H_eff)) if self.direction == "down" else (lp.max(axis=1) >= math.log(self.H_eff))
            surv = (~hit).astype(float)
        y = vanilla * surv if self.knock == "out" else vanilla * (1.0 - surv)
        return y, vanilla


# --------------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------------
def _run(prod: _Product, n_paths: int, antithetic: bool, control_variate: bool, seed, batch_size, return_samples: bool) -> MCResult:
    if int(n_paths) != n_paths or n_paths < 2:
        raise ValueError("n_paths must be an integer >= 2")
    n_paths = int(n_paths)
    if antithetic and n_paths % 2:
        raise ValueError("n_paths must be even with antithetic=True (paths come in +Z/-Z pairs)")
    n_samples = n_paths // 2 if antithetic else n_paths
    if n_samples < 2:
        raise ValueError("need at least 2 independent samples")
    m = prod.steps
    batch = int(batch_size) if batch_size else max(1, 2_000_000 // m)
    rng = np.random.default_rng(seed)

    mom, single = _Moments(), _Moments()
    keep_y, keep_x = ([], []) if return_samples else (None, None)
    done = 0
    while done < n_samples:
        nb = min(batch, n_samples - done)
        Z = rng.standard_normal((nb, m))
        y, x = prod.sample(Z)
        if antithetic:
            y2, x2 = prod.sample(-Z)
            single.add(np.concatenate([y, y2]))
            y = 0.5 * (y + y2)
            x = None if x is None else 0.5 * (x + x2)
        else:
            single.add(y)
        mom.add(y, x)
        if return_samples:
            keep_y.append(y)
            keep_x.append(x)
        done += nb

    est, se, beta = _estimate(mom, prod.mu_x, control_variate)
    plain, _, _ = _estimate(mom, None, False)
    var_plain_equal_paths = single.syy / (single.n - 1) / n_paths
    ratio = var_plain_equal_paths / (se * se) if se > 0 else float("inf")
    samples = None
    if return_samples:
        samples = (np.concatenate(keep_y), None if keep_x[0] is None else np.concatenate(keep_x))
    return MCResult(price=est, stderr=se, n_paths=n_paths, plain_price=plain, variance_ratio=ratio, beta=beta, samples=samples)


def price_european(kind: str, S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, *,
                   n_paths: int = 100_000, antithetic: bool = False, control_variate: bool = False,
                   seed=None, batch_size: Optional[int] = None, return_samples: bool = False) -> MCResult:
    """European option. Control variate: the discounted terminal price (known mean S e^{-qT})."""
    return _run(_European(kind, S, K, T, r, sigma, q), n_paths, antithetic, control_variate, seed, batch_size, return_samples)


def price_asian(kind: str, S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, *,
                steps: int = 12, n_paths: int = 100_000, antithetic: bool = False, control_variate: bool = False,
                seed=None, batch_size: Optional[int] = None, return_samples: bool = False) -> MCResult:
    """Fixed-strike arithmetic-average Asian option on ``steps`` equally spaced fixings.
    Control variate: the geometric-average Asian option, whose price is known exactly."""
    return _run(_Asian(kind, S, K, T, r, sigma, q, steps), n_paths, antithetic, control_variate, seed, batch_size, return_samples)


def price_barrier(kind: str, direction: str, knock: str, S: float, K: float, H: float, T: float, r: float,
                  sigma: float, q: float = 0.0, *, steps: int = 50, monitoring: str = "bridge",
                  n_paths: int = 100_000, antithetic: bool = False, control_variate: bool = False,
                  seed=None, batch_size: Optional[int] = None, return_samples: bool = False) -> MCResult:
    """Single-barrier option with zero rebate. See :class:`_Barrier` for the ``monitoring`` choices.
    Control variate: the vanilla option of the same strike (known Black-Scholes price)."""
    return _run(_Barrier(kind, direction, knock, S, K, H, T, r, sigma, q, steps, monitoring),
                n_paths, antithetic, control_variate, seed, batch_size, return_samples)


# --------------------------------------------------------------------------------------------------
# Convergence helper
# --------------------------------------------------------------------------------------------------
def running_estimates(y: np.ndarray, x: Optional[np.ndarray], mu_x: Optional[float], checkpoints, control_variate: bool):
    """Estimate and standard error using only the first n samples, for each n in ``checkpoints``.

    Uses cumulative sums on data centred at the overall mean (avoids cancellation). With a control variate,
    beta is re-estimated on each prefix.
    """
    y = np.asarray(y, dtype=float)
    n = np.asarray(checkpoints, dtype=int)
    cy = np.cumsum(y - y.mean())
    cyy = np.cumsum((y - y.mean()) ** 2)
    ny = y.mean()
    my = ny + cy[n - 1] / n
    syy = cyy[n - 1] - n * (cy[n - 1] / n) ** 2
    if control_variate and x is not None and mu_x is not None:
        x = np.asarray(x, dtype=float)
        xc = x - x.mean()
        yc = y - y.mean()
        cx, cxx, cxy = np.cumsum(xc), np.cumsum(xc * xc), np.cumsum(xc * yc)
        mx = x.mean() + cx[n - 1] / n
        sxx = cxx[n - 1] - n * (cx[n - 1] / n) ** 2
        sxy = cxy[n - 1] - n * (cx[n - 1] / n) * (cy[n - 1] / n)
        beta = sxy / sxx
        est = my - beta * (mx - mu_x)
        resid = np.maximum(syy - sxy * sxy / sxx, 0.0)
        return est, np.sqrt(resid / (n - 1) / n)
    return my, np.sqrt(syy / (n - 1) / n)
