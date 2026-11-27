"""Closed-form prices used as benchmarks, control variates and test oracles.

All functions take scalars (floats). Conventions: ``kind`` is ``'call'`` or ``'put'``; ``q`` is a
continuous dividend yield; the cost of carry is ``b = r - q``.

* :func:`bs_price`               European option (Black-Scholes-Merton).
* :func:`geometric_asian_price`  Asian option on the *geometric* average of ``m`` equally spaced
                                 fixings (exact; the control variate for the arithmetic Asian).
* :func:`barrier_price`          Single-barrier option with *continuous* monitoring and no rebate
                                 (Reiner-Rubinstein), all eight in/out x up/down x call/put cases.
"""
from __future__ import annotations

import math

from scipy.special import ndtr as _N


def _phi(kind: str) -> int:
    if kind == "call":
        return 1
    if kind == "put":
        return -1
    raise ValueError("kind must be 'call' or 'put'")


def _check(S, K, T, sigma):
    if not (S > 0 and K > 0):
        raise ValueError("S and K must be positive")
    if not (T > 0 and sigma > 0):
        raise ValueError("T and sigma must be positive")


def bs_price(kind: str, S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """European option price."""
    phi = _phi(kind)
    _check(S, K, T, sigma)
    v = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / v
    d2 = d1 - v
    return phi * (S * math.exp(-q * T) * _N(phi * d1) - K * math.exp(-r * T) * _N(phi * d2))


def geometric_asian_moments(S: float, T: float, r: float, sigma: float, q: float, m: int):
    """Mean and standard deviation of ln(G) for the geometric average of m fixings at T/m, 2T/m, ..., T."""
    if m < 1:
        raise ValueError("m must be at least 1")
    mu = math.log(S) + (r - q - 0.5 * sigma**2) * T * (m + 1) / (2.0 * m)
    var = sigma**2 * T * (m + 1) * (2 * m + 1) / (6.0 * m**2)
    return mu, math.sqrt(var)


def geometric_asian_price(kind: str, S: float, K: float, T: float, r: float, sigma: float, q: float, m: int) -> float:
    """Discretely monitored geometric-average Asian option (fixed strike). With ``m = 1`` this is Black-Scholes."""
    phi = _phi(kind)
    _check(S, K, T, sigma)
    mu, v = geometric_asian_moments(S, T, r, sigma, q, m)
    d1 = (mu - math.log(K) + v * v) / v
    d2 = d1 - v
    fwd = math.exp(mu + 0.5 * v * v)  # E[G]
    return math.exp(-r * T) * phi * (fwd * _N(phi * d1) - K * _N(phi * d2))


def barrier_price(kind: str, direction: str, knock: str, S: float, K: float, H: float, T: float, r: float,
                  sigma: float, q: float = 0.0) -> float:
    """Continuously monitored single-barrier option, zero rebate (Reiner and Rubinstein 1991).

    direction: 'down' (barrier below spot) or 'up' (barrier above spot); knock: 'in' or 'out'.
    A barrier already breached at inception (S <= H for 'down', S >= H for 'up') makes the option
    knocked out (worth 0) or already knocked in (a plain vanilla).
    """
    phi = _phi(kind)
    if direction not in ("down", "up") or knock not in ("in", "out"):
        raise ValueError("direction must be 'down'/'up' and knock must be 'in'/'out'")
    _check(S, K, T, sigma)
    if H <= 0:
        raise ValueError("H must be positive")
    eta = 1 if direction == "down" else -1
    if (direction == "down" and S <= H) or (direction == "up" and S >= H):
        return 0.0 if knock == "out" else bs_price(kind, S, K, T, r, sigma, q)

    b = r - q
    v = sigma * math.sqrt(T)
    mu = (b - 0.5 * sigma**2) / sigma**2
    es = math.exp((b - r) * T)  # = exp(-qT)
    ek = math.exp(-r * T)
    x1 = math.log(S / K) / v + (1 + mu) * v
    x2 = math.log(S / H) / v + (1 + mu) * v
    y1 = math.log(H * H / (S * K)) / v + (1 + mu) * v
    y2 = math.log(H / S) / v + (1 + mu) * v
    hs1 = (H / S) ** (2 * (mu + 1))
    hs0 = (H / S) ** (2 * mu)

    A = phi * S * es * _N(phi * x1) - phi * K * ek * _N(phi * x1 - phi * v)
    B = phi * S * es * _N(phi * x2) - phi * K * ek * _N(phi * x2 - phi * v)
    C = phi * S * es * hs1 * _N(eta * y1) - phi * K * ek * hs0 * _N(eta * y1 - eta * v)
    D = phi * S * es * hs1 * _N(eta * y2) - phi * K * ek * hs0 * _N(eta * y2 - eta * v)

    above = K > H  # strike on the same side of the barrier as the option's "live" region
    table = {
        ("call", "down", "in"): C if above else A - B + D,
        ("call", "up", "in"): A if above else B - C + D,
        ("put", "down", "in"): B - C + D if above else A,
        ("put", "up", "in"): A - B + D if above else C,
        ("call", "down", "out"): A - C if above else B - D,
        ("call", "up", "out"): 0.0 if above else A - B + C - D,
        ("put", "down", "out"): A - B + C - D if above else 0.0,
        ("put", "up", "out"): B - D if above else A - C,
    }
    return table[(kind, direction, knock)]
