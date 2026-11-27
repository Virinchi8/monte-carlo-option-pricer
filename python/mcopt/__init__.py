"""Monte Carlo option pricing under geometric Brownian motion.

    from mcopt import price_european, price_asian, price_barrier
    res = price_asian("call", 100, 100, 1, 0.05, 0.2, 0.0, steps=12, n_paths=200_000, antithetic=True, control_variate=True, seed=1)
    res.price, res.stderr, res.ci95, res.variance_ratio
"""
from . import analytic
from .engine import MCResult, price_asian, price_barrier, price_european, running_estimates

__all__ = ["analytic", "MCResult", "price_european", "price_asian", "price_barrier", "running_estimates"]
