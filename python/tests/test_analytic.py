import math
import random

import pytest

from mcopt import analytic as a

PARAMS = dict(S=100.0, T=1.0, r=0.05, sigma=0.2, q=0.02)
BARRIER_CASES = [(k, d, kn) for k in ("call", "put") for d in ("down", "up") for kn in ("in", "out")]


def test_black_scholes_textbook_values():
    assert a.bs_price("call", 42, 40, 0.5, 0.1, 0.2) == pytest.approx(4.7594, abs=5e-5)  # Hull
    assert a.bs_price("put", 42, 40, 0.5, 0.1, 0.2) == pytest.approx(0.8086, abs=5e-5)
    assert a.bs_price("call", 100, 100, 1, 0.05, 0.2) == pytest.approx(10.4506, abs=5e-5)


def test_put_call_parity():
    rnd = random.Random(1)
    for _ in range(200):
        S, K, T = 100.0, rnd.uniform(60, 150), rnd.uniform(0.1, 3)
        r, q, s = rnd.uniform(-0.01, 0.08), rnd.uniform(0, 0.05), rnd.uniform(0.08, 0.8)
        lhs = a.bs_price("call", S, K, T, r, s, q) - a.bs_price("put", S, K, T, r, s, q)
        assert lhs == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), abs=1e-12)


def test_geometric_asian_with_one_fixing_is_black_scholes():
    rnd = random.Random(2)
    for kind in ("call", "put"):
        for _ in range(50):
            K, T = rnd.uniform(70, 140), rnd.uniform(0.1, 3)
            r, q, s = rnd.uniform(-0.01, 0.08), rnd.uniform(0, 0.05), rnd.uniform(0.08, 0.8)
            assert a.geometric_asian_price(kind, 100, K, T, r, s, q, 1) == pytest.approx(a.bs_price(kind, 100, K, T, r, s, q), rel=1e-12)


def test_geometric_asian_is_cheaper_than_european_and_put_call_parity_in_forward():
    # Averaging lowers variance, so the geometric Asian call is below the European call (r >= q here)
    for K in (80, 100, 120):
        assert a.geometric_asian_price("call", 100, K, 1, 0.05, 0.2, 0.02, 12) < a.bs_price("call", 100, K, 1, 0.05, 0.2, 0.02)
    # parity for the geometric average: C - P = e^{-rT}(E[G] - K)
    m, K = 12, 105.0
    mu, v = a.geometric_asian_moments(100, 1, 0.05, 0.2, 0.02, m)
    lhs = a.geometric_asian_price("call", 100, K, 1, 0.05, 0.2, 0.02, m) - a.geometric_asian_price("put", 100, K, 1, 0.05, 0.2, 0.02, m)
    assert lhs == pytest.approx(math.exp(-0.05) * (math.exp(mu + v * v / 2) - K), abs=1e-12)


@pytest.mark.parametrize("kind,direction", [(k, d) for k in ("call", "put") for d in ("down", "up")])
def test_in_plus_out_equals_vanilla(kind, direction):
    rnd = random.Random(3)
    for _ in range(100):
        H = rnd.uniform(60, 95) if direction == "down" else rnd.uniform(105, 160)
        K, T = rnd.uniform(70, 140), rnd.uniform(0.1, 2)
        r, q, s = rnd.uniform(-0.01, 0.08), rnd.uniform(0, 0.05), rnd.uniform(0.1, 0.6)
        i = a.barrier_price(kind, direction, "in", 100, K, H, T, r, s, q)
        o = a.barrier_price(kind, direction, "out", 100, K, H, T, r, s, q)
        assert i >= -1e-12 and o >= -1e-12
        assert i + o == pytest.approx(a.bs_price(kind, 100, K, T, r, s, q), abs=1e-11)


def test_barrier_limits():
    v = a.bs_price("call", 100, 100, 1, 0.05, 0.2, 0.02)
    assert a.barrier_price("call", "down", "out", 100, 100, 1e-6, 1, 0.05, 0.2, 0.02) == pytest.approx(v, rel=1e-9)  # barrier ~0
    assert a.barrier_price("call", "up", "out", 100, 100, 1e6, 1, 0.05, 0.2, 0.02) == pytest.approx(v, rel=1e-9)  # barrier ~inf
    assert a.barrier_price("call", "down", "in", 100, 100, 1e-6, 1, 0.05, 0.2, 0.02) == pytest.approx(0.0, abs=1e-9)
    # barrier right at the spot: knock-out is worth ~0
    assert a.barrier_price("call", "down", "out", 100, 100, 100 - 1e-9, 1, 0.05, 0.2, 0.02) == pytest.approx(0.0, abs=1e-6)
    # price of a knock-out decreases as the barrier approaches the spot
    prices = [a.barrier_price("call", "down", "out", 100, 100, H, 1, 0.05, 0.2, 0.02) for H in (60, 70, 80, 90, 95, 99)]
    assert all(x > y for x, y in zip(prices, prices[1:]))


def test_barrier_breached_at_inception():
    v = a.bs_price("put", 100, 100, 1, 0.05, 0.2)
    assert a.barrier_price("put", "down", "out", 100, 100, 100, 1, 0.05, 0.2) == 0.0
    assert a.barrier_price("put", "down", "in", 100, 100, 110, 1, 0.05, 0.2) == pytest.approx(v, rel=1e-14)
    assert a.barrier_price("put", "up", "out", 100, 100, 90, 1, 0.05, 0.2) == 0.0


def test_matches_50_digit_reference(reference_rows):
    worst = 0.0
    for row in reference_rows:
        p = {k: float(row[k]) for k in ("S", "K", "T", "r", "q", "sigma")}
        ref = float(row["price"])
        if row["product"] == "european":
            val = a.bs_price(row["kind"], p["S"], p["K"], p["T"], p["r"], p["sigma"], p["q"])
        elif row["product"] == "geometric_asian":
            val = a.geometric_asian_price(row["kind"], p["S"], p["K"], p["T"], p["r"], p["sigma"], p["q"], int(row["m"]))
        else:
            val = a.barrier_price(row["kind"], row["direction"], row["knock"], p["S"], p["K"], float(row["H"]), p["T"], p["r"], p["sigma"], p["q"])
        worst = max(worst, abs(val - ref) / max(abs(ref), 1e-6))
        assert val == pytest.approx(ref, rel=1e-9, abs=1e-11), row
    assert len(reference_rows) >= 400


def test_invalid_inputs():
    with pytest.raises(ValueError):
        a.bs_price("straddle", 100, 100, 1, 0.05, 0.2)
    with pytest.raises(ValueError):
        a.bs_price("call", -1, 100, 1, 0.05, 0.2)
    with pytest.raises(ValueError):
        a.bs_price("call", 100, 100, 0, 0.05, 0.2)
    with pytest.raises(ValueError):
        a.geometric_asian_price("call", 100, 100, 1, 0.05, 0.2, 0.0, 0)
    with pytest.raises(ValueError):
        a.barrier_price("call", "sideways", "in", 100, 100, 90, 1, 0.05, 0.2)
    with pytest.raises(ValueError):
        a.barrier_price("call", "down", "in", 100, 100, -1, 1, 0.05, 0.2)
