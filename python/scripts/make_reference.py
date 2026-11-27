"""Generate data/analytic_reference.csv: 50-digit values of the closed forms in mcopt.analytic.

Same formulas as the float64 code, evaluated with mpmath at 50 digits, so the reference isolates
floating-point error (it does not independently validate the formulas: the Monte Carlo tests do that).
Parameters are drawn from a fixed-seed generator and rounded to 4 decimals so the CSV inputs are exact decimals.

Run:  python scripts/make_reference.py
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import mpmath as mp

mp.mp.dps = 50
OUT = Path(__file__).resolve().parents[2] / "data" / "analytic_reference.csv"


def N(x):
    return mp.ncdf(x)


def bs(kind, S, K, T, r, sg, q):
    phi = 1 if kind == "call" else -1
    v = sg * mp.sqrt(T)
    d1 = (mp.log(S / K) + (r - q + sg**2 / 2) * T) / v
    d2 = d1 - v
    return phi * (S * mp.exp(-q * T) * N(phi * d1) - K * mp.exp(-r * T) * N(phi * d2))


def geo(kind, S, K, T, r, sg, q, m):
    phi = 1 if kind == "call" else -1
    mu = mp.log(S) + (r - q - sg**2 / 2) * T * (m + 1) / (2 * m)
    v = mp.sqrt(sg**2 * T * (m + 1) * (2 * m + 1) / (6 * m**2))
    d1 = (mu - mp.log(K) + v * v) / v
    d2 = d1 - v
    return mp.exp(-r * T) * phi * (mp.exp(mu + v * v / 2) * N(phi * d1) - K * N(phi * d2))


def barrier(kind, direction, knock, S, K, H, T, r, sg, q):
    phi = 1 if kind == "call" else -1
    eta = 1 if direction == "down" else -1
    b = r - q
    v = sg * mp.sqrt(T)
    mu = (b - sg**2 / 2) / sg**2
    es, ek = mp.exp((b - r) * T), mp.exp(-r * T)
    x1 = mp.log(S / K) / v + (1 + mu) * v
    x2 = mp.log(S / H) / v + (1 + mu) * v
    y1 = mp.log(H * H / (S * K)) / v + (1 + mu) * v
    y2 = mp.log(H / S) / v + (1 + mu) * v
    h1, h0 = (H / S) ** (2 * (mu + 1)), (H / S) ** (2 * mu)
    A = phi * S * es * N(phi * x1) - phi * K * ek * N(phi * x1 - phi * v)
    B = phi * S * es * N(phi * x2) - phi * K * ek * N(phi * x2 - phi * v)
    C = phi * S * es * h1 * N(eta * y1) - phi * K * ek * h0 * N(eta * y1 - eta * v)
    D = phi * S * es * h1 * N(eta * y2) - phi * K * ek * h0 * N(eta * y2 - eta * v)
    above = K > H
    t = {
        ("call", "down", "in"): C if above else A - B + D,
        ("call", "up", "in"): A if above else B - C + D,
        ("put", "down", "in"): B - C + D if above else A,
        ("put", "up", "in"): A - B + D if above else C,
        ("call", "down", "out"): A - C if above else B - D,
        ("call", "up", "out"): mp.mpf(0) if above else A - B + C - D,
        ("put", "down", "out"): A - B + C - D if above else mp.mpf(0),
        ("put", "up", "out"): B - D if above else A - C,
    }
    return t[(kind, direction, knock)]


def main():
    rnd = random.Random(20261127)
    u = lambda a, b, d=4: round(rnd.uniform(a, b), d)
    rows = []
    for i in range(80):
        kind = "call" if i % 2 == 0 else "put"
        S, K, T, r, q, sg = 100.0, u(60, 150, 2), u(0.1, 3), u(-0.01, 0.08), u(0, 0.05), u(0.08, 0.8)
        rows.append(["european", kind, "", "", S, K, "", T, r, q, sg, "", bs(kind, *map(mp.mpf, (S, K, T, r, sg, q)))])
    for i in range(120):
        kind = "call" if i % 2 == 0 else "put"
        S, K, T, r, q, sg = 100.0, u(70, 140, 2), u(0.1, 3), u(-0.01, 0.08), u(0, 0.05), u(0.08, 0.8)
        m = rnd.choice([1, 2, 4, 12, 52, 250])
        rows.append(["geometric_asian", kind, "", "", S, K, "", T, r, q, sg, m,
                     geo(kind, *map(mp.mpf, (S, K, T, r, sg, q)), m)])
    for direction in ("down", "up"):
        for knock in ("in", "out"):
            for kind in ("call", "put"):
                for _ in range(30):
                    S = 100.0
                    H = u(60, 95, 2) if direction == "down" else u(105, 160, 2)
                    K = u(70, 140, 2)
                    T, r, q, sg = u(0.1, 2), u(-0.01, 0.08), u(0, 0.05), u(0.1, 0.6)
                    rows.append(["barrier", kind, direction, knock, S, K, H, T, r, q, sg, "",
                                 barrier(kind, direction, knock, *map(mp.mpf, (S, K, H, T, r, sg, q)))])
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["product", "kind", "direction", "knock", "S", "K", "H", "T", "r", "q", "sigma", "m", "price"])
        for row in rows:
            row[-1] = mp.nstr(row[-1], 30)
            w.writerow(row)
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
