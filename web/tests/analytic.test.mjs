import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { bsPrice, geometricAsianPrice, geometricAsianMoments, barrierPrice, normCdf } from '../src/analytic.js';

const DATA = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../data');
const rows = (() => {
  const [head, ...lines] = fs.readFileSync(path.join(DATA, 'analytic_reference.csv'), 'utf8').trim().split(/\r?\n/);
  const cols = head.split(',');
  return lines.map((l) => Object.fromEntries(l.split(',').map((v, i) => [cols[i], v])));
})();

const close = (a, b, tol, msg = '') => assert.ok(Math.abs(a - b) <= tol, `${msg} ${a} vs ${b}`);

test('matches the 50-digit reference file (all 440 rows, same CSV as the Python tests)', () => {
  assert.ok(rows.length >= 400);
  let worst = 0;
  for (const row of rows) {
    const [S, K, T, r, q, sigma] = ['S', 'K', 'T', 'r', 'q', 'sigma'].map((k) => Number(row[k]));
    const ref = Number(row.price);
    let val;
    if (row.product === 'european') val = bsPrice(row.kind, S, K, T, r, sigma, q);
    else if (row.product === 'geometric_asian') val = geometricAsianPrice(row.kind, S, K, T, r, sigma, q, Number(row.m));
    else val = barrierPrice(row.kind, row.direction, row.knock, S, K, Number(row.H), T, r, sigma, q);
    const err = Math.abs(val - ref) / Math.max(Math.abs(ref), 1e-6);
    worst = Math.max(worst, err);
    assert.ok(Math.abs(val - ref) <= 1e-9 * Math.abs(ref) + 1e-11, `${JSON.stringify(row)} -> ${val}`);
  }
  assert.ok(worst < 1e-9);
});

test('textbook Black-Scholes values and put-call parity', () => {
  close(bsPrice('call', 42, 40, 0.5, 0.1, 0.2), 4.7594, 5e-5);
  close(bsPrice('put', 42, 40, 0.5, 0.1, 0.2), 0.8086, 5e-5);
  for (const K of [70, 100, 130]) {
    const lhs = bsPrice('call', 100, K, 1.5, 0.04, 0.3, 0.01) - bsPrice('put', 100, K, 1.5, 0.04, 0.3, 0.01);
    close(lhs, 100 * Math.exp(-0.015) - K * Math.exp(-0.06), 1e-12);
  }
});

test('normal CDF: symmetry and tails', () => {
  assert.equal(normCdf(0), 0.5);
  for (let z = -8; z <= 8; z += 0.31) close(normCdf(z) + normCdf(-z), 1, 1e-15);
  assert.ok(normCdf(-12) > 1e-33 && normCdf(-12) < 1e-32);
  assert.equal(normCdf(60), 1);
  assert.ok(Number.isNaN(normCdf(NaN)));
});

test('geometric Asian with one fixing is Black-Scholes; averaging is cheaper than European', () => {
  for (const kind of ['call', 'put']) {
    close(geometricAsianPrice(kind, 100, 95, 1.3, 0.04, 0.25, 0.01, 1), bsPrice(kind, 100, 95, 1.3, 0.04, 0.25, 0.01), 1e-12);
  }
  assert.ok(geometricAsianPrice('call', 100, 100, 1, 0.05, 0.2, 0.02, 12) < bsPrice('call', 100, 100, 1, 0.05, 0.2, 0.02));
  const { mu, sd } = geometricAsianMoments(100, 1, 0.05, 0.2, 0.02, 12);
  const lhs = geometricAsianPrice('call', 100, 105, 1, 0.05, 0.2, 0.02, 12) - geometricAsianPrice('put', 100, 105, 1, 0.05, 0.2, 0.02, 12);
  close(lhs, Math.exp(-0.05) * (Math.exp(mu + sd * sd / 2) - 105), 1e-12);
});

test('barrier: in + out = vanilla, limits, and breached-at-inception', () => {
  for (const kind of ['call', 'put']) {
    for (const [direction, H] of [['down', 85], ['up', 120]]) {
      for (const K of [90, 110]) {
        const i = barrierPrice(kind, direction, 'in', 100, K, H, 1, 0.05, 0.2, 0.02);
        const o = barrierPrice(kind, direction, 'out', 100, K, H, 1, 0.05, 0.2, 0.02);
        assert.ok(i >= -1e-12 && o >= -1e-12);
        close(i + o, bsPrice(kind, 100, K, 1, 0.05, 0.2, 0.02), 1e-11);
      }
    }
  }
  const v = bsPrice('call', 100, 100, 1, 0.05, 0.2, 0.02);
  close(barrierPrice('call', 'down', 'out', 100, 100, 1e-6, 1, 0.05, 0.2, 0.02), v, 1e-9);
  close(barrierPrice('call', 'up', 'out', 100, 100, 1e6, 1, 0.05, 0.2, 0.02), v, 1e-9);
  assert.equal(barrierPrice('put', 'down', 'out', 100, 100, 100, 1, 0.05, 0.2), 0);
  close(barrierPrice('put', 'down', 'in', 100, 100, 110, 1, 0.05, 0.2), bsPrice('put', 100, 100, 1, 0.05, 0.2), 1e-14);
});

test('invalid inputs throw RangeError', () => {
  assert.throws(() => bsPrice('straddle', 100, 100, 1, 0.05, 0.2), RangeError);
  assert.throws(() => bsPrice('call', -1, 100, 1, 0.05, 0.2), RangeError);
  assert.throws(() => bsPrice('call', 100, 100, 0, 0.05, 0.2), RangeError);
  assert.throws(() => geometricAsianPrice('call', 100, 100, 1, 0.05, 0.2, 0, 0), RangeError);
  assert.throws(() => barrierPrice('call', 'sideways', 'in', 100, 100, 90, 1, 0.05, 0.2), RangeError);
  assert.throws(() => barrierPrice('call', 'down', 'in', 100, 100, -1, 1, 0.05, 0.2), RangeError);
});
