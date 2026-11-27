import test from 'node:test';
import assert from 'node:assert/strict';
import { makeRng, createRun, price } from '../src/mc.js';
import { bsPrice, barrierPrice, geometricAsianPrice } from '../src/analytic.js';

const base = { kind: 'call', S: 100, K: 100, T: 1, r: 0.05, sigma: 0.2, q: 0.02 };
const EU = { type: 'european', ...base };
const AS = { type: 'asian', steps: 12, ...base };
const bar = (extra) => ({ type: 'barrier', steps: 10, direction: 'down', knock: 'out', H: 90, monitoring: 'bridge', ...base, ...extra });
const COMBOS = [[false, false], [true, false], [false, true], [true, true]];
const z = (res, exact) => (res.price - exact) / res.stderr;

test('random numbers: uniform and normal moments, reproducibility, independence of seeds', () => {
  const rng = makeRng(123);
  const n = 400000;
  let su = 0, suu = 0, sz = 0, szz = 0, sz4 = 0;
  for (let i = 0; i < n; i++) {
    const u = rng.uniform();
    assert.ok(u > 0 && u < 1);
    su += u; suu += u * u;
    const g = rng.normal();
    sz += g; szz += g * g; sz4 += g ** 4;
  }
  assert.ok(Math.abs(su / n - 0.5) < 4 * Math.sqrt(1 / 12 / n));
  assert.ok(Math.abs(suu / n - 1 / 3) < 5e-3);
  assert.ok(Math.abs(sz / n) < 4 / Math.sqrt(n));
  assert.ok(Math.abs(szz / n - 1) < 4 * Math.sqrt(2 / n));
  assert.ok(Math.abs(sz4 / n - 3) < 0.1);
  const a = makeRng(5), b = makeRng(5), c = makeRng(6);
  const sa = Array.from({ length: 20 }, () => a.normal()), sb = Array.from({ length: 20 }, () => b.normal()), sc = Array.from({ length: 20 }, () => c.normal());
  assert.deepEqual(sa, sb);
  assert.notDeepEqual(sa, sc);
});

test('normal generator tail: P(|Z| > 3) is about 0.0027', () => {
  const rng = makeRng(9);
  const n = 2_000_000;
  let c = 0;
  for (let i = 0; i < n; i++) if (Math.abs(rng.normal()) > 3) c++;
  assert.ok(Math.abs(c / n - 0.0026998) < 5 * Math.sqrt(0.0027 / n));
});

for (const kind of ['call', 'put']) {
  for (const [anti, cv] of COMBOS) {
    test(`European ${kind} matches Black-Scholes (antithetic=${anti}, control variate=${cv})`, () => {
      const spec = { ...EU, kind, K: 105 };
      const res = price(spec, { nPaths: 300000, antithetic: anti, controlVariate: cv, seed: 11 });
      const exact = bsPrice(kind, 100, 105, 1, 0.05, 0.2, 0.02);
      assert.ok(Math.abs(z(res, exact)) < 4.5, `z = ${z(res, exact)}`);
      assert.ok(res.ci95[0] < res.price && res.price < res.ci95[1]);
    });
  }
}

test('the control-variate means are right (simulated mean of x equals the closed-form mean)', () => {
  // Use the control variate coefficient identity: with CV the estimate is mean(y) - beta (mean(x) - mu_x);
  // an error in mu_x shifts the estimate, so compare with and without CV on a large run.
  for (const spec of [EU, AS, bar({})]) {
    const withCv = price(spec, { nPaths: 400000, antithetic: true, controlVariate: true, seed: 21 });
    const plain = price(spec, { nPaths: 400000, antithetic: true, controlVariate: false, seed: 21 });
    assert.ok(Math.abs(withCv.price - plain.price) < 4.5 * plain.stderr, `${spec.type}: ${withCv.price} vs ${plain.price}`);
  }
});

test('antithetic, plain and control-variate Asian estimates agree', () => {
  const ref = price(AS, { nPaths: 400000, antithetic: true, controlVariate: true, seed: 31 });
  for (const [anti, cv] of COMBOS) {
    const res = price(AS, { nPaths: 400000, antithetic: anti, controlVariate: cv, seed: 32 });
    assert.ok(Math.abs(res.price - ref.price) < 4.5 * Math.hypot(res.stderr, ref.stderr));
  }
  assert.ok(ref.price < bsPrice('call', 100, 100, 1, 0.05, 0.2, 0.02));
  assert.ok(ref.price > geometricAsianPrice('call', 100, 100, 1, 0.05, 0.2, 0.02, 12)); // AM >= GM
});

test('Asian with one fixing equals the European run on the same random stream', () => {
  const a = price({ ...AS, steps: 1 }, { nPaths: 20000, seed: 4 });
  const e = price(EU, { nPaths: 20000, seed: 4 });
  assert.ok(Math.abs(a.price - e.price) < 1e-12);
});

const CASES = [
  ['call', 'down', 'out', 100, 90], ['call', 'down', 'in', 85, 90], ['call', 'up', 'out', 100, 120], ['call', 'up', 'in', 125, 120],
  ['put', 'down', 'out', 100, 90], ['put', 'down', 'in', 100, 90], ['put', 'up', 'out', 125, 120], ['put', 'up', 'in', 100, 120],
];
for (const [kind, direction, knock, K, H] of CASES) {
  test(`bridge barrier ${kind}/${direction}/${knock} (K=${K}, H=${H}) matches the continuous closed form`, () => {
    const exact = barrierPrice(kind, direction, knock, 100, K, H, 1, 0.05, 0.2, 0.02);
    for (const steps of [1, 5]) {
      const res = price(bar({ kind, direction, knock, K, H, steps }), { nPaths: 300000, antithetic: true, controlVariate: true, seed: 40 + steps });
      assert.ok(Math.abs(res.price - exact) < 4.5 * res.stderr + 1e-12, `steps=${steps}: ${res.price} vs ${exact} (se ${res.stderr})`);
    }
  });
}

test('barrier in + out equals the vanilla estimate on the same paths (one monitoring date)', () => {
  for (const monitoring of ['discrete', 'bridge']) {
    const i = price(bar({ knock: 'in', steps: 1, monitoring }), { nPaths: 30000, seed: 5 });
    const o = price(bar({ knock: 'out', steps: 1, monitoring }), { nPaths: 30000, seed: 5 });
    const v = price(EU, { nPaths: 30000, seed: 5 });
    assert.ok(Math.abs(i.price + o.price - v.price) < 1e-11, monitoring);
  }
});

test('discrete monitoring overprices the knock-out; the BGK shift removes most of the bias', () => {
  const exact = barrierPrice('call', 'down', 'out', 100, 100, 90, 1, 0.05, 0.2, 0.02);
  const opts = { nPaths: 400000, antithetic: true, seed: 61 };
  const d = price(bar({ steps: 12, monitoring: 'discrete' }), opts);
  const b = price(bar({ steps: 12, monitoring: 'bgk' }), opts);
  assert.ok(d.price - exact > 10 * d.stderr);
  assert.ok(Math.abs(b.price - exact) < 0.25 * (d.price - exact));
  const d2 = price(bar({ steps: 48, monitoring: 'discrete' }), opts);
  assert.ok(d2.price - exact > 0 && d2.price - exact < d.price - exact); // bias shrinks with denser monitoring
});

test('results do not depend on how the work is chunked, only on the seed', () => {
  for (const [anti, cv] of COMBOS) {
    const one = createRun(AS, { antithetic: anti, controlVariate: cv, seed: 7 }).step(6000).snapshot();
    const chunked = createRun(AS, { antithetic: anti, controlVariate: cv, seed: 7 });
    for (const k of [1, 17, 983, 4999, 0]) chunked.step(k);
    const s = chunked.snapshot();
    assert.equal(s.nPaths, one.nPaths);
    assert.ok(Math.abs(s.price - one.price) < 1e-12 && Math.abs(s.stderr - one.stderr) < 1e-12);
  }
  const other = createRun(AS, { seed: 8 }).step(6000).snapshot();
  assert.notEqual(other.price, createRun(AS, { seed: 7 }).step(6000).snapshot().price);
});

test('variance reduction: ratios and beta', () => {
  const opts = { nPaths: 200000, seed: 81 };
  assert.ok(Math.abs(price(EU, opts).varianceRatio - 1) < 1e-9);
  const anti = price(EU, { ...opts, antithetic: true });
  const cv = price(EU, { ...opts, controlVariate: true });
  const both = price(EU, { ...opts, antithetic: true, controlVariate: true });
  assert.ok(anti.varianceRatio > 1.4 && cv.varianceRatio > 3 && both.varianceRatio > anti.varianceRatio);
  const asian = price(AS, { ...opts, controlVariate: true });
  assert.ok(asian.varianceRatio > 300 && Math.abs(asian.beta - 1) < 0.1);
});

test('95% confidence intervals cover the truth ~95% of the time and z-scores are standard normal', () => {
  const reps = 400;
  const exact = barrierPrice('call', 'down', 'out', 100, 100, 90, 1, 0.05, 0.2, 0.02);
  const zs = [];
  for (let s = 0; s < reps; s++) {
    zs.push(z(price(bar({ steps: 4 }), { nPaths: 4000, antithetic: true, controlVariate: true, seed: s + 1 }), exact));
  }
  const cover = zs.filter((v) => Math.abs(v) <= 1.959963984540054).length / reps;
  const mean = zs.reduce((a, b) => a + b, 0) / reps;
  const sd = Math.sqrt(zs.reduce((a, b) => a + (b - mean) ** 2, 0) / (reps - 1));
  assert.ok(cover >= 0.913 && cover <= 0.987, `coverage ${cover}`);
  assert.ok(Math.abs(mean) < 4 / Math.sqrt(reps) && sd > 0.85 && sd < 1.15, `mean ${mean} sd ${sd}`);
});

test('history snapshots are recorded at growing sample counts', () => {
  const run = createRun(EU, { seed: 1, controlVariate: true }).step(20000);
  assert.ok(run.history.length > 20);
  for (let i = 1; i < run.history.length; i++) assert.ok(run.history[i].nPaths > run.history[i - 1].nPaths);
  assert.ok(run.history.at(-1).stderr < run.history[0].stderr);
});

test('input validation', () => {
  assert.throws(() => price(EU, { nPaths: 1 }), RangeError);
  assert.throws(() => price(EU, { nPaths: 1001, antithetic: true }), RangeError);
  assert.throws(() => price({ ...EU, sigma: 0 }), RangeError);
  assert.throws(() => price({ ...AS, steps: 0 }), RangeError);
  assert.throws(() => price(bar({ H: 110 })), RangeError);
  assert.throws(() => price(bar({ monitoring: 'continuous' })), RangeError);
  assert.throws(() => price({ type: 'lookback', ...base }), RangeError);
});
