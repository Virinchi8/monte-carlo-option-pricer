// Monte Carlo engine in JavaScript: a port of python/mcopt/engine.py (same estimators and statistics).
//
//  * exact GBM transitions, so the only discretisation is how many dates the payoff looks at;
//  * antithetic variates: the i.i.d. sample is the average of the +Z and -Z payoffs, and standard errors
//    use these pair averages;
//  * control variates: terminal price (European), geometric-average Asian (arithmetic Asian), vanilla (barrier);
//  * barrier monitoring: 'discrete', 'bgk' (Broadie-Glasserman-Kou barrier shift) or 'bridge' (Brownian-bridge weights);
//  * statistics are updated one observation at a time (Welford), so the result depends only on the seed, never on
//    how the work is split into chunks.

import { bsPrice, geometricAsianPrice, phiOf } from './analytic.js';

export const BGK_BETA = 0.5825971579390106;
export const Z95 = 1.959963984540054;

// ------------------------------------------------------------------------------------------ random numbers
function splitmix32(a) {
  return () => {
    a = (a + 0x9e3779b9) | 0;
    let t = a ^ (a >>> 16);
    t = Math.imul(t, 0x21f0aaad);
    t ^= t >>> 15;
    t = Math.imul(t, 0x735a2d97);
    return (t ^ (t >>> 15)) >>> 0;
  };
}

const rotl = (x, k) => (x << k) | (x >>> (32 - k));

/** xoshiro128** seeded through splitmix32. Returns { uniform(), normal() }. */
export function makeRng(seed = 1) {
  const sm = splitmix32(seed >>> 0);
  let s0 = sm(), s1 = sm(), s2 = sm(), s3 = sm();
  const next = () => {
    const result = Math.imul(rotl(Math.imul(s1, 5), 7), 9) >>> 0;
    const t = s1 << 9;
    s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3; s2 ^= t; s3 = rotl(s3, 11);
    return result;
  };
  // 53-bit uniform strictly inside (0, 1)
  const uniform = () => ((next() >>> 5) * 67108864 + (next() >>> 6) + 0.5) / 9007199254740992;
  let spare = NaN;
  const normal = () => {
    if (!Number.isNaN(spare)) {
      const z = spare;
      spare = NaN;
      return z;
    }
    const r = Math.sqrt(-2 * Math.log(uniform()));
    const ang = 2 * Math.PI * uniform();
    spare = r * Math.sin(ang);
    return r * Math.cos(ang);
  };
  return { uniform, normal };
}

// ------------------------------------------------------------------------------------------ products
function validate(p) {
  const { S, T, sigma } = p;
  if (!(S > 0 && T > 0 && sigma > 0)) throw new RangeError('S, T and sigma must be positive');
  if (!(p.K > 0)) throw new RangeError('K must be positive');
  if (!Number.isInteger(p.steps) || p.steps < 1) throw new RangeError('steps must be a positive integer');
}

/**
 * Build a product. p = { type: 'european'|'asian'|'barrier', kind, S, K, T, r, sigma, q, steps,
 *                        direction, knock, H, monitoring }.
 * Returns { steps, muX, hasControl, payoff(Z, sign) -> [y, x] } where Z is a Float64Array of normals.
 */
export function makeProduct(p) {
  const steps = p.type === 'european' ? 1 : p.steps;
  validate({ ...p, steps });
  const phi = phiOf(p.kind);
  const dt = p.T / steps;
  const drift = (p.r - p.q - 0.5 * p.sigma * p.sigma) * dt;
  const vol = p.sigma * Math.sqrt(dt);
  const disc = Math.exp(-p.r * p.T);
  const lnS = Math.log(p.S);
  const out = [0, 0];
  const pay = (X) => Math.max(phi * (X - p.K), 0);

  if (p.type === 'european') {
    return {
      steps, hasControl: true, muX: p.S * Math.exp(-p.q * p.T),
      payoff(Z, sign) {
        const ST = Math.exp(lnS + drift + vol * sign * Z[0]);
        out[0] = disc * pay(ST); out[1] = disc * ST;
        return out;
      },
    };
  }
  if (p.type === 'asian') {
    return {
      steps, hasControl: true, muX: geometricAsianPrice(p.kind, p.S, p.K, p.T, p.r, p.sigma, p.q, steps),
      payoff(Z, sign) {
        let ls = lnS, sumS = 0, sumL = 0;
        for (let i = 0; i < steps; i++) {
          ls += drift + vol * sign * Z[i];
          sumS += Math.exp(ls);
          sumL += ls;
        }
        out[0] = disc * pay(sumS / steps); out[1] = disc * pay(Math.exp(sumL / steps));
        return out;
      },
    };
  }
  if (p.type === 'barrier') {
    if (!['down', 'up'].includes(p.direction) || !['in', 'out'].includes(p.knock)) throw new RangeError('bad barrier direction or knock');
    if (!['discrete', 'bgk', 'bridge'].includes(p.monitoring)) throw new RangeError('monitoring must be discrete, bgk or bridge');
    if (!(p.H > 0)) throw new RangeError('H must be positive');
    const down = p.direction === 'down';
    if ((down && p.S <= p.H) || (!down && p.S >= p.H)) throw new RangeError('barrier already breached at inception');
    const out_ = p.knock === 'out';
    const lnH = Math.log(p.H);
    const lnHeff = p.monitoring === 'bgk' ? lnH + (down ? 1 : -1) * BGK_BETA * vol : lnH;
    const sgn = down ? 1 : -1; // a = sgn * (ln S - ln H) is positive on the live side
    const twoOverV2 = 2 / (p.sigma * p.sigma * dt);
    return {
      steps, hasControl: true, muX: bsPrice(p.kind, p.S, p.K, p.T, p.r, p.sigma, p.q),
      payoff(Z, sign) {
        let ls = lnS;
        let surv = 1;
        if (p.monitoring === 'bridge') {
          let aPrev = sgn * (ls - lnH);
          for (let i = 0; i < steps; i++) {
            ls += drift + vol * sign * Z[i];
            const a = Math.max(sgn * (ls - lnH), 0);
            surv *= 1 - Math.exp(-twoOverV2 * Math.max(aPrev, 0) * a);
            aPrev = a;
          }
        } else {
          for (let i = 0; i < steps; i++) {
            ls += drift + vol * sign * Z[i];
            if (down ? ls <= lnHeff : ls >= lnHeff) surv = 0;
          }
        }
        const vanilla = disc * pay(Math.exp(ls));
        out[0] = out_ ? vanilla * surv : vanilla * (1 - surv);
        out[1] = vanilla;
        return out;
      },
    };
  }
  throw new RangeError("type must be 'european', 'asian' or 'barrier'");
}

// ------------------------------------------------------------------------------------------ statistics
class Moments {
  constructor() { this.n = 0; this.my = 0; this.mx = 0; this.syy = 0; this.sxx = 0; this.sxy = 0; }
  add(y, x) {
    this.n += 1;
    const dy = y - this.my;
    this.my += dy / this.n;
    const dx = x - this.mx;
    this.mx += dx / this.n;
    this.syy += dy * (y - this.my);
    this.sxx += dx * (x - this.mx);
    this.sxy += dx * (y - this.my);
  }
}

function estimate(mom, muX, useCv) {
  const n = mom.n;
  if (useCv && mom.sxx > 0) {
    const beta = mom.sxy / mom.sxx;
    const resid = Math.max(mom.syy - (mom.sxy * mom.sxy) / mom.sxx, 0);
    return { price: mom.my - beta * (mom.mx - muX), stderr: Math.sqrt(resid / (n - 1) / n), beta };
  }
  return { price: mom.my, stderr: Math.sqrt(mom.syy / (n - 1) / n), beta: null };
}

/**
 * A resumable Monte Carlo run. run.step(k) simulates k more samples (pairs when antithetic).
 * run.snapshot() -> { price, stderr, ci95, nPaths, plainPrice, varianceRatio, beta }.
 * run.history holds snapshots at roughly geometric spacing of nPaths, for convergence charts.
 */
export function createRun(spec, { antithetic = false, controlVariate = false, seed = 1 } = {}) {
  const prod = makeProduct(spec);
  const rng = makeRng(seed);
  const Z = new Float64Array(prod.steps);
  const mom = new Moments();
  const single = new Moments();
  const history = [];
  let nextCheck = 50;

  const run = {
    history,
    get samples() { return mom.n; },
    get nPaths() { return antithetic ? 2 * mom.n : mom.n; },
    step(k) {
      for (let j = 0; j < k; j++) {
        for (let i = 0; i < prod.steps; i++) Z[i] = rng.normal();
        const a = prod.payoff(Z, 1);
        let y = a[0], x = a[1];
        if (antithetic) {
          const b = prod.payoff(Z, -1);
          single.add(y, x);
          single.add(b[0], b[1]);
          y = 0.5 * (y + b[0]);
          x = 0.5 * (x + b[1]);
        } else {
          single.add(y, x);
        }
        mom.add(y, x);
        if (mom.n >= nextCheck) {
          nextCheck = Math.ceil(nextCheck * 1.15);
          if (mom.n >= 2) history.push(run.snapshot());
        }
      }
      return run;
    },
    snapshot() {
      const e = estimate(mom, prod.muX, controlVariate);
      const plain = estimate(mom, prod.muX, false);
      const nPaths = antithetic ? 2 * mom.n : mom.n;
      const varEqualPaths = single.syy / (single.n - 1) / nPaths;
      return {
        price: e.price, stderr: e.stderr, beta: e.beta, nPaths, plainPrice: plain.price,
        ci95: [e.price - Z95 * e.stderr, e.price + Z95 * e.stderr],
        varianceRatio: e.stderr > 0 ? varEqualPaths / (e.stderr * e.stderr) : Infinity,
      };
    },
  };
  return run;
}

/** Convenience: run nPaths paths in one go. */
export function price(spec, { nPaths = 100000, antithetic = false, controlVariate = false, seed = 1 } = {}) {
  if (!Number.isInteger(nPaths) || nPaths < 2) throw new RangeError('nPaths must be an integer >= 2');
  if (antithetic && nPaths % 2) throw new RangeError('nPaths must be even with antithetic');
  const run = createRun(spec, { antithetic, controlVariate, seed });
  run.step(antithetic ? nPaths / 2 : nPaths);
  return run.snapshot();
}
