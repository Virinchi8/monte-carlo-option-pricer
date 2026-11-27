// Closed-form prices: Black-Scholes, geometric-average Asian, continuously monitored single barrier.
// A JavaScript port of python/mcopt/analytic.py (same formulas, same conventions).
// Prices are for European exercise with continuous dividend yield q; all rates and vols are decimals.

const INV_SQRT_2PI = 0.3989422804014326779;

// exp(-z^2/2) with z^2 split exactly (zh has few mantissa bits so zh^2 is exact); avoids losing relative accuracy in the tails.
function expHalfNegSq(z) {
  if (Math.abs(z) > 40) return 0;
  const zh = Math.round(z * 16) / 16;
  return Math.exp(-0.5 * zh * zh) * Math.exp(-0.5 * (z - zh) * (z + zh));
}

export function normPdf(z) {
  return INV_SQRT_2PI * expHalfNegSq(z);
}

// N(-z) for z >= 0: positive-term series for small z, Gaussian continued fraction otherwise (~4e-16 relative error).
function upperTail(z) {
  if (z < 1.2) {
    let term = z;
    let sum = z;
    for (let n = 1; n < 400; n++) {
      term *= (z * z) / (2 * n + 1);
      sum += term;
      if (term < sum * 1e-17) break;
    }
    return 0.5 - normPdf(z) * sum;
  }
  const terms = z >= 5 ? 30 : z >= 3 ? 80 : 300;
  let t = z;
  for (let k = terms; k >= 1; k--) t = z + k / t;
  return normPdf(z) / t;
}

export function normCdf(z) {
  if (Number.isNaN(z)) return NaN;
  return z >= 0 ? 1 - upperTail(z) : upperTail(-z);
}

export function phiOf(kind) {
  if (kind === 'call') return 1;
  if (kind === 'put') return -1;
  throw new RangeError("kind must be 'call' or 'put'");
}

function check(S, K, T, sigma) {
  if (![S, K, T, sigma].every(Number.isFinite)) throw new RangeError('inputs must be finite numbers');
  if (!(S > 0 && K > 0)) throw new RangeError('S and K must be positive');
  if (!(T > 0 && sigma > 0)) throw new RangeError('T and sigma must be positive');
}

export function bsPrice(kind, S, K, T, r, sigma, q = 0) {
  const phi = phiOf(kind);
  check(S, K, T, sigma);
  const v = sigma * Math.sqrt(T);
  const d1 = (Math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / v;
  const d2 = d1 - v;
  return phi * (S * Math.exp(-q * T) * normCdf(phi * d1) - K * Math.exp(-r * T) * normCdf(phi * d2));
}

export function geometricAsianMoments(S, T, r, sigma, q, m) {
  if (!(m >= 1)) throw new RangeError('m must be at least 1');
  const mu = Math.log(S) + (r - q - 0.5 * sigma * sigma) * T * (m + 1) / (2 * m);
  const variance = (sigma * sigma * T * (m + 1) * (2 * m + 1)) / (6 * m * m);
  return { mu, sd: Math.sqrt(variance) };
}

export function geometricAsianPrice(kind, S, K, T, r, sigma, q, m) {
  const phi = phiOf(kind);
  check(S, K, T, sigma);
  const { mu, sd } = geometricAsianMoments(S, T, r, sigma, q, m);
  const d1 = (mu - Math.log(K) + sd * sd) / sd;
  const d2 = d1 - sd;
  return Math.exp(-r * T) * phi * (Math.exp(mu + 0.5 * sd * sd) * normCdf(phi * d1) - K * normCdf(phi * d2));
}

/** Continuously monitored single-barrier option, zero rebate (Reiner and Rubinstein). direction 'down'|'up', knock 'in'|'out'. */
export function barrierPrice(kind, direction, knock, S, K, H, T, r, sigma, q = 0) {
  const phi = phiOf(kind);
  if (!['down', 'up'].includes(direction) || !['in', 'out'].includes(knock)) throw new RangeError("direction must be 'down'/'up' and knock 'in'/'out'");
  check(S, K, T, sigma);
  if (!(H > 0)) throw new RangeError('H must be positive');
  const eta = direction === 'down' ? 1 : -1;
  if ((direction === 'down' && S <= H) || (direction === 'up' && S >= H)) return knock === 'out' ? 0 : bsPrice(kind, S, K, T, r, sigma, q);

  const b = r - q;
  const v = sigma * Math.sqrt(T);
  const mu = (b - 0.5 * sigma * sigma) / (sigma * sigma);
  const es = Math.exp((b - r) * T);
  const ek = Math.exp(-r * T);
  const x1 = Math.log(S / K) / v + (1 + mu) * v;
  const x2 = Math.log(S / H) / v + (1 + mu) * v;
  const y1 = Math.log((H * H) / (S * K)) / v + (1 + mu) * v;
  const y2 = Math.log(H / S) / v + (1 + mu) * v;
  const hs1 = (H / S) ** (2 * (mu + 1));
  const hs0 = (H / S) ** (2 * mu);
  const A = phi * S * es * normCdf(phi * x1) - phi * K * ek * normCdf(phi * x1 - phi * v);
  const B = phi * S * es * normCdf(phi * x2) - phi * K * ek * normCdf(phi * x2 - phi * v);
  const C = phi * S * es * hs1 * normCdf(eta * y1) - phi * K * ek * hs0 * normCdf(eta * y1 - eta * v);
  const D = phi * S * es * hs1 * normCdf(eta * y2) - phi * K * ek * hs0 * normCdf(eta * y2 - eta * v);
  const above = K > H;
  const key = `${kind}/${direction}/${knock}`;
  switch (key) {
    case 'call/down/in': return above ? C : A - B + D;
    case 'call/up/in': return above ? A : B - C + D;
    case 'put/down/in': return above ? B - C + D : A;
    case 'put/up/in': return above ? A - B + D : C;
    case 'call/down/out': return above ? A - C : B - D;
    case 'call/up/out': return above ? 0 : A - B + C - D;
    case 'put/down/out': return above ? A - B + C - D : 0;
    case 'put/up/out': return above ? B - D : A - C;
    default: throw new RangeError('unreachable');
  }
}
