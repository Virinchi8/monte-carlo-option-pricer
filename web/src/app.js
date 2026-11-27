import { createRun } from './mc.js';
import { bsPrice, barrierPrice, geometricAsianPrice } from './analytic.js';

const $ = (id) => document.getElementById(id);
const tip = $('tip');
let token = 0; // bumped to cancel a running simulation

// ---------------------------------------------------------------- reading and validating the form
function readSpec() {
  const num = (id) => (($(id).value ?? '').trim() === '' ? NaN : Number($(id).value));
  const type = $('type').value;
  const spec = {
    type, kind: $('kind').value, S: num('S'), K: num('K'), T: num('T'),
    sigma: num('sigma') / 100, r: num('r') / 100, q: num('q') / 100, steps: type === 'european' ? 1 : num('steps'),
  };
  if (type === 'barrier') Object.assign(spec, { direction: $('direction').value, knock: $('knock').value, H: num('H'), monitoring: $('monitoring').value });
  const bad = (m) => { $('msg').textContent = m; return null; };
  if (![spec.S, spec.K, spec.T, spec.sigma, spec.r, spec.q].every(Number.isFinite)) return bad('Enter a number in every field.');
  if (!(spec.S > 0 && spec.K > 0)) return bad('Spot and strike must be positive.');
  if (!(spec.T > 0)) return bad('Expiry must be positive.');
  if (!(spec.sigma > 0)) return bad('Volatility must be positive.');
  if (type !== 'european' && !(Number.isInteger(spec.steps) && spec.steps >= 1 && spec.steps <= 1000)) return bad('Dates must be a whole number from 1 to 1000.');
  if (type === 'barrier') {
    if (!(spec.H > 0)) return bad('Barrier must be positive.');
    if (spec.direction === 'down' && spec.S <= spec.H) return bad('A down barrier must be below the spot.');
    if (spec.direction === 'up' && spec.S >= spec.H) return bad('An up barrier must be above the spot.');
  }
  $('msg').textContent = '';
  return spec;
}

function benchmark(spec) {
  if (spec.type === 'european') return { value: bsPrice(spec.kind, spec.S, spec.K, spec.T, spec.r, spec.sigma, spec.q), label: 'Black-Scholes price', exact: true };
  if (spec.type === 'barrier') {
    const v = barrierPrice(spec.kind, spec.direction, spec.knock, spec.S, spec.K, spec.H, spec.T, spec.r, spec.sigma, spec.q);
    return { value: v, label: 'Continuous-monitoring closed form', exact: spec.monitoring === 'bridge', note: spec.monitoring !== 'bridge', monitoring: spec.monitoring };
  }
  const g = geometricAsianPrice(spec.kind, spec.S, spec.K, spec.T, spec.r, spec.sigma, spec.q, spec.steps);
  return { value: g, label: spec.kind === 'call' ? 'Geometric-average price (lower bound)' : 'Geometric-average price (upper bound)', bound: true };
}

const fmt = (x, d = 5) => (Number.isFinite(x) ? x.toFixed(d) : '–');
const sci = (x) => (Number.isFinite(x) ? (x >= 0.001 ? x.toPrecision(2) : x.toExponential(1)) : '–');
const nfmt = (n) => Math.round(n).toLocaleString('en-US');

// ---------------------------------------------------------------- async simulation in time-sliced chunks
function simulate(spec, opts, nPaths, onTick) {
  const my = token;
  return new Promise((resolve) => {
    const run = createRun(spec, opts);
    const total = opts.antithetic ? nPaths / 2 : nPaths;
    const t0 = performance.now();
    let chunk = 200;
    const loop = () => {
      if (my !== token) return resolve({ run, cancelled: true, ms: performance.now() - t0 });
      const s = performance.now();
      run.step(Math.min(chunk, total - run.samples));
      const dt = performance.now() - s;
      chunk = Math.min(200000, Math.max(50, Math.round(chunk * (25 / Math.max(dt, 0.5)))));
      onTick(run, total);
      if (run.samples >= total) return resolve({ run, cancelled: false, ms: performance.now() - t0 });
      setTimeout(loop, 0);
    };
    loop();
  });
}

// ---------------------------------------------------------------- results panel
function showResult(run, spec, bench, ms) {
  if (run.samples < 2) return;
  const s = run.snapshot();
  $('o-price').textContent = fmt(s.price);
  $('o-se').textContent = `± ${sci(s.stderr)} standard error`;
  $('o-ci').textContent = `${fmt(s.ci95[0], 4)} to ${fmt(s.ci95[1], 4)}`;
  $('o-bench-l').textContent = bench.label;
  $('o-bench').textContent = fmt(bench.value);
  if (bench.exact) {
    const z = (s.price - bench.value) / s.stderr;
    $('o-z').textContent = `error ${s.price - bench.value >= 0 ? '+' : ''}${sci(Math.abs(s.price - bench.value))} (${z.toFixed(2)} standard errors)`;
  } else if (bench.note) {
    $('o-z').textContent = bench.monitoring === 'bgk'
      ? `BGK approximates this; difference ${sci(Math.abs(s.price - bench.value))} (${((s.price - bench.value) / s.stderr).toFixed(1)} standard errors)`
      : `naive discrete monitoring is biased by design: off by ${sci(Math.abs(s.price - bench.value))} (${((s.price - bench.value) / s.stderr).toFixed(0)} standard errors)`;
  } else {
    $('o-z').textContent = 'no closed form for the arithmetic average; the geometric average bounds it';
  }
  $('o-n').textContent = nfmt(s.nPaths);
  $('o-vr').textContent = `${s.varianceRatio >= 100 ? Math.round(s.varianceRatio).toLocaleString('en-US') : s.varianceRatio.toFixed(2)}×`;
  $('o-beta').textContent = s.beta === null ? 'not used' : s.beta.toFixed(4);
  $('o-plain').textContent = `${fmt(s.plainPrice)} (before the control variate)`;
  if (ms !== undefined) $('o-time').textContent = ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(2)} s`;
}

function explain(spec) {
  const cv = { european: 'the discounted terminal price (its mean is known exactly)', asian: 'the geometric-average Asian option (its price is known in closed form and it is almost perfectly correlated with the arithmetic one)', barrier: 'the vanilla option with the same strike (its price is Black-Scholes)' }[spec.type];
  const mon = spec.type === 'barrier'
    ? { bridge: ' Barrier crossings between dates are accounted for exactly with Brownian-bridge weights, so the estimator is unbiased for a continuously monitored barrier at any number of dates.',
        bgk: ' The barrier is shifted towards the spot by exp(0.5826 σ√Δt) to correct most of the discrete-monitoring bias.',
        discrete: ' Crossings between dates are missed, so a knock-out is overpriced and a knock-in underpriced; the bias shrinks only like 1/√(dates).' }[spec.monitoring]
    : '';
  $('how').textContent = `Control variate: ${cv}. Antithetic variates pair each path with its mirror image.${mon}`;
}

// ---------------------------------------------------------------- chart
function drawChart(host, run, spec, bench, total, nTotalPaths) {
  const hist = run.history.slice();
  if (run.samples >= 2) hist.push(run.snapshot());
  if (hist.length < 2) { host.innerHTML = ''; return; }
  const W = Math.max(320, host.clientWidth || 700);
  const H = W < 520 ? 280 : 340;
  const M = { l: 62, r: 18, t: 12, b: 44 };
  const pw = W - M.l - M.r, ph = H - M.t - M.b;
  const x0 = Math.log10(Math.max(100, hist[0].nPaths)), x1 = Math.log10(Math.max(nTotalPaths, 1000));
  const sx = (n) => M.l + ((Math.log10(n) - x0) / (x1 - x0)) * pw;
  const view = hist.filter((h) => h.nPaths >= 400);
  const pts = view.length >= 3 ? view : hist;
  let lo = Math.min(...pts.map((h) => h.ci95[0])), hi = Math.max(...pts.map((h) => h.ci95[1]));
  if (!bench.note) { lo = Math.min(lo, bench.value); hi = Math.max(hi, bench.value); }
  const pad = (hi - lo) * 0.08 || 0.1;
  lo -= pad; hi += pad;
  const sy = (y) => M.t + (1 - (y - lo) / (hi - lo)) * ph;
  const ticks = (a, b, n) => {
    const raw = (b - a) / n, mag = 10 ** Math.floor(Math.log10(raw)), nm = raw / mag;
    const step = (nm < 1.5 ? 1 : nm < 3.5 ? 2 : nm < 7.5 ? 5 : 10) * mag, out = [];
    for (let t = Math.ceil(a / step - 1e-9) * step; t <= b + step * 1e-9; t += step) out.push(t);
    return { out, dec: Math.max(0, -Math.floor(Math.log10(step) + 1e-9)) };
  };
  const yt = ticks(lo, hi, 5);
  let svg = `<svg class="plot" viewBox="0 0 ${W} ${H}" role="img" aria-label="Running Monte Carlo estimate against number of paths"><defs><clipPath id="clip"><rect x="${M.l}" y="${M.t}" width="${pw}" height="${ph}"/></clipPath></defs>`;
  for (const t of yt.out) svg += `<line class="grid-l" x1="${M.l}" x2="${W - M.r}" y1="${sy(t)}" y2="${sy(t)}"/><text class="axis-t" x="${M.l - 8}" y="${sy(t) + 4}" text-anchor="end">${t.toFixed(yt.dec)}</text>`;
  for (let e = Math.ceil(x0); e <= x1 + 1e-9; e++) svg += `<line class="grid-l" x1="${sx(10 ** e)}" x2="${sx(10 ** e)}" y1="${M.t}" y2="${M.t + ph}"/><text class="axis-t" x="${sx(10 ** e)}" y="${H - M.b + 18}" text-anchor="middle">${(10 ** e).toLocaleString('en-US')}</text>`;
  svg += `<line class="axis-l" x1="${M.l}" x2="${W - M.r}" y1="${M.t + ph}" y2="${M.t + ph}"/>`;
  svg += `<text class="axis-t" x="${M.l + pw / 2}" y="${H - 6}" text-anchor="middle">paths simulated (log scale)</text>`;
  svg += `<text class="axis-t" transform="translate(14 ${M.t + ph / 2}) rotate(-90)" text-anchor="middle">price</text>`;
  const upper = hist.map((h) => `${sx(h.nPaths).toFixed(1)},${sy(h.ci95[1]).toFixed(1)}`);
  const lower = hist.map((h) => `${sx(h.nPaths).toFixed(1)},${sy(h.ci95[0]).toFixed(1)}`).reverse();
  svg += `<g clip-path="url(#clip)"><polygon points="${upper.concat(lower).join(' ')}" style="fill:var(--s1);opacity:.2"/>`;
  svg += `<polyline points="${hist.map((h) => `${sx(h.nPaths).toFixed(1)},${sy(h.price).toFixed(1)}`).join(' ')}" fill="none" style="stroke:var(--s1);stroke-width:2;stroke-linejoin:round"/>`;
  if (!bench.note && !bench.bound) svg += `<line x1="${M.l}" x2="${W - M.r}" y1="${sy(bench.value)}" y2="${sy(bench.value)}" style="stroke:var(--s2);stroke-width:2;stroke-dasharray:6 4"/>`;
  svg += `</g>`;
  if (!bench.note && !bench.bound) svg += `<text x="${M.l + 6}" y="${sy(bench.value) - 7}" text-anchor="start" style="font-size:12px;fill:var(--text)">exact</text>`;
  const last = hist[hist.length - 1];
  svg += `<text x="${Math.min(W - M.r - 4, sx(last.nPaths))}" y="${Math.max(M.t + 12, sy(last.ci95[1]) - 6)}" text-anchor="end" style="font-size:12px;fill:var(--text)">estimate</text>`;
  svg += `<g id="hov" style="display:none"><line id="hov-l" y1="${M.t}" y2="${M.t + ph}" style="stroke:var(--text-2);stroke-width:1"/><circle id="hov-c" r="4.5" style="fill:var(--s1);stroke:var(--surface);stroke-width:2"/></g>`;
  svg += `<rect id="hit" x="${M.l}" y="${M.t}" width="${pw}" height="${ph}" fill="transparent"/></svg>`;
  const legend = `<div class="legend"><span><svg viewBox="0 0 28 10" aria-hidden="true"><line x1="0" y1="5" x2="28" y2="5" style="stroke:var(--s1);stroke-width:2"/></svg>Estimate</span><span><i class="patch"></i>95% confidence interval</span>${!bench.note && !bench.bound ? '<span><svg viewBox="0 0 28 10" aria-hidden="true"><line x1="0" y1="5" x2="28" y2="5" style="stroke:var(--s2);stroke-width:2;stroke-dasharray:6 4"/></svg>Exact value</span>' : ''}</div>`;
  host.innerHTML = legend + svg;
  const el = host.querySelector('svg.plot'), hov = el.querySelector('#hov'), hl = el.querySelector('#hov-l'), hc = el.querySelector('#hov-c'), hit = el.querySelector('#hit');
  const move = (ev) => {
    const b = el.getBoundingClientRect();
    const px = ((ev.clientX - b.left) / b.width) * W;
    let best = hist[0];
    for (const h of hist) if (Math.abs(sx(h.nPaths) - px) < Math.abs(sx(best.nPaths) - px)) best = h;
    hov.style.display = '';
    hl.setAttribute('x1', sx(best.nPaths)); hl.setAttribute('x2', sx(best.nPaths));
    hc.setAttribute('cx', sx(best.nPaths)); hc.setAttribute('cy', Math.min(M.t + ph, Math.max(M.t, sy(best.price))));
    tip.hidden = false;
    tip.innerHTML = `<b>${nfmt(best.nPaths)} paths</b><div>estimate ${fmt(best.price)}</div><div>95% CI ${fmt(best.ci95[0], 4)} to ${fmt(best.ci95[1], 4)}</div>${bench.exact ? `<div>exact ${fmt(bench.value)}</div>` : ''}`;
    tip.style.left = `${Math.min(window.innerWidth - tip.offsetWidth - 8, ev.clientX + 14)}px`;
    tip.style.top = `${Math.max(8, ev.clientY - 20 - tip.offsetHeight)}px`;
  };
  hit.addEventListener('pointermove', move);
  hit.addEventListener('pointerdown', move);
  hit.addEventListener('pointerleave', () => { hov.style.display = 'none'; tip.hidden = true; });

  const picks = hist.filter((_, i) => i % Math.max(1, Math.floor(hist.length / 10)) === 0 || i === hist.length - 1);
  $('table').innerHTML = `<table class="tbl"><thead><tr><th scope="col">Paths</th><th scope="col" class="num">Estimate</th><th scope="col" class="num">Std error</th><th scope="col" class="num">95% CI</th></tr></thead><tbody>${picks.map((h) => `<tr><td>${nfmt(h.nPaths)}</td><td class="num">${fmt(h.price)}</td><td class="num">${sci(h.stderr)}</td><td class="num">${fmt(h.ci95[0], 4)} to ${fmt(h.ci95[1], 4)}</td></tr>`).join('')}</tbody></table>`;
}

// ---------------------------------------------------------------- actions
function readSim() {
  const anti = $('anti').checked;
  let n = Number($('paths').value);
  if (anti && n % 2) n += 1;
  const seed = Math.max(0, Math.floor(Number($('seed').value) || 0));
  return { nPaths: n, opts: { antithetic: anti, controlVariate: $('cv').checked, seed } };
}

function setBusy(busy) {
  $('run').disabled = busy;
  $('compare').disabled = busy;
  $('stop').disabled = !busy;
}

async function onRun() {
  const spec = readSpec();
  if (!spec) return;
  token += 1;
  const { nPaths, opts } = readSim();
  const bench = benchmark(spec);
  explain(spec);
  setBusy(true);
  $('cmp-panel').classList.add('hidden');
  let lastDraw = 0;
  const host = $('chart');
  const res = await simulate(spec, opts, nPaths, (run, total) => {
    $('bar').style.width = `${(100 * run.samples) / total}%`;
    const now = performance.now();
    if (now - lastDraw > 120 || run.samples >= total) {
      lastDraw = now;
      showResult(run, spec, bench);
      drawChart(host, run, spec, bench, total, nPaths);
    }
  });
  showResult(res.run, spec, bench, res.ms);
  drawChart(host, res.run, spec, bench, 0, nPaths);
  if (!res.cancelled) $('bar').style.width = '100%';
  setBusy(false);
}

async function onCompare() {
  const spec = readSpec();
  if (!spec) return;
  token += 1;
  const { nPaths, opts } = readSim();
  const bench = benchmark(spec);
  explain(spec);
  setBusy(true);
  $('cmp-panel').classList.remove('hidden');
  $('cmp-body').innerHTML = '';
  const rows = [];
  for (const [label, anti, cv] of [['Plain', false, false], ['Antithetic', true, false], ['Control variate', false, true], ['Antithetic + control variate', true, true]]) {
    const n = anti && nPaths % 2 ? nPaths + 1 : nPaths;
    const res = await simulate(spec, { ...opts, antithetic: anti, controlVariate: cv }, n, (run, total) => { $('bar').style.width = `${(100 * run.samples) / total}%`; });
    if (res.cancelled) break;
    const s = res.run.snapshot();
    rows.push({ label, s, ms: res.ms });
    $('cmp-body').innerHTML = rows.map((r) => `<tr><th scope="row">${r.label}</th><td class="num">${fmt(r.s.price)}</td><td class="num">${sci(r.s.stderr)}</td><td class="num">${r.s.varianceRatio >= 100 ? Math.round(r.s.varianceRatio).toLocaleString('en-US') : r.s.varianceRatio.toFixed(2)}×</td><td class="num">${r.ms < 1000 ? Math.round(r.ms) + ' ms' : (r.ms / 1000).toFixed(2) + ' s'}</td></tr>`).join('');
  }
  $('cmp-note').textContent = `${bench.label}: ${fmt(bench.value)}. Variance reduction is measured against a plain estimator with the same number of paths; time is wall-clock in your browser.`;
  setBusy(false);
}

function syncVisibility() {
  const t = $('type').value;
  $('barrier-box').classList.toggle('hidden', t !== 'barrier');
  $('f-steps').classList.toggle('hidden', t === 'european');
  if (t === 'asian' && Number($('steps').value) > 365) $('steps').value = 12;
  const kind = $('kind').value, dir = $('direction').value;
  if (t === 'barrier') {
    // keep a sensible default barrier when the side changes
    const S = Number($('S').value) || 100;
    const h = Number($('H').value);
    if (dir === 'down' && h >= S) $('H').value = Math.round(S * 0.9);
    if (dir === 'up' && h <= S) $('H').value = Math.round(S * 1.1);
  }
  void kind;
}

function init() {
  $('type').addEventListener('change', () => { syncVisibility(); onRun(); });
  $('direction').addEventListener('change', () => { syncVisibility(); onRun(); });
  for (const id of ['kind', 'knock', 'monitoring']) $(id).addEventListener('change', onRun);
  $('run').addEventListener('click', onRun);
  $('stop').addEventListener('click', () => { token += 1; });
  $('compare').addEventListener('click', onCompare);
  $('theme').addEventListener('click', () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
  });
  for (const id of ['S', 'K', 'T', 'sigma', 'r', 'q', 'steps', 'H', 'seed']) {
    $(id).addEventListener('keydown', (e) => { if (e.key === 'Enter') onRun(); });
  }
  syncVisibility();
  onRun();
}

init();
