// Barrel Lab v2: the sea of waves (sets, per-wave crests, per-crest-point onset) and the JS mirror of geom() in v2_wgsl.js.
//
// Shape family (Hb units, crest-aligned, wave runs +u): see the header of v2_wgsl.js. Its strength axis beta (0..1)
// blends the weak end, calibrated on the BEM fit (barrel_params.json: touchdown time t_td(S0), tip thickness
// lip_thick(S0), small elongated cavity, lip landing high on the face), into the strong end, an analytic overturning jet
// calibrated on the La Jolla video measurements (refs_local/la_jolla_waves/catalogue.md): tube opening W/H 1.18, lip
// 6-18 % of the face at its root (clean days small, big days thick), lip landing on the flat water ahead of the face,
// touchdown to collapse 0.5-1 s, whitewater standing to about 1.25x the face.
// beta comes from each crest point's own S0 (the local bed slope under the break, Battjes' xi mapped to S0 as in the
// atlas), so bar faces and reef edges barrel, gentle bar tops and channels spill. Offshore wind adds hold-up.
import { bedY, makeBathy, BATHY } from './param.js';
import { NCW } from './v2_wgsl.js';
export { BATHY };
export const ZL = 90, NC = NCW;
const G = 9.81;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const mix = (a, b, t) => a + (b - a) * t;
export const S0ofXi = (xi) => 0.025 * Math.pow(0.30 / 0.025, Math.log(Math.max(xi, 0.05) / 0.4) / Math.log(2.0 / 0.4));
export const betaOfS0 = (S0) => clamp((Math.log(S0) - Math.log(0.032)) / (Math.log(0.20) - Math.log(0.032)), 0, 1);

function mulberry(a) { return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function gauss(r) { return Math.sqrt(-2 * Math.log(r() + 1e-9)) * Math.cos(2 * Math.PI * r()); }
function smoothNoise(r, lmin, lmax, n = 4) {
  const c = []; for (let i = 0; i < n; i++) c.push([2 * Math.PI / (lmin * Math.pow(lmax / lmin, r())), 2 * Math.PI * r(), 0.5 + r()]);
  const norm = Math.sqrt(c.reduce((s, x) => s + x[2] * x[2] / 2, 0));
  return (z) => { let s = 0; for (const [k, p, a] of c) s += a * Math.sin(k * z + p); return s / norm; };
}

// ---------------------------------------------------------------- sets: groups of 3-8 waves, lulls between
// The set's peak is Rayleigh-distributed about Hs (scale so the set peaks average about 1.05 Hs, clamped 0.8-1.5);
// waves in a set follow a sin^0.8 envelope with 7 % scatter; lulls are 1-4 waves at 35-60 % of Hs.
export function setSequence(seed, n = 600) {
  const r = mulberry(seed * 2654435761 + 99);
  const f = [], role = [];
  while (f.length < n) {
    const lull = 1 + Math.floor(r() * 4);
    for (let i = 0; i < lull; i++) { f.push(0.35 + 0.25 * r()); role.push('lull'); }
    const k = 3 + Math.floor(r() * 6);
    const peak = clamp(0.8 * Math.sqrt(-2 * Math.log(1 - r() * 0.999)) + 0.05, 0.8, 1.5);
    const sk = 0.3 + 0.4 * r();   // where in the set the biggest wave sits
    for (let i = 0; i < k; i++) {
      const x = (i + 0.5) / k, e = Math.pow(Math.sin(Math.PI * clamp(x / (2 * sk) * (x < sk ? 1 : 0) + (x >= sk ? 0.5 + (x - sk) / (2 * (1 - sk)) : 0), 0, 1)), 0.8);
      f.push(peak * (0.62 + 0.38 * e) * (1 + 0.07 * gauss(r))); role.push(`set ${i + 1}/${k}`);
    }
  }
  return { f, role };
}

// ---------------------------------------------------------------- the sea
// o: { H (Hs of the sets, m), T, N, tide, wind (-1 onshore..+1 offshore), angle (deg), bathy, seed, nuance (0..2) }
export function makeSea(P, o) {
  const s = 1 / o.N, shoreX = o.tide / s;
  const hb0 = o.H / 0.78;
  const B = makeBathy(o.bathy, s, shoreX, hb0);
  const L0 = G * o.T * o.T / (2 * Math.PI);
  const c = 1.55 * Math.sqrt(G * o.H);
  const xs = shoreX - 3.6 * hb0 / s - 1.15 * c * o.T;
  const seq = setSequence(o.seed);
  const cache = new Map();
  const sea = { P, o, B, s, shoreX, hb0, L0, c, xs, seq, cache, focus: null };
  sea.tn = (n) => n * o.T + o.T * 0.08 * Math.sin(n * 12.9898 + o.seed);
  sea.wave = (n) => { let w = cache.get(n); if (!w) { w = makeWave(sea, n); cache.set(n, w); if (cache.size > 24) cache.delete(cache.keys().next().value); } return w; };
  // the camera section: a reference wave at Hs, no nuance; the best barrel inside |z| < 60 m
  const ref = makeWave(sea, -1, true);
  let fi = NC >> 1, best = -1;
  for (let i = 0; i < NC; i++) { if (Math.abs(ref.z[i]) > 60 || ref.xb[i] > shoreX - 4) continue; let sc = -Math.abs(ref.z[i]) * 0.002; for (let k = -10; k <= 10; k++) { const j = clamp(i + k, 0, NC - 1); sc += (ref.beta[j] * 2 + (ref.cls[j] === 0 ? 1 : 0)) / 21; } if (sc > best) { best = sc; fi = i; } }
  sea.focus = { i: fi, z: ref.z[fi], xb: ref.xb[fi], pdir: ref.pdir[fi] || 1, beta: ref.beta[fi], td: ref.td[fi], Ts: Math.sqrt(ref.H[fi] / G), H: ref.H[fi] };
  sea.ref = ref;
  return sea;
}

function makeWave(sea, n, isRef) {
  const { P, o, B, s, shoreX, L0, c } = sea;
  const r = mulberry((o.seed + 1) * 7919 + (n + 7) * 104729 + 17);
  const fn = isRef ? 1 : sea.seq.f[((n % sea.seq.f.length) + sea.seq.f.length) % sea.seq.f.length];
  const Hn = o.H * fn;
  const nu = isRef ? 0 : o.nuance;
  const nSw = 3 + Math.floor(r() * 4), sw = [];
  const Lb = o.T * Math.sqrt(G * sea.hb0);
  for (let i = 0; i < nSw; i++) { const th = (8 + 27 * r()) * Math.PI / 180; sw.push([2 * Math.PI * Math.sin(th) / Lb, 2 * Math.PI * r(), (0.05 + 0.07 * r()) / Math.sqrt(nSw / 3)]); }
  const nuH = smoothNoise(r, 14, 45), nuG = smoothNoise(r, 10, 40), nuS = smoothNoise(r, 12, 50), nuX = smoothNoise(r, 2.2, 7, 5), nuC = smoothNoise(r, 6, 25), nuT = smoothNoise(r, 8, 30);
  const ang = (o.angle || 0) * Math.PI / 180, w = o.wind;
  const z = new Float32Array(NC), H = new Float32Array(NC), xb = new Float32Array(NC), hb = new Float32Array(NC), tb = new Float64Array(NC), x0 = new Float32Array(NC);
  const beta = new Float32Array(NC), S0 = new Float32Array(NC), td = new Float32Array(NC), tc = new Float32Array(NC), lf = new Float32Array(NC), lt = new Float32Array(NC);
  const nuz = new Float32Array(NC), cls = new Uint8Array(NC), alpha = new Float32Array(NC), pdir = new Float32Array(NC);
  const tn = isRef ? 0 : sea.tn(n);
  const dz = 2 * ZL / (NC - 1);
  for (let i = 0; i < NC; i++) {
    const zi = -ZL + dz * i; z[i] = zi;
    let m = 1; if (!isRef) for (const [k, p, a] of sw) m += a * Math.cos(k * zi + p);
    m += 0.04 * nu * nuH(zi);
    if (o.bathy === 'canyon') m *= 1 + 0.38 * Math.exp(-(((zi + 4) / 13) ** 2)) - 0.55 / (1 + Math.exp((zi + 18) / 7));
    if (o.bathy === 'peak') m *= 1 + 0.12 * Math.exp(-((zi / 30) ** 2));
    H[i] = Hn * Math.max(m, 0.3);
    // onset: march shoreward until H/h passes the breaking ratio, which rises on steep beds (plungers break later)
    let x = shoreX, gm = 0.85, bt = 0;
    for (let pass = 0; pass < 3; pass++) {
      gm = (0.78 + 0.18 * bt) * (1 + 0.05 * w) * (1 + 0.03 * nu * nuG(zi));
      let xp = sea.xs, hp = -bedY(B, xp, zi); x = shoreX - 1;
      for (let xx = sea.xs + 1; xx < shoreX; xx += 1) {
        const h = -bedY(B, xx, zi);
        if (h <= 0.08 || H[i] / h >= gm) { const f = clamp((H[i] / gm - hp) / ((h - hp) || -1e-6), 0, 1); x = h <= 0.08 ? xx : xp + f; break; }
        xp = xx; hp = h;
      }
      const Ls = Math.max(3 * H[i] / gm, 8);
      const sl = Math.max((bedY(B, x, zi) - bedY(B, x - Ls, zi)) / Ls, 0.004);
      const xi = sl / Math.sqrt(H[i] / L0);
      S0[i] = S0ofXi(xi) * (1 + 0.22 * w) * (1 + 0.08 * nu * nuS(zi));
      bt = betaOfS0(S0[i]);
    }
    xb[i] = x + 0.9 * (isRef ? 0 : nu) * nuX(zi);
    hb[i] = Math.max(-bedY(B, xb[i], zi), 0.1);
    beta[i] = clamp(bt + 0.12 * w + 0.06 * nu * nuC(zi), 0, 1);
    const ln = Math.log(clamp(S0[i], P.S0min, P.S0max));
    const Ts = Math.sqrt(H[i] / G);
    td[i] = (P.sc('t_td', ln) + 0.6 * Math.max(0, Math.log(S0[i] / P.S0max))) * (1 + 0.1 * w) * (1 + 0.04 * nu * nuT(zi));
    tc[i] = (0.55 + 0.4 * (0.5 + 0.5 * nuT(zi * 1.7 + 3))) / Ts;
    lf[i] = mix(0.06, 0.18, sstep(2, 5, H[i])) * (1 + 0.15 * nu * nuC(zi * 1.3 + 5));
    lt[i] = Math.max(P.sc('lip_thick', ln), 0.02);
    nuz[i] = nu * nuC(zi * 0.7 + 11);
  }
  // a crest can't jump between breaking on the bar and breaking at the shore from one metre to the next: the break line,
  // strength and timing are smoothed over ~4 m (longer where the jump is large, as the wave energy spreads along the crest)
  const blur = (A, sg) => { const R = Math.ceil(3 * sg), B2 = new Float32Array(NC); for (let i = 0; i < NC; i++) { let s = 0, ws = 0; for (let k = -R; k <= R; k++) { const j = clamp(i + k, 0, NC - 1), wk = Math.exp(-0.5 * (k / sg) ** 2); s += wk * A[j]; ws += wk; } B2[i] = s / ws; } A.set(B2); };
  blur(xb, 7); blur(beta, 5); blur(td, 5); blur(S0, 5);
  for (let i = 0; i < NC; i++) hb[i] = Math.max(-bedY(B, xb[i], z[i]), 0.1);
  // the incoming crest: straight at the swell angle, lagging a little over shallow ground (refraction)
  for (let i = 0; i < NC; i++) {
    const lag = -bedY(B, xb[i] - 30, z[i]) + B.s * (xb[i] - 30 - shoreX);
    x0[i] = sea.xs + z[i] * Math.tan(ang) + clamp(lag * 1.2, -6, 6);
    tb[i] = tn + (xb[i] - x0[i]) / c;
  }
  // peel angle (Hutt et al. 2001): tan(alpha) = c |dt_b/dz|, over 3 m
  const hw = Math.max(1, Math.round(1.5 / dz));
  for (let i = 0; i < NC; i++) {
    const a = Math.max(0, i - hw), b = Math.min(NC - 1, i + hw);
    const gr = (tb[b] - tb[a]) / (z[b] - z[a]);
    alpha[i] = Math.atan(c * Math.abs(gr)) * 180 / Math.PI;
    pdir[i] = gr >= 0 ? 1 : -1;
    const near = xb[i] >= shoreX - 4;
    cls[i] = near ? 4 : beta[i] < 0.22 ? 2 : alpha[i] < 30 ? 1 : alpha[i] <= 70 ? 0 : 3;   // 0 barrel, 1 closeout, 2 spill, 3 shoulder, 4 shorebreak
  }
  let xmin = 1e9; for (let i = 0; i < NC; i++) xmin = Math.min(xmin, x0[i]);
  const tEnd = tn + (shoreX + 6 - xmin) / c;
  return { n, Hn, fn, role: isRef ? 'ref' : sea.seq.role[((n % sea.seq.role.length) + sea.seq.role.length) % sea.seq.role.length], z, H, xb, hb, tb, x0, beta, S0, td, tc, lf, lt, nuz, cls, alpha, pdir, tn, tEnd };
}

// crest state at sample i, wave time t (s): X, local time, amplitude (shoaling before the break, depth-limited bore after)
export function stateAt(sea, W, i, t) {
  const H = W.H[i], Ts = Math.sqrt(H / G);
  const X = W.x0[i] + sea.c * (t - W.tn);
  const tl = (t - W.tb[i]) / Ts;
  const h = -bedY(sea.B, X, W.z[i]);
  const shoal = clamp(Math.pow(W.hb[i] / Math.max(h, 0.3), 0.25), 0.3, 1);
  const boreA = clamp(0.95 * h / H + 0.08, 0, 1) * sstep(sea.shoreX + 4, sea.shoreX - 6, X);
  const after = sstep(W.td[i] + W.tc[i], W.td[i] + W.tc[i] + 4, tl);
  const amp = tl < 0 ? shoal : mix(1, Math.min(1, boreA), after);
  return { X, tl, amp: amp * sstep(sea.shoreX + 6, sea.shoreX - 2, X) * sstep(W.tn, W.tn + 0.35 * sea.o.T, t), H, Ts };
}

// JS mirror of geom() (no lip ripples)
export function secGeom(S) {
  const { tl, td, tc, be } = S;
  const tau = clamp(tl / td, 0, 1), pre = sstep(-7, 0, tl), post = clamp((tl - td) / tc, 0, 1), bore = sstep(td + tc, td + tc + 6, tl);
  const strong = sstep(0.18, 0.55, be);
  const g = { tau, pre, post, bore, strong };
  g.A = S.amp * (1 - 0.32 * bore);
  g.uc = -(0.22 * strong * sstep(0, 1, tau) + 0.12 * post * strong);
  g.wb = mix(2.4, 1.3, pre) + 1.4 * bore;
  g.wf = mix(mix(1.9, mix(0.55, 0.30, be), pre), 0.30, bore);
  g.cav = sstep(0, 0.12, tl) * sstep(0.1, 0.3, be) * (1 - sstep(0.75, 1, post));
  g.th0 = S.lf * (1 + 1.2 * post); g.thT = S.lt * (1 + 2 * post);
  const grow = sstep(0, 0.8, tau);
  const top = (0.95 * g.A - g.th0) * (1 - 0.45 * post);
  const hgt = Math.max(top - 0.03, 0.05);
  g.bu = 0.5 * hgt * mix(0.32, 1, be) * mix(0.45, 1, grow) * (1 + 0.08 * (S.nu || 0)) * Math.pow(1 - post, 0.8) + 0.004;
  g.a = g.bu * mix(1, 1.18, be);
  g.cv = top - g.bu; g.bl = Math.max(g.cv - 0.02, g.bu);
  g.cu = g.uc + 0.08 + 0.85 * g.a;
  const reach = mix(Math.PI * 0.5 + 0.9, Math.PI * 1.5 - 0.2, strong);
  g.psT = mix(Math.PI * 0.5 + 0.1, reach, Math.pow(sstep(0, 1, tau), 0.85));
  const rise = sstep(td - 0.2, td + 0.7 * tc, tl), riseS = sstep(0, 2.5, tl);
  const ui = g.cu + 0.6 * g.a;
  g.mh = g.A * (strong * 1.25 * rise + (1 - strong) * 0.42 * riseS) * (1 - 0.62 * bore);
  g.mu = mix(mix(g.uc + 0.2 * g.wf, ui - 0.2, strong * rise), g.uc + 0.15, bore);
  g.mw = g.A * mix(mix(0.45, 0.8, strong * rise), 0.55, bore);
  const ft = Math.PI - g.psT, k = mix(0.6, 1, g.cav) * sstep(0.01, 0.45, g.cav), bt = (Math.sin(ft) > 0 ? g.bu : g.bl) * k;
  g.tip = [g.cu + (g.a * k + 0.5 * g.thT) * Math.cos(ft), g.cv + (bt + 0.5 * g.thT) * Math.sin(ft)];
  g.imp = [ui, 0.04];
  return g;
}
// everything the shader and the emitters need for one wave at time t
export function waveRows(sea, W, t, out, off) {
  for (let i = 0; i < NC; i++) {
    const st = stateAt(sea, W, i, t), o = (off + i) * 12;
    out[o] = st.X; out[o + 1] = W.H[i]; out[o + 2] = st.tl; out[o + 3] = W.beta[i];
    out[o + 4] = W.td[i]; out[o + 5] = W.tc[i]; out[o + 6] = W.lf[i] + (sea.o.lipBias || 0) / W.H[i]; out[o + 7] = W.lt[i] + (sea.o.lipBias || 0) / W.H[i];
    out[o + 8] = st.amp; out[o + 9] = W.nuz[i]; out[o + 10] = W.cls[i]; out[o + 11] = W.pdir[i];
  }
}
export function sampleS(sea, W, i, t) {
  const st = stateAt(sea, W, i, t);
  return { X: st.X, H: W.H[i], tl: st.tl, be: W.beta[i], td: W.td[i], tc: W.tc[i], lf: W.lf[i], lt: W.lt[i], amp: st.amp, nu: W.nuz[i], Ts: st.Ts, z: W.z[i] };
}
// which waves are in the water at time t
export function activeWaves(sea, t) {
  const T = sea.o.T, n1 = Math.floor(t / T) + 1, out = [];
  for (let n = n1; n >= n1 - 8 && out.length < 4; n--) { if (sea.tn(n) > t) continue; const W = sea.wave(n); if (t < W.tEnd) out.push(W); }
  return out;
}
export const CLS = ['barrel', 'closeout', 'spill', 'shoulder', 'shorebreak'];
