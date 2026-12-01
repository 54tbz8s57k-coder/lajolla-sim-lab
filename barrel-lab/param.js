// Barrel Lab, parametric path: the fitted barrel model (walk/tools/bake_breaker/param/fit_params.py -> barrel_params.json)
// and the crest model that gives every point along the crest its own wave.
//   section:  P(sigma; tau, S0) = mean(sigma) + sum_k a_k(tau, S0) mode_k(sigma),  a_k = sum_d C[d][k](S0) T_d(tau)
//             C(S0) cubic Hermite in ln S0 over the 6 baked profiles; T_d Chebyshev. Lengths in Hb, time in sqrt(Hb/g).
//   crest:    each crest point z has its own bed (slope and depth under it), its own height (wave group, crossing swells,
//             focusing), its own onset (H/h passes the bake's breaking ratio, raised by offshore wind) and so its own S0,
//             breaking time and peel angle. Barrel, closeout, spill and shoulder come out of that, not from a script.
export const NPT = 128;            // points per section curve
export const ZL = 90;              // crest half-length simulated (m)
export const NC = 512;             // crest state samples
export const MAXF = 6;             // bathymetry features
const G = 9.81;

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

export async function loadParams(url) {
  const J = await (await fetch(url)).json();
  const blk = (b) => ({
    K: b.K, D: b.D,
    mean: Float32Array.from(b.mean.flat()), modes: Float32Array.from(b.modes.flat(2)), variance: b.variance,
    vals: b.coef.values.map((n) => Float32Array.from(n.flat())), slopes: b.coef.slopes.map((n) => Float32Array.from(n.flat())),
  });
  return {
    J, nodes: J.s0_nodes_ln, S0min: J.s0_nodes[0], S0max: J.s0_nodes[J.s0_nodes.length - 1],
    main: blk(J.main), post: blk(J.post), seg: J.curve.segments,
    sc: (name, lnS0) => hermS(J.s0_nodes_ln, J[name].values, J[name].slopes, lnS0),
  };
}
function hermIdx(nodes, u) {
  u = clamp(u, nodes[0], nodes[nodes.length - 1]);
  let i = 0; while (i < nodes.length - 2 && u >= nodes[i + 1]) i++;
  const h = nodes[i + 1] - nodes[i], t = (u - nodes[i]) / h;
  return { i, h, t, w: [2 * t ** 3 - 3 * t * t + 1, (t ** 3 - 2 * t * t + t) * h, -2 * t ** 3 + 3 * t * t, (t ** 3 - t * t) * h] };
}
function hermS(nodes, V, M, u) { const { i, w } = hermIdx(nodes, u); return w[0] * V[i] + w[1] * M[i] + w[2] * V[i + 1] + w[3] * M[i + 1]; }
// C(S0) for a block: (D+1)*K
export function coefAt(b, nodes, lnS0) {
  const { i, w } = hermIdx(nodes, lnS0), n = (b.D + 1) * b.K, C = new Float32Array(n);
  const a = b.vals[i], ma = b.slopes[i], c = b.vals[i + 1], mc = b.slopes[i + 1];
  for (let j = 0; j < n; j++) C[j] = w[0] * a[j] + w[1] * ma[j] + w[2] * c[j] + w[3] * mc[j];
  return C;
}
// a_k(tau) from C
export function weightsAt(b, C, tau, out) {
  const D = b.D, K = b.K; tau = clamp(tau, -1, 1);
  out = out || new Float32Array(K); out.fill(0);
  let t0 = 1, t1 = tau;
  for (let d = 0; d <= D; d++) {
    const T = d === 0 ? 1 : d === 1 ? tau : 2 * tau * t1 - t0;
    if (d >= 2) { t0 = t1; t1 = T; }
    for (let k = 0; k < K; k++) out[k] += C[d * K + k] * T;
  }
  return out;
}
export function curveFrom(b, a, out) {
  out = out || new Float32Array(NPT * 2);
  const n = NPT * 2;
  for (let j = 0; j < n; j++) { let s = b.mean[j]; for (let k = 0; k < b.K; k++) s += a[k] * b.modes[k * n + j]; out[j] = s; }
  return out;
}

// The phase recipe of barrel_params.json, per section: main block weights, post block weights, blend, amplitude
export function phase(P, S0, tl, spill, Cm, Cp) {
  const ln = Math.log(clamp(S0, P.S0min, P.S0max));
  const td = P.sc('t_td', ln), p0 = P.sc('post_t0', ln), p1 = P.sc('post_t1', ln);
  let tau, tp = -1, blend = 0, amp = 1;
  if (tl <= 0) { tau = Math.max(tl / 4, -1); amp = 1 - 0.45 * sstep(0, 10, -4 - tl); }
  else if (tl <= td) tau = tl / td;
  else { tau = 1; tp = clamp(2 * (tl - p0) / (p1 - p0) - 1, -1, 1); blend = sstep(td, p0, tl); }
  if (tl > p1) amp = Math.max(0.35, Math.exp(-(tl - p1) / 25));
  // a spilling section never throws: the lip stops at the vertical stage and the top goes to the broken (post) outline
  if (spill > 0 && tl > 0) {
    tau = Math.min(tau, 1 - 0.78 * spill);
    blend = Math.max(blend, spill * sstep(0.25 * td, 0.9 * td, tl));
    tp = Math.max(tp, -1);
  }
  const a = weightsAt(P.main, Cm, tau), b = weightsAt(P.post, Cp, tp);
  return { a, b, blend, amp, tau, td, p0, p1 };
}

// ---------------------------------------------------------------- random numbers (seeded, reproducible per wave)
function mulberry(a) { return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function gauss(r) { return Math.sqrt(-2 * Math.log(r() + 1e-9)) * Math.cos(2 * Math.PI * r()); }
// a smooth random function along the crest: a few sines with random phases, unit RMS
function smoothNoise(r, lmin, lmax, n = 4) {
  const c = []; for (let i = 0; i < n; i++) c.push([2 * Math.PI / (lmin * Math.pow(lmax / lmin, r())), 2 * Math.PI * r(), 0.5 + r()]);
  const norm = Math.sqrt(c.reduce((s, x) => s + x[2] * x[2] / 2, 0));
  return (z) => { let s = 0; for (const [k, p, a] of c) s += a * Math.sin(k * z + p); return s / norm; };
}

// ---------------------------------------------------------------- bathymetry
// bed height y (m, 0 = still water at the current tide) = plane beach + features. The WGSL copy is bedY() in param_wgsl.js.
// feature: f0 = (type, xc, zc, d), f1 = (sx, sz, k, 0)
//   type 0: a bar crest along x = xc + k (z - zc), filled up to crest depth d, Gaussian width sx, window exp(-((z-zc)/sz)^4)
//   type 1: a shoal (reef or peak) at (xc, zc) up to crest depth d, Gaussian sx by sz
//   type 2: a canyon: depth +d on the z < zc side, edge width sz, its head at x = xc (fading over 40 m shoreward)
export function bedY(B, x, z) {
  let y = B.s * (x - B.shoreX);
  for (let i = 0; i < B.n; i++) {
    const [t, xc, zc, d] = B.f[i * 2], [sx, sz, k] = B.f[i * 2 + 1];
    if (t === 0) {
      const xz = xc + k * (z - zc), lift = Math.max(B.s * (B.shoreX - xz) - d, 0);
      y += lift * Math.exp(-(((x - xz) / sx) ** 2)) * Math.exp(-(((z - zc) / sz) ** 4));
    } else if (t === 1) {
      const lift = Math.max(B.s * (B.shoreX - xc) - d, 0);
      y += lift * Math.exp(-(((x - xc) / sx) ** 2) - ((z - zc) / sz) ** 2);
    } else if (t === 2) {
      y -= d / (1 + Math.exp((z - zc) / sz)) * (1 - sstep(xc, xc + 40, x));
    }
  }
  return y;
}
export const BATHY = { bar: 'Sand bar: oblique horn, straight bar, rip channel, wide bar', channel: 'Straight bar cut by a rip channel', peak: 'Peak: a shoal (A-frame)', canyon: 'Canyon edge', flat: 'Plane beach only' };
export function makeBathy(kind, s, shoreX, hb0) {
  const xd = (dep) => shoreX - dep / s;          // x where the plane beach has depth dep
  const f = [];
  const xb = xd(1.7 * hb0);
  if (kind === 'bar') {
    // an oblique horn of the bar (45 deg to the crest: a peeling barrel), a straight bar (closes out), a rip channel, a wide low bar (mush)
    f.push([[0, xb - 6, -42, 0.55 * hb0], [11, 30, 0.9, 0]]);
    f.push([[0, xb + 21, 4, 0.6 * hb0], [10, 15, 0.0, 0]]);
    f.push([[0, xb + 8, 64, 1.0 * hb0], [34, 20, 0.0, 0]]);
  } else if (kind === 'channel') {
    f.push([[0, xb, -45, 0.6 * hb0], [11, 34, 0.0, 0]]);
    f.push([[0, xb, 45, 0.6 * hb0], [11, 34, 0.0, 0]]);
  } else if (kind === 'peak') {
    f.push([[1, xb, 0, 0.55 * hb0], [22, 26, 0, 0]]);
  } else if (kind === 'canyon') {
    f.push([[2, xd(0.9 * hb0), -18, 14], [0, 7, 0, 0]]);
    f.push([[1, xb + 6, 6, 0.6 * hb0], [18, 22, 0, 0]]);
  }
  const fl = []; f.forEach(([a, b]) => { fl.push(a, b); });
  return { kind, s, shoreX, n: f.length, f: fl };
}

// ---------------------------------------------------------------- one wave along the crest
// o: { H, T, N, tide, wind (-1 onshore .. +1 offshore), angle (deg), seed, wave (index in the set), bathy, nuance (0..2),
//      stutter (0..2) }, meta: the atlas profiles' c_b and Hb/hb (for the breaking ratio)
export function makeWave(P, meta, o) {
  const s = 1 / o.N, shoreX = o.tide / s;
  const L0 = G * o.T * o.T / (2 * Math.PI);
  const prof = meta.profiles.map((p) => [Math.log(p.S0), p.c_b, p.validation.Hb_hb]).sort((a, b) => a[0] - b[0]);
  const lerpP = (ln, c) => { if (ln <= prof[0][0]) return prof[0][c]; for (let i = 0; i < prof.length - 1; i++) if (ln <= prof[i + 1][0]) { const t = (ln - prof[i][0]) / (prof[i + 1][0] - prof[i][0]); return prof[i][c] * (1 - t) + prof[i + 1][c] * t; } return prof[prof.length - 1][c]; };
  const r = mulberry(o.seed * 7919 + o.wave * 104729 + 17);
  // the set: 7 waves, the 3rd-5th biggest; each wave +-7 %
  const gph = ((o.wave % 7) + 7) % 7;
  const grp = 0.78 + 0.22 * Math.sin(Math.PI * (gph + 0.5) / 7) ** 2 + 0.07 * gauss(r);
  const Hw = o.H * clamp(grp, 0.6, 1.15);
  const hb0 = o.H / 0.78;
  const B = makeBathy(o.bathy, s, shoreX, hb0);
  // crossing swells (3-6 directions) modulate the height along the crest; a seeded field for each of: height, onset ratio,
  // S0, the shape's mode weights, the peel stutter
  const nSw = 3 + Math.floor(r() * 4), sw = [];
  const Lb = o.T * Math.sqrt(G * hb0);
  for (let i = 0; i < nSw; i++) { const th = (8 + 27 * r()) * Math.PI / 180; sw.push([2 * Math.PI * Math.sin(th) / Lb, 2 * Math.PI * r(), (0.05 + 0.07 * r()) / Math.sqrt(nSw / 3)]); }
  const nuH = smoothNoise(r, 14, 45), nuG = smoothNoise(r, 10, 40), nuS = smoothNoise(r, 12, 50), nuX = smoothNoise(r, 2.2, 7, 5);
  const nuM = []; for (let k = 0; k < P.main.K; k++) nuM.push(smoothNoise(r, 7, 30));
  const nuMw = P.main.variance.map((v, k) => (k === 0 ? 0.035 : 0.09) * Math.sqrt(v));
  const ang = (o.angle || 0) * Math.PI / 180;
  const w = o.wind;
  const z = new Float32Array(NC), H = new Float32Array(NC), S0r = new Float32Array(NC), S0 = new Float32Array(NC), xb = new Float32Array(NC), tb = new Float32Array(NC);
  const cls = new Uint8Array(NC), alpha = new Float32Array(NC), x0 = new Float32Array(NC), xi = new Float32Array(NC), gam = new Float32Array(NC), spill = new Float32Array(NC);
  const dmod = new Float32Array(NC * P.main.K);
  const xOff = shoreX - 3.2 * hb0 / s - 40;
  for (let i = 0; i < NC; i++) {
    const zi = -ZL + 2 * ZL * i / (NC - 1); z[i] = zi;
    let m = 1; for (const [k, p, a] of sw) m += a * Math.cos(k * zi + p);
    m += 0.04 * o.nuance * nuH(zi);
    if (o.bathy === 'canyon') m *= 1 + 0.38 * Math.exp(-(((zi + 4) / 13) ** 2)) - 0.55 / (1 + Math.exp((zi + 18) / 7));
    if (o.bathy === 'peak') m *= 1 + 0.12 * Math.exp(-((zi / 30) ** 2));
    H[i] = Hw * Math.max(m, 0.3);
    // onset: march shoreward until H/h passes the breaking ratio for this point's S0 (two passes: S0 depends on where)
    let S = 0.06, x = xOff, gm = 1.3;
    for (let pass = 0; pass < 3; pass++) {
      gm = lerpP(Math.log(S), 2) * (1 + 0.07 * w) * (1 + 0.035 * o.nuance * nuG(zi));
      let xp = xOff, hp = -bedY(B, xOff, zi); x = shoreX;
      for (let xx = xOff + 1; xx < shoreX; xx += 1) {
        const h = -bedY(B, xx, zi);
        if (h <= 0.05 || H[i] / h >= gm) { const hq = Math.max(h, 0.05); const f = clamp((H[i] / gm - hp) / ((hq - hp) || -1e-6), 0, 1); x = xp + f; if (h <= 0.05) x = xx; break; }
        xp = xx; hp = h;
      }
      // local slope of the bed the wave shoals over just before the break
      const Ls = Math.max(3 * H[i] / gm, 8);
      const sl = Math.max((bedY(B, x, zi) - bedY(B, x - Ls, zi)) / Ls, 0.004);
      xi[i] = sl / Math.sqrt(H[i] / L0);
      const S0x = 0.025 * Math.pow(0.30 / 0.025, Math.log(xi[i] / 0.4) / Math.log(2.0 / 0.4));
      S = S0x * (1 + 0.22 * w) * (1 + 0.06 * o.nuance * nuS(zi));
    }
    gam[i] = gm; S0r[i] = S; S0[i] = clamp(S, P.S0min, P.S0max);
    spill[i] = sstep(0.026, 0.017, S) * (1 - sstep(0.5, 1, w));     // offshore wind holds even a gentle wave up a little
    xb[i] = x + 0.9 * o.stutter * nuX(zi);
    for (let k = 0; k < P.main.K; k++) dmod[i * P.main.K + k] = o.nuance * nuMw[k] * nuM[k](zi);
  }
  // the incoming crest: straight, at the swell angle, bent a little toward shallow water (refraction)
  const cb0 = lerpP(Math.log(0.06), 1) * Math.sqrt(G * Hw);
  let xsh = 0;
  for (let i = 0; i < NC; i++) {
    const dz = -bedY(B, xb[i] - 30, z[i]) - (-(B.s * (xb[i] - 30 - shoreX)));   // shallower than the plane: the crest lags
    x0[i] = z[i] * Math.tan(ang) + clamp(dz * 1.2, -6, 6);
    tb[i] = (xb[i] - x0[i]) / cb0;
  }
  // time 0 = the first break inside |z| < 60 m
  let tmin = 1e9; for (let i = 0; i < NC; i++) if (Math.abs(z[i]) < 60 && xb[i] < shoreX - 3) tmin = Math.min(tmin, tb[i]);
  if (tmin > 1e8) tmin = 0;
  for (let i = 0; i < NC; i++) tb[i] -= tmin;
  xsh = -cb0 * tmin;   // frame origin at time t: X = xsh' ... (x0 + cb0 (t + tmin))
  // peel angle (Hutt 2001): tan(alpha) = c |dt_b/dz|, smoothed over 3 m
  const dz = 2 * ZL / (NC - 1), hw = Math.max(1, Math.round(1.5 / dz));
  for (let i = 0; i < NC; i++) {
    const a = Math.max(0, i - hw), b = Math.min(NC - 1, i + hw);
    const g = Math.abs(tb[b] - tb[a]) / (z[b] - z[a]);
    alpha[i] = Math.atan(cb0 * g) * 180 / Math.PI;
    const near = xb[i] >= shoreX - 3;
    cls[i] = near ? 3 : spill[i] > 0.5 ? 2 : alpha[i] < 30 ? 1 : alpha[i] <= 70 ? 0 : 3;
  }
  // time window: from a little before the first break to the collapse of the section breaking last inside |z| < 45 m
  let tlast = 0; for (let i = 0; i < NC; i++) if (Math.abs(z[i]) < 45 && xb[i] < shoreX - 3) tlast = Math.max(tlast, tb[i]);
  const Ts = Math.sqrt(Hw / G);
  const t0 = -2.2, t1 = Math.min(tlast + 4.2 * Ts * 2.5 + 2.5, 16);
  // the section the camera follows: the most plunging barrel section that breaks inside |z| < 50 m (else the most plunging one)
  let fi = -1, best = -1;
  for (let i = 0; i < NC; i++) { if (Math.abs(z[i]) > 50 || xb[i] >= shoreX - 3) continue; const sc = (cls[i] === 0 ? 10 : 0) + S0[i] * 20 - Math.abs(z[i]) * 0.002; if (sc > best) { best = sc; fi = i; } }
  if (fi < 0) fi = NC >> 1;
  return { P, B, o, z, H, S0r, S0, xb, tb, cls, alpha, x0, xi, gam, spill, dmod, cb0, tmin, Hw, Ts, t0, t1, focus: fi, shoreX, hb0, L0, Lb, grp, gph };
}

// crest state at index i and wave time t: local time in sqrt(H/g), frame origin x
export function local(Wv, i, t) {
  const Ts = Math.sqrt(Wv.H[i] / G);
  return { tl: (t - Wv.tb[i]) / Ts, X: Wv.x0[i] + Wv.cb0 * (t + Wv.tmin), Ts };
}
export function idxOfZ(z) { return clamp((z + ZL) / (2 * ZL) * (NC - 1), 0, NC - 1); }

// shape progress along the crest, used to put more sections where the shape changes fast
function progress(tl, td) { return tl <= 0 ? Math.max(tl / 4, -1) * 0.6 : tl <= td ? 2.4 * tl / td : 2.4 + 0.9 * Math.min((tl - td) / 1.5, 1) + 0.05 * Math.min(tl - td, 8); }

// Per frame: place NS sections along the crest (dense where the shape changes fast) and fill the section table.
// slice layout (12 vec4 = 48 floats): see SLICE in param_wgsl.js
export const SLW = 48, ZMAP = 1024;
export function buildSlices(Wv, t, NS, out, zmap, lipBias) {
  const P = Wv.P, K = P.main.K, Kp = P.post.K;
  // density
  const prog = new Float32Array(NC), dens = new Float64Array(NC);
  for (let i = 0; i < NC; i++) { const L = local(Wv, i, t); prog[i] = progress(L.tl, P.sc('t_td', Math.log(Wv.S0[i]))); }
  let tot = 0; const dz = 2 * ZL / (NC - 1);
  for (let i = 0; i < NC; i++) { const a = Math.max(0, i - 1), b = Math.min(NC - 1, i + 1); dens[i] = Math.abs(prog[b] - prog[a]) / ((b - a) * dz); tot += dens[i] * dz; }
  const base = 0.38 * NS / (2 * ZL), k = tot > 1e-6 ? 0.62 * NS / tot : 0;
  const cum = new Float64Array(NC); cum[0] = 0;
  for (let i = 1; i < NC; i++) cum[i] = cum[i - 1] + (base + 0.5 * k * (dens[i] + dens[i - 1])) * dz;
  const scale = (NS - 1) / cum[NC - 1];
  // zmap: fractional section index at ZMAP uniform z
  for (let j = 0; j < ZMAP; j++) { const x = j / (ZMAP - 1) * (NC - 1), i0 = Math.min(NC - 2, Math.floor(x)), f = x - i0; zmap[j] = (cum[i0] * (1 - f) + cum[i0 + 1] * f) * scale; }
  // section z from the inverse
  let i = 0; const zs = new Float32Array(NS);
  for (let s = 0; s < NS; s++) {
    const target = s / scale;
    while (i < NC - 2 && cum[i + 1] < target) i++;
    const f = clamp((target - cum[i]) / ((cum[i + 1] - cum[i]) || 1), 0, 1);
    zs[s] = Wv.z[i] + f * dz;
  }
  const Cm = new Map();
  for (let s = 0; s < NS; s++) {
    const x = idxOfZ(zs[s]), i0 = Math.min(NC - 2, Math.floor(x)), f = x - i0;
    const mix = (A) => A[i0] * (1 - f) + A[i0 + 1] * f;
    const H = mix(Wv.H), S0 = mix(Wv.S0), tb = mix(Wv.tb), x0 = mix(Wv.x0), sp = mix(Wv.spill);
    const Ts = Math.sqrt(H / G), tl = (t - tb) / Ts;
    const ln = Math.log(S0);
    const key = ln.toFixed(4);
    let C = Cm.get(key); if (!C) { C = [coefAt(P.main, P.nodes, ln), coefAt(P.post, P.nodes, ln)]; Cm.set(key, C); }
    const ph = phase(P, S0, tl, sp, C[0], C[1]);
    const o = out.subarray(s * SLW, s * SLW + SLW);
    // shape nuance: seeded mode-weight offsets, fading in with the overturn and out after touchdown (no clone barrels)
    const nf = sstep(-1.2, 0.2, tl) * (1 - ph.blend);
    for (let kk = 0; kk < K; kk++) o[16 + kk] = ph.a[kk] + nf * (Wv.dmod[i0 * K + kk] * (1 - f) + Wv.dmod[(i0 + 1) * K + kk] * f);
    for (let kk = 0; kk < Kp; kk++) o[28 + kk] = ph.b[kk];
    const X = x0 + Wv.cb0 * (t + Wv.tmin);
    const lipT = P.sc('lip_thick', ln);
    // collapse cover: 0 before touchdown, 1 soon after, slowly thinning on the bore
    const tdl = ph.td;
    const cover = Math.max(sstep(tdl - 0.15, tdl + 0.5, tl) * Math.max(0.25, Math.exp(-Math.max(tl - tdl - 2, 0) / 14)), sp * sstep(0.2 * tdl, 0.8 * tdl, tl) * 0.8);
    o[0] = X; o[1] = H; o[2] = ph.amp; o[3] = tl;
    o[4] = zs[s]; o[5] = ph.blend; o[6] = S0; o[7] = sp;
    o[8] = cover; o[9] = tdl; o[10] = Math.max(lipBias, 0) / H; o[11] = Wv.cls[Math.round(x)];
    o[12] = ph.tau; o[13] = Ts; o[14] = mix(Wv.alpha); o[15] = 0;
    // the impact point: the lip tip (landmark 3, point 88) at touchdown, where the whitewater and the plume start
    let a1 = C[2]; if (!a1) { a1 = weightsAt(P.main, C[0], 1); C[2] = a1; }
    let tu = P.main.mean[176], tv = P.main.mean[177];
    for (let kk = 0; kk < K; kk++) { tu += a1[kk] * P.main.modes[kk * 256 + 176]; tv += a1[kk] * P.main.modes[kk * 256 + 177]; }
    o[36] = tu; o[37] = tv; o[38] = 0; o[39] = 0;
  }
  return zs;
}
// one section's curve on the CPU (for particle emitters and cameras): world-space (x, y) of the 128 points
export function sectionCurve(Wv, z, t, out) {
  const P = Wv.P, x = idxOfZ(z), i0 = Math.min(NC - 2, Math.floor(x)), f = x - i0;
  const mix = (A) => A[i0] * (1 - f) + A[i0 + 1] * f;
  const H = mix(Wv.H), S0 = mix(Wv.S0), tb = mix(Wv.tb), x0 = mix(Wv.x0), sp = mix(Wv.spill);
  const Ts = Math.sqrt(H / G), tl = (t - tb) / Ts, ln = Math.log(S0);
  const ph = phase(P, S0, tl, sp, coefAt(P.main, P.nodes, ln), coefAt(P.post, P.nodes, ln));
  const nf = sstep(-1.2, 0.2, tl) * (1 - ph.blend);
  for (let k = 0; k < P.main.K; k++) ph.a[k] += nf * (Wv.dmod[i0 * P.main.K + k] * (1 - f) + Wv.dmod[(i0 + 1) * P.main.K + k] * f);
  const cm = curveFrom(P.main, ph.a), cp = curveFrom(P.post, ph.b);
  const X = x0 + Wv.cb0 * (t + Wv.tmin);
  out = out || new Float32Array(NPT * 2);
  for (let j = 0; j < NPT; j++) {
    const u = cm[j * 2] * (1 - ph.blend) + cp[j * 2] * ph.blend, v = (cm[j * 2 + 1] * (1 - ph.blend) + cp[j * 2 + 1] * ph.blend) * ph.amp;
    out[j * 2] = X + u * H; out[j * 2 + 1] = v * H;
  }
  return { pts: out, H, S0, tl, td: ph.td, tau: ph.tau, blend: ph.blend, X, Ts, sp, cls: Wv.cls[Math.round(x)] };
}
