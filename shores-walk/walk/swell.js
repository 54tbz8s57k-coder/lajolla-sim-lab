// Swell phase map for the walk page (new for M1 stage 1).
// Each swell's phase S(x) solves the eikonal |grad S| = k(depth), with k from the linear dispersion relation, by fast
// sweeping on a 4 m grid over the CoNED bed. Wave rays bend toward shallow water, so crests turn to line up with the
// depth contours and reach the beach nearly parallel to it (refraction). Amplitude comes from Green's law (shoaling) and
// is capped at 0.78 of the depth (breaking). No diffraction or reflection; no energy lost to the canyon. [own method]
// The same wave formula runs here (for the robot's hover and the camera) and in scene_wgsl.js (for the picture).
export const PH = { X0: 3500, Z0: 1800, cell: 4, nx: 776, nz: 701 };
const G = 9.81;
// Eckart's approximation of omega^2 = g k tanh(k d)
export const kOf = (w, d) => (w * w / G) / Math.sqrt(Math.tanh(w * w * Math.max(d, 0.05) / G));

export async function bedGrid(getTile, msl) {
  // CoNED level 2 (4 m) texel n sits at 4 n + 2 m, the same points as this grid's cell centres
  const { X0, Z0, nx, nz, cell } = PH, n0x = (X0 + 2 - 2) / cell, n0z = (Z0 + 2 - 2) / cell;
  const depth = new Float32Array(nx * nz);
  const tiles = new Map();
  for (let ti = Math.floor(n0x / 256); ti <= Math.floor((n0x + nx - 1) / 256); ti++) for (let tj = Math.floor(n0z / 256); tj <= Math.floor((n0z + nz - 1) / 256); tj++) tiles.set(`${ti}_${tj}`, getTile(2, ti, tj));
  for (const [k, p] of tiles) tiles.set(k, (await p).a);
  for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
    const nxg = n0x + i, nzg = n0z + j, t = tiles.get(`${Math.floor(nxg / 256)}_${Math.floor(nzg / 256)}`);
    depth[j * nx + i] = msl - (t[(nzg % 256) * 256 + (nxg % 256)] * 0.02 - 700);
  }
  return depth;
}

// fast sweeping (Zhao 2005) for one plane swell travelling along dir (unit, map XZ) with angular frequency w
export function eikonal(depth, w, dir) {
  const { X0, Z0, nx, nz, cell: h } = PH, N = nx * nz;
  const f = new Float64Array(N), S = new Float64Array(N).fill(Infinity), fixed = new Uint8Array(N);
  for (let c = 0; c < N; c++) { const d = depth[c]; f[c] = d > 0.25 ? kOf(w, d) : kOf(w, 0.25) * 3.0; }
  const k0 = kOf(w, 400);
  const seed = (i, j) => { const c = j * nx + i; if (depth[c] > 8) { S[c] = k0 * (dir[0] * (X0 + (i + 0.5) * h) + dir[1] * (Z0 + (j + 0.5) * h)); fixed[c] = 1; } };
  if (dir[0] > 0.05) for (let j = 0; j < nz; j++) seed(0, j);
  if (dir[0] < -0.05) for (let j = 0; j < nz; j++) seed(nx - 1, j);
  if (dir[1] > 0.05) for (let i = 0; i < nx; i++) seed(i, 0);
  if (dir[1] < -0.05) for (let i = 0; i < nx; i++) seed(i, nz - 1);
  const upd = (i, j) => {
    const c = j * nx + i; if (fixed[c]) return;
    const a = Math.min(i > 0 ? S[c - 1] : Infinity, i < nx - 1 ? S[c + 1] : Infinity);
    const b = Math.min(j > 0 ? S[c - nx] : Infinity, j < nz - 1 ? S[c + nx] : Infinity);
    const fh = f[c] * h;
    let v;
    if (!isFinite(a) && !isFinite(b)) return;
    if (Math.abs(a - b) >= fh) v = Math.min(a, b) + fh;
    else v = 0.5 * (a + b + Math.sqrt(2 * fh * fh - (a - b) * (a - b)));
    if (v < S[c]) S[c] = v;
  };
  for (let it = 0; it < 3; it++) {
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) upd(i, j);
    for (let j = 0; j < nz; j++) for (let i = nx - 1; i >= 0; i--) upd(i, j);
    for (let j = nz - 1; j >= 0; j--) for (let i = 0; i < nx; i++) upd(i, j);
    for (let j = nz - 1; j >= 0; j--) for (let i = nx - 1; i >= 0; i--) upd(i, j);
  }
  for (let c = 0; c < N; c++) if (!isFinite(S[c])) S[c] = 0;
  return S;
}
// WK-04's bright strip: the first-arrival eikonal has creases (shocks) where rays bent round the canyon meet the direct
// ones; the crest direction turns 20-30 deg within one 4 m cell there (south of the pier, from the shore out to
// about 260 m), and the crests shade as a kinked seam. Round the crease: where the phase gradient turns fast, blend
// in a Gaussian blur of the phase (sigma 6 cells, about 24 m, water cells only), so the crests turn over about a
// wavelength. A symmetric blur keeps a plane phase exactly, so the rest of the field is untouched. [own fix]
export function smoothCreases(S, depth) {
  const { nx, nz } = PH, N = nx * nz;
  const ux = new Float32Array(N), uz = new Float32Array(N), m = new Float32Array(N);
  for (let j = 1; j < nz - 1; j++) for (let i = 1; i < nx - 1; i++) {
    const c = j * nx + i, gx = S[c + 1] - S[c - 1], gz = S[c + nx] - S[c - nx], l = Math.hypot(gx, gz) || 1;
    ux[c] = gx / l; uz[c] = gz / l;
  }
  for (let j = 3; j < nz - 3; j++) for (let i = 3; i < nx - 3; i++) {
    const c = j * nx + i; if (depth[c] < 0.5) continue;
    let mn = 1;
    for (const o of [2, -2, 2 * nx, -2 * nx]) { if (depth[c + o] < 0.5) continue; mn = Math.min(mn, ux[c] * ux[c + o] + uz[c] * uz[c + o]); }
    const x = Math.min(Math.max(((1 - mn) - 0.004) / 0.012, 0), 1); m[c] = x * x * (3 - 2 * x);   // (1 - cos 5 deg .. 1 - cos 10 deg per 8 m)
  }
  const R = 18, K = Array.from({ length: 2 * R + 1 }, (_, k) => Math.exp(-((k - R) ** 2) / (2 * 36)));
  const blur = (src, wet) => {   // separable, normalised over water cells
    const a = new Float64Array(N), wa = new Float64Array(N), b = new Float64Array(N);
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
      let s = 0, w = 0; for (let k = -R; k <= R; k++) { const ii = i + k; if (ii < 0 || ii >= nx) continue; const c = j * nx + ii; if (wet && depth[c] < 0.5) continue; s += src[c] * K[k + R]; w += K[k + R]; }
      a[j * nx + i] = w ? s / w : src[j * nx + i]; wa[j * nx + i] = w;
    }
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
      let s = 0, w = 0; for (let k = -R; k <= R; k++) { const jj = j + k; if (jj < 0 || jj >= nz) continue; const c = jj * nx + i; if (!wa[c]) continue; s += a[c] * K[k + R]; w += K[k + R]; }
      b[j * nx + i] = w ? s / w : a[j * nx + i];
    }
    return b;
  };
  const mb = blur(m, false), Sb = blur(S, true);
  let n = 0;
  for (let c = 0; c < N; c++) { if (depth[c] < 0.5) continue; const w = Math.min(1, mb[c] * 4); if (w > 0.01) { S[c] = S[c] + (Sb[c] - S[c]) * w; n++; } }
  return n;
}
// texture data: S_A, S_B, still-water depth below MSL (m, negative on land), 1
export function packPhase(SA, SB, depth) {
  const N = PH.nx * PH.nz, o = new Float32Array(N * 4);
  for (let c = 0; c < N; c++) { o[c * 4] = SA[c]; o[c * 4 + 1] = SB[c]; o[c * 4 + 2] = depth[c]; o[c * 4 + 3] = 1; }
  return o;
}
// the day's swells from sunset.js's buoy tables (Hs, Tp, mean direction): a groundswell and a short NW wind swell [estimate]
export function swellsFor(p) {
  const hs = p ? p.hs : 0.9, tp = p ? Math.max(9, p.tp) : 14, mwd = p ? p.mwd : 260;
  const to = (fromDeg) => { const b = (fromDeg + 180) * Math.PI / 180; return [Math.sin(b), -Math.cos(b)]; };
  return [{ H: 0.85 * hs, T: tp, dir: to(mwd) }, { H: 0.32 * hs, T: 8.0, dir: to(292) }];
}

// ---- the wave formula (mirrored in scene_wgsl.js waterAt)
const smoothJ = (a, b, x) => { const t = Math.min(Math.max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); };
export function makeSampler(tex) {
  const { X0, Z0, cell, nx, nz } = PH;
  return (X, Z, ch) => {
    const qx = Math.min(Math.max((X - X0) / cell - 0.5, 0), nx - 1.001), qz = Math.min(Math.max((Z - Z0) / cell - 0.5, 0), nz - 1.001);
    const i = Math.floor(qx), j = Math.floor(qz), fx = qx - i, fz = qz - j, c = (j * nx + i) * 4 + ch;
    return (tex[c] * (1 - fx) + tex[c + 4] * fx) * (1 - fz) + (tex[c + nx * 4] * (1 - fx) + tex[c + nx * 4 + 4] * fx) * fz;
  };
}
export function profile(th, steep, sk) {
  let t = th - 2 * Math.PI * Math.round(th / (2 * Math.PI));
  if (t > 0) { const x = t / Math.PI; t = Math.PI * (1 - Math.pow(1 - x, 1 + sk)); } else { const x = -t / Math.PI; t = -Math.PI * (1 - Math.pow(1 - x, 1 / (1 + sk))); }
  const c = 0.5 + 0.5 * Math.cos(t);
  return 2 * Math.pow(c, 1 + 1.8 * steep) - 1;
}
// water surface height at (X, Z): W.lev still level, W.sw = [{H, w}, {H, w}], W.t time
// bed: the ground height there if known (the 0.5 m lidar near the pier), else the phase map's 4 m CoNED depth is used
export function waterAt(smp, W, X, Z, bed) {
  const { X0, Z0, cell, nx, nz } = PH;
  const d = bed === undefined ? W.lev - W.msl + smp(X, Z, 2) : W.lev - bed;
  const edge = Math.min(X - X0, X0 + nx * cell - X, Z - Z0, Z0 + nz * cell - Z);
  const fadeE = smoothJ(0, 300, edge);
  let eta = 0, swash = 0;
  for (let s = 0; s < 2; s++) {
    const sw = W.sw[s], S = smp(X, Z, s), e = 2.0;
    const kx = (smp(X + e, Z, s) - smp(X - e, Z, s)) / (2 * e), kz = (smp(X, Z + e, s) - smp(X, Z - e, s)) / (2 * e);
    const kl = Math.max(Math.hypot(kx, kz), 1e-4);
    const sh = d < 30 ? Math.min(Math.max(Math.pow(30 / Math.max(d, 0.4), 0.25), 1), 2.2) : 1;
    const aRaw = 0.5 * sw.H * sh, a = Math.min(aRaw, 0.39 * Math.max(d, 0)) * fadeE;
    const brk = smoothJ(0.62, 0.92, 2 * aRaw / Math.max(d, 0.05));
    const th = S - sw.w * W.t, steep = Math.min(a * kl * 3, 1);
    eta += a * profile(th, steep, brk * 1.6);
    if (s === 0) swash = Math.pow(0.5 + 0.5 * Math.cos(th - 0.9), 2.2);
  }
  const R = 0.16 + 0.45 * W.sw[0].H;
  const wS = smoothJ(1.2, -0.2, d);
  const zsw = W.lev + R * swash * wS - 0.03;
  const a0 = W.lev + eta;
  return a0 + (Math.max(a0, zsw) - a0) * wS;
}
