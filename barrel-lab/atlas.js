// Barrel Lab: the baked breaker atlas (walk/tools/bake_breaker, PHOTOREAL.md v117).
// Each of the 6 profiles has 48 frames: an SDF (128 x 64 over x -3..1.5 Hb, y -0.75..1.5 Hb, water < 0, cell-centred)
// and a 256-point surface curve (x, y, u, v, foam). Here each frame becomes one RGBA layer: r = SDF, g = foam splatted
// from the curve, b = flow speed from the curve, a = position along the curve (0 back .. 1 front, for flow streaks).
// Profiles are blended frame by frame (the phases line up: 16 steepening, 14 overturn, 18 after touchdown).
export const W = 128, HH = 64, NF = 48, NP = 256;
export const X0 = -3.0, X1 = 1.5, Y0 = -0.75, Y1 = 1.5, TX = 4.5 / 128;

let HALF = null;
function halfTable() {
  if (HALF) return HALF;
  HALF = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    HALF[h] = e === 0 ? s * m * 5.960464477539063e-8 : e === 31 ? (m ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + m / 1024);
  }
  return HALF;
}
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
export function toHalf(v) {
  f32[0] = v; const x = u32[0];
  const s = (x >>> 16) & 0x8000; let e = ((x >>> 23) & 255) - 112; let m = x & 0x7fffff;
  if (e <= 0) { if (e < -10) return s; m = (m | 0x800000) >> (1 - e); return s | ((m + 0x1000) >> 13); }
  if (e >= 31) return s | 0x7c00;
  return s | Math.min(0x7bff, (e << 10) + ((m + 0x1000) >> 13));
}

export async function loadAtlas(onProgress) {
  onProgress && onProgress('index');
  const meta = await (await fetch('breaker_atlas.json')).json();
  onProgress && onProgress('frames (5.2 MB)');
  // (served as base64 text: the artifact host doesn't serve raw .bin files)
  const res = await fetch('breaker_atlas_b64.txt');
  if (!res.ok) throw new Error('breaker_atlas_b64.txt: HTTP ' + res.status);
  const b64 = (await res.text()).trim();
  const raw = atob(b64), bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  const buf = bytes.buffer;
  const h = new Uint16Array(buf), F = halfTable();
  const profiles = meta.profiles.map((p) => buildProfile(p, h, F));
  return { meta, profiles };
}

function buildProfile(p, h, F) {
  const so = p.sdf_offset / 2, co = p.curve_offset / 2, N = W * HH;
  const tex = new Float32Array(NF * N * 4);
  const sig = new Float32Array(NF * 16);
  for (let f = 0; f < NF; f++) {
    const base = f * N;
    for (let i = 0; i < N; i++) tex[(base + i) * 4] = F[h[so + base + i]];
    // splat the curve's foam and speed into the grid (Gaussian, 2 cells), then fill the gaps from the neighbours
    const acc = new Float32Array(N * 4);
    for (let k = 0; k < NP; k++) {
      const q = co + (f * NP + k) * 5;
      const x = F[h[q]], y = F[h[q + 1]], uu = F[h[q + 2]], vv = F[h[q + 3]], fo = F[h[q + 4]];
      if (!isFinite(x) || !isFinite(y)) continue;
      const cx = (x - X0) / TX - 0.5, cy = (y - Y0) / TX - 0.5;
      const sp = Math.hypot(uu, vv), arc = k / (NP - 1);
      for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) {
        const ix = Math.round(cx) + dx, iy = Math.round(cy) + dy;
        if (ix < 0 || iy < 0 || ix >= W || iy >= HH) continue;
        const d2 = (ix - cx) ** 2 + (iy - cy) ** 2, w = Math.exp(-d2 / 2.5);
        const j = (iy * W + ix) * 4;
        acc[j] += fo * w; acc[j + 1] += sp * w; acc[j + 2] += arc * w; acc[j + 3] += w;
      }
    }
    const have = new Uint8Array(N), vals = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) if (acc[i * 4 + 3] > 0.05) {
      const w = acc[i * 4 + 3]; have[i] = 1;
      vals[i * 3] = acc[i * 4] / w; vals[i * 3 + 1] = acc[i * 4 + 1] / w; vals[i * 3 + 2] = acc[i * 4 + 2] / w;
    }
    // fill the cells the splat missed from their filled neighbours (a few passes: only cells near the surface matter)
    const nh = new Uint8Array(N), nv = new Float32Array(N * 3);
    for (let pass = 0; pass < 10; pass++) {
      nh.set(have); nv.set(vals); let any = false;
      for (let y = 0; y < HH; y++) for (let x = 0; x < W; x++) {
        const i = y * W + x; if (have[i]) continue;
        let s0 = 0, s1 = 0, s2 = 0, c = 0;
        if (x > 0 && have[i - 1]) { s0 += vals[(i - 1) * 3]; s1 += vals[(i - 1) * 3 + 1]; s2 += vals[(i - 1) * 3 + 2]; c++; }
        if (x < W - 1 && have[i + 1]) { s0 += vals[(i + 1) * 3]; s1 += vals[(i + 1) * 3 + 1]; s2 += vals[(i + 1) * 3 + 2]; c++; }
        if (y > 0 && have[i - W]) { s0 += vals[(i - W) * 3]; s1 += vals[(i - W) * 3 + 1]; s2 += vals[(i - W) * 3 + 2]; c++; }
        if (y < HH - 1 && have[i + W]) { s0 += vals[(i + W) * 3]; s1 += vals[(i + W) * 3 + 1]; s2 += vals[(i + W) * 3 + 2]; c++; }
        if (c) { nh[i] = 1; nv[i * 3] = s0 / c; nv[i * 3 + 1] = s1 / c; nv[i * 3 + 2] = s2 / c; any = true; }
      }
      have.set(nh); vals.set(nv); if (!any) break;
    }
    for (let i = 0; i < N; i++) {
      const j = (base + i) * 4;
      tex[j + 1] = have[i] ? vals[i * 3] : 0; tex[j + 2] = have[i] ? vals[i * 3 + 1] : 0; tex[j + 3] = have[i] ? vals[i * 3 + 2] : 0.5;
    }
    // per-frame signals
    const fr = p.frames[f], s = sig.subarray(f * 16, f * 16 + 16);
    s[0] = fr.spray; s[1] = fr.air; s[2] = fr.foam_rate; s[3] = fr.h;
    s[4] = fr.spray_at[0]; s[5] = fr.spray_at[1]; s[6] = fr.spray_vel[0]; s[7] = fr.spray_vel[1];
    const cv = fr.cavity;
    if (cv) { s[8] = cv.cx; s[9] = cv.cy; s[10] = cv.a; s[11] = cv.b; s[12] = cv.ang; s[13] = 1; }
    else { s[8] = 0.1; s[9] = 0.5; s[10] = 0; s[11] = 0; s[12] = 2.4; s[13] = 0; }
    s[14] = edgeHeight(tex, base, 0); s[15] = edgeHeight(tex, base, W - 1);
  }
  return {
    id: p.id, S0: p.S0, slope: p.slope, cb: p.c_b, HbHb: p.validation.Hb_hb, tTouch: p.t_touchdown,
    times: Float32Array.from(p.frames.map((f) => f.t)), tex, sig, lipThick: p.validation.lip_thick,
  };
}
// the water surface height in one SDF column (top-most crossing), in Hb; 0 (still water) if the column is dry
function edgeHeight(tex, base, col) {
  for (let r = HH - 2; r >= 0; r--) {
    const a = tex[(base + r * W + col) * 4], b = tex[(base + (r + 1) * W + col) * 4];
    if (a < 0 && b >= 0) { const fr = a / (a - b); return Y0 + TX * (r + 0.5 + fr); }
  }
  return tex[(base + (HH - 1) * W + col) * 4] < 0 ? Y1 : 0;
}

// Iribarren number -> the Grilli et al. slope parameter, the same rule as bake.py cases(): plunging xi_b 0.4..2.0
// (Battjes 1974) <-> S0 0.025..0.30
export const S0ofXi = (xi) => 0.025 * Math.pow(0.30 / 0.025, Math.log(xi / 0.4) / Math.log(2.0 / 0.4));

// weights over the profiles for a target S0, linear in log S0 between the two neighbours
export function profileWeights(profiles, S0) {
  const order = profiles.map((p, i) => i).sort((a, b) => profiles[a].S0 - profiles[b].S0);
  const w = new Float32Array(profiles.length);
  const ls = Math.log(S0);
  if (ls <= Math.log(profiles[order[0]].S0)) { w[order[0]] = 1; return w; }
  const last = order[order.length - 1];
  if (ls >= Math.log(profiles[last].S0)) { w[last] = 1; return w; }
  for (let k = 0; k < order.length - 1; k++) {
    const a = Math.log(profiles[order[k]].S0), b = Math.log(profiles[order[k + 1]].S0);
    if (ls >= a && ls <= b) { const t = (ls - a) / (b - a || 1); w[order[k]] = 1 - t; w[order[k + 1]] += t; break; }
  }
  return w;
}

export function blend(profiles, w) {
  const n = NF * W * HH * 4;
  const tex = new Float32Array(n), sig = new Float32Array(NF * 16), times = new Float32Array(NF);
  let cb = 0, HbHb = 0, tTouch = 0, lip = 0;
  profiles.forEach((p, i) => {
    const k = w[i]; if (!k) return;
    for (let j = 0; j < n; j++) tex[j] += k * p.tex[j];
    for (let j = 0; j < NF; j++) times[j] += k * p.times[j];
    for (let j = 0; j < NF * 16; j++) sig[j] += k * p.sig[j];
    cb += k * p.cb; HbHb += k * p.HbHb; tTouch += k * p.tTouch; lip += k * p.lipThick;
  });
  // a cavity is present when any blended profile has one; take its shape from those that do
  for (let f = 0; f < NF; f++) {
    let wp = 0; const acc = [0, 0, 0, 0, 0];
    profiles.forEach((p, i) => { const k = w[i]; if (!k || !p.sig[f * 16 + 13]) return; wp += k; for (let c = 0; c < 5; c++) acc[c] += k * p.sig[f * 16 + 8 + c]; });
    if (wp > 0) { for (let c = 0; c < 5; c++) sig[f * 16 + 8 + c] = acc[c] / wp; sig[f * 16 + 13] = 1; } else sig[f * 16 + 13] = 0;
  }
  const half = new Uint16Array(n);
  for (let j = 0; j < n; j++) half[j] = toHalf(tex[j]);
  // frame index as a function of time: 128 entries uniform in time over [t0, t47]
  const tab = new Float32Array(128), t0 = times[0], t1 = times[NF - 1];
  let k = 0;
  for (let i = 0; i < 128; i++) {
    const t = t0 + (t1 - t0) * i / 127;
    while (k < NF - 2 && times[k + 1] < t) k++;
    tab[i] = Math.min(NF - 1, k + Math.max(0, Math.min(1, (t - times[k]) / (times[k + 1] - times[k] || 1))));
  }
  return { tex, half, sig, times, tab, cb, HbHb, tTouch, lip, t0, t1 };
}

export function frameAt(B, ta) {
  const x = Math.max(0, Math.min(1, (ta - B.t0) / (B.t1 - B.t0))) * 127, i = Math.floor(x), j = Math.min(127, i + 1);
  return B.tab[i] + (B.tab[j] - B.tab[i]) * (x - i);
}
// SDF in Hb at (u, v), frame index fi (bilinear in space, linear in frames); for placing cameras
export function sdfAt(B, u, v, fi) {
  const f0 = Math.floor(fi), f1 = Math.min(NF - 1, f0 + 1), fr = fi - f0;
  const s = (f) => {
    const x = Math.max(0, Math.min(W - 1.001, (u - X0) / TX - 0.5)), y = Math.max(0, Math.min(HH - 1.001, (v - Y0) / TX - 0.5));
    const ix = Math.floor(x), iy = Math.floor(y), ax = x - ix, ay = y - iy, b = f * W * HH;
    const g = (X, Y) => B.tex[(b + Y * W + X) * 4];
    return (g(ix, iy) * (1 - ax) + g(ix + 1, iy) * ax) * (1 - ay) + (g(ix, iy + 1) * (1 - ax) + g(ix + 1, iy + 1) * ax) * ay;
  };
  return s(f0) * (1 - fr) + s(f1) * fr;
}
export function sigAt(B, fi) {
  const f0 = Math.floor(fi), f1 = Math.min(NF - 1, f0 + 1), fr = fi - f0, o = new Float32Array(16);
  for (let c = 0; c < 16; c++) o[c] = B.sig[f0 * 16 + c] * (1 - fr) + B.sig[f1 * 16 + c] * fr;
  return o;
}
