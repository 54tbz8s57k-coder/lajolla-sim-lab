// Barrel Lab v2 (parametric): WGSL.
// The water is a closed-form signed distance, evaluated per ray step. Every wave in flight (up to 4) is a crest line
// with 256 state samples along it (CPU, each frame); the shader interpolates them with uniform cubic B-splines in z, so
// every shape parameter is C2 along the crest (no stair steps, no creases). Per section (Hb units, wave runs +u):
//   body    v < eta(u): skewed Gaussian hump, back width wb, front width wf (steepens to a near-vertical face)
//   cavity  an ellipse under the lip (semi-axes a, b_up above its centre, b_lo below so its floor meets the water),
//           carved out of the body: the concave face and the round tube vault
//   lip     a ring of thickness th(psi) around the cavity from its back-top (psi 0.8) to the tip angle psi_tip(tau),
//           tapering from the root (5-20 % of the face) to the fitted tip thickness, closed by a round cap
//   mound   the whitewater over the collapse and on the bore: an ellipse up to 1.3x the face, displaced by
//           advected ridged noise (turrets), its own material
// geom() is mirrored in v2_geom.js (secGeom) for the particle emitters and the cameras: keep them in step.
//
// The flowing surface (4 Nov). Nothing on the water scrolls in world, screen or arc-length space any more: every detail
// (foam, bubble cells, streaks, chop, plume) is evaluated at the water's own material (Lagrangian) coordinate, so it moves
// exactly with the water. Methods:
//  - Lagrangian map of each wave (waveFlow): the long-wave mass flux in the crest frame, (c - u)(h + eta) = c h, gives the
//    surface velocity u = c eta / (h + eta) and the forward displacement a wave has given a water particle so far,
//    D = (1/h) int_s^inf eta ds' (closed form: the section's skewed Gaussian integrates to erf). This is the shallow-water
//    limit of the trochoidal (Gerstner 1802) orbit: particles rise and surge forward under the crest and keep only the mass
//    transport after it. Detail is evaluated at the rest position a = x - sum D (a domain deformation, p -> rest position).
//  - What the closed form can't keep (displacement left by waves whose height changed or that have gone, the foam itself)
//    lives in a world-aligned foam grid (FOAM_CS, 1024 x 512 over the surf zone) advected each frame semi-Lagrangian
//    (Stam 1999) by the same u, with sources (lip landing, roller, bore front), decay and age: r = residual material
//    offset, g = foam thickness, b = foam age, a = churn. The residual is advected with the analytic D removed, so the
//    steep face (finer than a grid cell) is resolved by the closed form, not the grid.
//  - Foam texture: multi-scale Worley cells (Worley 1996) evaluated in material coordinates (texture advection in the sense
//    of Max and Becker 1995 and Neyret 2003, but with the exact map instead of a regenerated one, so it never needs a
//    blend and never smears); cells thin, open into holes and pop as the advected density decays (lace, Darles et al. 2011
//    survey); per-bubble dome normals and twinkling glints; pixel-footprint filtering of every scale.
//  - Whitewater roller: the mound's noise is sampled in a frame rotating about the roller axis (two phases half a period
//    apart, as in a flow-map blend), so the lumps tumble over the front with the wave instead of sliding through it.
//  - Particles (spray, mist, surface foam blobs, sub-surface bubbles) ride the same velocity field.
export const NCW = 256, MAXW = 4;

const HEAD = /* wgsl */`
const PI = 3.14159265;
const G = 9.81;
const NC = ${NCW}u;
struct PU {
  res: vec4f, camPos: vec4f, camFwd: vec4f, camRight: vec4f, camUp: vec4f,
  sun: vec4f, sunCol: vec4f, amb: vec4f,
  wave: vec4f,    // Hs (m), c (m/s), beach slope, shoreline x
  wave2: vec4f,   // wave slots, ZL (m), tide (m), lip bias (m)
  look: vec4f,    // foam, spray, translucency, chop
  look2: vec4f,   // clarity, hue, exposure, haze
  look3: vec4f,   // cloud, stake z, wind (-1 onshore .. 1 offshore), debug
  grid2: vec4f,   // -, -, dt (s), particle count
  pz: vec4f,      // -, -, feature count, particle size
  emit: vec4f,    // emitter count, spawn count, ring head, random seed
  wnd: vec4f,     // wind velocity (m/s) x, y, z, gust
  feat: array<vec4f, 12>,
  fg0: vec4f,     // foam grid: x0, z0, dx, dz (m)
  fg1: vec4f,     // foam grid: NX, NZ, foam lifetime (s), bubble size
  fg2: vec4f,     // foam grid step: reset, previous wave count, dt (s), seed
};
fn hash12(p: vec2f) -> f32 { var p3 = fract(vec3f(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
fn hash22(p: vec2f) -> vec2f { var p3 = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1030, 0.0973)); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.xx + p3.yz) * p3.zy); }
fn hash13(p: vec3f) -> f32 { var p3 = fract(p * 0.1031); p3 += dot(p3, p3.zyx + 31.32); return fract((p3.x + p3.y) * p3.z); }
fn vnoise2(p: vec2f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash12(i), hash12(i + vec2f(1.0, 0.0)), u.x), mix(hash12(i + vec2f(0.0, 1.0)), hash12(i + vec2f(1.0, 1.0)), u.x), u.y);
}
fn vnoise3(p: vec3f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  let a = mix(mix(hash13(i), hash13(i + vec3f(1.0, 0.0, 0.0)), u.x), mix(hash13(i + vec3f(0.0, 1.0, 0.0)), hash13(i + vec3f(1.0, 1.0, 0.0)), u.x), u.y);
  let b = mix(mix(hash13(i + vec3f(0.0, 0.0, 1.0)), hash13(i + vec3f(1.0, 0.0, 1.0)), u.x), mix(hash13(i + vec3f(0.0, 1.0, 1.0)), hash13(i + vec3f(1.0, 1.0, 1.0)), u.x), u.y);
  return mix(a, b, u.z);
}
fn fbm2(p: vec2f, o: i32) -> f32 {
  var a = 0.5; var s = 0.0; var q = p; var n = 0.0;
  for (var i = 0; i < o; i++) { s += a * vnoise2(q); n += a; q = mat2x2f(1.6, 1.2, -1.2, 1.6) * q + vec2f(3.1, 1.7); a *= 0.5; }
  return s / n;
}
`;

const BED = /* wgsl */`
fn bedY(x: f32, z: f32) -> f32 {
  let s = U.wave.z; let sx0 = U.wave.w;
  var y = s * (x - sx0);
  let n = i32(U.pz.z);
  for (var i = 0; i < n; i++) {
    let a = U.feat[i * 2]; let b = U.feat[i * 2 + 1];
    if (a.x < 0.5) {
      let xz = a.y + b.z * (z - a.z); let lift = max(s * (sx0 - xz) - a.w, 0.0);
      let q = (x - xz) / b.x; let r = (z - a.z) / b.y;
      y += lift * exp(-q * q) * exp(-r * r * r * r);
    } else if (a.x < 1.5) {
      let lift = max(s * (sx0 - a.y) - a.w, 0.0);
      let q = (x - a.y) / b.x; let r = (z - a.z) / b.y;
      y += lift * exp(-q * q - r * r);
    } else {
      let e = clamp((x - a.y) / 40.0, 0.0, 1.0);
      y -= a.w / (1.0 + exp((z - a.z) / b.y)) * (1.0 - e * e * (3.0 - 2.0 * e));
    }
  }
  return y;
}
`;

// crest state: WV[(w*NC + i)*3 + r]
//   r0 = (X m, H m, tl (sqrt(H/g)), beta), r1 = (td, tc, lip root frac, lip tip frac), r2 = (amp, nuance, cls, peel dir)
// WH[w*2] = (zero z, dz, Xmin - reach, Xmax + reach), WH[w*2+1] = (active, Hmax, seed, -)
const WATER = /* wgsl */`
struct Sp { X: f32, H: f32, tl: f32, be: f32, td: f32, tc: f32, lf: f32, lt: f32, amp: f32, nu: f32, cls: f32, pdir: f32 };
fn cr4(a: vec4f, b: vec4f, c: vec4f, d: vec4f, t: f32) -> vec4f {
  // uniform cubic B-spline: C2 along the crest, so reflections on the tube wall show no rings at the samples
  let s = 1.0 - t; let t2 = t * t; let t3 = t2 * t;
  return (a * (s * s * s) + b * (3.0 * t3 - 6.0 * t2 + 4.0) + c * (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) + d * t3) / 6.0;
}
fn rowAt(w: u32, i: i32, r: u32) -> vec4f { let k = u32(clamp(i, 0, i32(NC) - 1)); return WV[(w * NC + k) * 3u + r]; }
fn secP(w: u32, z: f32) -> Sp {
  let h = WH[w * 2u];
  let x = clamp((z - h.x) / h.y, 0.0, f32(NC - 1u));
  let i = i32(floor(x)); let f = x - f32(i);
  let a = cr4(rowAt(w, i - 1, 0u), rowAt(w, i, 0u), rowAt(w, i + 1, 0u), rowAt(w, i + 2, 0u), f);
  let b = cr4(rowAt(w, i - 1, 1u), rowAt(w, i, 1u), rowAt(w, i + 1, 1u), rowAt(w, i + 2, 1u), f);
  let c = cr4(rowAt(w, i - 1, 2u), rowAt(w, i, 2u), rowAt(w, i + 1, 2u), rowAt(w, i + 2, 2u), f);
  var s: Sp;
  s.X = a.x; s.H = max(a.y, 0.05); s.tl = a.z; s.be = clamp(a.w, 0.0, 1.0);
  s.td = max(b.x, 0.3); s.tc = max(b.y, 0.3); s.lf = max(b.z, 0.01); s.lt = max(b.w, 0.008);
  s.amp = max(c.x, 0.0); s.nu = c.y; s.cls = c.z; s.pdir = c.w;
  return s;
}
struct Gm { A: f32, uc: f32, wb: f32, wf: f32, cav: f32, a: f32, bu: f32, bl: f32, cu: f32, cv: f32, psT: f32, th0: f32, thT: f32,
            mh: f32, mu: f32, mw: f32, post: f32, tau: f32, bore: f32, pre: f32 };
fn geom(s: Sp, z: f32) -> Gm {
  var g: Gm;
  let tl = s.tl; let td = s.td; let tc = s.tc; let be = s.be;
  let tau = clamp(tl / td, 0.0, 1.0);
  let pre = smoothstep(-7.0, 0.0, tl);
  let post = clamp((tl - td) / tc, 0.0, 1.0);
  let bore = smoothstep(td + tc, td + tc + 6.0, tl);
  let strong = smoothstep(0.18, 0.55, be);
  g.tau = tau; g.post = post; g.bore = bore; g.pre = pre;
  g.A = s.amp * (1.0 - 0.32 * bore);
  g.uc = -(0.22 * strong * smoothstep(0.0, 1.0, tau) + 0.12 * post * strong);
  g.wb = mix(2.4, 1.3, pre) + 1.4 * bore;
  g.wf = mix(mix(1.9, mix(0.55, 0.30, be), pre), 0.30, bore);
  // cavity and lip
  g.cav = smoothstep(0.0, 0.12, tl) * smoothstep(0.1, 0.3, be) * (1.0 - smoothstep(0.75, 1.0, post));
  g.th0 = s.lf * (1.0 + 1.2 * post);
  g.thT = s.lt * (1.0 + 2.0 * post);
  let grow = smoothstep(0.0, 0.8, tau);
  let top = (0.95 * g.A - g.th0) * (1.0 - 0.45 * post);
  let hgt = max(top - 0.03, 0.05);
  g.bu = 0.5 * hgt * mix(0.32, 1.0, be) * mix(0.45, 1.0, grow) * (1.0 + 0.08 * s.nu) * pow(1.0 - post, 0.8) + 0.004;
  g.a = g.bu * mix(1.0, 1.18, be);
  g.cv = top - g.bu;
  g.bl = max(g.cv - 0.02, g.bu);
  g.cu = g.uc + 0.08 + 0.85 * g.a;
  // the tip: from the crest, over the front and down to the water; ripples along the lip (seeded, smooth in z)
  let reach = mix(PI * 0.5 + 0.9, PI * 1.5 - 0.2, strong);
  let rip = (vnoise2(vec2f(z * 0.55 + s.nu * 7.0, 3.1)) - 0.5) * 0.22 + (vnoise2(vec2f(z * 1.7, 9.4)) - 0.5) * 0.08;
  g.psT = mix(PI * 0.5 + 0.1, reach, pow(smoothstep(0.0, 1.0, tau), 0.85)) + rip * tau * (1.0 - post);
  // whitewater: the touchdown plume and the collapse (strong), the spill roller (weak), then the bore roller
  let rise = smoothstep(td - 0.2, td + 0.7 * tc, tl);
  let riseS = smoothstep(0.0, 2.5, tl);
  let ui = g.cu + 0.6 * g.a;
  g.mh = g.A * (strong * 1.25 * rise + (1.0 - strong) * 0.42 * riseS) * (1.0 - 0.62 * bore);
  g.mu = mix(mix(g.uc + 0.2 * g.wf, ui - 0.2, strong * rise), g.uc + 0.15, bore);
  g.mw = g.A * mix(mix(0.45, 0.8, strong * rise), 0.55, bore);
  return g;
}
fn smin(a: f32, b: f32, k: f32) -> f32 { let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0); return mix(b, a, h) - k * h * (1.0 - h); }
fn ellD(q: vec2f, ab: vec2f) -> f32 {
  let k0 = length(q / ab); let k1 = length(q / (ab * ab));
  return k0 * (k0 - 1.0) / max(k1, 1e-5);
}
// (water distance, mound distance, lip weight, psi) in Hb units
fn sdfSec(u: f32, v: f32, g: Gm, p: vec3f, H: f32) -> vec4f {
  let du = u - g.uc;
  let w = select(g.wb, g.wf, du > 0.0);
  let e = exp(-(du / w) * (du / w));
  let eta = g.A * e - 0.05 * g.A * exp(-(du / (3.0 * w)) * (du / (3.0 * w)));
  let deta = g.A * e * (-2.0 * du / (w * w));
  var d = (v - eta) / sqrt(1.0 + deta * deta);
  var lipw = 0.0; var psi = 0.0;
  if (g.cav > 0.01) {
    let q = vec2f(u - g.cu, v - g.cv);
    let bb = select(g.bl, g.bu, q.y > 0.0);
    // the cavity grows from nothing as cav rises (at a section's edge along the crest and at the first throw);
    // holding it at 0.6 size until cav hit 0.01 cut the tube off in a flat end cap
    let ck = mix(0.6, 1.0, g.cav) * smoothstep(0.01, 0.45, g.cav);
    let ab = max(vec2f(g.a, bb) * ck, vec2f(1e-3));
    // roughness in the throat
    let de0 = ellD(q, ab);
    let de = de0 + (vnoise3(mat3x3f(0.8, 0.36, -0.48, -0.6, 0.48, -0.64, 0.0, 0.8, 0.6) * (p / H) * 7.0) - 0.5) * 0.006 * (1.0 - smoothstep(0.0, 0.08, abs(de0)));
    d = max(d, -de);
    psi = PI - atan2(q.y / ab.y, q.x / ab.x);
    var lip = 1e3;
    if (psi > 0.8 && psi < g.psT) {
      let th = mix(g.th0, g.thT, smoothstep(PI * 0.5, max(g.psT, PI * 0.5 + 0.05), psi));
      lip = abs(de - 0.5 * th) - 0.5 * th;
    }
    let ft = PI - g.psT;
    let bt = select(g.bl, g.bu, sin(ft) > 0.0) * ck;
    let ct = vec2f(g.cu + (ab.x + 0.5 * g.thT) * cos(ft), g.cv + (bt + 0.5 * g.thT) * sin(ft));
    lip = smin(lip, length(vec2f(u, v) - ct) - 0.55 * g.thT * smoothstep(0.01, 0.3, g.cav), 0.006);
    lipw = smoothstep(0.02, -0.01, lip - d);
    d = smin(d, lip, 0.025);
  }
  var dm = 1e3;
  if (g.mh > 0.01) {
    // the dense body sits lower (0.85 of the whitewater height); the mist and spray above it stand to the full height
    let mhd = 0.85 * g.mh;
    let qm = vec2f((u - g.mu) / g.mw, v / mhd);
    dm = (length(qm) - 1.0) * min(g.mw, mhd);
    if (dm < 0.6 * g.mh) {
      // the roller tumbles: noise sampled in a frame turning about the roller axis (top forward, toe back), two phases
      // half a period apart so the lumps re-form instead of turning like a wheel
      let t = U.res.z; let per = 1.3;
      let om = 0.35 * U.wave.y / (H * max(0.5 * g.mh, 0.1));
      let rq = vec2f(u - g.mu, v - 0.45 * g.mh);
      var nn = 0.0;
      for (var k = 0; k < 2; k++) {
        let tk = t / per + 0.5 * f32(k); let ph = fract(tk); let id = floor(tk);
        let an = om * ph * per; let ca = cos(an); let sa = sin(an);
        let r2 = vec2f(ca * rq.x - sa * rq.y, sa * rq.x + ca * rq.y);
        let q3 = vec3f(r2.x, r2.y, p.z / H) / 0.3 + vec3f(id * 7.31, id * 3.17, id * 5.3 + f32(k) * 11.0);
        let n1 = 1.0 - abs(vnoise3(q3) * 2.0 - 1.0);
        let n2 = 1.0 - abs(vnoise3(q3 * 2.3 + vec3f(5.1, 2.7, 1.3)) * 2.0 - 1.0);
        nn += (n1 * 0.62 + n2 * 0.38) * (1.0 - abs(ph * 2.0 - 1.0));
      }
      dm -= (nn - 0.42) * 0.75 * g.mh * smoothstep(-0.2, 0.15, v);
    }
    d = smin(d, dm, 0.05);
  }
  return vec4f(d, dm, lipw, psi);
}
var<private> gFar: bool = true;
var<private> gW: i32 = -1;
fn fWater4(p: vec3f) -> vec4f {
  var best = vec4f(p.y, 1e3, 0.0, 0.0);
  gFar = true; gW = -1;
  let nw = u32(U.wave2.x);
  for (var w = 0u; w < nw; w++) {
    let h = WH[w * 2u]; let h2 = WH[w * 2u + 1u];
    if (h2.x < 0.5 || p.x < h.z || p.x > h.w) { continue; }
    let s = secP(w, p.z);
    let u = (p.x - s.X) / s.H;
    if (u < -7.0 || u > 6.0) { continue; }
    gFar = false;
    let g = geom(s, p.z);
    let r = sdfSec(u, p.y / s.H, g, p, s.H);
    let dw = r.x * s.H * 0.8;
    if (dw < best.x) { best = vec4f(dw, r.y * s.H, r.z, r.w); gW = i32(w); }
  }
  return best;
}
fn fWater(p: vec3f) -> f32 { return fWater4(p).x; }
// the Lagrangian map of one wave (see the header)
fn erfA(x: f32) -> f32 {
  let a = abs(x); let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return select(-y, y, x >= 0.0);
}
// int_x^inf exp(-(t / w)^2) dt, w = wf ahead of the crest (t > 0), wb behind it
fn gTail(x: f32, wf: f32, wb: f32) -> f32 {
  if (x >= 0.0) { return 0.886226925 * wf * (1.0 - erfA(x / wf)); }
  return 0.886226925 * (wf + wb * erfA(-x / wb));
}
struct WF { D: f32, u: f32, src: f32, turb: f32 };
// D: forward displacement (m) the wave has given the water at x so far; u: surface velocity (m/s);
// src: foam made per second (roller, lip landing); turb: churn
fn waveFlow(w: u32, x: f32, z: f32) -> WF {
  var o = WF(0.0, 0.0, 0.0, 0.0);
  let h = WH[w * 2u]; let h2 = WH[w * 2u + 1u];
  if (h2.x < 0.5 || x > h.w) { return o; }
  let s = secP(w, z); let g = geom(s, z);
  let uu = (x - s.X) / s.H; let du = uu - g.uc;
  let ws = select(g.wb, g.wf, du > 0.0);
  let eta = s.H * g.A * (exp(-(du / ws) * (du / ws)) - 0.05 * exp(-(du / (3.0 * ws)) * (du / (3.0 * ws))));
  let hd = max(-bedY(s.X, z), 0.5 * s.H);
  o.D = s.H * s.H / hd * g.A * (gTail(du, g.wf, g.wb) - 0.05 * gTail(du, 3.0 * g.wf, 3.0 * g.wb));
  o.u = U.wave.y * eta / (hd + max(eta, -0.5 * hd));
  if (g.mh > 0.01 || g.cav > 0.05) {
    let strong = smoothstep(0.18, 0.55, s.be);
    let rol = exp(-pow((uu - g.mu - 0.25 * g.mw) / max(g.mw, 0.05), 2.0)) * smoothstep(0.0, 0.3, g.mh / max(g.A, 0.05));
    let land = smoothstep(s.td - 0.15, s.td + 0.1, s.tl) * (1.0 - smoothstep(s.td + 0.5 * s.tc, s.td + 1.2 * s.tc, s.tl));
    let imp = strong * land * exp(-pow((uu - (g.cu + 0.6 * g.a)) / 0.35, 2.0));
    o.src = 2.2 * rol * (1.0 - 0.5 * g.bore) + 9.0 * imp;
    o.turb = max(rol * (1.0 - 0.5 * g.bore), imp);
  }
  return o;
}
`;

export const SCENE_P = HEAD + /* wgsl */`
@group(0) @binding(0) var<uniform> U: PU;
@group(0) @binding(1) var<storage, read> WV: array<vec4f>;
@group(0) @binding(2) var<storage, read> WH: array<vec4f>;
@group(0) @binding(3) var skyT: texture_2d<f32>;
@group(0) @binding(4) var sampW: sampler;
@group(0) @binding(5) var FG: texture_2d<f32>;
${BED}
${WATER}
const SIG_W = vec3f(0.42, 0.09, 0.065);
// the foam grid at a world point (bilinear; outside: no foam, no residual)
fn fgAt(x: f32, z: f32) -> vec4f {
  let N = vec2i(U.fg1.xy);
  let fx = (x - U.fg0.x) / U.fg0.z - 0.5; let fz = (z - U.fg0.y) / U.fg0.w - 0.5;
  if (fx < -0.5 || fz < -0.5 || fx > f32(N.x) - 0.5 || fz > f32(N.y) - 0.5) { return vec4f(0.0, 0.0, 40.0, 0.0); }
  let i = vec2i(floor(vec2f(fx, fz))); let f = vec2f(fx, fz) - vec2f(i);
  let a = textureLoad(FG, clamp(i, vec2i(0), N - 1), 0); let b = textureLoad(FG, clamp(i + vec2i(1, 0), vec2i(0), N - 1), 0);
  let c = textureLoad(FG, clamp(i + vec2i(0, 1), vec2i(0), N - 1), 0); let d = textureLoad(FG, clamp(i + vec2i(1, 1), vec2i(0), N - 1), 0);
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
// material x of a surface point: rest position = x + residual - displacement of the waves in flight
fn matX(x: f32, z: f32, res: f32) -> f32 {
  var D = 0.0; let nw = u32(U.wave2.x);
  for (var w = 0u; w < nw; w++) { D += waveFlow(w, x, z).D; }
  return x + res - D;
}
struct Wy { f1: f32, f2: f32, id: f32, d: vec2f };
// Worley cells; wob jiggles the feature points (fresh churning foam)
fn worley(p: vec2f, wob: f32, t: f32) -> Wy {
  let i = floor(p); let f = p - i;
  var o: Wy; o.f1 = 9.0; o.f2 = 9.0; o.id = 0.0; o.d = vec2f(0.0);
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let c = vec2f(f32(x), f32(y)); let h = hash22(i + c);
      var jp = h;
      if (wob > 0.01) { jp += wob * 0.16 * vec2f(sin(t * (2.0 + 3.0 * h.x) + 6.28 * h.y), cos(t * (1.7 + 3.0 * h.y) + 6.28 * h.x)); }
      let r = c + clamp(jp, vec2f(0.04), vec2f(0.96)) - f;
      let d = dot(r, r);
      if (d < o.f1) { o.f2 = o.f1; o.f1 = d; o.id = h.x * 0.6 + h.y * 0.4; o.d = r; } else if (d < o.f2) { o.f2 = d; }
    }
  }
  o.f1 = sqrt(o.f1); o.f2 = sqrt(o.f2);
  return o;
}
struct FP { a: f32, sh: f32, nb: vec2f, gl: f32 };
// bubbly foam at material point m (metres): F thickness (advected), age (s), churn, pixel footprint (m)
fn foamPat(m: vec2f, F: f32, age: f32, turb: f32, pix: f32) -> FP {
  var o: FP;
  let t = U.res.z; let bs = U.fg1.w;
  let D = clamp(F * 0.38, 0.0, 1.0);
  let lace = smoothstep(3.0, 16.0, age) * (1.0 - D);
  // two warps: the slow one bends the patches, the fast one (0.6 m) curls every cell wall so no edge stays straight
  let wq0 = m + (vec2f(vnoise2(m * 0.45), vnoise2(m * 0.45 + 7.3)) - 0.5) * 1.8;
  let wq = wq0 + (vec2f(vnoise2(m * 1.7 + 3.1), vnoise2(m * 1.7 + 11.4)) - 0.5) * 0.6;
  // patches and branching threads (1.7 m cells): holes open from the cell centres as the foam thins
  let S1 = 1.7 * mix(1.0, bs, 0.4);
  let w1 = worley(wq / S1, turb * 0.5, t * 0.5);
  let l1 = clamp(S1 / (pix * 5.0) - 0.2, 0.0, 1.0);
  // a second, finer cell layer (0.75 m) for the lumps of thick foam and the branches between the big holes
  let w1b = worley(wq / (S1 * 0.45) + 9.1, turb, t * 0.7);
  let nA = vnoise2(wq * 0.9 + 4.0); let nB = vnoise2(wq * 2.3 + 1.0);
  // hole size varies smoothly (a per-cell value would jump at the cell wall and cut holes along straight lines)
  let hole = (1.0 - D) * (0.4 + 0.5 * vnoise2(wq / S1 * 0.8 + 5.3)) + 0.22 * lace + (nA - 0.5) * 0.25 + 0.06 * (1.0 - D);
  // hole rims are crisp (a bubble wide), softened only by the pixel footprint
  let he = max(0.03, 1.5 * pix / S1);
  let keep1 = smoothstep(hole - he, hole + he, w1.f1 + (nB - 0.5) * 0.18);
  let wall1 = w1.f2 - w1.f1;
  // threads of uneven, beaded width, broken in places (branching lace, not a net)
  let bead = vnoise2(wq * 5.5 + 2.7);
  // a thread is a rope of bubbles several cm wide, never a hairline (hairlines over dark water read as cracked ice)
  let tw1 = (0.05 + 0.1 * D + 0.05 * (1.0 - lace)) * (0.5 + 1.0 * nA) * (0.5 + 1.0 * bead);
  let thrA = smoothstep(tw1, tw1 * 0.5, wall1) * smoothstep(0.35, 0.62, nB) * smoothstep(0.15, 0.5, F) * smoothstep(0.035, 0.07, tw1);
  let tw1b = 0.12 * (0.5 + nB) * (0.5 + bead);
  let thrB = smoothstep(tw1b, tw1b * 0.5, w1b.f2 - w1b.f1) * smoothstep(0.55, 0.78, nA) * smoothstep(0.08, 0.12, tw1b) * 0.85;
  let thr = max(thrA, thrB) * smoothstep(0.06, 0.35, F);
  var c1 = max(keep1, thr);
  c1 = mix(clamp(1.0 - hole * hole * 2.2, 0.08, 1.0) * smoothstep(0.0, 0.1, F), c1, l1);
  // bubbles (5-15 cm): domes with bright walls; they pop as the foam thins
  let S2 = 0.11 * bs;
  let w2 = worley(wq / S2 + 3.1, turb, t);
  let l2 = clamp(S2 / (pix * 3.0) - 0.2, 0.0, 1.0);
  let wall2 = w2.f2 - w2.f1;
  let dome2 = smoothstep(0.0, 0.4, wall2);
  // bubbles pop in clusters (a popped bubble takes most of its wall with it), so the thinning foam opens in ragged holes
  let pid = w2.id * 0.6 + (vnoise2(wq * 1.7 + 2.0) - 0.5) * 0.9 + 0.2;
  let pop2 = smoothstep(D * 1.1 + 0.08, D * 1.1 + 0.2, pid) * (1.0 - D) * l2;
  let c2 = 1.0 - pop2 * (0.75 + 0.25 * smoothstep(0.08, 0.3, wall2));
  // small bubbles (1-4 cm): normals, glints, a few popping
  let S3 = 0.028 * bs;
  let w3 = worley(wq / S3 + 7.7, turb * 1.5, t * 1.3);
  let l3 = clamp(S3 / (pix * 3.0) - 0.2, 0.0, 1.0);
  let dome3 = smoothstep(0.0, 0.35, w3.f2 - w3.f1);
  let pop3 = smoothstep(D + 0.25, D + 0.35, w3.id) * (1.0 - D) * 0.7 * l3;
  o.a = clamp(c1 * c2 * (1.0 - pop3) * (1.0 - exp(-5.0 * F)), 0.0, 1.0);
  // thick foam self-shadows into its cells, thin walls are bright
  o.sh = mix(1.0, mix(0.8, 0.9, 1.0 - D) + 0.2 * (1.0 - dome2) - 0.12 * w2.id, l2) * mix(1.0, 0.85 + 0.15 * (1.0 - dome3), l3);
  o.nb = -w2.d * 1.4 * dome2 * l2 - w3.d * 0.9 * dome3 * l3 - w1b.d * 0.9 * D * smoothstep(0.0, 0.5, w1b.f2 - w1b.f1);
  o.sh *= mix(1.0, 0.55 + 0.45 * smoothstep(0.0, 0.45, w1b.f2 - w1b.f1) + 0.15 * (nB - 0.5), D);
  let tw = pow(0.5 + 0.5 * sin(t * (4.0 + 9.0 * w3.id) + 40.0 * w3.id), 24.0) * smoothstep(0.4, 0.08, w3.f1) * l3
         + 0.5 * pow(0.5 + 0.5 * sin(t * (2.0 + 5.0 * w2.id) + 30.0 * w2.id), 30.0) * smoothstep(0.3, 0.05, w2.f1) * l2;
  o.gl = tw * (0.4 + 0.6 * D) * o.a;
  return o;
}
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
fn skyL(d: vec3f) -> vec3f {
  let el = asin(clamp(d.y, -1.0, 1.0)); let az = atan2(d.x, d.z);
  let v = sqrt(clamp((el + 0.15) / (PI * 0.5 + 0.15), 0.0, 1.0));
  return textureSampleLevel(skyT, sampW, vec2f(az / (2.0 * PI) + 0.5, 1.0 - v), 0.0).rgb;
}
fn sunDisc(d: vec3f) -> vec3f { return U.sunCol.rgb * U.sun.w * smoothstep(0.999986, 0.999992, dot(d, U.sun.xyz)); }
fn fBed(p: vec3f) -> f32 { return (p.y - bedY(p.x, p.z)) * 0.8; }
fn nW(p: vec3f, e: f32) -> vec3f {
  let k = vec2f(1.0, -1.0);
  return normalize(k.xyy * fWater(p + k.xyy * e) + k.yyx * fWater(p + k.yyx * e) + k.yxy * fWater(p + k.yxy * e) + k.xxx * fWater(p + k.xxx * e));
}
fn nBed(p: vec3f) -> vec3f {
  let e = 0.15;
  return normalize(vec3f(bedY(p.x - e, p.z) - bedY(p.x + e, p.z), 2.0 * e, bedY(p.x, p.z - e) - bedY(p.x, p.z + e)));
}
struct Hit { t: f32, k: i32 };
fn march(ro: vec3f, rd: vec3f, tmax: f32, under: bool) -> Hit {
  let yTop = U.wave.x * 2.4 + 0.6;
  var t = 0.0;
  if (!under && ro.y > yTop) { if (rd.y >= 0.0) { return Hit(tmax, 0); } t = (ro.y - yTop) / -rd.y; }
  for (var i = 0; i < 240; i++) {
    if (t > tmax) { break; }
    let p = ro + rd * t;
    if (!under && p.y > yTop && rd.y > 0.0) { break; }
    var fw = fWater(p);
    let far = gFar;
    if (under) { fw = -fw; }
    let fb = fBed(p);
    let eps = 0.0012 + 0.0009 * t;
    if (fb < eps) { return Hit(t, 2); }
    if (fw < eps) { return Hit(t, 1); }
    var st = fw * 0.75;
    if (far) { st = max(st, fw / (abs(rd.y) + 0.25)); }
    t += min(st, max(fb, eps));
  }
  return Hit(tmax, 0);
}
fn stakes(ro: vec3f, rd: vec3f, tmax: f32) -> vec3f {
  var best = vec3f(-1.0, 0.0, 0.0);
  let zs = U.look3.y; let r = 0.07; let a = rd.x * rd.x + rd.z * rd.z;
  if (a < 1e-8) { return best; }
  var tb = tmax;
  for (var k = 0; k < 15; k++) {
    let xk = -250.0 + 25.0 * f32(k);
    let oc = vec2f(ro.x - xk, ro.z - zs);
    let b = dot(oc, rd.xz); let c = dot(oc, oc) - r * r; let disc = b * b - a * c;
    if (disc < 0.0) { continue; }
    let t = (-b - sqrt(disc)) / a;
    if (t <= 0.0 || t >= tb) { continue; }
    let y = ro.y + rd.y * t;
    if (y < bedY(xk, zs) || y > 4.5 - U.wave2.z) { continue; }
    tb = t; best = vec3f(t, xk, y);
  }
  return best;
}
fn ggx(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: f32) -> f32 {
  let hv = normalize(v + l);
  let nl = max(dot(n, l), 0.0); let nv = max(dot(n, v), 1e-4); let nh = max(dot(n, hv), 0.0); let vh = max(dot(v, hv), 0.0);
  let a = rough * rough; let a2 = a * a; let dd = nh * nh * (a2 - 1.0) + 1.0;
  let D = a2 / (PI * dd * dd);
  let vis = 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2) + 1e-5);
  return min(D * vis * (f0 + (1.0 - f0) * pow(1.0 - vh, 5.0)) * nl, 60.0);
}
fn waterSigma() -> vec3f { return SIG_W / U.look2.x + vec3f(0.03, 0.035, 0.04) / U.look2.x; }
// green near shore with sand in suspension (yellow-green), bluer outside
fn scatCol(x: f32) -> vec3f {
  let base = mix(vec3f(0.06, 0.45, 0.40), vec3f(0.035, 0.26, 0.52), U.look2.y);
  let sandy = smoothstep(U.wave.w - 140.0, U.wave.w - 30.0, x);
  return mix(base, vec3f(0.20, 0.46, 0.30), sandy * 0.55);
}
fn shadeSand(p: vec3f, rd: vec3f, depth: f32) -> vec3f {
  let L = U.sun.xyz; let q = p.xz;
  let rip = sin(q.x * 7.0 + fbm2(q * 0.35, 3) * 9.0) * smoothstep(0.1, 0.6, depth + 0.2);
  let nb = nBed(p);
  let n = normalize(nb + vec3f(rip * 0.08, 0.0, fbm2(q * 2.0, 2) * 0.06 - 0.03));
  let wet = 1.0 - smoothstep(0.05, 0.6, p.y);
  let alb = mix(vec3f(0.62, 0.53, 0.40), vec3f(0.33, 0.27, 0.20), wet) * (0.85 + 0.3 * fbm2(q * 1.3, 3));
  let sunL = U.sunCol.rgb * max(dot(n, L), 0.0);
  var c: vec3f;
  if (depth > 0.0) {
    let sg = waterSigma(); let Ls = depth / max(L.y, 0.15);
    let cq = q * 0.9 + vec2f(U.res.z * 0.35, U.res.z * 0.2);
    let ca = 1.0 - abs(vnoise2(cq) * 2.0 - 1.0); let cb = 1.0 - abs(vnoise2(cq * 1.7 + 3.0) * 2.0 - 1.0);
    let caus = 0.55 + 1.4 * pow(ca * cb, 3.0) * smoothstep(4.0, 0.3, depth);
    c = alb * (sunL * exp(-sg * Ls) * caus + U.amb.rgb * exp(-sg * depth) * 0.8);
  } else {
    c = alb * (sunL + U.amb.rgb);
    let V = -rd;
    c += U.sunCol.rgb * PI * ggx(n, V, L, 0.25, 0.02) * wet * 0.5;
    c = mix(c, skyL(reflect(rd, n)), wet * 0.25 * pow(1.0 - max(dot(n, V), 0.0), 3.0));
  }
  return c;
}
fn shadeStake(p: vec3f, xk: f32) -> vec3f {
  let n = normalize(vec3f(p.x - xk, 0.0, p.z - U.look3.y));
  let ya = p.y + U.wave2.z;
  var alb = select(vec3f(0.70, 0.08, 0.05), vec3f(0.80, 0.80, 0.76), fract(ya) < 0.5);
  if (abs(ya - round(ya)) < 0.03) { alb = vec3f(0.05); }
  return alb * (U.sunCol.rgb * max(dot(n, U.sun.xyz), 0.0) + U.amb.rgb);
}
struct WS { col: vec3f, tr: vec3f, exit: vec3f, thin: bool, foam: f32 };
fn shadeWater(p: vec3f, rd: vec3f, allowThin: bool, t: f32) -> WS {
  var o: WS; o.thin = false; o.tr = vec3f(0.0); o.exit = p; o.foam = 0.0;
  let F4 = fWater4(p);
  // the wave this point belongs to: the nearest surface, or, on the flat water inside a wave's window (where the plane
  // and the wave's own surface trade places from pixel to pixel), that wave all the same, so its foam terms (scars,
  // crest foam) don't switch on and off in patches with straight edges; they fade out over the ends of the window
  var wi = gW;
  if (wi < 0) {
    for (var w = 0u; w < u32(U.wave2.x); w++) {
      let h = WH[w * 2u]; let h2 = WH[w * 2u + 1u];
      if (h2.x < 0.5 || p.x < h.z || p.x > h.w) { continue; }
      let s = secP(w, p.z); let uw = (p.x - s.X) / s.H;
      if (uw > -7.0 && uw < 6.0) { wi = i32(w); break; }
    }
  }
  var H = U.wave.x; var g: Gm; var sp: Sp; var u = 0.0; var v = 0.0; var onW = 0.0;
  if (wi >= 0) { sp = secP(u32(wi), p.z); H = sp.H; g = geom(sp, p.z); u = (p.x - sp.X) / H; v = p.y / H; onW = smoothstep(-7.0, -5.5, u) * smoothstep(6.0, 4.5, u); }
  var n = nW(p, 0.006 * H + 0.0006 * t);
  if (dot(n, rd) > 0.0) { n = -n; }
  let sc = scatCol(p.x);
  // material coordinates of this point (metres, rest position): the body by the Lagrangian map, the jet by the fraction
  // along it (the same water from root to tip, stretching as it is thrown)
  let lipw = F4.z * onW;
  let fg = fgAt(p.x, p.z);
  var mm = vec2f(matX(p.x, p.z, fg.x), p.z);
  if (lipw > 0.01) {
    let xc = sp.X + g.uc * H;
    let fj = clamp((F4.w - 0.8) / max(g.psT - 0.8, 0.1), 0.0, 1.2);
    mm = mix(mm, vec2f(matX(xc, p.z, fgAt(xc, p.z).x) + fj * 2.0 * H, p.z), lipw);
  }
  // pixel footprint on the surface
  let pix = (0.0015 + 2.0 * t * U.camPos.w / U.res.y) / max(abs(dot(n, rd)), 0.25);
  // chop and wind texture in material coordinates (the ripples travel through the water at their own speed, sqrt(g k))
  let ch = U.look.w * (1.0 - smoothstep(30.0, 160.0, t)) * (1.0 + 0.6 * max(-U.look3.z, 0.0));
  if (ch > 0.0) {
    let q = mm;
    var gg = vec2f(0.0);
    for (var i = 0; i < 5; i++) {
      let fq = f32(i); let dir = vec2f(cos(fq * 1.9 + 0.4), sin(fq * 1.9 + 0.4)); let k = 2.2 * pow(1.7, fq);
      let ph = dot(q, dir) * k + U.res.z * sqrt(G * k) + fbm2(q * 0.4 + fq, 2) * 6.0;
      gg += dir * cos(ph) * (0.16 / pow(1.6, fq)) * clamp(6.2832 / (k * pix * 4.0) - 0.3, 0.0, 1.0);
    }
    let wr = vnoise2(q * vec2f(9.0, 3.0)) - 0.5;
    n = normalize(n + vec3f(gg.x, 0.0, gg.y) * ch * 0.5 + vec3f(wr, 0.0, wr * 0.5) * 0.12 * abs(U.look3.z) * ch);
  }
  // face streaks: fixed in the water, so the face's own stretching (the surface is drawn up the face and over the lip)
  // pulls them into lines; nothing slides
  let onFace = onW * smoothstep(0.1, 0.35, v) * (1.0 - g.post) * g.pre;
  if (onFace > 0.0) {
    let k = vec2f(4.5, 0.9);
    let sk = fbm2(vec2f(mm.y, mm.x) * k, 3); let sk2 = fbm2(vec2f(mm.y + 0.08, mm.x) * k, 3);
    let skp = smoothstep(0.35, 0.75, vnoise2(vec2f(mm.y * 0.18, mm.x * 0.25 + 5.1)));
    n = normalize(n + vec3f(0.0, 0.0, 1.0) * (sk2 - sk) * (0.5 + 0.9 * skp) * onFace);
  }
  let L = U.sun.xyz; let V = -rd;
  let sg = waterSigma(); let amb = U.amb.rgb;
  var th = 2.5 * H;
  // thickness: step out through the water, then place the far surface between the last two samples from their
  // distances (a plain step count quantises the glow into rings along the tube wall)
  { var d0 = 0.0; var f0 = -0.01 * H;
    for (var i = 0; i < 5; i++) { let d = 0.02 * pow(2.3, f32(i)) * H; let f = fWater(p - n * d); if (f > 0.0) { th = d0 + (d - d0) * clamp(-f0 / max(f - f0, 1e-5), 0.0, 1.0); break; } d0 = d; f0 = f; } }
  var ls = 0.0;
  if (L.y > -0.02) { var dp = 0.0; var fp = -0.01 * H; for (var i = 1; i <= 5; i++) { let d = 0.06 * f32(i * i) * H; let f = fWater(p + L * d);
    if (f < 0.0 && fp < 0.0) { ls += d - dp; } else if ((f < 0.0) != (fp < 0.0)) { let w = clamp(-fp / (f - fp), 0.0, 1.0); ls += select(w, 1.0 - w, f < 0.0) * (d - dp); }
    dp = d; fp = f; } }
  let Tsun = exp(-(sg + 0.5) * ls);
  let back = 1.0 + 2.5 * U.look.z * pow(max(dot(rd, L), 0.0), 3.0);
  var r = reflect(rd, n);
  var occl = 0.0;
  if (fWater(p + r * 0.2 * H) < 0.0 || fWater(p + r * 0.6 * H) < 0.0) { occl = 1.0; }
  r.y = abs(r.y) + 0.005;
  // light through the water: glows only where it is thin (lip, crest)
  let thinGlow = smoothstep(0.9 * H, 0.06 * H, th);
  let glow = sc * (U.sunCol.rgb * Tsun * 0.55 * back * U.look.z * (0.3 + 0.7 * thinGlow) + amb * 0.35);
  let refl = mix(skyL(normalize(r)) + sunDisc(normalize(r)) * 0.15, glow * 1.3 + sc * amb * 0.2, occl);
  let F = 0.02 + 0.98 * pow(1.0 - max(dot(n, V), 0.0), 5.0);
  let rough = 0.05 + 0.25 * U.look.w;
  let spec = U.sunCol.rgb * PI * ggx(n, V, L, rough, 0.02) * Tsun * (1.0 - occl);
  // foam: the mound (whitewater), born at the lip as it thins near the tip, scars down the face after the lip lands
  // upstream, the lace left on the bore
  // foam thickness: the advected grid (lip landing, roller, bore, the lace left behind) plus the analytic foam of the
  // section itself (tip of the thinning lip, feathering crest, scars down the face); the mound is foam through
  var Fa = 0.0; var mound = 0.0;
  if (onW > 0.0) {
    mound = smoothstep(0.06 * H, -0.02 * H, F4.y - F4.x);
    let tipF = lipw * smoothstep(g.psT - 1.2, g.psT - 0.1, F4.w) * smoothstep(0.3, 0.9, g.tau);
    let crestF = (1.0 - lipw) * smoothstep(0.55, 0.95, v / max(g.A, 0.05)) * smoothstep(-0.5, 0.4, sp.tl) * 0.45 * (1.0 - g.post);
    let scar = smoothstep(0.0, 0.5, g.post + g.bore) * smoothstep(0.6, 0.0, v) * 0.5;
    Fa = tipF * 1.6 + crestF * 0.9 + scar * 0.7;
  }
  let Fg = fg.y;
  // the roller's steep front: add height to the material coordinate so its bubbles aren't drawn out into stripes
  if (onW > 0.0) { mm.x += p.y * 1.3 * smoothstep(0.2, 0.8, g.post + g.bore); }
  let Ft = (Fg + Fa + mound * 2.5) * U.look.x;
  let age = fg.z * Fg / max(Fg + Fa + mound * 2.5, 1e-3);
  let fp = foamPat(mm, Ft, age, max(fg.w, mound), pix);
  let fm = clamp(max(fp.a, mound * 0.9 * min(U.look.x, 1.0)), 0.0, 1.0);
  o.foam = fm;
  let tx = normalize(vec3f(1.0, 0.0, 0.0) - n * n.x + vec3f(0.0, 1e-4, 0.0)); let tz = normalize(vec3f(0.0, 0.0, 1.0) - n * n.z + vec3f(0.0, 1e-4, 0.0));
  let nf = normalize(n + (tx * fp.nb.x + tz * fp.nb.y) * 0.8);
  let wrap = clamp((dot(nf, L) + 0.5) / 1.5, 0.0, 1.0);
  let Dn = clamp(Ft * 0.55, 0.0, 1.0);
  // aerated whitewater: bright, translucent edges in the sun; each bubble a small mirror that twinkles
  let gsp = pow(max(dot(reflect(-L, nf), V), 0.0), 10.0);
  let glint = fp.gl * gsp * 9.0;
  let edge = pow(1.0 - max(dot(n, V), 0.0), 2.0) * pow(max(dot(rd, L), 0.0), 2.0) * max(mound, Dn * 0.5);
  var fcol = vec3f(0.88, 0.89, 0.88) * fp.sh * (U.sunCol.rgb * (0.14 + 0.86 * wrap) * mix(vec3f(1.0), vec3f(Tsun), 0.4) + amb * (0.65 + 0.35 * nf.y))
             + U.sunCol.rgb * (glint * Tsun + edge * 0.6 * vec3f(0.85, 1.0, 0.95));
  // thin foam is a film over the water: it takes the water's colour; thick foam is white
  fcol = mix(fcol * mix(vec3f(1.0), sc * 2.0 + 0.25, 0.45), fcol, smoothstep(0.1, 0.7, Dn));
  if (allowThin && th < 0.12 * H && mound < 0.5) {
    var tt = 0.003;
    for (var i = 0; i < 14; i++) { let f = fWater(p + rd * tt); if (f > 0.0) { break; } tt += max(-f, 0.004 * H); }
    let Tv = exp(-(sg + 0.9) * tt);
    o.thin = true; o.exit = p + rd * (tt + 0.008 * H);
    o.tr = (1.0 - F) * Tv * (1.0 - fm);
    let c = F * refl + spec + (1.0 - F) * glow * (1.0 - Tv) * 1.8;
    o.col = mix(c, fcol, fm);
    return o;
  }
  let deep = sc * 0.07 * (U.sunCol.rgb * max(L.y, 0.05) + amb);
  var body = deep + glow * 0.45 * smoothstep(1.4 * H, 0.12 * H, th) + sc * U.sunCol.rgb * Tsun * back * U.look.z * 0.08;
  // the bubble plume under the collapse lightens the water it fills
  var plume = 0.0;
  if (onW > 0.0) { plume = smoothstep(0.0, 0.3, g.post + g.bore * 0.5) * (1.0 - 0.7 * g.bore) * smoothstep(2.0, 0.0, abs(u - g.mu) / max(g.mw, 0.1)); }
  // the bubble cloud under the surface, in material coordinates: billows carried with the water, thinning with the foam
  plume = max(plume, clamp(fg.w * 0.8 + Fg * 0.12, 0.0, 0.7)) * (0.35 + 1.1 * fbm2(mm * 0.55 + vec2f(3.3, 1.1), 3));
  body = mix(body, (U.sunCol.rgb * max(L.y, 0.1) * 0.55 + amb * 0.75) * mix(sc, vec3f(0.8), 0.5), clamp(plume * 0.55, 0.0, 0.8));
  let rt = refract(rd, n, 0.75);
  if (dot(rt, rt) > 0.0 && rt.y < 0.0 && plume < 0.6) {
    var sb = 0.0; var hitb = false;
    for (var i = 0; i < 24; i++) { let q = p + rt * sb; let fb = q.y - bedY(q.x, q.z); if (fb < 0.02) { hitb = true; break; } sb += max(fb * 0.7, 0.05); if (sb > 30.0) { break; } }
    if (hitb) {
      let pb = p + rt * sb; let Tb = exp(-sg * sb) * (1.0 - plume);
      body = shadeSand(pb, rt, max(-pb.y, 0.0)) * Tb + body * (1.0 - Tb);
    }
  }
  let c = F * refl + spec + (1.0 - F) * body;
  o.col = mix(c, fcol, fm);
  return o;
}
// mist over the whitewater: tall, lumpy, sun-lit (the particles carry the drops)
fn haze(ro: vec3f, rd: vec3f, tEnd: f32, jit: f32) -> vec4f {
  let N = 10; let tmax = min(tEnd, 140.0);
  let ds = tmax / f32(N);
  let L = U.sun.xyz; let mu = dot(rd, L);
  let gq = 0.6; let ph = (1.0 - gq * gq) / (4.0 * PI * pow(1.0 + gq * gq - 2.0 * gq * mu, 1.5));
  let light = U.sunCol.rgb * ph * 4.0 * PI * 0.55 + U.amb.rgb * 0.9;
  var T = 1.0; var acc = vec3f(0.0);
  let nw = u32(U.wave2.x);
  for (var i = 0; i < N; i++) {
    let p = ro + rd * ((f32(i) + jit) * ds);
    if (p.y < -0.5 || p.y > 3.0 * U.wave.x) { continue; }
    var den = 0.0;
    for (var w = 0u; w < nw; w++) {
      let h = WH[w * 2u]; if (WH[w * 2u + 1u].x < 0.5 || p.x < h.z || p.x > h.w) { continue; }
      let s = secP(w, p.z); let g = geom(s, p.z);
      if (g.mh < 0.02) { continue; }
      let u = (p.x - s.X) / s.H; let v = p.y / s.H;
      den += smoothstep(1.6, 0.4, length(vec2f((u - g.mu) / (g.mw * 1.5), (v - 0.05 * g.mh) / (g.mh * 1.6)))) * 0.075 * U.look.y / s.H * (1.0 - 0.92 * g.bore);
    }
    if (den > 0.0) {
      // lumpy, see-through mist: puffs carried with the roller and blown back by the wind (two phases, regenerated)
      let vel = vec3f(U.wave.y * 0.85 + U.wnd.x * 0.6, 0.6, 0.0);
      var nn = 0.0; let tt = U.res.z * 0.5;
      for (var k = 0; k < 2; k++) {
        let tk = tt + 0.5 * f32(k); let ph = fract(tk); let id = floor(tk);
        let q = (p - vel * ph * 2.0) / (0.32 * U.wave.x) + vec3f(id * 3.7, id * 1.3, id * 5.9 + f32(k) * 9.0);
        nn += (vnoise3(q) * 0.7 + vnoise3(q * 2.7) * 0.3) * (1.0 - abs(ph * 2.0 - 1.0));
      }
      den *= smoothstep(0.3, 0.68, nn) * 2.0;
    }
    if (den > 0.0) { let tr = exp(-den * ds); acc += T * (1.0 - tr) * light; T *= tr; }
  }
  return vec4f(acc, T);
}
fn fogA(c: vec3f, t: f32, rd: vec3f) -> vec3f {
  let hz = U.look2.w;
  let k = 1.0 - exp(-t * (0.00008 + 0.0005 * hz * hz + 0.00012 * hz));
  return mix(c, skyL(normalize(vec3f(rd.x, 0.02, rd.z))), k);
}
fn underwater(ro: vec3f, rd: vec3f, jit: f32) -> vec4f {
  let h = march(ro, rd, 400.0, true);
  let sg = waterSigma(); let sc = scatCol(ro.x); let L = U.sun.xyz;
  let fogC = sc * (U.sunCol.rgb * max(L.y, 0.03) * 0.45 + U.amb.rgb * 0.45);
  var c = fogC;
  let p = ro + rd * h.t;
  if (h.k == 1) {
    let n = nW(p, 0.008 * U.wave.x);
    let tr = refract(rd, -n, 1.33);
    if (dot(tr, tr) < 1e-4) { c = fogC * 0.9; } else {
      let F = 0.02 + 0.98 * pow(1.0 - max(dot(n, rd), 0.0), 5.0);
      c = (1.0 - F) * (skyL(tr) + sunDisc(tr) * 0.3) + F * fogC;
    }
  } else if (h.k == 2) { c = shadeSand(p, rd, max(-p.y, 0.0)); }
  let T = exp(-sg * h.t);
  var col = c * T + fogC * (1.0 - T);
  // the bubble plume: a white cloud driven down under the impact
  let N = 12; let ds = min(h.t, 30.0) / f32(N);
  var Tb = 1.0; var acc = vec3f(0.0);
  let lc = (U.sunCol.rgb * max(L.y, 0.1) * 0.6 + U.amb.rgb) * 0.8;
  let nw = u32(U.wave2.x);
  for (var i = 0; i < N; i++) {
    let q = ro + rd * ((f32(i) + jit) * ds);
    var den = 0.0;
    for (var w = 0u; w < nw; w++) {
      let hh = WH[w * 2u]; if (WH[w * 2u + 1u].x < 0.5 || q.x < hh.z || q.x > hh.w) { continue; }
      let s = secP(w, q.z); let g = geom(s, q.z);
      if (g.mh < 0.02) { continue; }
      let u = (q.x - s.X) / s.H; let v = q.y / s.H;
      den += smoothstep(1.2, 0.3, length(vec2f((u - g.mu) / g.mw, (v + 0.2) / (0.9 * g.mh)))) * (0.5 + vnoise3(q * 2.0 + vec3f(0.0, U.res.z, 0.0))) * 1.4 / s.H * (1.0 - 0.7 * g.bore);
    }
    if (den > 0.0) { let tr = exp(-den * ds); acc += Tb * (1.0 - tr) * lc; Tb *= tr; }
  }
  col = col * Tb + acc;
  return vec4f(col, h.t);
}
struct FOut { @location(0) col: vec4f, @location(1) dep: vec4f };
@fragment fn fs(@builtin(position) fp: vec4f) -> FOut {
  let res = U.res.xy;
  let ndc = vec2f(fp.x / res.x * 2.0 - 1.0, 1.0 - fp.y / res.y * 2.0);
  let th = U.camPos.w; let asp = U.camFwd.w;
  let rd = normalize(U.camFwd.xyz + U.camRight.xyz * ndc.x * th * asp + U.camUp.xyz * ndc.y * th);
  let ro = U.camPos.xyz;
  let jit = hash12(fp.xy + vec2f(fract(U.res.w * 0.618) * 91.0, 0.0));
  var o: FOut;
  // debug: the section at z = look3.w - 100 around the camera target x (camRight.w), 1 m grid
  if (U.look3.w > 0.5) {
    let zc = U.look3.w - 100.0; let span = U.camUp.w;
    let pd = vec3f(U.camRight.w + ndc.x * span * asp * 0.5, (ndc.y * 0.5 + 0.45) * span, zc);
    let r = fWater4(pd);
    var c = select(vec3f(0.92), vec3f(0.1, 0.3, 0.7), r.x < 0.0);
    if (r.y < 0.0) { c = vec3f(0.85, 0.85, 0.6); }
    if (pd.y < bedY(pd.x, pd.z)) { c = vec3f(0.5, 0.4, 0.25); }
    c *= 0.7 + 0.3 * smoothstep(0.0, 0.03, abs(r.x));
    if (fract(pd.x) < 0.02 * span / 10.0 || fract(pd.y) < 0.02 * span / 10.0) { c *= 0.75; }
    o.col = vec4f(c / max(U.look2.z, 1e-3), 1.0); o.dep = vec4f(1e4);
    return o;
  }
  var col = vec3f(0.0); var firstT = -1.0;
  let under = fWater(ro) < 0.0 && ro.y > bedY(ro.x, ro.z);
  if (under) {
    let u = underwater(ro, rd, jit); col = u.rgb; firstT = u.w;
  } else {
    var acc = vec3f(0.0); var thr = vec3f(1.0); var o2 = ro; var tTot = 0.0;
    for (var layer = 0; layer < 2; layer++) {
      let h = march(o2, rd, 3000.0, false);
      let st = stakes(o2, rd, select(h.t, 3000.0, h.k == 0));
      if (st.x > 0.0) { if (firstT < 0.0) { firstT = tTot + st.x; } acc += thr * shadeStake(o2 + rd * st.x, st.y); break; }
      if (h.k == 0) {
        var sk = skyL(rd) + sunDisc(rd);
        if (rd.y < 0.0) {
          let tp = -o2.y / rd.y;
          let F = 0.02 + 0.98 * pow(1.0 - (-rd.y), 5.0);
          sk = F * skyL(vec3f(rd.x, -rd.y, rd.z)) + (1.0 - F) * scatCol(o2.x + rd.x * tp) * 0.07 * (U.sunCol.rgb * max(U.sun.y, 0.05) + U.amb.rgb);
          if (firstT < 0.0) { firstT = tTot + tp; }
        }
        acc += thr * sk;
        if (firstT < 0.0) { firstT = 1e5; }
        break;
      }
      let p = o2 + rd * h.t;
      tTot += h.t;
      if (firstT < 0.0) { firstT = tTot; }
      if (h.k == 2) { acc += thr * shadeSand(p, rd, 0.0); break; }
      let w = shadeWater(p, rd, layer == 0, tTot);
      acc += thr * w.col;
      if (!w.thin) { break; }
      thr *= w.tr;
      if (max(thr.x, max(thr.y, thr.z)) < 0.01) { break; }
      tTot += length(w.exit - p);
      o2 = w.exit;
    }
    col = fogA(acc, min(firstT, 20000.0), rd);
    let m = haze(ro, rd, firstT, jit);
    col = col * m.a + m.rgb;
  }
  o.col = vec4f(col, 1.0); o.dep = vec4f(min(firstT, 60000.0), 0.0, 0.0, 0.0);
  return o;
}
`;

// ------------------------------------------------------------------ particles
// particle: a = (position, life left s), b = (velocity, kind + size in [0,1) as the fraction)
// kinds: 0 droplet off the lip curtain / splash, 1 spray mist, 2 spit (out of the closing tube), 3 wind spray off the crest
const PSTRUCT = /* wgsl */`
struct Part { a: vec4f, b: vec4f };
struct Em { p0: vec4f, p1: vec4f, v: vec4f, k: vec4f };
fn rnd(s: ptr<function, u32>) -> f32 { *s = *s * 747796405u + 2891336453u; var w = ((*s >> ((*s >> 28u) + 4u)) ^ *s) * 277803737u; w = (w >> 22u) ^ w; return f32(w) / 4294967296.0; }
`;
export const PSPAWN_CS = HEAD + PSTRUCT + /* wgsl */`
@group(0) @binding(0) var<uniform> U: PU;
@group(0) @binding(1) var<storage, read_write> PA: array<Part>;
@group(0) @binding(2) var<storage, read> EM: array<Em>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; let n = u32(U.emit.y);
  if (i >= n) { return; }
  var lo = 0u; var hi = u32(U.emit.x) - 1u;
  loop { if (lo >= hi) { break; } let mid = (lo + hi + 1u) / 2u; if (u32(EM[mid].p0.w) <= i) { lo = mid; } else { hi = mid - 1u; } }
  let e = EM[lo];
  var sd = i * 9781u + u32(U.emit.w) * 6271u + 1u;
  let f = rnd(&sd);
  let pos = mix(e.p0.xyz, e.p1.xyz, f) + (vec3f(rnd(&sd), rnd(&sd), rnd(&sd)) - 0.5) * e.k.w;
  // foam blobs and bubbles (kind >= 4): the spread is a speed in m/s, and they go in their own ring after the spray
  let foamK = e.k.x > 3.5;
  let sp = select(length(e.v.xyz) * e.v.w, e.v.w, foamK);
  let dir = normalize(vec3f(rnd(&sd), rnd(&sd), rnd(&sd)) * 2.0 - 1.0 + vec3f(1e-4));
  let vel = e.v.xyz * (0.75 + 0.5 * rnd(&sd)) + dir * sp * pow(rnd(&sd), 0.5);
  let life = e.k.z * (0.5 + rnd(&sd));
  let size = clamp(e.k.y * (0.4 + 0.6 * rnd(&sd)), 0.0, 0.999);
  let N = u32(U.grid2.w); let NF = u32(U.grid2.x); let nS = u32(U.pz.y);
  var slot = (u32(U.emit.z) + i) % max(N, 1u);
  if (i >= nS) { if (NF == 0u) { return; } slot = N + (u32(U.grid2.y) + i - nS) % NF; }
  else if (N == 0u) { return; }
  PA[slot] = Part(vec4f(pos, life), vec4f(vel, e.k.x + size));
}
`;
export const PSIM_CS = HEAD + PSTRUCT + /* wgsl */`
@group(0) @binding(0) var<uniform> U: PU;
@group(0) @binding(1) var<storage, read_write> PA: array<Part>;
@group(0) @binding(2) var<storage, read> WV: array<vec4f>;
@group(0) @binding(3) var<storage, read> WH: array<vec4f>;
${BED}
${WATER}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= u32(U.grid2.w + U.grid2.x)) { return; }
  var p = PA[i];
  if (p.a.w <= 0.0) { return; }
  let dt = U.grid2.z;
  let kind = floor(p.b.w); let size = fract(p.b.w);
  if (kind > 3.5) {
    // foam blobs ride the surface; bubbles rise through the water and become foam when they reach it.
    // Both move with the water (the waves' surface velocity), plus a spreading jitter that dies away
    var ux = 0.0; let nw = u32(U.wave2.x);
    for (var w = 0u; w < nw; w++) { ux += waveFlow(w, p.a.x, p.a.z).u; }
    let jv = p.b.xyz * exp(-dt / 1.6);
    var x = p.a.xyz + vec3f(ux + jv.x, 0.0, jv.z) * dt;
    var life = p.a.w - dt; var kw = p.b.w;
    if (kind < 4.5) {
      for (var k = 0; k < 2; k++) { x.y -= fWater(x) * 1.15; }
      if (x.y < bedY(x.x, x.z) + 0.02) { life = min(life, 0.3); }
    } else {
      x.y += (0.15 + 0.45 * size) * dt;
      if (fWater(x) > -0.03) { kw = 4.0 + size; life = min(life + 2.0, 3.0 + 6.0 * size); }
    }
    PA[i] = Part(vec4f(x, life), vec4f(jv, kw));
    return;
  }
  // drag toward the wind (quadratic-ish via the kind's coefficient): big drops barely feel it, mist rides it
  let kd = select(select(select(0.25, 2.2, kind == 1.0), 0.9, kind == 2.0), 1.6, kind == 3.0) * (1.2 - size);
  let rel = U.wnd.xyz - p.b.xyz;
  var v = p.b.xyz + (vec3f(0.0, -G * select(1.0, 0.25, kind == 1.0), 0.0) + rel * kd * (0.4 + 0.6 * min(length(rel) / 8.0, 1.5))) * dt;
  let x = p.a.xyz + v * dt;
  var life = p.a.w - dt;
  if (fWater(x) < 0.0 || x.y < bedY(x.x, x.z)) {
    if (kind != 1.0) { life = 0.0; } else { v = vec3f(v.x * 0.5, max(v.y, 0.3), v.z * 0.5); }
  }
  PA[i] = Part(vec4f(x, life), vec4f(v, p.b.w));
}
`;
export const PRENDER = HEAD + PSTRUCT + /* wgsl */`
@group(0) @binding(0) var<uniform> U: PU;
@group(0) @binding(1) var<storage, read> PA: array<Part>;
@group(0) @binding(2) var DEP: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> WV: array<vec4f>;
@group(0) @binding(4) var<storage, read> WH: array<vec4f>;
${BED}
${WATER}
struct VO { @builtin(position) pos: vec4f, @location(0) q: vec2f, @location(1) col: vec4f, @location(2) dist: f32, @location(3) soft: f32, @location(4) kd: vec2f };
fn projW(wp: vec3f) -> vec4f {
  let rw = wp - U.camPos.xyz; let z2 = max(dot(rw, U.camFwd.xyz), 1e-3);
  return vec4f(dot(rw, U.camRight.xyz) / (z2 * U.camPos.w * U.camFwd.w), dot(rw, U.camUp.xyz) / (z2 * U.camPos.w), 0.5, 1.0);
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var o: VO;
  let p = PA[ii];
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0); o.q = vec2f(0.0); o.col = vec4f(0.0); o.dist = 0.0; o.soft = 1.0; o.kd = vec2f(0.0);
  if (p.a.w <= 0.0) { return o; }
  let kind = floor(p.b.w); let size = fract(p.b.w);
  var cs = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let corner = cs[vi];
  let rel = p.a.xyz - U.camPos.xyz;
  let zf = dot(rel, U.camFwd.xyz);
  if (zf < 0.05) { return o; }
  if (kind > 3.5) {
    let L = U.sun.xyz; let fade = smoothstep(0.0, 1.2, p.a.w) * U.look.x;
    let pixel = 2.0 * zf * U.camPos.w / U.res.y;
    o.kd = vec2f(kind, fract(f32(ii) * 0.6180339));
    if (kind < 4.5) {
      // a foam blob lies in the surface: a quad in its tangent plane, lifted a little off it
      let e = 0.05; let k = vec2f(1.0, -1.0);
      let n = normalize(k.xyy * fWater(p.a.xyz + k.xyy * e) + k.yyx * fWater(p.a.xyz + k.yyx * e) + k.yxy * fWater(p.a.xyz + k.yxy * e) + k.xxx * fWater(p.a.xyz + k.xxx * e));
      let t1 = normalize(cross(n, vec3f(0.0, 0.0, 1.0)) + vec3f(0.0, 0.0, 1e-4)); let t2 = cross(n, t1);
      let r = max(U.pz.w * (0.12 + 0.3 * size) * U.fg1.w * (1.0 + 0.5 * clamp(1.0 - p.a.w / 8.0, 0.0, 1.0)), pixel * 1.5);
      o.pos = projW(p.a.xyz + (t1 * corner.x + t2 * corner.y) * r + n * 0.015);
      o.q = corner; o.dist = length(rel); o.soft = r;
      var sh = 1.0; if (fWater(p.a.xyz + L * 0.25 * U.wave.x) < 0.0) { sh = 0.35; }
      let lit = U.sunCol.rgb * (0.15 + 0.85 * clamp((dot(n, L) + 0.4) / 1.4, 0.0, 1.0)) * sh + U.amb.rgb * (0.7 + 0.3 * n.y);
      let a = 0.6 * fade;
      o.col = vec4f(lit * 0.9 * a, a);
    } else {
      // a bubble under the surface: part of the cloudy plume, seen through the water
      let r = max(U.pz.w * (0.15 + 0.35 * size), pixel * 1.5);
      o.pos = projW(p.a.xyz + (U.camRight.xyz * corner.x + U.camUp.xyz * corner.y) * r);
      o.q = corner; o.dist = length(rel); o.soft = r;
      let lit = (U.sunCol.rgb * max(L.y, 0.1) * 0.6 + U.amb.rgb) * vec3f(0.6, 0.9, 0.85);
      let a = 0.1 * fade;
      o.col = vec4f(lit * a, a);
    }
    return o;
  }
  var r = U.pz.w * select(select(select(0.035, 0.45, kind == 1.0), 0.09, kind == 2.0), 0.18, kind == 3.0) * (0.5 + size);
  if (kind == 1.0 || kind == 3.0) { r *= 1.0 + 1.5 * clamp(1.0 - p.a.w / 3.0, 0.0, 1.0); }
  let th = U.camPos.w; let asp = U.camFwd.w;
  let pixel = 2.0 * zf * th / U.res.y;
  r = max(r, pixel * 1.2);
  let vel = p.b.xyz;
  let vs = vec2f(dot(vel, U.camRight.xyz), dot(vel, U.camUp.xyz));
  let stretch = select(1.0, clamp(1.0 + length(vs) * 0.02 / r, 1.0, 5.0), kind == 0.0 || kind == 2.0);
  let ax = select(vec2f(1.0, 0.0), normalize(vs), length(vs) > 1e-3);
  let off = (ax * corner.x * stretch + vec2f(-ax.y, ax.x) * corner.y) * r;
  let wp = p.a.xyz + U.camRight.xyz * off.x + U.camUp.xyz * off.y;
  let rw = wp - U.camPos.xyz; let z2 = dot(rw, U.camFwd.xyz);
  o.pos = vec4f(dot(rw, U.camRight.xyz) / (z2 * th * asp), dot(rw, U.camUp.xyz) / (z2 * th), 0.5, 1.0);
  o.q = corner; o.dist = length(rel); o.soft = r;
  let L = U.sun.xyz; let H = U.wave.x;
  var sh = 1.0;
  if (fWater(p.a.xyz + L * 0.25 * H) < 0.0) { sh *= 0.25; }
  if (fWater(p.a.xyz + L * 0.9 * H) < 0.0) { sh *= 0.4; }
  let mu = dot(normalize(rel), L);
  let gq = 0.72; let ph = (1.0 - gq * gq) / (4.0 * PI * pow(1.0 + gq * gq - 2.0 * gq * mu, 1.5));
  let lit = U.sunCol.rgb * (ph * 4.0 * PI * 0.5 + 0.25) * sh + U.amb.rgb * 1.05;
  let fade = smoothstep(0.0, 0.35, p.a.w);
  var a = select(select(select(0.75, 0.035, kind == 1.0), 0.32, kind == 2.0), 0.03, kind == 3.0) * fade / stretch;
  // splats right at the lens (inside the tube) fade instead of whiting out the frame
  a *= U.look.y * smoothstep(0.4, 2.5, zf);
  o.col = vec4f(lit * a, a);
  return o;
}
@fragment fn fs(v: VO) -> @location(0) vec4f {
  let r2 = dot(v.q, v.q);
  if (r2 > 1.0) { discard; }
  let d = textureLoad(DEP, vec2i(v.pos.xy), 0).x;
  if (v.kd.x > 3.5 && v.kd.x < 4.5) {
    // a clump of bubbles: a few domes with bright rims, cut out of a soft disc
    var cov = 0.0; var rim = 0.0;
    for (var k = 0; k < 6; k++) {
      let h = hash22(vec2f(v.kd.y * 97.0, f32(k) * 7.31));
      let c = (h - 0.5) * 1.1; let rr = 0.22 + 0.3 * fract(h.x * 13.7 + h.y);
      let dd = length(v.q - c) / rr;
      if (dd < 1.0) { cov = max(cov, smoothstep(1.0, 0.55, dd) * (0.55 + 0.45 * h.y)); rim = max(rim, smoothstep(0.45, 0.9, dd)); }
    }
    let soft = clamp((d - v.dist) / (0.03 + 0.004 * v.dist) + 0.6, 0.0, 1.0);
    let a = cov * smoothstep(1.0, 0.2, r2) * soft;
    return vec4f(v.col.rgb * (0.78 + 0.3 * rim) * a, v.col.a * a);
  }
  if (v.kd.x > 4.5) {
    let dd = v.dist - d;
    let vis = select(1.0, exp(-dd * 1.3) * step(dd, 2.5), dd > 0.0);
    return v.col * exp(-r2 * 2.5) * vis;
  }
  let g = exp(-r2 * 3.0);
  let soft = clamp((d - v.dist) / max(v.soft * 1.5, 0.05), 0.0, 1.0);
  return v.col * g * soft;
}
`;

// ------------------------------------------------------------------ foam grid (semi-Lagrangian advection, see the header)
// wave slots 0..MAXW-1 hold the waves now, MAXW.. the same waves one step ago (for the residual's analytic part)
export const FOAM_CS = HEAD + /* wgsl */`
@group(0) @binding(0) var<uniform> U: PU;
@group(0) @binding(1) var<storage, read> WV: array<vec4f>;
@group(0) @binding(2) var<storage, read> WH: array<vec4f>;
@group(0) @binding(3) var FIN: texture_2d<f32>;
@group(0) @binding(4) var FOUT: texture_storage_2d<rgba32float, write>;
${BED}
${WATER}
fn ld(ix: i32, iz: i32) -> vec4f { let N = vec2i(U.fg1.xy); return textureLoad(FIN, vec2i(clamp(ix, 0, N.x - 1), iz), 0); }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) gid: vec3u) {
  let N = vec2u(U.fg1.xy);
  if (gid.x >= N.x || gid.y >= N.y) { return; }
  let x = U.fg0.x + (f32(gid.x) + 0.5) * U.fg0.z; let z = U.fg0.y + (f32(gid.y) + 0.5) * U.fg0.w;
  let iz = i32(gid.y);
  if (U.fg2.x > 0.5) {
    // start: no residual; the lace the earlier waves left between the break line and the shore, of mixed ages
    let zone = smoothstep(U.pz.x - 15.0, U.pz.x + 20.0, x) * smoothstep(U.wave.w + 2.0, U.wave.w - 15.0, x);
    let n = fbm2(vec2f(x, z) * 0.06 + U.fg2.w, 3);
    let F = zone * (0.12 + 0.75 * smoothstep(0.4, 0.75, n));
    textureStore(FOUT, vec2i(gid.xy), vec4f(0.0, F, 8.0 + 30.0 * hash12(vec2f(x, z) * 0.3), 0.0));
    return;
  }
  let dt = U.fg2.z;
  let nw = u32(U.wave2.x); let np = u32(U.fg2.y);
  var Dc = 0.0; var vel = 0.0; var src = 0.0; var turb = 0.0;
  for (var w = 0u; w < nw; w++) { let f = waveFlow(w, x, z); Dc += f.D; vel += f.u; src += f.src; turb = max(turb, f.turb); }
  // back-trace to the departure point, linear in x (the flow has no along-crest component)
  let xd = x - vel * dt;
  let fx = (xd - U.fg0.x) / U.fg0.z - 0.5; let i0 = i32(floor(fx)); let fr = fx - f32(i0);
  let o = mix(ld(i0, iz), ld(i0 + 1, iz), fr);
  var Dp = 0.0;
  for (var w = 0u; w < np; w++) { Dp += waveFlow(${MAXW}u + w, xd, z).D; }
  // residual material offset: carried with the water; changes only where the analytic map does not hold (growing,
  // decaying and departing waves)
  let res = o.x - vel * dt + Dc - Dp;
  let dec = exp(-dt / max(U.fg1.z, 0.5));
  let Fo = o.y * dec;
  let add = src * dt;
  let Fn = min(Fo + add, 2.6);
  let age = select(o.z + dt, (o.z + dt) * Fo / max(Fo + add, 1e-4), add > 0.0);
  let ch = max(o.w * exp(-dt / 0.9), turb);
  // dry sand: the foam left on it goes (the swash is not modelled)
  let dry = smoothstep(U.wave.w + 1.0, U.wave.w + 6.0, x);
  textureStore(FOUT, vec2i(gid.xy), vec4f(res, Fn * (1.0 - dry), min(age, 200.0), ch));
}
`;

export const COMPOSITE = /* wgsl */`
struct CU { e: vec4f };
@group(0) @binding(0) var<uniform> C: CU;
@group(0) @binding(1) var HDR: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
fn hash12(p: vec2f) -> f32 { var p3 = fract(vec3f(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
fn aces(x: vec3f) -> vec3f { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)); }
@fragment fn fs(@builtin(position) fp: vec4f) -> @location(0) vec4f {
  let c = textureLoad(HDR, vec2i(fp.xy), 0).rgb;
  var col = aces(c * C.e.x);
  col = pow(col, vec3f(1.0 / 2.2)) + (hash12(fp.xy + C.e.y) - 0.5) / 255.0;
  return vec4f(col, 1.0);
}
`;
