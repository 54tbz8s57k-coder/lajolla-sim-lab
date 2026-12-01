// The surf window (v109): the first cutaway diorama's shallow-water surf, run on a grid that follows the player and is
// driven at its edges by the walk's swell. Kernels ported from the diorama's shaders.js (inject/advect/height/velocity,
// foam, pack, brkScan, brkSmooth: "shallow water" and "plunging breakers (barrels)" sections); what changed for the walk
// is marked. The grid's i axis runs along the shore (the pier frame's +c), j runs onshore (the pier frame's -a), so the
// diorama's per-column breaker scan works unchanged along j.
// (v118) the baked breaker atlas (tools/bake_breaker/pack_gpu.py): per profile the frame times as three pieces (16
// steepening frames from t0 to 0, 14 overturning to touchdown, then the post-touchdown frames 0.444 Tn apart), the
// profiles in breaker-type order (S0), and the case from the Iribarren number (the baker's log fit of its case table)
import { paramLib, foamLib } from './breaker_wgsl.js';
export function brFrameLib(T) {
  const P = T.profiles, n = P.length, f4 = (v) => (+v).toFixed(5);
  const arr = (k) => `array<f32, ${n}>(${P.map((q) => f4(q[k])).join(', ')})`;
  return /* wgsl */`
const BR_NP: i32 = ${n}; const BR_NF: f32 = ${T.frames}.0;
const BR_X0: f32 = ${f4(T.x0)}; const BR_X1: f32 = ${f4(T.x1)}; const BR_Y0: f32 = ${f4(T.y0)}; const BR_Y1: f32 = ${f4(T.y1)};
fn brT0(p: i32) -> f32 { var a = ${arr('t0')}; return a[clamp(p, 0, ${n - 1})]; }
fn brTTD(p: i32) -> f32 { var a = ${arr('t_td')}; return a[clamp(p, 0, ${n - 1})]; }
fn brT30(p: i32) -> f32 { var a = ${arr('t30')}; return a[clamp(p, 0, ${n - 1})]; }
fn brOrd(k: i32) -> i32 { var a = array<i32, ${n}>(${T.order.join(', ')}); return a[clamp(k, 0, ${n - 1})]; }
fn brFrame(p: i32, t: f32) -> f32 {
  let t0 = brT0(p); let td = brTTD(p); let t3 = brT30(p);
  var f = 0.0;
  if (t < 0.0) { f = 15.0 * (1.0 - t / t0); } else if (t < td) { f = 15.0 + 14.0 * t / td; } else if (t < t3) { f = 29.0 + (t - td) / (t3 - td); } else { f = 30.0 + (t - t3) / 0.44444; }
  return clamp(f, 0.0, BR_NF - 1.0);
}
fn brFrameDt(p: i32, f: f32) -> f32 {   // time between frame f and f + 1
  if (f < 15.0) { return -brT0(p) / 15.0; } if (f < 29.0) { return brTTD(p) / 14.0; } if (f < 30.0) { return brT30(p) - brTTD(p); } return 0.44444;
}
fn brK(xi: f32) -> f32 {   // the fractional place in the S0-ordered profiles
  let l = ${f4(T.xi_fit[0])} + ${f4(T.xi_fit[1])} * log(xi);
  var a = array<f32, ${n}>(${T.logS0.map(f4).join(', ')});
  if (l <= a[0]) { return 0.0; }
  for (var k = 0; k < ${n - 1}; k++) { if (l < a[k + 1]) { return f32(k) + (l - a[k]) / (a[k + 1] - a[k]); } }
  return ${n - 1}.0;
}
`;
}
export function surfWGSL(o) {
  const { NX, NZ, DX, PH, SP } = o;
  const f = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v));
  const head = /* wgsl */`
const NX: u32 = ${NX}u; const NZ: u32 = ${NZ}u; const DX: f32 = ${f(DX)};
const G: f32 = 9.81; const PI: f32 = 3.14159265;
const SP: f32 = ${f(SP)};   // sponge width, cells: the band at every edge relaxed to the walk's swell
const PHO = vec2f(${PH.X0}.0, ${PH.Z0}.0); const PHC: f32 = ${PH.cell}.0; const PHN = vec2i(${PH.nx}, ${PH.nz});
struct SS {
  dt: f32, time: f32, frameDt: f32, tide: f32,
  o: vec2f, A: vec2f,        // window origin (world xz of cell 0's corner), alongshore unit (i)
  N: vec2f, msl: f32, barrel: f32,   // onshore unit (j)
  sw: vec4f,                 // swell A height, omega, swell B height, omega
  p0: vec4f,                 // GAMB, KBRK, KOUT, foam amount
  p1: vec4f,                 // swell period, xi threshold for plunging, shift di, shift dj
  stir: vec4f,               // robot in window metres x, z; push velocity along i, j (m/s)
  p2: vec4f,                 // stir radius, init all (1), -, -
  p3: vec4f,                 // (v118) peel: peak spacing L m, peak offset m, baked phase at detection, peel on (1)
};
@group(0) @binding(0) var<uniform> S: SS;
fn cellW(i: f32, j: f32) -> vec2f { return S.o + S.A * ((i + 0.5) * DX) + S.N * ((j + 0.5) * DX); }
`;
  // the walk's swell at a point, as scene_wgsl.js waveAt draws it (phAt, profileW copied from there; no swash: the sim
  // makes its own), plus its linear velocity eta * c / d along each swell's travel, in the window's (i, j) components
  const waveLib = /* wgsl */`
@group(0) @binding(1) var phT: texture_2d<f32>;
fn phV(p: vec2f) -> mat2x4f {   // (value, d/dx, d/dz packed) of the phase map, bilinear (scene_wgsl.js phAt)
  let q = clamp((p - PHO) / PHC - 0.5, vec2f(0.0), vec2f(PHN - vec2i(2)));
  let i = vec2i(floor(q)); let fq = q - vec2f(i);
  let a = textureLoad(phT, i, 0); let b = textureLoad(phT, i + vec2i(1, 0), 0);
  let c = textureLoad(phT, i + vec2i(0, 1), 0); let d = textureLoad(phT, i + vec2i(1, 1), 0);
  let v = mix(mix(a, b, fq.x), mix(c, d, fq.x), fq.y);
  let gx = mix(b - a, d - c, fq.y) / PHC; let gz = mix(c - a, d - b, fq.x) / PHC;
  return mat2x4f(v, vec4f(gx.x, gz.x, gx.y, gz.y));
}
fn profileW(th: f32, steep: f32, sk: f32) -> f32 {
  var t = th - 6.2831853 * round(th / 6.2831853);
  if (t > 0.0) { let x = t / PI; t = PI * (1.0 - pow(1.0 - x, 1.0 + sk)); } else { let x = -t / PI; t = -PI * (1.0 - pow(max(1.0 - x, 0.0), 1.0 / (1.0 + sk))); }
  let c = 0.5 + 0.5 * cos(t);
  return 2.0 * pow(c, 1.0 + 1.8 * steep) - 1.0;
}
fn waveA(p: vec2f, bed: f32, t: f32) -> vec3f {
  let ph = phV(p);
  let d = S.tide - bed;
  let edge = min(min(p.x - PHO.x, PHO.x + f32(PHN.x) * PHC - p.x), min(p.y - PHO.y, PHO.y + f32(PHN.y) * PHC - p.y));
  let fadeE = smoothstep(0.0, 300.0, edge);
  let sh = select(1.0, clamp(pow(30.0 / max(d, 0.4), 0.25), 1.0, 2.2), d < 30.0);
  var eta = 0.0; var v = vec2f(0.0);
  for (var s = 0; s < 2; s++) {
    let g = select(ph[1].zw, ph[1].xy, s == 0);
    let H = select(S.sw.z, S.sw.x, s == 0); let om = select(S.sw.w, S.sw.y, s == 0);
    let k = max(length(g), 1e-4);
    let aRaw = 0.5 * H * sh; let a = min(aRaw, 0.39 * max(d, 0.0)) * fadeE;
    let brk = smoothstep(0.62, 0.92, 2.0 * aRaw / max(d, 0.05));
    let th = select(ph[0].y, ph[0].x, s == 0) - om * t;
    let e = a * profileW(th, min(a * k * 3.0, 1.0), brk * 1.6);
    eta += e;
    let dir = g / k;
    v += vec2f(dot(dir, S.A), dot(dir, S.N)) * e * (om / k) / max(d, 0.3);
  }
  let vmax = 0.25 * DX / max(S.dt, 1e-4);
  return vec3f(S.tide + eta, clamp(v, vec2f(-vmax), vec2f(vmax)));
}
`;
  const cidx = /* wgsl */`fn cidx(i: i32, j: i32) -> u32 { return u32(clamp(j, 0, i32(NZ) - 1)) * NX + u32(clamp(i, 0, i32(NX) - 1)); }\n`;

  // ---- sponge + robot stir: every edge band relaxes to the swell (a generating and absorbing boundary on all four
  // sides; the diorama had one generating edge and closed walls), the robot pushes water like the diorama's stir
  const force = head + waveLib + /* wgsl */`
@group(0) @binding(2) var<storage, read_write> h: array<f32>;
@group(0) @binding(3) var<storage, read_write> u: array<f32>;
@group(0) @binding(4) var<storage, read_write> w: array<f32>;
@group(0) @binding(5) var<storage, read> b: array<f32>;
${cidx}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let j = id.y;
  if (i > NX || j > NZ) { return; }
  // robot stir (diorama inject: S.stir)
  if (S.stir.z != 0.0 || S.stir.w != 0.0) {
    let r2 = S.p2.x * S.p2.x;
    if (j < NZ && i > 0u && i < NX) {
      let p = vec2f(f32(i) * DX, (f32(j) + 0.5) * DX);
      u[j * (NX + 1u) + i] += S.stir.z * exp(-dot(p - S.stir.xy, p - S.stir.xy) / r2);
    }
    if (i < NX && j > 0u && j < NZ) {
      let p = vec2f((f32(i) + 0.5) * DX, f32(j) * DX);
      w[j * NX + i] += S.stir.w * exp(-dot(p - S.stir.xy, p - S.stir.xy) / r2);
    }
  }
  let ic = min(i, NX - 1u); let jc = min(j, NZ - 1u);
  let e = f32(min(min(i, NX - 1u - ic), min(j, NZ - 1u - jc)));
  if (e >= SP) { return; }
  let k = pow(1.0 - e / SP, 2.0) * min(1.0, S.dt * 90.0);
  let bb = b[cidx(i32(ic), i32(jc))];
  let wa = waveA(cellW(f32(ic), f32(jc)), bb, S.time);
  if (i < NX && j < NZ) { let x = j * NX + i; h[x] = mix(h[x], max(wa.x - bb, 0.0), k); }
  let wet = select(0.0, 1.0, wa.x - bb > 0.02);
  if (j < NZ) { let x = j * (NX + 1u) + i; u[x] = mix(u[x], wa.y * wet, k); }
  if (i < NX) { let x = j * NX + i; w[x] = mix(w[x], wa.z * wet, k); }
}
`;
  // ---- the initial state (and the strip a recentre uncovers): the swell, at rest otherwise
  const init = head + waveLib + /* wgsl */`
@group(0) @binding(2) var<storage, read_write> h: array<f32>;
@group(0) @binding(3) var<storage, read_write> u: array<f32>;
@group(0) @binding(4) var<storage, read_write> w: array<f32>;
@group(0) @binding(5) var<storage, read> b: array<f32>;
@group(0) @binding(6) var<storage, read_write> foam: array<f32>;
@group(0) @binding(7) var<storage, read_write> wet: array<f32>;
@group(0) @binding(8) var<storage, read_write> emAvg: array<f32>;
@group(0) @binding(9) var<storage, read_write> uv: array<vec4f>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = i32(id.x); let j = i32(id.y);
  if (i > i32(NX) || j > i32(NZ)) { return; }
  // a cell is new when the cell it came from (i + di, j + dj) was outside the old window
  let si = i + i32(S.p1.z); let sj = j + i32(S.p1.w);
  let isNew = S.p2.y > 0.5 || si < 0 || sj < 0 || si >= i32(NX) || sj >= i32(NZ);
  if (!isNew) { return; }
  let ic = min(u32(i), NX - 1u); let jc = min(u32(j), NZ - 1u);
  let x = jc * NX + ic;
  let bb = b[x];
  let wa = waveA(cellW(f32(ic), f32(jc)), bb, S.time);
  let wt = select(0.0, 1.0, wa.x - bb > 0.02);
  if (u32(j) < NZ) { u[u32(j) * (NX + 1u) + u32(i)] = wa.y * wt; }
  if (u32(i) < NX) { w[u32(j) * NX + u32(i)] = wa.z * wt; }
  if (u32(i) < NX && u32(j) < NZ) {
    h[x] = max(wa.x - bb, 0.0);
    foam[x] = 0.0; emAvg[x] = 0.0;
    // (walk) the sand starts with the beach's wetness as the far view draws it (scene_wgsl.js groundSurf: wet to the
    // swash's reach, a damp fringe above), so the window does not open on a dry beach before the sim has run it
    let reach = S.tide + S.p2.z * 0.95 + 0.05;
    wet[x] = select(select(select(0.0, 0.15, bb < reach + 0.3), 0.6, bb < reach), 1.0, wa.x - bb > 0.003);
    uv[x] = vec4f(0.0, 0.0, 30.0, 0.0);   // (v123: material displacement, age, churn)
  }
}
`;
  // ---- recentre: copy a buffer shifted by whole cells (dst[i, j] = src[i + di, j + dj]; 0 outside)
  const shift = (T, nxE, nzE) => head + /* wgsl */`
@group(0) @binding(1) var<storage, read> src: array<${T}>;
@group(0) @binding(2) var<storage, read_write> dst: array<${T}>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let nx = i32(NX) + ${nxE}; let nz = i32(NZ) + ${nzE};
  let i = i32(id.x); let j = i32(id.y);
  if (i >= nx || j >= nz) { return; }
  let si = i + i32(S.p1.z); let sj = j + i32(S.p1.w);
  var v = ${T}(0.0);
  if (si >= 0 && sj >= 0 && si < nx && sj < nz) { v = src[sj * nx + si]; }   // (v123: the foam's material displacement is relative: copied as is)
  dst[j * nx + i] = v;
}
`;
  // breaker slots move with the window: columns by di, positions along the column by dj
  const shiftBrk = head + /* wgsl */`
@group(0) @binding(1) var<storage, read> src: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4f>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = i32(id.x); if (i >= i32(NX)) { return; }
  let si = i + i32(S.p1.z);
  for (var k = 0; k < 4; k++) {
    var v = vec4f(0.0);
    if (si >= 0 && si < i32(NX)) { v = src[u32(si) * 4u + u32(k)]; if (k % 2 == 0) { v.x -= S.p1.w * DX; } }
    dst[u32(i) * 4u + u32(k)] = v;
  }
}
`;
  const faceLib = /* wgsl */`
fn U(i: i32, j: i32) -> f32 { let ii = clamp(i, 0, i32(NX)); let jj = clamp(j, 0, i32(NZ) - 1); return u[u32(jj) * (NX + 1u) + u32(ii)]; }
fn Wv(i: i32, j: i32) -> f32 { let ii = clamp(i, 0, i32(NX) - 1); let jj = clamp(j, 0, i32(NZ)); return w[u32(jj) * NX + u32(ii)]; }
fn sampU(p: vec2f) -> f32 { let fp = vec2f(p.x / DX, p.y / DX - 0.5); let i = vec2i(floor(fp)); let t = fp - floor(fp);
  return mix(mix(U(i.x, i.y), U(i.x + 1, i.y), t.x), mix(U(i.x, i.y + 1), U(i.x + 1, i.y + 1), t.x), t.y); }
fn sampW(p: vec2f) -> f32 { let fp = vec2f(p.x / DX - 0.5, p.y / DX); let i = vec2i(floor(fp)); let t = fp - floor(fp);
  return mix(mix(Wv(i.x, i.y), Wv(i.x + 1, i.y), t.x), mix(Wv(i.x, i.y + 1), Wv(i.x + 1, i.y + 1), t.x), t.y); }
`;
  // ---- semi-Lagrangian velocity advection (diorama advect; open edges: the sponge sets them, no walls)
  const advect = head + /* wgsl */`
@group(0) @binding(1) var<storage, read> u: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> uOut: array<f32>;
@group(0) @binding(4) var<storage, read_write> wOut: array<f32>;
${faceLib}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let j = id.y; let dt = S.dt;
  if (i <= NX && j < NZ) { let p = vec2f(f32(i) * DX, (f32(j) + 0.5) * DX); let v = vec2f(U(i32(i), i32(j)), sampW(p)); uOut[j * (NX + 1u) + i] = sampU(p - dt * v); }
  if (i < NX && j <= NZ) { let p = vec2f((f32(i) + 0.5) * DX, f32(j) * DX); let v = vec2f(sampU(p), Wv(i32(i), i32(j))); wOut[j * NX + i] = sampW(p - dt * v); }
}
`;
  // ---- continuity (diorama height: upwind fluxes, soak above the still line, KOUT damping of the seaward wave; the
  // diorama's bucket and rock terms are not here)
  const height = head + /* wgsl */`
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> u: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read> b: array<f32>;
@group(0) @binding(5) var<storage, read_write> hOut: array<f32>;
@group(0) @binding(6) var<storage, read_write> emAvg: array<f32>;
fn outZone(d0: f32) -> f32 { return smoothstep(0.12, 0.35, d0) * (1.0 - smoothstep(1.2, 1.6, d0)); }
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let j = id.y;
  if (i >= NX || j >= NZ) { return; }
  let idx = j * NX + i;
  let hc = h[idx];
  let uL = u[j * (NX + 1u) + i]; let uR = u[j * (NX + 1u) + i + 1u];
  let hl = select(hc, h[max(idx, 1u) - 1u], i > 0u);
  let hr = select(hc, h[min(idx + 1u, NX * NZ - 1u)], i < NX - 1u);
  let fL = uL * select(hc, hl, uL > 0.0);
  let fR = uR * select(hr, hc, uR > 0.0);
  let wB = w[j * NX + i]; let wT = w[(j + 1u) * NX + i];
  let hb = select(hc, h[max(idx, NX) - NX], j > 0u);
  let ht = select(hc, h[min(idx + NX, NX * NZ - 1u)], j < NZ - 1u);
  let fB = wB * select(hc, hb, wB > 0.0);
  let fT = wT * select(ht, hc, wT > 0.0);
  let soak = select(0.0, 0.0015, b[idx] > S.tide + 0.05);
  let d0 = S.tide - b[idx];
  var damp = 0.0;
  if (hc > 0.05 && d0 > 0.05) {
    let s = hc / sqrt(G * hc);
    let em = 0.5 * (hc + b[idx] - S.tide - s * 0.5 * (wB + wT));
    let ea = emAvg[idx] + (em - emAvg[idx]) * min(1.0, S.dt / 20.0);
    emAvg[idx] = ea;
    damp = S.p0.z * outZone(d0) * (em - ea);   // (KOUT)
  }
  hOut[idx] = max(0.0, hc - S.dt * ((fR - fL) + (fT - fB)) / DX - S.dt * (soak + damp));
}
`;
  // ---- momentum (diorama velocity faceVel: wet/dry faces, bed friction, surf-zone breaking GAMB/KBRK, KOUT; no rocks)
  const velocity = head + /* wgsl */`
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> u: array<f32>;
@group(0) @binding(4) var<storage, read_write> w: array<f32>;
@group(0) @binding(5) var<storage, read> emAvg: array<f32>;
const EPS: f32 = 0.0001;
const FRIC: f32 = 0.007;
fn outZone(d0: f32) -> f32 { return smoothstep(0.12, 0.35, d0) * (1.0 - smoothstep(1.2, 1.6, d0)); }
fn faceVel(v0: f32, a: u32, c: u32, zdir: bool) -> f32 {
  let ha = h[a]; let hc = h[c]; let ba = b[a]; let bc = b[c];
  let ea = ha + ba; let ec = hc + bc;
  if ((ha <= EPS && hc <= EPS) || (ha <= EPS && ec <= ba) || (hc <= EPS && ea <= bc)) { return 0.0; }
  var v = v0 - G * S.dt / DX * (ec - ea);
  let hf = max(0.5 * (ha + hc), 0.003);
  v /= (1.0 + S.dt * FRIC * abs(v) / hf);
  let d0 = S.tide - 0.5 * (ba + bc);
  let over = max(0.5 * (ea + ec) - S.tide - S.p0.x * max(d0, 0.0), 0.0);   // (GAMB)
  v /= (1.0 + S.dt * S.p0.y * smoothstep(0.03, 0.2, d0) * over / max(d0, 0.05));   // (KBRK)
  if (zdir && min(ha, hc) > 0.05 && d0 > 0.05) {
    let hm = 0.5 * (ha + hc); let s = hm / sqrt(G * hm);
    let em = 0.5 * (0.5 * (ea + ec) - S.tide - s * v) - 0.5 * (emAvg[a] + emAvg[c]);
    v += S.dt * S.p0.z * outZone(d0) * em / s;   // (KOUT)
  }
  let vmax = 0.25 * DX / S.dt;
  return clamp(v, -vmax, vmax);
}
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x; let j = id.y;
  if (i <= NX && j < NZ) { let k = j * (NX + 1u) + i; if (i > 0u && i < NX) { u[k] = faceVel(u[k], j * NX + i - 1u, j * NX + i, false); } }
  if (i < NX && j <= NZ) { let k = j * NX + i; if (j > 0u && j < NZ) { w[k] = faceVel(w[k], (j - 1u) * NX + i, j * NX + i, true); } }
}
`;
  const cellVel = head + /* wgsl */`
@group(0) @binding(1) var<storage, read> u: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> velC: array<vec2f>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ || S.dt < 0.0) { return; }
  let i = id.x; let j = id.y; let ku = j * (NX + 1u) + i; let kw = j * NX + i;
  velC[kw] = vec2f(0.5 * (u[ku] + u[ku + 1u]), 0.5 * (w[kw] + w[kw + NX]));
}
`;
  // ---- (v123) foam (the Barrel Lab's advected foam grid, on the sim's own velocities): per cell the thickness F, and in
  // uv the water's material displacement d (m, window axes: the material point is c - d), the foam's age (s) and churn.
  // Each frame both are traced back along the sim's cell velocity (semi-Lagrangian, Stam 1999) and d grows by vel * dt, so
  // the foam's bubble cells (scene foamPat at c - d) move exactly with the water: nothing scrolls, nothing is blended
  // between phases. d is re-anchored to 0 only where there is no foam to see. Sources: the sim's fronts, bores and fast
  // swash (as v116), and near a breaker the lab's roller and lip-landing sources from the parametric section; on the clean
  // face before the roller forms the sim's steep front makes none. Lifetime: 2-6 s in the water (as v116), 14 s stranded
  // on the sand, where it is left behind by the backwash.
  const foam = head + paramLib + /* wgsl */`
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> velC: array<vec2f>;
@group(0) @binding(4) var<storage, read> foamIn: array<f32>;
@group(0) @binding(5) var<storage, read_write> foamOut: array<f32>;
@group(0) @binding(6) var<storage, read> uvIn: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> uvOut: array<vec4f>;
@group(0) @binding(8) var brkT: texture_2d<f32>;   // last frame's crest state (brkSmooth)
${cidx}
fn sampF(p: vec2f) -> f32 { let fp = p / DX - 0.5; let i = vec2i(floor(fp)); let t = fp - floor(fp);
  return mix(mix(foamIn[cidx(i.x, i.y)], foamIn[cidx(i.x + 1, i.y)], t.x), mix(foamIn[cidx(i.x, i.y + 1)], foamIn[cidx(i.x + 1, i.y + 1)], t.x), t.y); }
fn sampUV(p: vec2f) -> vec4f { let fp = p / DX - 0.5; let i = vec2i(floor(fp)); let t = fp - floor(fp);
  return mix(mix(uvIn[cidx(i.x, i.y)], uvIn[cidx(i.x + 1, i.y)], t.x), mix(uvIn[cidx(i.x, i.y + 1)], uvIn[cidx(i.x + 1, i.y + 1)], t.x), t.y); }
fn etaAt(i: i32, j: i32, fallback: f32) -> f32 { let k = cidx(i, j); return select(fallback, h[k] + b[k], h[k] > 0.001); }
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let i = i32(id.x); let j = i32(id.y); let idx = id.y * NX + id.x;
  let c = (vec2f(id.xy) + 0.5) * DX;
  let hc = h[idx]; let vel = velC[idx]; let dt = S.frameDt;
  let back = c - dt * vel;
  var F = sampF(back); let q = sampUV(back);
  let e = hc + b[idx];
  let gx = (etaAt(i + 1, j, e) - etaAt(i - 1, j, e)) / (2.0 * DX);
  let gz = (etaAt(i, j + 1, e) - etaAt(i, j - 1, e)) / (2.0 * DX);
  let steep = length(vec2f(gx, gz));
  let div = (velC[cidx(i + 1, j)].x - velC[cidx(i - 1, j)].x + velC[cidx(i, j + 1)].y - velC[cidx(i, j - 1)].y) / (2.0 * DX);
  let speed = length(vel);
  let fr = speed / sqrt(G * max(hc, 0.01));
  let isWet = hc > 0.002;
  var gen = 0.0;
  var churn = 0.0;
  if (isWet) {
    let inK = smoothstep(1.2, 0.5, hc);
    gen += mix(smoothstep(0.22, 0.55, steep) * 2.0, smoothstep(0.16, 0.5, steep) * 2.6, inK);
    gen += mix(smoothstep(0.7, 1.2, fr) * clamp(-div * 1.0, 0.0, 3.0), smoothstep(0.55, 1.1, fr) * clamp(-div * 1.3, 0.0, 3.0), inK);
    gen += smoothstep(0.04, 0.0, hc) * smoothstep(0.5, 1.2, speed) * 0.5;
    churn = clamp(gen * 0.35, 0.0, 1.0);
  }
  var src = 0.0;
  for (var s = 0; s < 2; s++) {
    let BA = textureLoad(brkT, vec2i(i, s * 2), 0); let BM = textureLoad(brkT, vec2i(i, s * 2 + 1), 0);
    if (BM.x < 0.01) { continue; }
    let BC = textureLoad(brkT, vec2i(i, 4 + s * 2), 0); let BD = textureLoad(brkT, vec2i(i, 5 + s * 2), 0);
    let uF = (c.y - BA.x) / BA.z;
    if (uF < -4.0 || uF > 2.5) { continue; }
    let sp = plState(BA.z, BA.w, BC.z, (BD.x - BA.y) / BA.z);
    let g = plGeom(sp, c.x);
    let u = plU(uF, g);
    let band = smoothstep(-3.0, -1.8, u) * smoothstep(1.8, 1.2, u) * BM.x;
    let rolK = smoothstep(0.0, 0.3, g.mh / max(g.A, 0.05));
    gen *= 1.0 - band * (1.0 - rolK) * 0.95;
    if (isWet) {
      let strong = smoothstep(0.18, 0.55, sp.be);
      let rol = exp(-pow((u - g.mu - 0.25 * g.mw) / max(g.mw, 0.05), 2.0)) * rolK;
      let land = smoothstep(sp.td - 0.15, sp.td + 0.1, sp.tl) * (1.0 - smoothstep(sp.td + 0.5 * sp.tc, sp.td + 1.2 * sp.tc, sp.tl));
      let imp = strong * land * exp(-pow((u - (g.cu + 0.6 * g.a)) / 0.35, 2.0));
      src += BM.x * (2.2 * rol * (1.0 - 0.5 * g.bore) + 9.0 * imp);
      churn = max(churn, BM.x * max(rol * (1.0 - 0.5 * g.bore), imp));
    }
  }
  // (v123) the swash's leading edge gathers a bubbly line as it runs up (the front over dry sand), and foam in the thin
  // swash sheet lives about 9 s (it is left behind by each uprush and strands on the backwash; v116 had 2.5 s)
  if (isWet && hc < 0.06) {
    let dryN = select(0.0, 1.0, h[cidx(i, j + 1)] <= 0.002) + select(0.0, 1.0, h[cidx(i, j - 1)] <= 0.002) + select(0.0, 1.0, h[cidx(i + 1, j)] <= 0.002) + select(0.0, 1.0, h[cidx(i - 1, j)] <= 0.002);
    gen += min(dryN, 1.0) * 1.6 * smoothstep(0.15, 0.7, speed);
  }
  // (v123 check: 2.5-6 s in the water left the inner surf bare between sets (12 s apart); the Scripps and Black's foam
  // fields stay 60-70% covered between bores, the old foam thinning to lace (foamPat's age term), so 7-12 s)
  let tau = select(14.0, mix(mix(9.0, 7.0, smoothstep(0.03, 0.2, hc)), mix(10.0, 12.0, smoothstep(1.2, 0.5, hc)), smoothstep(0.05, 0.3, hc)), isWet);
  let Fo = F * exp(-dt / tau);
  let add = (gen * S.p0.w * 1.4 + src * 0.55) * dt * (1.0 - 0.6 * clamp(Fo, 0.0, 1.0));
  let Fn = clamp(Fo + add, 0.0, 2.0);
  foamOut[idx] = Fn;
  // material displacement carried with the water; re-anchored where nothing shows; held under 14 m for the half floats
  var d = q.xy + vel * dt;
  d *= mix(exp(-dt / 0.25), 1.0, smoothstep(0.0, 0.03, Fn));
  let dl = length(d); if (dl > 14.0) { d *= 14.0 / dl; }
  let age = select(q.z + dt, (q.z + dt) * Fo / max(Fo + add, 1e-4), add > 0.0);
  let ch = max(q.w * exp(-dt / 0.9), churn);
  uvOut[idx] = vec4f(d, min(age, 200.0), ch);
}
`;
  // ---- textures for the scene (diorama pack: shock fronts rounded for rendering, dry cells just under the sand, the
  // wet-sand memory; the flow-map coordinates as displacements so half floats hold them)
  const pack = head + /* wgsl */`
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> foamB: array<f32>;
@group(0) @binding(4) var<storage, read_write> wet: array<f32>;
@group(0) @binding(5) var<storage, read> uv: array<vec4f>;
@group(0) @binding(6) var pk0: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var pk1: texture_storage_2d<rgba16float, write>;
${cidx}
const EW: f32 = 0.0005;
const WET_D: f32 = 0.25;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= NX || id.y >= NZ) { return; }
  let i = i32(id.x); let j = i32(id.y); let idx = id.y * NX + id.x;
  let hc = h[idx];
  var eta = hc + b[idx];
  if (hc > EW) {
    var sw = 0.0; var se = 0.0;
    // (walk: 3 x 3 with fixed weights at 5 cm cells, the same 10-12 cm radius as the diorama's 5 x 5 at 2.5 cm)
    let R1 = select(1, 2, DX < 0.035);
    for (var dj = -R1; dj <= R1; dj++) { for (var di = -R1; di <= R1; di++) {
      let k = cidx(i + di, j + dj);
      let hk = h[k];
      if (hk > EW) { let r2 = di * di + dj * dj; let wg = select(select(0.497, 0.705, r2 == 1), 1.0, r2 == 0) * select(1.0, 0.25, r2 > 2); sw += wg; se += wg * (hk + b[k]); }
    } }
    eta = max(se / sw, b[idx] + hc * 0.5);
  } else {
    var sum = 0.0; var cnt = 0.0;
    for (var dj = -1; dj <= 1; dj++) { for (var di = -1; di <= 1; di++) {
      let k = cidx(i + di, j + dj);
      if (h[k] > EW) { sum += h[k] + b[k]; cnt += 1.0; }
    } }
    eta = select(b[idx] - 0.03, sum / max(cnt, 1.0) - 0.004, cnt > 0.0);
  }
  let dryT = select(35.0, 120.0, b[idx] > S.tide + 0.05);
  let dampT = mix(1800.0, 600.0, smoothstep(S.tide + 0.6, S.tide + 1.2, b[idx]));
  let s0 = wet[idx];
  var s1 = s0 * exp(-S.frameDt / dampT);
  if (s0 > WET_D) {
    let filmNext = (s0 - WET_D) / (1.0 - WET_D) * exp(-S.frameDt / dryT) - 0.001 * S.frameDt;
    s1 = WET_D + (1.0 - WET_D) * max(filmNext, 0.0);
  }
  wet[idx] = select(s1, 1.0, hc > 0.003);
  textureStore(pk0, vec2i(id.xy), vec4f(eta, hc, foamB[idx], wet[idx]));
  textureStore(pk1, vec2i(id.xy), uv[idx]);   // (v123: material displacement d (m), foam age (s), churn)
}
`;
  // ---- plunging breakers: brkScan and brkSmooth copied from the diorama (the threshold on the Iribarren number is a
  // uniform here: the Shores' bar face is flatter than the diorama's compressed beach)
  const brkScan = head + /* wgsl */`
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> st: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> outB: array<vec4f>;
const MAXC: i32 = 6;
const BRK_GRACE: f32 = 4.0;
const TLIFE: f32 = 8.0;
var<workgroup> sH: array<f32, ${NZ}>;
var<workgroup> sB: array<f32, ${NZ}>;
fn E(i: u32, j: i32) -> f32 { let k = u32(clamp(j, 0, i32(NZ) - 1)); return sH[k] + sB[k]; }
fn H(i: u32, j: i32) -> f32 { return sH[u32(clamp(j, 0, i32(NZ) - 1))]; }
fn B(i: u32, j: i32) -> f32 { return sB[u32(clamp(j, 0, i32(NZ) - 1))]; }
// (walk: one workgroup per column; its 64 threads copy the column into workgroup memory, then one runs the diorama's
// serial scan from there. The diorama's one thread per column reading storage cost 2.9 ms here.)
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) li: u32) {
  let i = wid.x;
  for (var j = li; j < NZ; j += 64u) { sH[j] = h[j * NX + i]; sB[j] = b[j * NX + i]; }
  workgroupBarrier();
  if (li != 0u || i >= NX) { return; }
  let dt = S.frameDt;
  var cz: array<f32, 6>; var cyc: array<f32, 6>; var cyt: array<f32, 6>; var cH: array<f32, 6>;
  var cplunge: array<f32, 6>; var cdep: array<f32, 6>;
  var nc = 0;
  let thr = 0.28;
  var inSeg = false; var segMax = 0.0; var jm = 0;
  let L0 = G * S.p1.x * S.p1.x / (2.0 * PI);
  let j0 = i32(SP);   // (walk: not inside the sponge band)
  for (var j = j0; j < i32(NZ) - 6; j += 2) {
    let wetj = H(i, j) > 0.03;
    let slope = (E(i, j - 1) - E(i, j + 2)) / (3.0 * DX);
    if (inSeg) {
      if (slope > segMax) { segMax = slope; jm = j; }
      if (slope < thr * 0.6 || !wetj || j >= i32(NZ) - 8) {
        inSeg = false;
        var yc = -1e3; var jc = jm;
        for (var jj = jm; jj >= max(jm - 80, 0); jj--) { if (H(i, jj) > 0.03) { let e = E(i, jj); if (e > yc) { yc = e; jc = jj; } } }
        var yt = 1e3;
        for (var jj = jm; jj <= min(jm + 60, i32(NZ) - 1); jj++) { if (H(i, jj) > 0.01) { yt = min(yt, E(i, jj)); } }
        let hh = yc - yt;
        let wv = w[u32(jm) * NX + i];
        let dep = yc - B(i, jc);
        if (hh > 0.12 && hh < 3.0 && wv > 0.05 && dep > 0.15 && f32(jc) * DX > 1.5 && nc < MAXC) {
          let tanb = max((B(i, jm + 24) - B(i, jm - 24)) / (48.0 * DX), 0.0);
          let xi = tanb / sqrt(hh / L0);
          cz[nc] = (f32(jm) + 0.5) * DX; cyc[nc] = yc; cyt[nc] = yt; cH[nc] = hh;   // (v118: cz is the face, not the crest: the top of a bore is flat and its highest point jumps)
          cplunge[nc] = xi; cdep[nc] = dep;   // (v118: the Iribarren number itself, kept in the slot for the profile blend)
          nc++;
        }
      }
    } else if (slope > thr && wetj) { inSeg = true; segMax = slope; jm = j; }
  }
  var taken: array<bool, 6>;
  for (var s = 0u; s < 2u; s++) {
    let a = st[i * 4u + s * 2u];
    var m = st[i * 4u + s * 2u + 1u];
    if (m.z < 0.5) { continue; }
    let pred = a.x + m.y * dt;
    var best = -1; var bd = 0.45;
    for (var k = 0; k < nc; k++) { let d = abs(cz[k] - pred); if (!taken[k] && d < bd) { bd = d; best = k; } }
    if (best >= 0) {
      taken[best] = true;
      st[i * 4u + s * 2u] = vec4f(cz[best], cyc[best], cyt[best], a.w + dt);
      m.y = sqrt(G * max(cdep[best], 0.1)); m.z = 1.0;
      st[i * 4u + s * 2u + 1u] = m;
    } else {
      if (m.z < 1.0 + BRK_GRACE) { m.z += 1.0; st[i * 4u + s * 2u] = vec4f(pred, a.y, a.z, a.w + dt); st[i * 4u + s * 2u + 1u] = m; }
      else { st[i * 4u + s * 2u + 1u] = vec4f(0.0); }
    }
  }
  for (var k = 0; k < nc; k++) {
    if (taken[k] || cplunge[k] < S.p1.y) { continue; }
    for (var s = 0u; s < 2u; s++) {
      if (st[i * 4u + s * 2u + 1u].z < 0.5) {
        st[i * 4u + s * 2u] = vec4f(cz[k], cyc[k], cyt[k], 0.0);
        st[i * 4u + s * 2u + 1u] = vec4f(cH[k], sqrt(G * max(cdep[k], 0.1)), 1.0, cplunge[k]);
        break;
      }
    }
  }
  for (var s = 0u; s < 2u; s++) {
    let a = st[i * 4u + s * 2u];
    var m = st[i * 4u + s * 2u + 1u];
    let H0 = max(m.x, 0.05);
    let tf = 1.55 * sqrt(H0 / G);
    let age = a.w;
    // (v118) no collapse clock here: the baked profile's phase runs the breaker through to the bore; the slot lives
    // until TLIFE (the peel's delay plus the baked sequence) or until the tracker loses the front
    if (m.z > 0.5 && age > TLIFE) { m = vec4f(0.0); st[i * 4u + s * 2u + 1u] = m; }
    let prog = clamp(age / tf, 0.0, 1.0);
    let size = select(0.0, 1.0, m.z > 0.5) * step(0.01, S.barrel);
    outB[i * 4u + s * 2u] = vec4f(a.x, a.y, a.z, prog);
    outB[i * 4u + s * 2u + 1u] = vec4f(m.w, size, H0, age);
  }
}
`;
  // ---- (v118) the crest for the baked breaker profiles: position and heights smoothed along shore as v112 (sigma 0.8 m,
  // state 1.5 m), then per column the baked state: the case (Iribarren number -> profile blend), the scale (the height at
  // detection), and the phase. The phase runs with the tracker's age, delayed along the crest so the break peels: the
  // peel speed is c_b / tan(angle between the crest and the depth contours), held to VPMIN-VPMAX, and peaks are set
  // along shore every 2L from which the break runs out both ways at that speed (a crest square to the contours would
  // otherwise close out all at once).
  const T = o.AT;   // breaker_gpu.json
  const tab = (name, key) => `var<private> ${name}: array<f32, ${T.profiles.length * T.frames}> = array<f32, ${T.profiles.length * T.frames}>(${T.profiles.flatMap((q) => q[key]).map((v) => (+v).toFixed(4)).join(', ')});
fn ${name}At(p: i32, fr: f32) -> f32 { let f0 = clamp(i32(floor(fr)), 0, ${T.frames - 2}); let a = clamp(fr - f32(f0), 0.0, 1.0); return mix(${name}[p * ${T.frames} + f0], ${name}[p * ${T.frames} + f0 + 1], a); }
`;
  const brkSmooth = head + brFrameLib(T) + tab('XCR', 'xcr') + tab('SPR', 'spray') + tab('AIR', 'air') + tab('FMR', 'foam_rate') + /* wgsl */`
@group(0) @binding(1) var<storage, read> inB: array<vec4f>;
@group(0) @binding(2) var brkTex: texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var<storage, read> b: array<f32>;
${cidx}
const RADX: i32 = 60;
const VPMIN: f32 = 2.0; const VPMAX: f32 = 6.0;
struct SmS { A: vec4f, M: vec4f, dz: f32, gAge: f32 };
fn smoothSlot(i: i32, s: i32) -> SmS {
  var a0 = inB[u32(i) * 4u + u32(s) * 2u];
  let m0 = inB[u32(i) * 4u + u32(s) * 2u + 1u];
  var found = m0.y > 0.0;
  for (var d = 1; d <= RADX && !found; d++) {
    for (var sg = -1; sg <= 1 && !found; sg += 2) {
      let ii = i + d * sg;
      if (ii < 0 || ii >= i32(NX)) { continue; }
      let m = inB[u32(ii) * 4u + u32(s) * 2u + 1u]; if (m.y > 0.0) { a0 = inB[u32(ii) * 4u + u32(s) * 2u]; found = true; }
    }
  }
  var sa = vec4f(0.0); var sw = 0.0; var sm = vec4f(0.0); var sw2 = 0.0; var hits = 0.0; var cnt = 0.0; var near = 0.0;
  var zr = vec3f(0.0); var ar = vec3f(0.0);   // weighted sums of d, d^2, value * d for the two slopes
  for (var d = -RADX; d <= RADX; d++) {
    let ii = i + d; let w2 = exp(-f32(d * d) / 1800.0); cnt += w2;
    if (ii < 0 || ii >= i32(NX)) { continue; }
    for (var s2 = 0; s2 < 2; s2++) {
      let a = inB[u32(ii) * 4u + u32(s2) * 2u]; let m = inB[u32(ii) * 4u + u32(s2) * 2u + 1u];
      if (m.y > 0.0 && abs(a.x - a0.x) < 0.9) {
        let w1 = exp(-f32(d * d) / 512.0); let dm = f32(d) * DX;
        sa += vec4f(a.xyz, 0.0) * w1; sw += w1; zr += vec3f(dm, dm * dm, a.x * dm) * w1;
        sm += m * w2; sw2 += w2; hits += w2; if (abs(d) <= 30) { near += 1.0; } ar += vec3f(dm, dm * dm, m.w * dm) * w2; break;
      }
    }
  }
  var A = a0; var M = vec4f(m0.x, 0.0, m0.z, m0.w); var dz = 0.0; var gA = 0.0;
  if (found && sw > 0.0) {
    A = vec4f(sa.xyz / sw, a0.w); M = sm / sw2;
    M.y = M.y * smoothstep(0.25, 0.6, hits / cnt) * smoothstep(0.55, 0.9, near / 61.0);   // (v118: and over 1.5 m at a crest's ends; v130 tried 2.5 m: 1.2x in the tube views, the phase ease below does the taper)
    dz = (zr.z - zr.x * A.x) / max(zr.y - zr.x * zr.x / sw, 1e-4);
    gA = (ar.z - ar.x * M.w) / max(ar.y - ar.x * ar.x / sw2, 1e-4);
  }
  return SmS(A, M, clamp(dz, -1.5, 1.5), gA);
}
fn bedAt(i: i32, j: i32) -> f32 { return b[cidx(i, j)]; }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = i32(id.x);
  if (i >= i32(NX) || S.dt < 0.0) { return; }
  var r: array<SmS, 2> = array<SmS, 2>(smoothSlot(i, 0), smoothSlot(i, 1));
  if (r[0].M.y > 0.0 && abs(r[1].A.x - r[0].A.x) < 0.9) { r[1].M.y = 0.0; }
  for (var s = 0; s < 2; s++) {
    let A = r[s].A; let M = r[s].M;
    let Hs = max(M.z, 0.3); let Tn = sqrt(Hs / G); let age = M.w;
    // the peel speed from the angle between the crest and the depth contours (bed slope over +-1 m round the crest)
    let jz = i32(A.x / DX);
    let gb = vec2f(bedAt(i + 20, jz) - bedAt(i - 20, jz), bedAt(i, jz + 20) - bedAt(i, jz - 20)) / (40.0 * DX);
    var ct = normalize(vec2f(gb.y, -gb.x) + vec2f(1e-5, 0.0)); if (ct.x < 0.0) { ct = -ct; }
    let tc = normalize(vec2f(1.0, r[s].dz));
    let tanA = abs(tc.x * ct.y - tc.y * ct.x) / max(abs(dot(tc, ct)), 1e-3);
    let cb = 1.6 * sqrt(G * Hs);
    let vp = clamp(cb / max(tanA, 1e-3), VPMIN, VPMAX);
    // (the sim's own spread of detection times along the crest adds to the delay; leaving the delay out where the age's
    // gradient was already steep switched it on and off along shore, in 2-3 m panels)
    let kk = 1.0;
    let sg = dot(S.o, S.A) + (f32(i) + 0.5) * DX;
    let L = max(S.p3.x, 2.0);
    let uq = fract((sg - S.p3.y) / (2.0 * L)) - 0.5;
    let dist = 2.0 * L * sqrt(uq * uq + 0.012);   // (the peak rounded over about a fifth of L: no crease along shore there)
    let delay = kk * dist / vp * S.p3.w;
    let tau = (age - delay) / Tn - S.p3.z;
    let xi = max(M.x, 0.05);
    let kf = brK(xi); let k0 = i32(floor(kf)); let fk = kf - f32(k0);
    let pa = brOrd(k0); let pb = brOrd(k0 + 1);
    let fa = brFrame(pa, tau); let fb = brFrame(pb, tau);
    let xcr = mix(XCRAt(pa, fa), XCRAt(pb, fb), fk);
    let spr = mix(SPRAt(pa, fa), SPRAt(pb, fb), fk); let air = mix(AIRAt(pa, fa), AIRAt(pb, fb), fk); let fmr = mix(FMRAt(pa, fa), FMRAt(pb, fb), fk);
    // the baked shape's weight: the tracker's taper, faded in over 0.35 s from detection, out after the bore (baked 9 Tn),
    // and waves under 0.8 m left to the sim
    let w = M.y * smoothstep(0.0, 0.35, age) * (1.0 - smoothstep(8.6, 9.3, tau)) * smoothstep(0.8, 1.1, Hs);   // (v119: under 0.8 m left to the sim, was 0.4-0.7: the inner surf's small breakers drew as dark isolated slabs, WK-05)
    textureStore(brkTex, vec2i(i, s * 2), vec4f(A.x, A.z, Hs, tau));
    textureStore(brkTex, vec2i(i, s * 2 + 1), vec4f(w, kf, xcr, spr));
    textureStore(brkTex, vec2i(i, 4 + s * 2), vec4f(fmr, air, xi, vp));
    textureStore(brkTex, vec2i(i, 5 + s * 2), vec4f(A.y, age, delay, r[s].gAge));
  }
}
`;
  return { force, init, shiftC1: shift('f32', 0, 0), shiftC4: shift('vec4f', 0, 0), shiftU: shift('f32', 1, 0), shiftW: shift('f32', 0, 1), shiftBrk, advect, height, velocity, cellVel, foam, pack, brkScan, brkSmooth };
}

// ---- the scene side: sampling the window, mixing it into the walk's sea, and the barrel's lip and tube (the diorama's
// "plunging-breaker geometry" block: loadBrl, brlGeo, dVoid, dCut, shellParams, waterField, adapted to the window frame)
export function surfSceneWGSL(o) {
  const { NX, NZ, DX, SP } = o;
  const frameLib = brFrameLib(o.AT);
  const f = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v));
  return frameLib + paramLib + foamLib + /* wgsl */`
@group(0) @binding(9) var swT0: texture_2d<f32>;
@group(0) @binding(10) var swT1: texture_2d<f32>;
@group(0) @binding(11) var brkT: texture_2d<f32>;
@group(0) @binding(12) var<uniform> SWU: array<vec4f, 3>;   // (origin xz, A), (N, on, -), (-)
@group(0) @binding(13) var clampS: sampler;
const SW_NX: f32 = ${NX}.0; const SW_NZ: f32 = ${NZ}.0; const SW_DX: f32 = ${f(DX)};
const SW_SPM: f32 = ${f(SP * DX)};
fn swLoc(p: vec2f) -> vec2f { let d = p - SWU[0].xy; return vec2f(dot(d, SWU[0].zw), dot(d, SWU[1].xy)); }
fn swWeight(l: vec2f) -> f32 {
  if (SWU[1].z < 0.5) { return 0.0; }
  let e = min(min(l.x, SW_NX * SW_DX - l.x), min(l.y, SW_NZ * SW_DX - l.y));
  return smoothstep(SW_SPM, SW_SPM + 3.0, e);
}
fn swUV(l: vec2f) -> vec2f { return l / (vec2f(SW_NX, SW_NZ) * SW_DX); }
fn swPk0(l: vec2f) -> vec4f { return textureSampleLevel(swT0, clampS, swUV(l), 0.0); }
fn swPk1(l: vec2f) -> vec4f { return textureSampleLevel(swT1, clampS, swUV(l), 0.0); }
// (v118) the barrel from the baked breaker profiles (tools/bake_breaker: a 2D potential-flow wave tank run to jet
// touchdown, a kinematic model after it, packed as signed distance fields per frame). Along the crest curve (the v112
// quadratic B-spline through brkSmooth's columns: position, slope and the baked state continuous along shore) each
// point carries a scale (the height at detection), a case blend and a phase; the section there is the baked SDF at that
// phase in the crest's own frame, lengths x Hs. The sim's surface and the baked field are blended by a weight that is 1
// round the crest and falls to 0 at the baked window's back and front, along the crest's ends and in the shoulder, so
// the join is a smooth blend of two fields that agree away from the crest (no box, no seam). Frames are interpolated
// along the baked surface velocity (a moving lip does not dissolve between frames).
struct Brl { zc: f32, yt: f32, Hs: f32, tau: f32, w: f32, k: f32, xcr: f32, spray: f32, dz: f32, xi: f32, yc: f32 };
var<private> gNoShell: bool = false;
var<private> gBrlNear: bool = false;
var<private> gWKind: f32 = 0.0;    // what the water march hit: 0 surface, 1 breaker water, 3 a thin sheet (the lip)
var<private> gWSlot: f32 = -1.0;
var<private> gBP: vec4f = vec4f(0.0);   // at the last wField point, the breaker there: (sheet thickness m, lip 0..1, weight, spray)
var<private> gBQ: vec4f = vec4f(0.0);   // (surface speed m/s, distance along the flow m, along-shore x m, onshore u m)
var<private> gBA: vec4f = vec4f(0.0);
var<private> gPlRough: bool = true;   // (v123) the section's throat roughness and tumbling lumps (off for the shading's thickness probes)   // (v123) (whitewater 0..1, lip-edge foam 0..1, strength beta, Hs)
fn loadBrl(x: f32, s: i32) -> Brl {
  let fx = x / SW_DX - 0.5; let ic = clamp(i32(round(fx)), 1, i32(SW_NX) - 2); let t = clamp(fx - f32(ic), -0.5, 0.5);
  let ac = textureLoad(brkT, vec2i(ic, s * 2), 0); let mc = textureLoad(brkT, vec2i(ic, s * 2 + 1), 0);
  let wq = vec3f(0.5 * (0.5 - t) * (0.5 - t), 0.75 - t * t, 0.5 * (0.5 + t) * (0.5 + t));
  let dq = vec3f(t - 0.5, -2.0 * t, t + 0.5);
  var A = vec4f(0.0); var M = vec4f(0.0); var C = vec2f(0.0); var dz = 0.0;
  for (var k = 0; k < 3; k++) {
    var a = textureLoad(brkT, vec2i(ic + k - 1, s * 2), 0); var m = textureLoad(brkT, vec2i(ic + k - 1, s * 2 + 1), 0);
    var cc = vec2f(textureLoad(brkT, vec2i(ic + k - 1, 4 + s * 2), 0).z, textureLoad(brkT, vec2i(ic + k - 1, 5 + s * 2), 0).x);
    if (abs(a.x - ac.x) > 0.9 || m.x < 1e-4) { a = ac; m = mc; m.x = 0.0; cc = vec2f(textureLoad(brkT, vec2i(ic, 4 + s * 2), 0).z, textureLoad(brkT, vec2i(ic, 5 + s * 2), 0).x); }   // (another breaker or none there: this one tapers out)
    A += a * wq[k]; M += m * wq[k]; C += cc * wq[k]; dz += a.x * dq[k];
  }
  return Brl(A.x, A.y, max(A.z, 0.3), A.w, M.x, M.y, M.z, M.w, dz / SW_DX, C.x, C.y);
}
// (v123) the barrel is the Barrel Lab's parametric section (breaker_wgsl.js: body, cavity, lip ring, tumbling roller) at
// each point of the smoothed crest curve, with that point's own strength (from the lidar bed slope under it), size and
// phase; blended into the sim's surface by a weight that is 1 round the crest and falls to 0 behind it, ahead of the lip's
// landing, along the crest's ends and in the shoulder (two fields that agree away from the crest: no box, no seam).
fn wField(p: vec3f) -> f32 {
  let h = waterH(p.xz);
  gBrlNear = false; gWKind = 0.0; gWSlot = -1.0;
  if (SWU[1].z < 0.5) { return p.y - h; }
  let l = swLoc(p.xz);
  if (l.x < SW_DX * 1.5 || l.y < 0.0 || l.x > (SW_NX - 1.5) * SW_DX || l.y > SW_NZ * SW_DX) { return p.y - h; }
  var f = p.y - h;
  var wBest = 0.0;
  let icq = clamp(i32(round(l.x / SW_DX - 0.5)), 1, i32(SW_NX) - 2);
  for (var s = 0; s < 2; s++) {
    let mq = textureLoad(brkT, vec2i(icq, s * 2 + 1), 0);
    if (mq.x < 0.004) { continue; }
    let aq = textureLoad(brkT, vec2i(icq, s * 2), 0);
    let Hq = aq.z; let uq = l.y - aq.x;
    if (uq < -3.6 * Hq - 0.4 || uq > 2.0 * Hq + 0.4 || p.y > aq.y + 2.0 * Hq + 0.3 || p.y < aq.y - 1.0 * Hq - 0.3) { continue; }
    let B = loadBrl(l.x, s);
    if (B.w < 0.004) { continue; }
    // (v123 check) toward the crest's ends (w falling over its 1.5 m taper) the section shrinks to the sim's own crest
    // height there, so the two blended fields agree and the end is a sloping shoulder, not a wall of the full section's height
    let He = mix(clamp(B.yc - B.yt, 0.3, B.Hs), B.Hs, smoothstep(0.35, 1.0, B.w));
    // (v130) and its phase eases back to before the throw (tl -0.3: a steep face, no cavity), so the tube narrows to a
    // cone and the lip shrinks to nothing along the end (a peeling shoulder) instead of the mixed fields closing the tube
    // with a flat wall across the crest
    let tauE = mix(min(B.tau, -0.3), B.tau, smoothstep(0.25, 1.0, B.w));
    let sp = plState(He, tauE * sqrt(B.Hs / He), B.xi, (B.yc - B.yt) / He);
    var g = plGeom(sp, l.x);
    g.cav *= smoothstep(0.3, 0.9, B.w);   // (the tube closes before the crest's end blends it out: no open end cap)
    let u = plU((l.y - B.zc) * inverseSqrt(1.0 + B.dz * B.dz) / He, g);
    let v = (p.y - B.yt) / He - 0.05 * g.A;
    if (u < -3.6 || u > 2.1 || v > 1.9 || v < -1.1) { continue; }
    let wx = B.w * smoothstep(-3.5, -2.3, u) * smoothstep(2.0, 1.45, u);
    if (wx < 0.004) { continue; }
    let cb = 1.6 * sqrt(9.81 * He);
    let r = plSec(u, v, g, vec3f(l.x, p.y, l.y), He, R.camPos.w, cb, gPlRough);
    var fb = r.d * He;
    let thickM = mix(1.5 * He, r.th * He, r.lipw);
    let thin = r.lipw > 0.5 && thickM < clamp(0.12 * He, 0.12, 0.35) && v > 0.2;
    if (gNoShell && thin) { fb = abs(fb) + 0.02; }
    if (abs(fb) < 1.2) { gBrlNear = true; }
    f = mix(f, fb, wx);
    if (wx > wBest) {
      wBest = wx;
      if (wx > 0.5) {
        gWKind = select(1.0, 3.0, thin && !gNoShell); gWSlot = f32(s);
        let lipK = r.lipw * smoothstep(0.3, 0.7, v);
        gBP = vec4f(thickM, lipK, wx, B.spray);
        // along the flow: round the cavity on the lip, up the face elsewhere (the water's own path, at about c_b)
        let along = select(u + v, r.psi * g.a, r.lipw > 0.5) * He;   // (u + v: on the near-vertical face and the cavity's back wall u alone is constant up the wall and drew vertical stripes)
        gBQ = vec4f(cb * (0.4 + 0.6 * g.tau), along, l.x, u * He);
        let ww = select(0.0, smoothstep(0.1, -0.04, r.dm) * smoothstep(0.01, 0.15, g.mh), g.mh > 0.01);
        gBA = vec4f(ww, r.lipw * smoothstep(g.psT - 0.7, g.psT, r.psi) * smoothstep(0.4, 0.9, g.tau), sp.be, He);
      }
    }
  }
  return f;
}
fn brAux() -> vec4f { return gBA; }
fn wFieldN(p: vec3f) -> vec3f {
  let e = 0.6 * SW_DX;
  let k = gWKind; let s = gWSlot; let bp = gBP; let bq = gBQ; let bx = gBA;
  // (v112: four-tap tetrahedral gradient, the field is C1 now)
  let k1 = vec3f(1.0, -1.0, -1.0); let k2 = vec3f(-1.0, -1.0, 1.0); let k3 = vec3f(-1.0, 1.0, -1.0); let k4 = vec3f(1.0, 1.0, 1.0);
  let n = normalize(k1 * wField(p + k1 * e) + k2 * wField(p + k2 * e) + k3 * wField(p + k3 * e) + k4 * wField(p + k4 * e));
  gWKind = k; gWSlot = s; gBP = bp; gBQ = bq; gBA = bx;
  return n;
}
`;
}
