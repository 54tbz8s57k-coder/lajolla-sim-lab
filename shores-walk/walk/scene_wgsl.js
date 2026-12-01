// The walk page's scene kernel: real terrain (CoNED clipmap + the M1 0.5 m lidar block), Scripps Pier SDF, a refracted
// swell with shoaling, foam and swash, the sand and sandstone materials, and the robot. Output: linear radiance, alpha = distance.
// Sources: the clipmap functions are copied from world/world.js (TERRAIN_LIB, lines 33-133) with M1 added; sandAlbedo,
// sandMicroNormal, fbm2, ggx from shaders.js (lines 211, 4597-4650); the sea shading follows world.js fs (Fresnel, refracted bed,
// absorption) and shaders.js fresnel. Everything else is new for M1 stage 1.
export const RU_STRUCT = /* wgsl */`
struct RU {
  camPos: vec4f,   // eye (map frame); w: time s
  camRight: vec4f, // w: tan(fov/2)
  camUp: vec4f,    // w: aspect
  camFwd: vec4f,   // w: radians per pixel
  sunTrue: vec4f,  // the sun, diorama frame (sky kernels); w: elevation rad
  moonDir: vec4f,  // diorama frame; w: lit fraction
  sunCol: vec4f,   // sunlight on the scene; w: sun power
  fog: vec4f,      // (no sea fog in stage 1: zeros)
  fog2: vec4f,
  sunMap: vec4f,   // light direction in the map frame (sun or moon); w: night 0..1
  wat: vec4f,      // still water level NAVD88, MSL, swell A height, swell A omega
  wat2: vec4f,     // swell B height, swell B omega, run-up m, wind chop
  res: vec4f,      // width, height, exposure, frame
  rbP: vec4f,      // robot body centre; w: shown
  rbX: vec4f, rbY: vec4f, rbZ: vec4f,
  rhP: vec4f,      // robot head centre; w: LED level
  rhX: vec4f, rhY: vec4f, rhZ: vec4f,
  rArm: vec4f,     // left swing, right swing, blink 0 open .. 1 shut, mood
  rEye: vec4f,     // glance u, glance v, mouth level, LED gain
  mode: vec4f,     // 0 scene, 1 clean room on white, 2 on black; quality; walker x, z
  wind: vec4f,     // wind direction x, z (map), speed m/s, -
  uw: vec4f,       // TAA jitter x, y (pixels); lens half height m (a half-submerged camera splits along the waterline); under-water blend
  bub: array<vec4f, 24>,  // bubbles: centre, radius (0: none)
  wake: array<vec4f, 8>,  // wake points: x, z, age s, strength
  sh: array<vec4f, 4>,    // (v108) sky irradiance over pi, order-1 SH per channel (A, B.xyz; diorama frame); (v126) [3] the weather on the ground: surface film, damp sand, puddles 0..1, rain mm/h
  lt: array<vec4f, 4>,    // (v127) lightning (storm.js): [0] channel at the cloud base xyz, line intensity J; [1] its ground end xyz, diffuse glow power; [2] glow centre xyz, radius; [3] colour
  cw: array<vec4f, 2>,    // (v127) cliff runoff (runoff.js): [0] box X0, Z0, size x, z (m); [1] shown, wetness floor, time s, -
};
// (v108) the sky's radiance against its own sun: the v94 sky gives a diffuse-to-direct ratio on a level surface of about
// 1.0 in green at 26 degrees (3 Nov, 15:00), about twice a clear-sky estimate (Rayleigh 0.097 + AOD 0.1 single scattering
// plus 20% multiple scattering: about 0.45). Everything that sees the sky (the sky pixels, reflections, the sky light,
// the meter) takes it times this, so sun and sky agree; v2 halved the sky light only (skyAmb x 0.5), not what was seen.
const SKY_K: f32 = 1.0;   // (v120: 1, as the diorama: the sky is seen and lights at its own radiance)
`;
// (v124) without the city layer (?city=0): stubs, so the scene compiles the same calls
const CITY_STUB = /* wgsl */`
fn cityPix(pos: vec2f) -> vec4f { return vec4f(0.0, 0.0, 0.0, -1.0); }
fn cityTopH(q: vec2f) -> f32 { return -1e4; }
fn cityTopC(q: vec2f, tx: f32) -> vec3f { return vec3f(-1e4, 1e4, -1e4); }
fn cityGroundAO(p: vec3f) -> f32 { return 1.0; }
fn cityGround(p: vec3f, s: ptr<function, Surf>) { }
`;
import { LT_LIB } from './storm_wgsl.js';
export function sceneWGSL(o) {
  const { NL, TEX, TILE, CELL, SLOTS, MAP, HS, HO, MSL, m1, PH, pierW, hashLib } = o;
  const surfW = o.surfW || '';   // (v109) the surf window's sampling and barrel geometry (surf_wgsl.js surfSceneWGSL)
  const MTEX = TEX / CELL;
  return hashLib + RU_STRUCT + /* wgsl */`
struct CU { win: array<vec4f, ${NL}>, fade: array<vec4f, ${NL * SLOTS}>, m1: vec4f };
${LT_LIB}
// (v127) the cliff runoff sim's state (runoff.js): water mm, sediment, face wetness, mud mm; plume, speed; static: flow
// accumulation, seep line, material, slope
@group(0) @binding(25) var roA: texture_2d<f32>;
@group(0) @binding(26) var roB: texture_2d<f32>;
@group(0) @binding(27) var roS: texture_2d<f32>;
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<uniform> CL: CU;
@group(0) @binding(2) var hT: texture_2d_array<u32>;
@group(0) @binding(3) var mT: texture_2d_array<u32>;
@group(0) @binding(4) var m1T: texture_2d<f32>;   // (v110) float metres, -1e4 outside the survey
@group(0) @binding(5) var m1M: texture_2d<u32>;
@group(0) @binding(6) var skyTex: texture_2d<f32>;
@group(0) @binding(7) var lin: sampler;
@group(0) @binding(8) var phT: texture_2d<f32>;
const PI: f32 = 3.14159265;
const MAP = ${MAP}.0; const MSL = ${MSL}; const HS = ${HS}; const HO = ${HO}.0;
const M1O = vec2f(${m1.X0}.0, ${m1.Z0}.0); const M1N = vec2i(${m1.nx}, ${m1.nz}); const M1C: f32 = 4.0;
const ORG = vec2f(5600.0, 3300.0);   // local origin for fine noise (keeps f32 precision at grain scale)
const PHO = vec2f(${PH.X0}.0, ${PH.Z0}.0); const PHC: f32 = ${PH.cell}.0; const PHN = vec2i(${PH.nx}, ${PH.nz});
var<private> gFoot: f32 = 0.0;
var<private> gStrand: f32 = 0.0;   // (v123) the sim's foam stranded on the sand at the shaded point
// (v113) the pipeline's path: 0 the eye is well above the water (no under-water code), 1 either (the lens may straddle
// the surface), 2 well under it (no above-water code). The walk picks the pipeline from the eye's height each frame.
override UW: i32 = 1;
// (v113) the sun's visibility at the shaded point: one shadow ray per pixel, traced at one call site per path (fs and
// underPixel) and read by the shading functions (was a whole inlined march in each of seven of them)
var<private> gSV: f32 = 1.0;
var<private> gN0: vec3f = vec3f(0.0, 1.0, 0.0);
var<private> gPN: vec3f = vec3f(0.0, 1.0, 0.0);
fn shadowOnce(p: vec3f, n: vec3f, far: bool, fine: bool) {
  let sB = gBed; let sG = gGrad;
  gSV = sunVis(p, n, R.sunMap.xyz, far, fine);
  gBed = sB; gGrad = sG;
}
fn fadeK(freq: f32) -> f32 { return 1.0 - smoothstep(0.25, 0.5, gFoot * freq); }
// ---- shaders.js:211
fn fbm2(p: vec2f, oct: i32) -> f32 {
  var a = 0.5; var s = 0.0; var q = p;
  for (var i = 0; i < oct; i++) { s += a * vnoise2(q); q = q * 2.03 + vec2f(17.1, 9.3); a *= 0.5; }
  return s;
}
// ---- world.js TERRAIN_LIB (u.win -> CL.win, u.misc.w -> R.camFwd.w)
fn wrap(i: i32, n: i32) -> i32 { return ((i % n) + n) % n; }
fn hLoad(L: i32, x: i32, z: i32) -> f32 { return f32(textureLoad(hT, vec2i(wrap(x, ${TEX}), wrap(z, ${TEX})), L, 0).r) * HS + HO; }
fn hBil(L: i32, p: vec2f) -> f32 {
  let q = p / CL.win[L].z - 0.5; let f = fract(q); let i = vec2i(floor(q));
  return mix(mix(hLoad(L, i.x, i.y), hLoad(L, i.x + 1, i.y), f.x), mix(hLoad(L, i.x, i.y + 1), hLoad(L, i.x + 1, i.y + 1), f.x), f.y);
}
fn fadeAt(L: i32, t: vec2i) -> f32 {
  let w = CL.win[L];
  let k = i32(w.w);
  if (t.x < 0 || t.y < 0 || t.x >= k || t.y >= k) { return 1.0; }
  let d = t - vec2i(w.xy);
  if (d.x < 0 || d.y < 0 || d.x >= ${SLOTS} || d.y >= ${SLOTS}) { return 0.0; }
  return CL.fade[L * ${SLOTS} + wrap(t.y, ${SLOTS})][wrap(t.x, ${SLOTS})];
}
fn levelW(L: i32, p: vec2f) -> f32 {
  let q = p / (CL.win[L].z * ${TILE}.0); let t = vec2i(floor(q)); var w = fadeAt(L, t);
  if (w <= 0.0) { return 0.0; }
  let f = q - vec2f(t); const B = 0.125;
  if (f.x < B) { w = min(w, mix(fadeAt(L, t + vec2i(-1, 0)), 1.0, smoothstep(0.0, B, f.x))); }
  if (f.x > 1.0 - B) { w = min(w, mix(fadeAt(L, t + vec2i(1, 0)), 1.0, smoothstep(0.0, B, 1.0 - f.x))); }
  if (f.y < B) { w = min(w, mix(fadeAt(L, t + vec2i(0, -1)), 1.0, smoothstep(0.0, B, f.y))); }
  if (f.y > 1.0 - B) { w = min(w, mix(fadeAt(L, t + vec2i(0, 1)), 1.0, smoothstep(0.0, B, 1.0 - f.y))); }
  return w;
}
fn lodAt(p: vec2f, dist: f32) -> f32 { return lodLd(p, max(log2(max(dist * R.camFwd.w, 1.0)), 0.0)); }
fn lodLd(p: vec2f, ld: f32) -> f32 {   // (v116: split from lodAt so the shadow-map build can pick its own level)
  var wl = 4.0;
  for (var L = 0; L < 4; L++) {
    if (f32(L + 1) <= ld) { continue; }
    let w = levelW(L, p);
    if (w >= 1.0) { wl = f32(L); break; }
    if (w > 0.0) { wl = f32(L) + 1.0 - w; break; }
  }
  return min(max(ld, wl), 4.0);
}
fn hAt(p: vec2f, lod: f32) -> f32 {
  let l = i32(floor(lod)); let f = smoothstep(0.3, 1.0, lod - f32(l));
  let a = hBil(l, p);
  if (f <= 0.0 || l >= 4) { return a; }
  return mix(a, hBil(l + 1, p), f);
}
fn inMap(p: vec2f) -> bool { return p.x >= 0.0 && p.y >= 0.0 && p.x < MAP && p.y < MAP; }
// ---- the M1 block: 0.5 m lidar, corner-sampled (texel i at X0 + i/2), 65535 outside the survey
fn inM1(p: vec2f) -> bool { let q = (p - M1O) * 2.0; return q.x >= 0.0 && q.y >= 0.0 && q.x < f32(M1N.x - 1) && q.y < f32(M1N.y - 1); }
fn hM1(p: vec2f) -> vec2f {
  let q = (p - M1O) * 2.0;
  if (q.x < 0.0 || q.y < 0.0 || q.x >= f32(M1N.x - 1) || q.y >= f32(M1N.y - 1)) { return vec2f(0.0); }
  let i = vec2i(floor(q)); let f = q - vec2f(i);
  let a = textureLoad(m1T, i, 0).r; let b = textureLoad(m1T, i + vec2i(1, 0), 0).r;
  let c = textureLoad(m1T, i + vec2i(0, 1), 0).r; let d = textureLoad(m1T, i + vec2i(1, 1), 0).r;
  if (min(min(a, b), min(c, d)) < -1000.0) { return vec2f(0.0); }
  return vec2f(mix(mix(a, b, f.x), mix(c, d, f.x), f.y), 1.0);
}
// (v110) the block up close: a uniform cubic B-spline over 4x4 texels (C2: no 0.5 m facets, no 2 cm terraces), blended
// to Catmull-Rom (interpolating, sharper) on the sheer faces above about 60 degrees so true cliff edges stay crisp.
// Returns height, dh/dx, dh/dz (per metre) and 1 when valid. [own; standard B-spline and Catmull-Rom weights]
fn bsW(t: f32) -> vec4f { let s = 1.0 - t; return vec4f(s * s * s, 3.0 * t * t * t - 6.0 * t * t + 4.0, -3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0, t * t * t) / 6.0; }
fn bsD(t: f32) -> vec4f { let s = 1.0 - t; return vec4f(-0.5 * s * s, 1.5 * t * t - 2.0 * t, -1.5 * t * t + t + 0.5, 0.5 * t * t); }
fn crW(t: f32) -> vec4f { return vec4f(-t * t * t + 2.0 * t * t - t, 3.0 * t * t * t - 5.0 * t * t + 2.0, -3.0 * t * t * t + 4.0 * t * t + t, t * t * t - t * t) * 0.5; }
fn crD(t: f32) -> vec4f { return vec4f(-3.0 * t * t + 4.0 * t - 1.0, 9.0 * t * t - 10.0 * t, -9.0 * t * t + 8.0 * t + 1.0, 3.0 * t * t - 2.0 * t) * 0.5; }
fn hM1c(p: vec2f) -> vec4f {
  let q = (p - M1O) * 2.0;
  if (q.x < 1.0 || q.y < 1.0 || q.x >= f32(M1N.x - 3) || q.y >= f32(M1N.y - 3)) { return vec4f(0.0); }
  let i = vec2i(floor(q)); let t = q - vec2f(i);
  let wx = bsW(t.x); let dx = bsD(t.x); let cx = crW(t.x); let cdx = crD(t.x);
  var rb = vec4f(0.0); var rd = vec4f(0.0); var rc = vec4f(0.0); var rcd = vec4f(0.0); var mn = 1e9;
  for (var j = 0; j < 4; j++) {
    let r = vec4f(textureLoad(m1T, i + vec2i(-1, j - 1), 0).r, textureLoad(m1T, i + vec2i(0, j - 1), 0).r, textureLoad(m1T, i + vec2i(1, j - 1), 0).r, textureLoad(m1T, i + vec2i(2, j - 1), 0).r);
    mn = min(mn, min(min(r.x, r.y), min(r.z, r.w)));
    rb[j] = dot(wx, r); rd[j] = dot(dx, r); rc[j] = dot(cx, r); rcd[j] = dot(cdx, r);
  }
  if (mn < -1000.0) { return vec4f(0.0); }
  let wy = bsW(t.y); let dy = bsD(t.y); let cy = crW(t.y); let cdy = crD(t.y);
  let hb = vec3f(dot(wy, rb), dot(wy, rd) * 2.0, dot(dy, rb) * 2.0);
  let hc = vec3f(dot(cy, rc), dot(cy, rcd) * 2.0, dot(cdy, rc) * 2.0);
  return vec4f(mix(hb, hc, smoothstep(1.6, 2.6, length(hb.yz))), 1.0);
}
// (v110) the beds of the Torrey Sandstone on the steep faces, as a height layer: the bed coordinate w rises with height
// (beds 0.45-1.1 m, pinching and swelling along the face); within each bed a smoothstep profile gives a near-level
// ledge (tread) and a steep riser, so h' = h + k (S(w) - w) / w' and dh'/dh = 1 + k (S' - 1). Hard beds stand out as
// tall risers over narrow treads, soft beds as wide recessed benches. gBed keeps the last bed for the colours. [own]
var<private> gBed: vec4f = vec4f(0.0);   // bed index, position in the bed 0..1, ledge strength, tread fraction
fn bedW(h: f32, q: vec2f) -> f32 { return (h + 0.5 * vnoise2(q * 0.04)) / 0.72 + 0.45 * vnoise2(vec2f(h * 1.1, 3.7)) + 0.9 * vnoise2(vec2f(h * 0.33, 8.1)); }   // (v113: + a slow term, beds 0.35 to 1.5 m)
fn strata(h: f32, g: vec2f, q: vec2f) -> vec2f {   // x: height change, y: d h'/d h
  let sl = length(g);
  let k0 = smoothstep(0.75, 1.5, sl) * smoothstep(2.5, 4.5, h);
  gBed = vec4f(0.0);
  if (k0 <= 0.0) { return vec2f(0.0, 1.0); }
  let w = bedW(h, q); let bi = floor(w); let u = w - bi;
  let hb = hash2i(vec2i(i32(bi), 41)); let hk = hash2i(vec2i(i32(bi), 43));
  let ft = mix(0.12, 0.6, hb);
  let k = k0 * clamp(mix(0.42, 0.95, hk) * (0.65 + 0.7 * vnoise2(q * 0.06 + vec2f(bi * 3.7, 1.0))), 0.0, 0.95);   // (v113: each bed's hardness also wanders along the face)
  let x = clamp((u - ft) / (1.0 - ft), 0.0, 1.0);
  let S = x * x * (3.0 - 2.0 * x); let dS = 6.0 * x * (1.0 - x) / (1.0 - ft);
  gBed = vec4f(bi, u, k, ft);
  return vec2f(k * (S - u) * 0.72, 1.0 + k * (dS - 1.0));
}
// joints: two regional sets of near-vertical cracks (irregular spacing, 3-4 m sets, some missing), cut into the steep
// faces as narrow grooves (depth across the face times the slope); talus: rounded blocks under the face. [own]
fn jointD(q: vec2f) -> f32 {
  let a = dot(q, vec2f(0.8, 0.6)) / 3.1 + 0.6 * vnoise2(q * 0.07) + 0.12 * vnoise2(q * 0.9);
  let b = dot(q, vec2f(-0.34, 0.94)) / 4.3 + 0.6 * vnoise2(q * 0.06 + 5.0) + 0.1 * vnoise2(q * 0.8 + 3.0);
  let da = abs(fract(a) - 0.5) * 3.1; let db = abs(fract(b) - 0.5) * 4.3;
  let ka = step(0.35, hash2i(vec2i(i32(floor(a)), 7))); let kb = step(0.45, hash2i(vec2i(i32(floor(b)), 9)));
  // (each crack runs a few beds and stops: broken by a patch field along it)
  let brk = smoothstep(0.4, 0.6, vnoise2(q * 0.35 + 9.0));
  return max(ka * (1.0 - smoothstep(0.03, 0.14, 1.55 - da)), kb * (1.0 - smoothstep(0.03, 0.14, 2.15 - db))) * brk;
}
// wind ripples on the dry sand (v110 height, was a normal tilt): crests across the wind about 8.5 cm apart, the spacing
// wandering 7-11 cm, crests forking and ending (a phase field warped at three scales), asymmetric, patchy; about 6 mm
// high. Faded by the pixel's footprint. Returns height and its gradient.
fn ripples(q: vec2f, foot: f32) -> vec3f {
  let wd = normalize(R.wind.xy + vec2f(1e-4, 0.0));
  let lam = 0.085;
  let fk = 1.0 - smoothstep(0.3, 0.6, foot / lam);
  if (fk <= 0.0) { return vec3f(0.0); }
  let amp = 0.006 * (0.35 + 0.65 * smoothstep(0.3, 0.7, fbm2(q * 0.25 + 3.0, 3))) * (0.7 + 0.6 * vnoise2(q * 1.3)) * fk;
  // (the spacing wanders through a slow phase term, about +-10%: dividing by a varying wavelength far from the origin
  // drew rings round every bump of the wavelength field)
  // (v123: + a 0.7 m wander, so crests bow and wave across a patch instead of running dead straight for metres)
  let pw = 22.0 * vnoise2(q * 0.3 + 2.0) + 5.0 * fbm2(q * 0.6, 3) + 6.5 * vnoise2(q * 1.4 + 7.0) + 2.2 * vnoise2(q * 3.1) + 1.4 * vnoise2(q * 9.0 + 4.0);
  // (v113) not one corduroy train: three, their crests turned -12, 0 and +13 degrees and 7.5, 8.5 and 9.8 cm apart, each
  // leading in its own slow patches; where two meet out of phase the crests fork (Y-junctions) or end, and the crests
  // also die out in patches a few crests long. Like dry_sand_01. [own]
  let d1 = vec2f(wd.x * 0.974 - wd.y * 0.226, wd.x * 0.226 + wd.y * 0.974);
  let d2 = vec2f(wd.x * 0.978 + wd.y * 0.208, -wd.x * 0.208 + wd.y * 0.978);
  var wt = vec3f(0.6, smoothstep(0.3, 0.75, vnoise2(q * 0.9 + 5.0)), smoothstep(0.35, 0.8, vnoise2(q * 0.75 + 9.0)));
  wt /= wt.x + wt.y + wt.z;
  let r = rip1(q, wd, lam, pw) * wt.x + rip1(q, d1, lam * 0.88, pw * 0.9 + 1.7) * wt.y + rip1(q, d2, lam * 1.15, pw * 1.1 + 4.1) * wt.z;
  // (v123) the dry upper beach is trampled and wind-scoured: ripples stand in patches a metre or two across with bare,
  // lumpy sand between (dry_sand_01), not one field to the horizon
  let tm = smoothstep(0.12, 0.42, vnoise2(q * 2.2 + 13.0)) * smoothstep(0.28, 0.58, fbm2(q * 0.45 + 21.0, 3));
  return r * amp * tm * 1.35;
}
fn rip1(q: vec2f, d: vec2f, lam: f32, ph0: f32) -> vec3f {   // one train: asymmetric crests (a gentle stoss, a steep lee)
  let ph = dot(q, d) * 6.2831853 / lam + ph0;
  return vec3f(cos(ph) + 0.35 * cos(2.0 * ph + 0.6), d * (-(sin(ph) + 0.7 * sin(2.0 * ph + 0.6)) * 6.2831853 / lam));
}
var<private> gGrad: vec2f = vec2f(0.0);   // the gradient of the last hFine
var<private> gHgt: bool = false;   // (v111 check) a height with its relief but no gradient (normalAt's difference taps)
var<private> gNeedG: bool = false;   // (v110) only the normal needs the detail's gradient: the march skips its extra taps
const FINE_D: f32 = 55.0;   // the B-spline and the ripples within this distance of the eye; strata and joints everywhere on the block
// (v111 check) one function for the march's coarse test and its detail: the bilinear block first (its four texels and
// slope); a point more than 0.6 m above it, or a coarse request (fine false), gets that back without the detail. The
// march and its bisection now take one height sample per iteration from one call site: v110 had about thirty inlined
// copies of the detail (each sunVis call inlined a trace with two), which cost register pressure on every pixel.
fn hFineY(p: vec2f, y: f32, fine: bool) -> vec2f {   // x: height, y: valid
  gBed = vec4f(0.0);
  let qq = (p - M1O) * 2.0;
  if (qq.x < 0.0 || qq.y < 0.0 || qq.x >= f32(M1N.x - 1) || qq.y >= f32(M1N.y - 1)) { return vec2f(0.0); }
  let i = vec2i(floor(qq)); let f = qq - vec2f(i);
  let a = textureLoad(m1T, i, 0).r; let b = textureLoad(m1T, i + vec2i(1, 0), 0).r;
  let c = textureLoad(m1T, i + vec2i(0, 1), 0).r; let d = textureLoad(m1T, i + vec2i(1, 1), 0).r;
  if (min(min(a, b), min(c, d)) < -1000.0) { return vec2f(0.0); }
  var base = vec4f(mix(mix(a, b, f.x), mix(c, d, f.x), f.y), mix(b - a, d - c, f.y) * 2.0, mix(c - a, d - b, f.x) * 2.0, 1.0);
  if (!fine || R.fog.x > 1.5 || y - base.x > 0.6) { gGrad = base.yz; return vec2f(base.x, 1.0); }
  let dE = length(p - R.camPos.xz);
  // (v111 check) in the march (no gradient wanted) the cubic within 35 m and the relief within about 25 m (a 5 cm
  // footprint): beyond, its few-pixel silhouette is not worth the march's cost; the normal and colours keep both to 55 m
  if (dE < select(35.0, FINE_D, gNeedG || gHgt) && R.fog.x < 0.5) { let bc = hM1c(p); if (bc.w > 0.5) { base = bc; } }
  let q = p - ORG;
  var h = base.x; var g = base.yz;
  // (in the march, the relief only where a pixel can resolve it: beyond, the normal and colours still carry it)
  let fE = (dE + abs(R.camPos.y - h)) * R.camFwd.w;
  if (R.fog.y > 0.5 || (!gNeedG && !gHgt && fE > 0.05)) { gBed = vec4f(0.0); gGrad = g; return vec2f(h, 1.0); }
  let st = strata(h, g, q);
  h += st.x; g *= st.y;
  let sl = length(base.yz);
  let kj = smoothstep(0.8, 1.4, sl) * smoothstep(2.5, 4.5, base.x);
  if (kj > 0.0) {
    let e = 0.05;
    let j0 = jointD(q); var jx = j0; var jz = j0;
    if (gNeedG) { jx = jointD(q + vec2f(e, 0.0)); jz = jointD(q + vec2f(0.0, e)); }
    let dpth = 0.18 * kj * min(sl, 3.0);
    h -= dpth * j0; g -= dpth * vec2f(jx - j0, jz - j0) / e;
  }
  let kt = smoothstep(0.12, 0.35, sl) * smoothstep(1.0, 0.6, sl) * smoothstep(R.wat.x + 9.0, R.wat.x + 3.5, base.x) * smoothstep(2.0, 3.5, base.x);
  if (kt > 0.0) {
    let e = 0.04;
    if (gNeedG) {
      let tb = vec3f(vnoise2(q * 2.6), vnoise2((q + vec2f(e, 0.0)) * 2.6), vnoise2((q + vec2f(0.0, e)) * 2.6));
      let tf = smoothstep(vec3f(0.35), vec3f(0.75), tb) * 0.16 + vec3f(vnoise2(q * 7.0), vnoise2((q + vec2f(e, 0.0)) * 7.0), vnoise2((q + vec2f(0.0, e)) * 7.0)) * 0.04;
      h += kt * tf.x; g += kt * vec2f(tf.y - tf.x, tf.z - tf.x) / e;
    } else { h += kt * (smoothstep(0.35, 0.75, vnoise2(q * 2.6)) * 0.16 + vnoise2(q * 7.0) * 0.04); }
  }
  let kr = smoothstep(0.14, 0.05, sl) * smoothstep(R.wat.x + R.wat2.z + 0.1, R.wat.x + R.wat2.z + 0.4, base.x) * smoothstep(FINE_D * 0.5, FINE_D * 0.3, dE);
  // (only in the normal: 6 mm of relief changes no silhouette, and in the march it cost about 2 ms on WK-06)
  if (kr > 0.0 && gNeedG) {
    // (the footprint along the view: stretched by the grazing angle, or the crests alias into rings at a few metres)
    let dy = max(R.camPos.y - base.x, 0.05); let sg = dy / length(vec2f(dE, dy));
    let r = ripples(q, dE * R.camFwd.w / max(sg, 0.08)) * kr; h += r.x; g += r.yz;
  }
  gGrad = g;
  return vec2f(h, 1.0);
}
fn hFine(p: vec2f) -> vec2f { return hFineY(p, -1e9, true); }
fn hAll(p: vec2f, lod: f32) -> f32 { let m = hFine(p); if (m.y > 0.5) { return m.x; } return hAt(p, lod); }
// the bilinear block without detail: for stepping well above the ground, the AO horizon and the 10 m face frame
fn hCoarse(p: vec2f, lod: f32) -> f32 { let m = hM1(p); if (m.y > 0.5) { return m.x; } return hAt(p, lod); }
struct Hit { t: f32, lod: f32, steps: f32 };
// (v116) the sun shadow height map: per ground texel, the lowest height from which the ray toward the sun clears the
// terrain (the max over distance d along the sun's azimuth of h(d) - d tan(elevation)), and the ray length to the
// texel that sets it, for the penumbra. Three cascades round the eye (0.5, 2 and 8 m texels, 512 each), double-buffered
// in six layers, built by smMain a slice a frame when the sun turns more than 0.1 degrees, the eye moves an eighth of a
// cascade or tiles arrive. Replaces the per-pixel terrain shadow ray (pier and robot keep their exact shadow rays).
@group(0) @binding(14) var smT: texture_2d_array<f32>;
@group(0) @binding(15) var<uniform> SM: array<vec4f, 4>;   // per cascade: origin x, z, texel m, front layer; [3].w: N
// (v130) ba: the crown layer, palms and high-crowned trees as elevated occluders (a height map would cast a crown down
// to the ground as a solid wedge): the band of heights over this texel whose ray to the sun passes through a crown,
// [lo, hi] (lo > hi: none). Each texel's band is tested at the point's height and the four results are blended.
fn smCrownIn(b: vec2f, y: f32) -> f32 { return smoothstep(b.x - 0.2, b.x + 0.2, y) * (1.0 - smoothstep(b.y - 0.2, b.y + 0.2, y)); }
fn smFetch(c: i32, p: vec2f, y: f32) -> vec4f {
  let s = SM[c]; let N = SM[3].w;
  let q = (p - s.xy) / s.z - 0.5;
  if (q.x < 1.0 || q.y < 1.0 || q.x > N - 2.0 || q.y > N - 2.0) { return vec4f(0.0); }
  let i = vec2i(floor(q)); let f = q - vec2f(i); let ly = i32(s.w);
  let a = textureLoad(smT, i, ly, 0); let b = textureLoad(smT, i + vec2i(1, 0), ly, 0);
  let c2 = textureLoad(smT, i + vec2i(0, 1), ly, 0); let d = textureLoad(smT, i + vec2i(1, 1), ly, 0);
  let cr = mix(mix(smCrownIn(a.ba, y), smCrownIn(b.ba, y), f.x), mix(smCrownIn(c2.ba, y), smCrownIn(d.ba, y), f.x), f.y);
  return vec4f(mix(mix(a.rg, b.rg, f.x), mix(c2.rg, d.rg, f.x), f.y), 1.0, cr);
}
fn smVis(p: vec3f) -> f32 {
  for (var c = 0; c < 3; c++) {
    let m = smFetch(c, p.xz, p.y);
    if (m.z > 0.5) {
      let clr = (p.y - m.x) / max(m.y, 0.5);
      return smoothstep(0.0, 1.0, clamp(0.5 + 0.5 * clr / (SUN_R * 1.5), 0.0, 1.0)) * (1.0 - 0.92 * m.w);   // (crowns: some light through the fronds)
    }
  }
  return 1.0;
}
// (v108) the smallest clearance angle met by the last trace (height above the ground over distance): a soft edge for
// the terrain's shadow from the sun's angular radius
var<private> gClr: f32 = 1e3;
var<private> gWBot: f32 = -1e9;   // (v111 check) below this the ground is always under water: the eye's march skips its detail there (the water's shading has its own bed)
var<private> gFineT: f32 = 1e9;   // (v110) march distance up to which the detailed surface is used (shadow rays: their first metres)
const SUN_R: f32 = 0.00465;   // the sun's angular radius, rad
const SM_CONTACT: bool = ${o.smContact ? 'true' : 'false'};
fn trace(ro: vec3f, rd: vec3f, t0: f32, t1: f32, maxSteps: i32, fine: bool) -> Hit {
  var t = t0; var hit = Hit(-1.0, 0.0, 0.0);
  let inv = 1.0 / (rd.xz + vec2f(1e-6));
  var prevT = t0;
  // (v111 check) the bisection runs in the same loop (bis >= 0) so the height is sampled at one call site
  var bis = -1; var ba = 0.0; var bb = 0.0; var blod = 0.0; var l = 0; var ca = 0.0; var cb = 0.0; var cPrev = 1.0;
  for (var s = 0; s < maxSteps + 8; s++) {
    var tq = t; var lod = blod; var inB = false;
    if (bis < 0) {
      if (s >= maxSteps || t >= t1) { break; }
      hit.steps = f32(s);
      let p = ro + rd * t;
      // (v113) a rising ray above the highest ground loaded (R.wind.w, kept by the walk from the tiles' max maps) can hit
      // nothing more: most of a shadow ray's 600-2500 m
      if (rd.y > 0.0 && p.y > R.wind.w) { break; }
      if (!inMap(p.xz)) {
        if ((p.x < 0.0 && rd.x <= 0.0) || (p.x >= MAP && rd.x >= 0.0) || (p.z < 0.0 && rd.z <= 0.0) || (p.z >= MAP && rd.z >= 0.0)) { break; }
        t += 8.0; continue;
      }
      lod = lodAt(p.xz, t); l = i32(floor(lod));
      inB = inM1(p.xz);
      let marg = select(0.0, 2.5, inB);
      var skipped = false;
      for (var lv = 4; lv >= l; lv--) {
        let w = CL.win[lv];
        let tile = vec2i(floor(p.xz / (w.z * ${TILE}.0)));
        if (fadeAt(lv, tile) <= 0.0) { continue; }
        let cs = w.z * ${CELL}.0; let c = vec2i(floor(p.xz / cs));
        let top = f32(textureLoad(mT, vec2i(wrap(c.x, ${MTEX}), wrap(c.y, ${MTEX})), lv, 0).r) * HS + HO + w.z + marg;
        if (p.y <= top) { continue; }
        let box = (vec2f(c) + step(vec2f(0.0), rd.xz)) * cs;
        let tb = (box - p.xz) * inv;
        var dt = min(tb.x, tb.y);
        if (rd.y < 0.0) { dt = min(dt, (top - p.y) / rd.y); }
        prevT = t; t += max(dt, 0.02) + 0.01; skipped = true; break;
      }
      if (skipped) { continue; }
      if (inB) {
        // the block's own max-map, 4 m cells
        let c = vec2i(floor((p.xz - M1O) / M1C));
        let top = f32(textureLoad(m1M, clamp(c, vec2i(0), vec2i(M1N / 8 - 1)), 0).r) * HS + HO + 0.35;   // (v110: + the cubic's overshoot, the talus and ledge detail)
        if (p.y > top) {
          let box = (vec2f(c) + step(vec2f(0.0), rd.xz)) * M1C + M1O;
          let tb = (box - p.xz) * inv;
          var dt = min(tb.x, tb.y);
          if (rd.y < 0.0) { dt = min(dt, (top - p.y) / rd.y); }
          prevT = t; t += max(dt, 0.01) + 0.01; continue;
        }
      }
    } else {
      // (v111 check) four halvings and then the secant through the bracket's clearances (was seven halvings)
      if (bis >= 4) { hit.t = clamp(ba + (bb - ba) * ca / max(ca - cb, 1e-5), ba, bb); hit.lod = blod; return hit; }
      tq = 0.5 * (ba + bb);
    }
    let q = ro + rd * tq;
    // (v110) the detailed surface only within 0.6 m of the bilinear one (the detail and the cubic stay inside that)
    let hm = hFineY(q.xz, q.y, fine && tq < gFineT && q.y > gWBot);
    var h = hm.x;
    if (hm.y < 0.5) { h = hAt(q.xz, lod); }
    if (bis >= 0) { if (q.y < h) { bb = tq; cb = q.y - h; } else { ba = tq; ca = q.y - h; } bis++; continue; }
    gClr = min(gClr, (q.y - h) / max(t, 0.5));
    if (q.y < h) { bis = 0; ba = prevT; bb = t; blod = lod; ca = max(cPrev, 0.0); cb = q.y - h; continue; }
    prevT = t; cPrev = q.y - h;
    let res = select(CL.win[l].z, 0.5, inB);
    t += max(max(res * 0.6, t * 0.0015), min((q.y - h) * 0.4, res * 3.0));
  }
  return hit;
}
fn normalAt(p: vec2f, lod: f32, t: f32) -> vec3f {
  // (v110) on the block: the analytic gradient of the B-spline and its detail within FINE_D of the eye; beyond, central
  // differences over 0.5 m or the footprint (the float block has no 2 cm steps any more)
  // (v111 check) the taps in one loop with a bound the compiler cannot unroll (one inlined copy of the detail, not
  // five); the centre tap comes last, anywhere on the block, so its gBed is the shaded point's for groundSurf
  let dE = length(p - R.camPos.xz);
  let onB = inM1(p);
  let kA0 = select(0.0, smoothstep(FINE_D, FINE_D * 0.75, dE), onB && dE < FINE_D);
  var e = select(CL.win[i32(floor(lod))].z, 0.5, onB);
  e = max(e, t * R.camFwd.w * 1.5);
  var hv = vec4f(0.0); var nA = vec3f(0.0, 1.0, 0.0); var kA = 0.0;
  var k0 = select(0, 4, kA0 >= 1.0); var k1 = select(4, 5, onB) + i32(min(R.fog.w, 0.0));
  gNeedG = true;
  for (var k = k0; k < k1; k++) {
    var o = vec2f(0.0);
    if (k == 0) { o = vec2f(-e, 0.0); } else if (k == 1) { o = vec2f(e, 0.0); } else if (k == 2) { o = vec2f(0.0, -e); } else if (k == 3) { o = vec2f(0.0, e); }
    gNeedG = k == 4; gHgt = k < 4;
    let m = hFineY(p + o, -1e9, true);
    if (k < 4) { var hh = m.x; if (m.y < 0.5) { hh = hAt(p + o, lod); } hv[k] = hh; }
    else if (m.y > 0.5) { nA = normalize(vec3f(-gGrad.x, 1.0, -gGrad.y)); kA = kA0; }
    else if (k0 == 4) { k0 = 0; k = -1; k1 = 4; kA = 0.0; }   // (the cubic failed at the block's edge: the differences after all)
  }
  gNeedG = false; gHgt = false;
  if (kA >= 1.0) { return nA; }
  let nF = normalize(vec3f(hv.x - hv.y, 2.0 * e, hv.z - hv.w));
  return normalize(mix(nF, nA, kA));
}
fn toD(d: vec3f) -> vec3f { return vec3f(-d.z, d.y, d.x); }
fn skyMap(dm: vec3f, lvl: f32) -> vec3f {
  let d = toD(dm);
  let u = atan2(d.z, d.x) * 0.15915494 + 0.5;
  let v = acos(clamp(d.y, -1.0, 1.0)) * 0.31830989;
  let hr = 0.5 * exp2(ceil(lvl)) / 256.0;
  return textureSampleLevel(skyTex, lin, vec2f(u, clamp(v, hr, 1.0 - hr)), lvl).rgb * SKY_K;
}
// (v108) sky light from the sky's own radiance: the order-1 SH the meter fits to the sky map each 10 frames (walk.js),
// plus the bounce off the ground below the horizon (sunlit sand, albedo from the sand below, warm), so faces turned
// down get warm light, not the old half-strength sky. v2's skyAmb was the coarsest sky level times 0.5.
const GND_A = vec3f(0.42, 0.37, 0.29);
// (v120) shaders.js skyAmb, verbatim in effect: RU.sh holds main.js ambSetup's gAmbUp, gAmbSun, gAmbAway (the sky map's
// coarsest level overhead, toward and away from the sun, times 0.36-0.55), read back with the meter; sh[3].xy the sun's
// horizontal direction (diorama frame). Replaces v108's SH fit with its fitted 0.72/0.71/0.53 share.
fn skyIrr(dm: vec3f) -> vec3f {
  let n = toD(dm);
  let side = dot(normalize(n.xz + vec2f(1e-5, 0.0)), R.sh[3].xy) * 0.5 + 0.5;
  return mix(mix(R.sh[2].xyz, R.sh[1].xyz, side), R.sh[0].xyz, clamp(abs(n.y) * 1.2, 0.0, 1.0));
}
fn eUp() -> vec3f { return (R.sunCol.rgb * max(R.sunMap.y, 0.0) + R.sh[0].xyz * 0.5) * 0.85; }
fn skyAmb(n: vec3f) -> vec3f {
  return mix(GND_A * eUp(), skyIrr(n), smoothstep(0.0, 1.0, n.y * 0.5 + 0.5));
}
// the environment seen in a reflection: the sky above the horizon, the lit ground below it (no ground in the sky map)
fn envAt(dm: vec3f, lvl: f32) -> vec3f {
  let sk0 = skyMap(vec3f(dm.x, max(dm.y, 0.0), dm.z), lvl);
  // (v128) R.sh[0].w: a forced deck past the sky map's depth 9 (walk.js kThick); its base seen in reflections is the
  // neutral grey the composite draws overhead, not the clamped deck's blue (0 on clear days and in the calendar)
  // (v129) and as dim as that base: the sky map's deck stops at depth 9, the real one (13-30) lets through about half as
  // much (diffuse transmission 1 / (1 + 0.75 tau (1 - g)), g 0.85: 0.66 at 9, 0.33 at 22); the sea under a closed deck
  // read 2.4x brighter than the sky over it
  let sk = mix(sk0, dot(sk0, vec3f(0.2126, 0.7152, 0.0722)) * vec3f(0.97, 1.0, 1.05) * 0.5, R.sh[0].w);
  return mix(GND_A * eUp(), sk, smoothstep(-0.06, 0.02, dm.y));
}
// aerial perspective (v108): Rayleigh plus the boundary layer's aerosol (AOD at 500 nm over the mixing height zi,
// Angstrom alpha; fog2 = aod, zi km, alpha), toward the horizon sky's own colour in that direction. v2 used one 11 km scale.
fn airHaze(c: vec3f, d: f32, rd: vec3f) -> vec3f {
  var hz = skyMap(normalize(vec3f(rd.x, max(rd.y, 0.015), rd.z)), 2.0);
  // (v110) looking down from height the path's own light is less than the horizon sky's (a finite path over a dark sea,
  // half its sky hidden by the ground): the far haze from 250 m read milky (FL-02). Dimmed and a little less blue.
  hz *= mix(vec3f(1.0), vec3f(0.72, 0.7, 0.64), smoothstep(-0.02, -0.25, rd.y));
  let lam = vec3f(0.61, 0.55, 0.465);
  let bR = vec3f(5.8e-6, 13.5e-6, 33.1e-6);
  let bA = R.fog2.x / max(R.fog2.y * 1000.0, 200.0) * pow(lam / 0.5, vec3f(-R.fog2.z));
  // a ray climbing out of the layer meets less of it
  let hm = max(R.camPos.y + rd.y * d * 0.5, 0.0);
  let tau = (bR * exp(-hm / 8000.0) + bA * exp(-hm / max(R.fog2.y * 1000.0, 200.0))) * d;
  return mix(hz, c, exp(-tau));
}
// ---- shaders.js ggx
fn ggx(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: f32) -> f32 {
  let hv = normalize(v + l);
  let nl = max(dot(n, l), 0.0); let nv = max(dot(n, v), 1e-4); let nh = max(dot(n, hv), 0.0); let vh = max(dot(v, hv), 0.0);
  let a = rough * rough; let a2 = a * a;
  let dd = nh * nh * (a2 - 1.0) + 1.0;
  let D = a2 / (PI * dd * dd);
  let vis = 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2) + 1e-5);
  let F = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
  return min(D * vis * F * nl, 60.0);
}
// ---- shaders.js sandAlbedo / sandMicroNormal (xz in local metres)
fn sandAlbedo(xz: vec2f) -> vec3f {
  let n1 = fbm2(xz * 0.9, 4);
  let n2 = vnoise2(xz * 55.0);
  let n3 = fbm2(xz * 3.5 + 4.0, 3);
  let gc = xz * 220.0;
  let ci = vec2i(floor(gc));
  let grain = hash2i(ci);
  let gj = vec2f(hash2i(ci + vec2i(17, 5)), hash2i(ci + vec2i(3, 29))) * 0.5 + 0.25;
  let gr = 0.16 + 0.14 * hash2i(ci + vec2i(41, 7));
  let fleck = 1.0 - smoothstep(gr * 0.55, gr, length(fract(gc) - gj));
  // (v108) La Jolla Shores arkosic sand, light tan-grey: rendered sunlit it should read r/g about 1.15, b/g about 0.75
  // (IMG_1261 sunlit 1.25/0.64 at a lower sun, IMG_3148 diffuse 1.06/0.90); v2's albedo read 1.09/0.90 under the new light
  var a = vec3f(0.48, 0.405, 0.285) * (0.84 + 0.3 * n1) * (0.9 + 0.2 * mix(0.5, n2, fadeK(55.0)));
  a = mix(a, vec3f(0.37, 0.33, 0.27), smoothstep(0.55, 0.8, n3) * 0.45);
  let fg = fadeK(220.0);
  a = mix(a, vec3f(0.2, 0.19, 0.17), mix(0.005, smoothstep(0.93, 1.0, grain) * fleck * 0.3, fg));
  a = mix(a, vec3f(0.6, 0.56, 0.48), mix(0.003, (1.0 - smoothstep(0.0, 0.05, grain)) * fleck * 0.25, fg));
  return a;
}
fn sandMicroNormal(xz: vec2f, n: vec3f, foot: f32) -> vec3f {
  // (v108 check) octave by octave, each faded by the pixel's footprint and differenced over a quarter of its own
  // period. v108 faded the whole stack at 4-20 mm and differenced over a fixed 4 mm, so its finest octaves
  // (6.5 and 13 mm periods) aliased into a regular waffle grid on the sand 3-8 m away (WK-03, WK-06)
  var g = vec2f(0.0);
  for (var i = 0; i < 6; i++) {
    let lo = i >= 3;
    let fq = select(38.0, 7.0, lo) * pow(2.03, f32(select(i, i - 3, lo)));
    let w = (select(0.6, 0.4, lo) * 0.5 * pow(0.5, f32(select(i, i - 3, lo)))) * (1.0 - smoothstep(0.25, 0.5, foot * fq));
    if (w <= 0.0) { continue; }
    let c = xz * fq + vec2f(17.1, 9.3) * f32(i);
    let eq = 0.25;
    g += w * fq / (2.0 * eq) * vec2f(vnoise2(c + vec2f(eq, 0.0)) - vnoise2(c - vec2f(eq, 0.0)), vnoise2(c + vec2f(0.0, eq)) - vnoise2(c - vec2f(0.0, eq)));
  }
  return normalize(n - vec3f(g.x, 0.0, g.y) * 0.012);
}
${pierW}
// ---- the robot (avatar.md): egg body, floating head, flush teardrop arms; parts in their own frames
fn sdEll(p: vec3f, r: vec3f) -> f32 { let k0 = length(p / r); let k1 = length(p / (r * r)); return k0 * (k0 - 1.0) / max(k1, 1e-6); }
fn sdRoundCone(p: vec3f, a: vec3f, b: vec3f, r1: f32, r2: f32) -> f32 {
  let ba = b - a; let l2 = dot(ba, ba); let rr = r1 - r2; let a2 = l2 - rr * rr; let il2 = 1.0 / l2;
  let pa = p - a; let y = dot(pa, ba); let z = y - l2; let xv = pa * l2 - ba * y; let x2 = dot(xv, xv);
  let y2 = y * y * l2; let z2 = z * z * l2;
  let k = sign(rr) * rr * rr * x2;
  if (sign(z) * a2 * z2 > k) { return sqrt(x2 + z2) * il2 - r2; }
  if (sign(y) * a2 * y2 < k) { return sqrt(x2 + y2) * il2 - r1; }
  return (sqrt(x2 * a2 * il2) + y * rr) * il2 - r1;
}
fn toBody(p: vec3f) -> vec3f { let q = p - R.rbP.xyz; return vec3f(dot(q, R.rbX.xyz), dot(q, R.rbY.xyz), dot(q, R.rbZ.xyz)); }
fn toHead(p: vec3f) -> vec3f { let q = p - R.rhP.xyz; return vec3f(dot(q, R.rhX.xyz), dot(q, R.rhY.xyz), dot(q, R.rhZ.xyz)); }
// the arm: a piece of a second shell round the egg (6 to 30 mm out, so a 6 mm seam), cut to a teardrop in side view
// and rounded 6 mm at the edges: it follows the body's curve exactly, flush at rest. The swing turns it about the
// shoulder (about body x), lifting it off the body.
fn eggD(b: vec3f) -> f32 { let s = 1.0 + 0.13 * clamp(b.y / 0.31, -1.0, 1.0); return sdEll(b, vec3f(0.19 * s, 0.31, 0.19 * s)); }
fn armD(b: vec3f, side: f32, sw: f32) -> f32 {
  let pv = vec3f(0.19, 0.1, 0.0);
  var q = vec3f(b.x * side, b.y, b.z) - pv;
  let cs = cos(sw); let sn = sin(sw);
  q = vec3f(q.x, q.y * cs + q.z * sn, -q.y * sn + q.z * cs) + pv;
  let shell = abs(eggD(q) - 0.018) - 0.006;
  let reg = max(sdRoundCone(vec3f(0.0, q.y, q.z), vec3f(0.0, 0.085, 0.0), vec3f(0.0, -0.175, 0.0), 0.05, 0.012), 0.1 - q.x);
  let m = vec2f(shell, reg);
  return length(max(m, vec2f(0.0))) + min(max(m.x, m.y), 0.0) - 0.006;
}
fn armsD(b: vec3f) -> f32 { return min(armD(b, 1.0, R.rArm.x), armD(b, -1.0, R.rArm.y)); }
// x: distance, y: part (10 body, 11 head, 12 arm)
fn robotSD(p: vec3f) -> vec2f {
  let b = toBody(p);
  let s = 1.0 + 0.13 * clamp(b.y / 0.31, -1.0, 1.0);
  var best = vec2f(sdEll(b, vec3f(0.19 * s, 0.31, 0.19 * s)), 10.0);
  let dA = armsD(b);
  if (dA < best.x) { best = vec2f(dA, 12.0); }
  let dH = sdEll(toHead(p), vec3f(0.15, 0.11, 0.12));
  if (dH < best.x) { best = vec2f(dH, 11.0); }
  return best;
}
fn robotBound(ro: vec3f, rd: vec3f) -> vec2f {
  let oc = ro - (R.rbP.xyz + R.rbY.xyz * 0.1); let b = dot(oc, rd); let c = dot(oc, oc) - 0.62 * 0.62;
  let h = b * b - c; if (h < 0.0) { return vec2f(1e9, -1.0); }
  let sq = sqrt(h); return vec2f(max(-b - sq, 0.0), -b + sq);
}
fn robotTrace(ro: vec3f, rd: vec3f, tmax: f32) -> vec2f {
  if (R.rbP.w < 0.5) { return vec2f(-1.0, 0.0); }
  let bd = robotBound(ro, rd);
  if (bd.y < 0.0 || bd.x > tmax) { return vec2f(-1.0, 0.0); }
  var t = bd.x;
  for (var i = 0; i < 96; i++) {
    let d = robotSD(ro + rd * t);
    if (d.x < 0.0002 + t * 0.0002) { return vec2f(t, d.y); }
    t += d.x * 0.9;
    if (t > min(bd.y, tmax)) { break; }
  }
  return vec2f(-1.0, 0.0);
}
fn robotNormal(p: vec3f) -> vec3f {
  let e = 0.0006; let k = vec2f(1.0, -1.0);
  return normalize(k.xyy * robotSD(p + k.xyy * e).x + k.yyx * robotSD(p + k.yyx * e).x + k.yxy * robotSD(p + k.yxy * e).x + k.xxx * robotSD(p + k.xxx * e).x);
}
fn robotShadow(ro: vec3f, rd: vec3f) -> f32 {
  if (R.rbP.w < 0.5) { return 1.0; }
  let bd = robotBound(ro, rd);
  if (bd.y < 0.0) { return 1.0; }
  var t = bd.x; var res = 1.0;
  for (var i = 0; i < 32; i++) {
    let d = robotSD(ro + rd * t).x;
    // (v108) penumbra from the sun's disc: half covered where the ray grazes the surface (v2: k = 10, about 6 degrees)
    res = min(res, 0.5 + 0.5 * d / (max(t, 1e-3) * SUN_R));
    if (res < 0.01) { return 0.0; }
    t += clamp(d, 0.005, 0.1);
    if (t > bd.y) { break; }
  }
  return smoothstep(0.0, 1.0, clamp(res, 0.0, 1.0));
}
// ---- pier trace, inside its box
fn pierBox(ro: vec3f, rd: vec3f) -> vec2f {
  let o = vec3f(dot(ro.xz - PB, PU), ro.y, dot(ro.xz - PB, PV));
  let d = vec3f(dot(rd.xz, PU), rd.y, dot(rd.xz, PV));
  let lo = vec3f(-1.0, -14.0, -4.8); let hi = vec3f(P_LEN + 1.0, 16.0, 11.6);
  let inv = 1.0 / (d + vec3f(1e-7));
  let ta = (lo - o) * inv; let tb = (hi - o) * inv;
  var tn = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), min(ta.z, tb.z));
  var tf = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
  // (5 Nov, pier head build) a second box over the head only, for the crane runways (c -7..14), the booms and the
  // 16.5 m mast; the span is the hull of the two (a single tall box cost about 3 ms in long low-sun shadow rays)
  let lo2 = vec3f(279.5, 9.0, -8.6); let hi2 = vec3f(P_LEN + 8.5, 27.5, 16.2);
  let ta2 = (lo2 - o) * inv; let tb2 = (hi2 - o) * inv;
  let tn2 = max(max(min(ta2.x, tb2.x), min(ta2.y, tb2.y)), min(ta2.z, tb2.z));
  let tf2 = min(min(max(ta2.x, tb2.x), max(ta2.y, tb2.y)), max(ta2.z, tb2.z));
  if (tf2 >= max(tn2, 0.0)) {
    if (tf >= max(tn, 0.0)) { tn = min(tn, tn2); tf = max(tf, tf2); } else { tn = tn2; tf = tf2; }
  }
  return vec2f(max(tn, 0.0), tf);
}
fn pierTrace(ro: vec3f, rd: vec3f, tmax: f32) -> vec3f {
  let bx = pierBox(ro, rd);
  if (bx.y < bx.x || bx.x > tmax) { return vec3f(-1.0, 0.0, 0.0); }
  var t = bx.x; let te = min(bx.y, tmax);
  for (var i = 0; i < 160; i++) {
    let d = pierSD(ro + rd * t);
    if (d.x < 0.002 + t * 0.0004) { return vec3f(t, d.y, f32(i)); }
    t += d.x;
    if (t > te) { break; }
  }
  return vec3f(-1.0, 0.0, 160.0);
}
fn pierNormal(p: vec3f) -> vec3f {
  let e = 0.004; let k = vec2f(1.0, -1.0);
  return normalize(k.xyy * pierSD(p + k.xyy * e).x + k.yyx * pierSD(p + k.yyx * e).x + k.yxy * pierSD(p + k.yxy * e).x + k.xxx * pierSD(p + k.xxx * e).x);
}
fn pierShadow(ro: vec3f, rd: vec3f) -> f32 {
  let bx = pierBox(ro, rd);
  if (bx.y < bx.x) { return 1.0; }
  var t = max(bx.x, 0.02); var res = 1.0;
  for (var i = 0; i < 72; i++) {
    let d = pierSD(ro + rd * t).x;
    res = min(res, 0.5 + 0.5 * d / (t * SUN_R));   // (v108) the sun's disc (v2: k = 18)
    if (res < 0.02) { return 0.0; }
    t += clamp(d, 0.02, 2.5);
    if (t > bx.y) { break; }
  }
  return smoothstep(0.0, 1.0, clamp(res, 0.0, 1.0));
}
fn pierAO(p: vec3f, n: vec3f) -> f32 {
  var o = 0.0; var w = 1.0;
  for (var i = 1; i <= 4; i++) { let h = 0.25 * f32(i) * f32(i); o += w * (h - pierSD(p + n * h).x); w *= 0.6; }
  return clamp(1.0 - 0.35 * o, 0.25, 1.0);
}
// ---- the sea: two refracted swells (phase map from swell.js), shoaling, breaking cap, swash. Mirrors swell.js waterAt.
struct Ph { s: vec2f, gA: vec2f, gB: vec2f, dep: f32 };
fn phAt(p: vec2f) -> Ph {
  let q = clamp((p - PHO) / PHC - 0.5, vec2f(0.0), vec2f(PHN - vec2i(2)));
  let i = vec2i(floor(q)); let f = q - vec2f(i);
  let a = textureLoad(phT, i, 0); let b = textureLoad(phT, i + vec2i(1, 0), 0);
  let c = textureLoad(phT, i + vec2i(0, 1), 0); let d = textureLoad(phT, i + vec2i(1, 1), 0);
  var o: Ph;
  let v = mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  o.s = v.xy; o.dep = v.z;
  let gx = mix(b - a, d - c, f.y) / PHC; let gz = mix(c - a, d - b, f.x) / PHC;
  o.gA = vec2f(gx.x, gz.x); o.gB = vec2f(gx.y, gz.y);
  return o;
}
fn profileW(th: f32, steep: f32, sk: f32) -> f32 {
  var t = th - 6.2831853 * round(th / 6.2831853);
  if (t > 0.0) { let x = t / PI; t = PI * (1.0 - pow(1.0 - x, 1.0 + sk)); } else { let x = -t / PI; t = -PI * (1.0 - pow(max(1.0 - x, 0.0), 1.0 / (1.0 + sk))); }
  let c = 0.5 + 0.5 * cos(t);
  return 2.0 * pow(c, 1.0 + 1.8 * steep) - 1.0;
}
struct Wv { h: f32, brk: f32, thA: f32, dep: f32, dirA: vec2f, swash: f32, wS: f32 };
var<private> gBedValid: bool = false;
// (v123) outside the swell's phase map its depth is the edge texel's, clamped: seen from high up (the NOAA oblique poses,
// 2.3 km) the sea there was shaded with a wrong depth (no absorption over shallow-looking water), so the seabed drew as
// sand-coloured land in patches with straight edges; there the bed is the terrain's own 8 m level (it covers the map)
fn bedAt(p: vec2f, ph: Ph) -> f32 {
  let m = hM1(p); if (m.y > 0.5) { return m.x; }
  let q = (p - PHO) / PHC;
  if (q.x < 0.5 || q.y < 0.5 || q.x > f32(PHN.x) - 1.5 || q.y > f32(PHN.y) - 1.5) { return hAt(p, 3.0); }
  return MSL - ph.dep;
}
fn waveAt(p: vec2f) -> Wv {
  let ph = phAt(p);
  let bed = bedAt(p, ph);
  let d = R.wat.x - bed;
  let edge = min(min(p.x - PHO.x, PHO.x + f32(PHN.x) * PHC - p.x), min(p.y - PHO.y, PHO.y + f32(PHN.y) * PHC - p.y));
  let fadeE = smoothstep(0.0, 300.0, edge);
  let sh = select(1.0, clamp(pow(30.0 / max(d, 0.4), 0.25), 1.0, 2.2), d < 30.0);
  var o: Wv; o.dep = d;
  var eta = 0.0;
  // swell A
  let kA = max(length(ph.gA), 1e-4);
  let aRawA = 0.5 * R.wat.z * sh; let aA = min(aRawA, 0.39 * max(d, 0.0)) * fadeE;
  let brkA = smoothstep(0.62, 0.92, 2.0 * aRawA / max(d, 0.05));
  let thA = ph.s.x - R.wat.w * R.camPos.w;
  eta += aA * profileW(thA, min(aA * kA * 3.0, 1.0), brkA * 1.6);
  // swell B
  let kB = max(length(ph.gB), 1e-4);
  let aRawB = 0.5 * R.wat2.x * sh; let aB = min(aRawB, 0.39 * max(d, 0.0)) * fadeE;
  let brkB = smoothstep(0.62, 0.92, 2.0 * aRawB / max(d, 0.05));
  let thB = ph.s.y - R.wat2.y * R.camPos.w;
  eta += aB * profileW(thB, min(aB * kB * 3.0, 1.0), brkB * 1.6);
  let sw = pow(0.5 + 0.5 * cos(thA - 0.9), 2.2);
  let wS = smoothstep(1.2, -0.2, d);
  let zsw = R.wat.x + R.wat2.z * sw * wS - 0.03;
  let a0 = R.wat.x + eta;
  o.h = a0 + (max(a0, zsw) - a0) * wS;
  o.brk = max(brkA * smoothstep(0.0, 0.05, aA), brkB * 0.6 * smoothstep(0.0, 0.05, aB));
  o.thA = thA; o.dirA = ph.gA / kA; o.swash = sw; o.wS = wS;
  // (v109) inside the surf window the sim's surface (its own swash and breaking), blended into the swell over the edge band
  // (v120) the sim's surface only where the surf is (under 8 m, gone past 14 m): it is a shallow-water solver on 5 cm
  // cells, and in deep water (the user's DIVE view over 35 m) its short waves drew a fine stripe moire, bright ribs and
  // stair steps on the surface seen from below; out there the refracted swell is the surface, as in the diorama's sea
  let swl = swLoc(p); let sww = swWeight(swl) * smoothstep(14.0, 8.0, d);
  if (sww > 0.0) { let pk = swPk0(swl);
    // a sheet under 2 cm is drawn by the sand's film (groundSurf), not as a water surface: as water it showed flat
    // pools with cut edges where the refracted bed march had no depth to work with (WK-02 first pass)
    let eS = mix(min(pk.x, bed - 0.02), pk.x, smoothstep(0.006, 0.02, pk.y));
    o.h = mix(o.h, eS, sww); o.brk = mix(o.brk, clamp(pk.z, 0.0, 1.0), sww); o.wS = o.wS * (1.0 - sww); }
  return o;
}
fn waterH(p: vec2f) -> f32 { return waveAt(p).h; }
// (v122) the field with the swell faded by footprint (a = 1: the full field; a = 0: the still level)
fn wFieldF(p: vec3f, a: f32) -> f32 { let f = wField(p); if (a >= 0.999) { return f; } return mix(p.y - R.wat.x, f, a); }
// small wind waves for the glints: a few sines round the wind, faded by the pixel's footprint
// (v107 check: seen from height the chop's sines aliased into a regular lattice of glints over the whole sea (FL-01,
// FL-02): each faded out only past the Nyquist limit. Each now fades out before it, its amplitude is broken into groups
// by a slow noise, and the slope variance the fade removes goes to the glint's roughness through gChopVar.)
var<private> gChopVar: f32 = 0.0;
fn chopN(p: vec2f, foot: f32) -> vec2f {
  var g = vec2f(0.0);
  let wd = normalize(R.wind.xy + vec2f(1e-4, 0.0));
  let gq = p * 0.045;
  let n1 = vnoise2(gq); let n2 = vnoise2(gq * 1.7 + vec2f(31.7, 11.3));
  var lost = 0.0;
  for (var i = 0; i < 9; i++) {
    let fi = f32(i);
    let lam = 0.18 * pow(1.45, fi);
    let a = (hash2i(vec2i(i, 7)) - 0.5) * 1.6;
    let dir = vec2f(wd.x * cos(a) - wd.y * sin(a), wd.x * sin(a) + wd.y * cos(a));
    let k = 6.2831853 / lam; let w = sqrt(9.81 * k);
    let a0 = lam * 0.012 * R.wat2.w;
    let fd = 1.0 - smoothstep(0.1, 0.42, foot / lam);   // (gone before the Nyquist limit, foot = lam / 2: the old 0.3..1.0 aliased into the lattice)
    let grp = 0.35 + 1.3 * select(n1, n2, (i & 1) == 1);   // (mean 1 over the noise's 0..1)
    let amp = a0 * fd * grp;
    let ph = dot(p, dir) * k - w * R.camPos.w + hash2i(vec2i(i, 3)) * 6.28;
    g += dir * (amp * k * cos(ph));
    lost += 0.5 * (a0 * k) * (a0 * k) * (1.0 - fd * fd);
  }
  gChopVar = lost;
  return g;
}
// cellular noise (v108): F2 - F1 of a jittered grid, small on the walls between cells (foam's bubble walls)
fn cellEdge(x: vec2f) -> f32 {
  let i = floor(x); let f = x - i;
  var d1 = 9.0; var d2 = 9.0;
  for (var j = -1; j <= 1; j++) {
    for (var k = -1; k <= 1; k++) {
      let o = vec2f(f32(k), f32(j));
      let c = vec2i(i + o);
      let h = vec2f(hash2i(c), hash2i(c + vec2i(19, 7)));
      let dd = length(o + h * 0.85 + 0.075 - f);
      if (dd < d1) { d2 = d1; d1 = dd; } else if (dd < d2) { d2 = dd; }
    }
  }
  return d2 - d1;
}
fn foamTex(p: vec2f) -> f32 {
  let q = p - ORG;
  // foam (v108): a turbulent field for the patches and holes, a lattice of bubble cells inside them (the lace of
  // real whitewash), stretched along the swell's travel so the bore leaves streaks; advected with the water.
  // v2 was fbm only and read as soft bands.
  let dir = normalize(R.wind.xy + vec2f(1e-4, 0.0));   // (wind.xy is the onshore travel direction, walk.js)
  let s = vec2f(dot(q, dir), dot(q, vec2f(-dir.y, dir.x)));
  let adv = vec2f(0.0);   // (v123: no scrolling: the far sea's foam lace stays with the water's mean position)
  let warp = vec2f(fbm2(q * 0.35 + 1.7, 3), fbm2(q * 0.35 + 9.2, 3)) * 2.2;
  let a = fbm2((s - adv) * vec2f(0.45, 1.1) + warp, 4);
  // (cells: 0.25 x 0.45 m, warped twice, their walls broken by noise so no regular net shows)
  let cw = (s - adv) * vec2f(2.2, 4.0) + warp * 3.0 + vec2f(fbm2(q * 1.7, 2), fbm2(q * 1.7 + 5.0, 2)) * 1.5;
  let cl = (1.0 - smoothstep(0.0, 0.3, cellEdge(cw))) * smoothstep(0.3, 0.6, vnoise2(q * 2.5 + 1.0));
  let c = vnoise2(q * 14.0 + 7.7);
  return a * 0.66 + mix(0.1, cl, fadeK(4.0)) * 0.22 + mix(0.5, c, fadeK(14.0)) * 0.12;
}
// foam cover at a surface point: crest and bore foam where the waves break, lace at the swash edge
fn foamAt(p: vec2f, w: Wv, film: f32) -> f32 {
  var th = w.thA - 6.2831853 * round(w.thA / 6.2831853);
  // foam only in a band at and just behind the crest (th > 0 is the face ahead of the crest); the bore trails off behind
  let crest = smoothstep(-0.35, -0.05, th) * smoothstep(0.5, 0.1, th);
  // (v116) the inner surf (under about 2.5 m of water) is broken bores: white water behind each front that thickens
  // and thins in patches drifting along the crest, spray thrown at the front, and a thin mat left behind between bores
  // (foam_whitewash_01, IMG refs WK-03/07); was a 0.4 trail decaying in a tenth of a wavelength
  let inner = w.brk * smoothstep(2.6, 0.9, w.dep) * (1.0 - smoothstep(0.0, 0.004, -w.dep));
  let qb = p - ORG; let al = vec2f(-w.dirA.y, w.dirA.x);
  let pat = smoothstep(0.3, 0.7, fbm2(vec2f(dot(qb, al) * 0.09, dot(qb, w.dirA) * 0.05 + th * 0.12), 3));
  let trail = exp(min(th, 0.0) * mix(1.8, 0.55, inner)) * (1.0 - smoothstep(0.0, 0.3, th));
  let cover = w.brk * (crest * 0.95 + trail * mix(0.4, 1.0, inner) * mix(1.0, 0.45 + 0.75 * pat, inner)) + inner * 0.3 * pat;
  let tex = foamTex(p);
  // (texture-led: a crest seen end-on read as one solid bright strip in WK-04 when the cover saturated the threshold)
  let ck = mix(1.0, 1.9, inner);
  var f = smoothstep(0.62 - cover * 0.16 * ck, 0.72 - cover * 0.12 * ck, tex + cover * 0.04 * ck) * smoothstep(0.02, 0.2, cover);
  // spray at the bore front: soft, not thresholded by the lace, broken along the crest
  let front = smoothstep(-0.16, -0.02, th) * smoothstep(0.2, 0.04, th);
  f = max(f, inner * front * smoothstep(0.35, 0.65, fbm2(vec2f(dot(qb, al) * 0.6, dot(qb, w.dirA) * 1.5 + th * 0.4), 3)) * 0.85);
  // swash: a lace that rides the leading edge, and a thin wash behind it
  let lace = smoothstep(0.05, 0.0, film) * smoothstep(0.0, 0.008, film) * w.wS;
  // (v108) the leading-edge lace as a net of bubble walls with holes, not a solid ribbon
  let qq = p - ORG;
  // (walls of varying width blended with a patch field, so it reads as torn foam with holes, not a honeycomb)
  // (v110) two nets of different cell size and angle, chosen by patches, so no one regular honeycomb shows (WK-03, WK-07)
  let wq = vec2f(fbm2(qq * 1.2, 3), fbm2(qq * 1.2 + 3.0, 3)) * 3.5 + vec2f(0.0, R.camPos.w * 0.2);
  let qr = vec2f(0.8 * qq.x - 0.6 * qq.y, 0.6 * qq.x + 0.8 * qq.y);
  let wn = smoothstep(0.4, 0.6, vnoise2(qq * 0.9 + 2.0));
  var ce = 0.0;
  if (lace <= 0.0) { ce = 1.0; }   // (the net only where the lace is: cellEdge is nine hashed cells per call)
  else if (wn <= 0.0) { ce = cellEdge(qq * 5.0 + wq); }
  else if (wn >= 1.0) { ce = cellEdge(qr * 3.1 + wq * 0.7 + 11.0) * 1.2; }
  else { ce = mix(cellEdge(qq * 5.0 + wq), cellEdge(qr * 3.1 + wq * 0.7 + 11.0) * 1.2, wn); }
  let pf = fbm2(qq * 2.3 + 6.0, 3);
  let net = smoothstep(0.47, 0.6, pf * 0.8 + (1.0 - smoothstep(0.0, 0.4, ce)) * 0.22) * (1.0 - 0.75 * smoothstep(0.55, 0.72, vnoise2(qq * 13.0)));
  f = max(f, lace * mix(0.45, net, fadeK(5.0)) * smoothstep(0.3, 0.6, vnoise2(qq * 3.0 + vec2f(0.0, R.camPos.w * 0.3)) + 0.25));
  f = max(f, w.wS * w.swash * 0.35 * smoothstep(0.45, 0.75, tex));
  return clamp(f, 0.0, 1.0);
}
// ---- materials on the terrain
var<private> gU: f32 = 0.0;   // the cliff face's horizontal coordinate (m), set by groundSurf
var<private> gResidue: f32 = 0.0;   // foam left on the sand (v108), set by groundSurf
var<private> gTg: vec3f = vec3f(1.0, 0.0, 0.0);
var<private> gCB: vec4f = vec4f(0.0);   // (v110) the bed at the shaded point, kept from gBed before other height calls
fn cliffCol(p: vec3f, n: vec3f) -> vec3f {
  let q = p.xz - ORG;
  // strata: bands in height, warped so they wander along the face [Torrey Sandstone look, colours to be fitted to CR-04]
  // [palette fitted by eye to CR-04: warm orange-tan beds, darker brown partings, a few pale sandy beds]
  let b = p.y * 0.75 + 0.9 * vnoise2(vec2f(p.y * 0.25, 2.0)) + 1.2 * fbm2(q * 0.012, 3) + 0.08 * fbm2(q * 0.05, 3);   // beds about 1.3 m thick (v113: 0.8 to 3 m, by a slow term in height)
  let bi = floor(b); let bf = fract(b);
  let h0 = hash2i(vec2i(i32(bi), 11)); let h1 = hash2i(vec2i(i32(bi) + 1, 11));
  // (v108) palette refitted: ECOSTRESS fine sandstone 1 and 2 give linear albedo r/g 1.09-1.16, b/g 0.70-0.73, and
  // the clear-sky cliff reference CR-01 (sunlit face) reads r/g 1.24, b/g 0.59 after warm sun; v2's beds were r/g ~1.5
  // (first v108 pass at the spectra's own values read 1.16/0.70 and 1.5x too light against CR-01: scaled 0.8, bluer end cut)
  var pal = array<vec3f, 5>(vec3f(0.44, 0.36, 0.22), vec3f(0.50, 0.42, 0.27), vec3f(0.34, 0.28, 0.17), vec3f(0.41, 0.34, 0.21), vec3f(0.55, 0.48, 0.33));
  let c0 = pal[i32(h0 * 4.99)]; let c1 = pal[i32(h1 * 4.99)];
  // the beds show on the steep faces; on the gentler slopes below, slope wash and talus mostly hide them
  var c = mix(vec3f(0.44, 0.37, 0.23), mix(c0, c1, smoothstep(0.55, 1.0, bf)), (0.7 * smoothstep(0.85, 0.55, n.y) + 0.15) * (0.45 + 0.55 * smoothstep(0.25, 0.7, vnoise2(vec2f(gU * 0.04, p.y * 0.06 + 5.0)))));   // (v113: the beds fade in and out along the face)
  // (v110) where the face carries the strata height layer, the colours follow its beds (gBed from the hit point): each
  // bed its own tint, the riser a little paler toward its weathered rim, the inner corner under each ledge dark (the
  // notch's shade and damp), the treads dusted with sand fallen from above; seeps stain down from some contacts
  let bd = gCB;
  if (bd.z > 0.05) {
    let hb = hash2i(vec2i(i32(bd.x), 17)); let hb2 = hash2i(vec2i(i32(bd.x), 23));
    var cb = pal[i32(hb * 4.99)] * (0.82 + 0.36 * hb2);
    let x = clamp((bd.y - bd.w) / (1.0 - bd.w), 0.0, 1.0);
    cb *= mix(0.62, 1.0, smoothstep(0.0, 0.22, x)) * mix(1.0, 1.1, smoothstep(0.7, 1.0, x));
    let tread = 1.0 - smoothstep(bd.w * 0.6, bd.w + 0.02, bd.y);
    cb = mix(cb, vec3f(0.5, 0.43, 0.3) * (0.85 + 0.3 * vnoise2(q * 3.0)), tread * smoothstep(0.55, 0.8, n.y) * 0.8);
    let sp = smoothstep(0.62, 0.82, vnoise2(vec2f(gU * 0.9, bd.x * 3.1))) * step(0.55, hb2) * smoothstep(0.3, 0.9, x);
    cb = mix(cb, cb * vec3f(0.58, 0.6, 0.52), sp);
    // honeycomb weathering pockets (tafoni) in the softer beds: dark hollows a hand to a forearm across (CR-01, cliffs_01)
    let tf = smoothstep(0.68, 0.86, vnoise2(vec2f(gU * 1.6, p.y * 2.2) + bd.x * 7.0)) * (1.0 - hb) * smoothstep(0.1, 0.5, x);
    cb *= 1.0 - 0.45 * tf * fadeK(1.6);
    c = mix(c, cb * vec3f(1.06, 1.0, 0.9), smoothstep(0.05, 0.3, bd.z));
  }
  // (no thin partings: on the bumpy 0.5 m lidar their iso-lines closed into woodgrain loops)
  // rills and gullies: grooves cut straight down the face, along the face's coordinate gU (from a normal smoothed over
  // 10 m, set in groundSurf), so they stay vertical and do not wander round the lidar's small bumps
  let u = gU;
  let rill = vnoise2(vec2f(u * 2.2, p.y * 0.07));
  let gully = smoothstep(0.55, 0.8, fbm2(vec2f(u * 0.16, p.y * 0.01 + 3.0), 3));
  // only on the steep faces: on the curved gentler slopes the lines of equal u bend round and the stretched noise reads
  // as woodgrain loops (the swirls of the old flute term)
  let steep = smoothstep(0.6, 0.35, n.y);
  c *= mix(1.0, (0.8 + 0.28 * rill) * (1.0 - 0.3 * gully), steep);
  // triplanar grain
  let w = pow(abs(n), vec3f(4.0)); let ws = w / (w.x + w.y + w.z);
  let g = vnoise2(vec2f(p.z, p.y) * 9.0) * ws.x + vnoise2(q * 9.0) * ws.y + vnoise2(vec2f(p.x - ORG.x, p.y) * 9.0) * ws.z;
  c *= 0.86 + 0.28 * mix(0.5, g, fadeK(9.0));
  // darker and wetter at the toe where the sea reaches; seepage stains below the beds (darker, a little green)
  c *= mix(0.5, 1.0, smoothstep(R.wat.x + 0.3, R.wat.x + 2.6, p.y));
  let seep = smoothstep(0.62, 0.8, vnoise2(vec2f(u * 0.5, p.y * 0.02 + 7.0))) * steep * smoothstep(R.wat.x + 6.0, R.wat.x + 1.0, p.y);
  c = mix(c, c * vec3f(0.72, 0.74, 0.66), seep);
  // talus at the base: cobbles and spalled blocks on the gentler slope under the face, greyer than the beds
  let tal = smoothstep(0.93, 0.8, n.y) * smoothstep(0.55, 0.75, n.y) * smoothstep(R.wat.x + 9.0, R.wat.x + 3.0, p.y);
  let cob = vnoise2(q * 3.3) * 0.6 + vnoise2(q * 8.0 + 3.0) * 0.4;
  c = mix(c, vec3f(0.33, 0.30, 0.24) * (0.65 + 0.6 * mix(0.5, cob, fadeK(8.0))), tal * 0.7);
  // (v113) iron-stained and grey-buff patches across the face, and long dark streaks down it from runoff and seeps
  let mo = smoothstep(0.35, 0.65, fbm2(vec2f(gU * 0.05, p.y * 0.035) + q * 0.004, 3));
  c *= mix(vec3f(1.07, 0.99, 0.87), vec3f(0.92, 0.93, 0.95), mo) * steep + vec3f(1.0 - steep);
  let stk = smoothstep(0.66, 0.86, vnoise2(vec2f(gU * 0.75, p.y * 0.012 + 1.0))) * smoothstep(0.45, 0.75, vnoise2(vec2f(gU * 0.2, p.y * 0.05 + 4.0)));
  c *= 1.0 - 0.38 * stk * steep;
  // scrub on the treads and the less steep parts high on the face, in patches (cliffs_01, CR-01)
  let scrH = smoothstep(R.wat.x + 7.0, R.wat.x + 13.0, p.y);
  let scr = max(smoothstep(0.62, 0.74, fbm2(q * 0.25 + 4.0, 3)) * smoothstep(0.3, 0.55, n.y), smoothstep(0.55, 0.7, fbm2(q * 0.5 + 8.0, 3)) * smoothstep(0.1, 0.5, bd.z) * (1.0 - smoothstep(bd.w * 0.6, bd.w + 0.02, bd.y))) * scrH;
  let scC = mix(vec3f(0.08, 0.10, 0.045), vec3f(0.21, 0.20, 0.11), vnoise2(q * 4.0)) * (0.7 + 0.5 * mix(0.5, vnoise2(q * 11.0), fadeK(11.0)));
  c = mix(c, scC, scr * (0.55 + 0.45 * smoothstep(0.3, 0.7, vnoise2(q * 2.5))));
  // sparse plants on the ledges up the face (scrub and ice plant): only on near-level ground high on the cliff
  let veg = smoothstep(0.78, 0.9, n.y) * smoothstep(R.wat.x + 12.0, R.wat.x + 18.0, p.y) * smoothstep(0.58, 0.7, fbm2(q * 0.4 + 11.0, 3));
  c = mix(c, mix(vec3f(0.10, 0.13, 0.06), vec3f(0.2, 0.2, 0.1), vnoise2(q * 2.0)), veg);
  return c;
}
fn landCol(p: vec3f, n: vec3f) -> vec3f {   // world.js landCol, local coordinates
  let q = p.xz - ORG;
  let nz = fbm2(q * 0.05, 4); let fine = fbm2(q * 0.6, 4);
  var c = mix(vec3f(0.29, 0.28, 0.17), vec3f(0.17, 0.2, 0.11), nz);
  let bare = smoothstep(0.82, 0.62, n.y);
  c = mix(c, vec3f(0.5, 0.42, 0.31) * (0.8 + 0.4 * fine), bare);
  return c;
}
struct Surf { alb: vec3f, rough: f32, f0: f32, film: f32, n: vec3f };
fn groundSurf(p: vec3f, n0: vec3f, t: f32) -> Surf {
  var s: Surf;
  let q = p.xz - ORG;
  let e = p.y;
  var n = n0;
  // beach sand, cliff sandstone, land cover above
  // (sandstone from n.y 0.9 down: the sand's ground-plane noise, stretched up the steeper slopes, read as woodgrain loops)
  let cliffW = smoothstep(0.92, 0.8, n0.y) * smoothstep(2.0, 4.0, e);
  let landW = smoothstep(6.0, 9.0, e) * (1.0 - cliffW) * smoothstep(0.7, 0.9, n0.y);
  var alb = sandAlbedo(q);
  // wet sand below the reach of the swash: darker, smoother, a film low down
  // (v108) the line where the last swash reached: wandering, soft over a few cm of height (a hand's width or two of
  // beach), a damp fringe above it; v2 faded over 0.3 m of height, several metres of beach, with no line at all
  let wl = 0.05 * (fbm2(q * 0.18, 3) - 0.5) + 0.02 * (vnoise2(q * 1.3) - 0.5);
  let wetTop = R.wat.x + R.wat2.z * 0.95 + 0.05 + wl;
  var wet = smoothstep(wetTop + 0.035, wetTop - 0.01, e);
  var damp = smoothstep(wetTop + 0.3, wetTop, e) * (1.0 - wet);
  var film = wet * smoothstep(R.wat.x + R.wat2.z * 0.55, R.wat.x - 0.05, e);
  // (v109) in the surf window the sand's wetness is the sim's memory: standing water and the drying film (1 .. 0.25),
  // then the damp pores (diorama pack's WET_D stages)
  let swlG = swLoc(p.xz); let swwG = swWeight(swlG);
  if (swwG > 0.0) {
    let pk = swPk0(swlG);
    let wS = smoothstep(0.3, 0.7, pk.w); let dS = smoothstep(0.02, 0.25, pk.w) * (1.0 - wS); let fS = wS * smoothstep(0.0, 0.004, pk.y);
    // (the far view's swash line stands for minutes of swashes; the sim adds where its own water has been since)
    wet = max(wet, wS * swwG); damp = max(damp, dS * swwG) * (1.0 - wet); film = max(film, fS * swwG);
    // (v123) the foam the backwash left stranded on the sand: the sim's own foam field, drawn on the ground where its
    // water has gone (under water the water's shading draws it)
    if (pk.z > 0.01 && pk.y < 0.01) { gStrand = swFoam(p.xz, swlG) * swwG * smoothstep(0.01, 0.002, pk.y); }
  }
  alb = mix(alb, alb * 0.86, damp);
  alb = mix(alb, pow(alb, vec3f(1.2)) * 0.58, wet);
  // foam lace and bubbles left on the sand: a thin line just inside the wet edge and scattered cells in the film
  let lc = smoothstep(0.47, 0.6, fbm2(q * 4.0 + 1.0, 3) * 0.8 + (1.0 - smoothstep(0.0, 0.35, cellEdge(q * 9.0 + vec2f(fbm2(q * 1.5, 3), fbm2(q * 1.5 + 4.0, 3)) * 4.0))) * 0.22);
  let laceB = smoothstep(wetTop - 0.022, wetTop - 0.01, e) * smoothstep(wetTop + 0.002, wetTop - 0.004, e);
  let bub = smoothstep(0.85, 0.97, vnoise2(q * 60.0)) * film * fadeK(60.0);
  let residue = max(clamp(laceB * mix(0.35, lc, fadeK(9.0)) * smoothstep(0.45, 0.62, fbm2(q * 0.7 + 2.0, 3)) + bub * 0.6, 0.0, 1.0) * (1.0 - swwG * 0.85), gStrand * gFP.sh) * (1.0 - cliffW);
  gStrand = 0.0;
  alb = mix(alb, vec3f(0.74, 0.75, 0.73), residue);
  gResidue = residue;
  // walker's patch: wind ripples and grain relief on the dry sand only
  let dW = length(p.xz - R.mode.zw);
  // (level sand only: on the slopes below the cliffs the ripple crests, seen obliquely, aliased into woodgrain loops)
  let near = smoothstep(30.0, 10.0, dW) * (1.0 - wet) * (1.0 - cliffW) * smoothstep(0.9, 0.97, n0.y);
  // (v110: the wind ripples are in the height now, hFine, so they show in the silhouette and the normal comes with them)
  if (near > 0.0) { n = sandMicroNormal(q, n, gFoot); }
  var c = alb;
  if (cliffW > 0.01) {
    gCB = gBed;   // (v111 check: set by normalAt's centre tap at this point, called just before groundSurf)
    // the face's own frame from a normal smoothed over 10 m: tangent along the face, coordinate u along it
    let E = 5.0;
    let ns = normalize(vec2f(hCoarse(p.xz - vec2f(E, 0.0), 0.0) - hCoarse(p.xz + vec2f(E, 0.0), 0.0), hCoarse(p.xz - vec2f(0.0, E), 0.0) - hCoarse(p.xz + vec2f(0.0, E), 0.0)) + vec2f(1e-4, 0.0));
    let tg2 = vec2f(-ns.y, ns.x);
    gU = dot(q, tg2); gTg = vec3f(tg2.x, 0.0, tg2.y);
    c = mix(c, cliffCol(p, n0), cliffW);
    // rill relief: tilt the normal across the grooves [shading detail, no height bake yet]
    let de = 0.04;
    let g = (vnoise2(vec2f((gU + de) * 2.2, p.y * 0.07)) - vnoise2(vec2f((gU - de) * 2.2, p.y * 0.07))) / (2.0 * de) * fadeK(2.2);
    // (v108) a height layer for the gullies (0.6 m deep, 6 m apart) and rills twice as deep as v2's: the face's
    // lateral slope from both tilts the normal across the face
    let dg = 0.25;
    let gl = (fbm2(vec2f((gU + dg) * 0.16, p.y * 0.01 + 3.0), 3) - fbm2(vec2f((gU - dg) * 0.16, p.y * 0.01 + 3.0), 3)) / (2.0 * dg);
    // (v113) flutes: narrow grooves straight down the face, 0.3 to 0.9 m apart, deeper in the soft beds and weak at the
    // hard ledges; their floors darker (shade, damp), their ribs paler. Ridged noise along u, so the floors are V-cut
    let fk = cliffW * smoothstep(0.6, 0.35, n0.y) * (1.0 - 0.65 * smoothstep(0.3, 0.8, gCB.z)) * fadeK(2.5) * smoothstep(R.wat.x + 1.5, R.wat.x + 4.0, p.y);
    var fdu = 0.0;
    if (fk > 0.0) {
      let fy = p.y * 0.045; let du = 0.03;
      let f0 = abs(2.0 * vnoise2(vec2f(gU * 1.6, fy)) - 1.0);
      let f1 = abs(2.0 * vnoise2(vec2f((gU + du) * 1.6, fy)) - 1.0);
      fdu = (f1 - f0) / du * fk;
      c *= mix(1.0, 0.68 + 0.42 * smoothstep(0.0, 0.6, f0), fk * 0.85);
    }
    n = normalize(n - gTg * (g * 0.08 + gl * 1.5 + fdu * 0.1) * cliffW * smoothstep(0.6, 0.35, n0.y) * (1.0 - 0.6 * smoothstep(0.05, 0.3, gCB.z)));   // (v110: weaker where the beds carry the relief)
  }
  c = mix(c, landCol(p, n0), landW);
  s.alb = c; s.n = n;
  s.rough = mix(mix(0.85, 0.35, wet), 0.9, max(cliffW, landW)) * (0.88 + 0.24 * vnoise2(q * 1.7));   // (v110: varied)
  s.f0 = mix(0.02, 0.03, wet);
  s.film = film * (1.0 - cliffW);
  // (v126) cityGround's own share (it scales the film by 1 - k): read back with a unit film, then restored
  let film0 = s.film; s.film = 1.0;
  cityGround(p, &s);   // (v124) lawn, paths, parking, seawall concrete
  let cityK = clamp(1.0 - s.film, 0.0, 1.0); s.film = film0 * (1.0 - cityK);
  // (v126) rain on the ground (weather.js's history): sand darkens through its pores and keeps it for hours (Lambert,
  // a little smoother); sandstone, paving and soil darken and gloss with the surface film; standing water in the paving's
  // low spots (the coarse height below its 6 m neighbours, broken by noise) takes the water film's mirror
  let rw = R.sh[3];
  if (rw.x + rw.y + rw.z > 0.0) {
    let sandK = (1.0 - cliffW) * (1.0 - landW) * (1.0 - cityK);
    let dS = max(rw.y, rw.x) * sandK * (1.0 - wet);
    s.alb = mix(s.alb, pow(s.alb, vec3f(1.2)) * 0.6, dS);
    s.rough = mix(s.rough, 0.55, dS * 0.7);
    let hardK = 1.0 - sandK;
    let vegK = landW * (1.0 - cityK);
    s.alb = mix(s.alb, s.alb * mix(0.6, 0.8, vegK), rw.x * hardK);
    s.rough = mix(s.rough, mix(0.22, 0.6, vegK), rw.x * hardK);
    s.f0 = mix(s.f0, 0.035, rw.x * hardK);
    if (rw.z > 0.0 && cityK > 0.3 && n0.y > 0.95 && t < 300.0) {
      let hc = hCoarse(p.xz, 0.0);
      let hn = 0.25 * (hCoarse(p.xz + vec2f(6.0, 0.0), 0.0) + hCoarse(p.xz - vec2f(6.0, 0.0), 0.0) + hCoarse(p.xz + vec2f(0.0, 6.0), 0.0) + hCoarse(p.xz - vec2f(0.0, 6.0), 0.0));
      let low = clamp((hn - hc) * 8.0 + 0.5, 0.0, 1.0) * 0.6 + fbm2(q * 0.35 + 9.0, 3) * 0.55 + vnoise2(q * 2.1) * 0.1;
      let pd = smoothstep(1.0 - 0.45 * rw.z, 1.06 - 0.45 * rw.z, low);
      s.film = max(s.film, pd * cityK);
    }
  }
  // (v127) the cliff runoff sim: the face darkens as it wets (sandstone loses about half its reflectance), the film
  // glosses it, running water streams down the fall line (brown with its sediment), falls white off the steepest
  // faces, seeps hold dark bands at the contacts, mud fans spread on the beach below the gullies
  if (R.cw[1].x > 0.5) {
    let ruv = (p.xz - R.cw[0].xy) / R.cw[0].zw;
    if (all(ruv > vec2f(0.0)) && all(ruv < vec2f(1.0))) {
      let ra = textureSampleLevel(roA, lin, ruv, 0.0); let rb = textureSampleLevel(roB, lin, ruv, 0.0); let rs0 = textureSampleLevel(roS, lin, ruv, 0.0);
      let hmm = ra.x; let sed = ra.y; let mud = ra.w;
      let faceK = max(cliffW, landW * 0.6);
      let wetF = max(ra.z, R.cw[1].y * (0.4 + 0.6 * faceK)) * faceK;
      s.alb = mix(s.alb, pow(s.alb, vec3f(1.15)) * 0.52, wetF);
      s.rough = mix(s.rough, 0.45, wetF * 0.6);
      let filmK = smoothstep(0.05, 0.6, hmm);
      s.rough = mix(s.rough, 0.12, filmK); s.f0 = mix(s.f0, 0.03, filmK);
      // running water: streaks moving down the fall line at the flow's speed, brown with the sediment it carries
      let runK = smoothstep(0.4, 2.5, hmm) * smoothstep(0.05, 0.4, rb.y);
      if (runK > 0.0) {
        let uu = select(dot(p.xz - ORG, vec2f(0.6, 0.8)), gU, cliffW > 0.01);
        let tm = R.cw[1].z;
        let stv = vnoise2(vec2f(uu * 7.0, p.y * 0.9 + tm * rb.y * 1.6)) * 0.6 + vnoise2(vec2f(uu * 19.0, p.y * 2.3 + tm * rb.y * 3.1)) * 0.4;
        let water = mix(vec3f(0.30, 0.28, 0.24), vec3f(0.36, 0.25, 0.13), clamp(sed * 2.5, 0.0, 1.0));
        s.alb = mix(s.alb, water * (0.75 + 0.5 * stv), runK * 0.7);
        // the steepest faces: water falling free, aerated and white-brown (the gully heads' falls)
        let fall = runK * smoothstep(0.45, 0.2, n0.y) * smoothstep(2.0, 8.0, hmm);
        s.alb = mix(s.alb, mix(vec3f(0.62, 0.58, 0.5), vec3f(0.5, 0.4, 0.27), clamp(sed * 2.0, 0.0, 1.0)) * (0.7 + 0.6 * smoothstep(0.35, 0.75, stv)), fall);
        s.rough = mix(s.rough, 0.3, fall);
        s.film = max(s.film, runK * smoothstep(0.85, 0.95, n0.y) * 0.8);
      }
      // mud fans on the beach under the gully mouths: grey-brown silt, glossy while wet
      let mk = smoothstep(0.3, 4.0, mud) * (1.0 - cliffW);
      if (mk > 0.0) {
        let mc = mix(vec3f(0.30, 0.24, 0.17), vec3f(0.22, 0.17, 0.12), wetF) * (0.85 + 0.3 * vnoise2((p.xz - ORG) * 1.3));
        s.alb = mix(s.alb, mc, mk); s.rough = mix(s.rough, 0.25, mk * 0.7);
      }
    }
  }
  return s;
}
// sunlight reaching p: the terrain toward the sun, the pier and the robot
fn sunVis(p: vec3f, n: vec3f, L: vec3f, far: bool, fine: bool) -> f32 {
  if (L.y <= -0.02) { return 0.0; }
  if (R.fog.w > 2.5) { return 1.0; }
  var v = pierShadow(p + n * 0.02, L) * robotShadow(p + n * 0.01, L);
  if (v <= 0.0) { return 0.0; }
  // (v116) the terrain beyond the first metres from the sun shadow height map (smVis); the old per-pixel ray to
  // 2500 m is gone. SM_CONTACT keeps a short exact ray over the detailed surface for contact shadows near the eye.
  v *= smVis(p + n * 0.05);
  if (SM_CONTACT && fine && !far && v > 0.0) {
    gFineT = 3.0;
    let h = trace(p + n * 0.15 + L * 0.2, L, 0.1, 3.0, 24, true);
    gFineT = 1e9;
    if (h.t > 0.0) { v = 0.0; }
  } else if (fine && !far && v > 0.0) {
    // (v116) contact: four taps of the 0.5 m block along the sun ray in its first 3 m (blocks, ledges, dune lips),
    // clearance against the sun's radius as the map does; no march
    var clr = 1e3;
    for (var k = 1; k <= 4; k++) {
      let d = 0.18 * f32(k * k);
      let q = p + n * 0.1 + L * d;
      clr = min(clr, (q.y - hCoarse(q.xz, 0.0)) / d);
    }
    v *= smoothstep(0.0, 1.0, clamp(0.5 + 0.5 * clr / (SUN_R * 6.0), 0.0, 1.0));
  }
  return v;
}
// ambient occlusion on the ground (v108): the height field's horizon in 8 directions at 1.2 and 4 m above the
// surface's own tangent plane, the robot as a sphere, the pier by its distance field. [own model]
fn groundAO(p: vec3f, n: vec3f, t: f32) -> f32 {
  var occ = 0.0;
  let k = 1.0 - smoothstep(120.0, 250.0, t);
  if (k > 0.0) {
    for (var i = 0; i < 8; i++) {
      let a = f32(i) * 0.7853982 + 0.39;
      let r = select(1.2, 4.0, (i & 1) == 1);
      let dv = vec2f(cos(a), sin(a)) * r;
      let plane = p.y - (n.x * dv.x + n.z * dv.y) / max(n.y, 0.2);
      let hr = hCoarse(p.xz + dv, 0.0) - plane;
      occ += max(hr, 0.0) / sqrt(hr * hr + r * r);
    }
    occ *= k / 8.0;
  }
  var ao = clamp(1.0 - 1.1 * occ, 0.25, 1.0);
  if (R.rbP.w > 0.5) {
    let dv = R.rbP.xyz - p; let dd = max(length(dv), 0.25);
    ao *= 1.0 - 0.9 * clamp(dot(n, dv / dd), 0.0, 1.0) * (0.22 * 0.22) / (dd * dd);
  }
  let dp = pierSD(p).x;
  if (dp < 8.0) {
    var o = 0.0; var w = 1.0;
    for (var i = 1; i <= 3; i++) { let hh = 0.9 * f32(i) * f32(i); o += w * max(hh - pierSD(p + vec3f(0.0, hh, 0.0)).x, 0.0) / hh; w *= 0.6; }
    ao *= clamp(1.0 - 0.45 * o, 0.3, 1.0);
  }
  return ao;
}
// (v116) what the wet sand mirrors: the pier (its own short march along the reflected ray, cheap concrete shading:
// the sun with the pier's own shadow, the sky by the normal, the tide band dark), else the sky. rough widens the sky
// and greys the pier toward the sky light, as a rougher mirror would.
fn wetRefl(p: vec3f, rr: vec3f, rough: f32) -> vec3f {
  let env = envAt(rr, 1.0 + 3.0 * rough);
  if (rr.y < -0.02) { return env; }
  let ph = pierTrace(p + rr * 0.05, rr, 90.0);
  if (ph.x <= 0.0) { return env; }
  let q = p + rr * (ph.x + 0.05); let n = pierNormal(q); let L = R.sunMap.xyz;
  var alb = vec3f(0.44, 0.40, 0.335) * (0.86 + 0.24 * vnoise2(vec2f(q.x + q.z, q.y) * 1.3));
  if (ph.y > 2.5 && ph.y < 3.5) { alb *= mix(0.35, 1.0, smoothstep(-0.1, 1.9, q.y)); }
  let col = alb * (R.sunCol.rgb * max(dot(n, L), 0.0) * pierShadow(q + n * 0.03, L) + skyAmb(n) * 0.75);
  return mix(col, env, smoothstep(0.15, 0.5, rough) * 0.6);
}
fn shadeGround(p: vec3f, rd: vec3f, t: f32, lod: f32) -> vec3f {
  let n0 = gN0;   // (v113: the fs found it before the shadow ray)
  let s = groundSurf(p, n0, t);
  let L = R.sunMap.xyz; let V = -rd;
  let sh = gSV;
  let sun = R.sunCol.rgb * sh;
  var dif = max(dot(s.n, L), 0.0);
  // (v110, playbook) dry sand and sandstone are rough porous media: Oren-Nayar (sigma 0.35) with a multiple-scattering
  // lift for the diffuse, and the opposition surge (shadow hiding, Hapke: B0 0.35, width 0.06) round the anti-sun
  // point; both fade out as the sand wets (its roughness drops). Wet sand keeps Lambert. [standard forms, own constants]
  let dry = smoothstep(0.5, 0.8, s.rough);
  if (dry > 0.0) {
    let nv = max(dot(s.n, V), 1e-3); let nl = dif;
    let cphi = dot(normalize(V - s.n * nv + vec3f(1e-5)), normalize(L - s.n * nl + vec3f(1e-5)));
    let sa = sqrt(max(1.0 - min(nv, nl) * min(nv, nl), 0.0)); let tb = sqrt(max(1.0 - max(nv, nl) * max(nv, nl), 0.0)) / max(max(nv, nl), 1e-3);
    let on = nl * (0.865 + 0.259 * max(cphi, 0.0) * sa * tb + 0.1);   // (+0.1: the multiple-scattering lift)
    let g = acos(clamp(dot(V, L), -1.0, 1.0));
    let opp = 1.0 + 0.35 / (1.0 + tan(0.5 * min(g, 3.0)) / 0.06);
    dif = mix(dif, on * opp, dry);
  }
  // (v108) sky light from the sky SH with the ground bounce (skyAmb), times the ground's AO; the bounce off the
  // sand round about also reaches the sand in shadow, warm (v2 had a fixed 0.1 bounce and no AO)
  var ao = groundAO(p, s.n, t);
  if (t < 400.0) { ao *= cityGroundAO(p); }   // (v124) walls and crowns
  // (v123) a level patch of sand sees the whole sky dome, cosine weighted: about half its light from within 45 deg of the
  // zenith and half from the lower, whiter sky round the horizon (toward and away from the sun); skyAmb's overhead term
  // alone made shadows on the beach a saturated blue from above (the ortho's are grey)
  let ambG = mix(skyAmb(s.n), 0.5 * R.sh[0].xyz + 0.25 * (R.sh[1].xyz + R.sh[2].xyz), smoothstep(0.5, 1.0, s.n.y));
  var c = s.alb * (sun * dif + ambG * ao + ltE(p, s.n));   // (v127: + the lightning's light)
  // (v110) specular AA: the roughness widened by the normal variance a pixel covers (grains and ripples it cannot show)
  let sAA = min(gFoot * gFoot * 400.0, 0.3);
  c += sun * ggx(s.n, V, L, sqrt(s.rough * s.rough + sAA), s.f0) * (1.0 - gResidue);
  // (v128) in the weather's wet (rain on the ground) the wet surface's own mirror lies under a film too: a puddle's
  // edge (the film going to 0.01) dropped it and drew a dark rim round every puddle. Clear days are unchanged
  let wetUnder = R.sh[3].x + R.sh[3].y + R.sh[3].z > 0.0 && s.film > 0.01 && s.rough < 0.62 && t < 300.0;
  if (wetUnder) {
    let wetK = clamp((0.62 - s.rough) / 0.25, 0.0, 1.0);
    let fr = 0.02 + 0.98 * pow(1.0 - max(dot(n0, V), 0.0), 5.0);
    let rr = reflect(rd, normalize(mix(n0, s.n, 0.5)));
    c = mix(c, wetRefl(p, rr, sqrt(0.2 * 0.2 + sAA)) * mix(1.0, ao, 0.5), fr * wetK * 0.45 * (1.0 - gResidue));
  }
  // a film of water on the low wet sand: the sky in it, by Fresnel (rough a little by the grains poking through)
  if (s.film > 0.01) {
    let fr = 0.02 + 0.98 * pow(1.0 - max(dot(n0, V), 0.0), 5.0);
    let nf = normalize(n0 + vec3f(vnoise2((p.xz - ORG) * 9.0) - 0.5, 0.0, vnoise2((p.xz - ORG) * 9.0 + 5.0) - 0.5) * 0.03 * fadeK(9.0));
    let rr = reflect(rd, nf);
    // (v110) not a glass ribbon: the film is broken by grains and drains in patches, so its mirror is partial, a little
    // rough, and widened with the footprint (specular AA); v108's 0.05 roughness and 0.95 cover read as a raised glassy strip
    let rF = sqrt(0.06 * 0.06 + sAA);   // (v116: 0.12 to 0.06, the film mirrors the piles as in pier_wet_sand)
    let cov = s.film * (0.65 + 0.35 * smoothstep(0.3, 0.7, vnoise2((p.xz - ORG) * 2.3)));
    c = mix(c, wetRefl(p, rr, rF) * 0.95 * mix(1.0, ao, 0.5) + sun * ggx(nf, V, L, rF, 0.02) * 1.5, fr * cov * (1.0 - gResidue) * 0.92);
  } else if (s.rough < 0.62 && t < 120.0) {
    // (v116) saturated sand without a film: a weaker, rougher mirror (the pores full, the grains a little proud)
    let wetK = clamp((0.62 - s.rough) / 0.25, 0.0, 1.0);
    let fr = 0.02 + 0.98 * pow(1.0 - max(dot(n0, V), 0.0), 5.0);
    let rr = reflect(rd, normalize(mix(n0, s.n, 0.5)));
    c = mix(c, wetRefl(p, rr, sqrt(0.2 * 0.2 + sAA)) * mix(1.0, ao, 0.5), fr * wetK * 0.45 * (1.0 - gResidue));
  }
  return c;
}
// ---- pier materials: concrete with weathering, the tide band on the piles, galvanised rails
fn shadePier(p: vec3f, rd: vec3f, part: f32, t: f32) -> vec3f {
  let n = gPN;   // (v113: the caller found it for the shadow ray; four pier SDF taps once, not twice)
  let q = p - vec3f(ORG.x, 0.0, ORG.y);
  let L = R.sunMap.xyz; let V = -rd;
  // (v108) concrete: the mean of the USGS splib07 concretes (GDS375 light grey road 0.29, WTC01-37A 0.52, linear sRGB
  // (0.32, 0.28, 0.22) and (0.56, 0.52, 0.45)), i.e. about (0.44, 0.40, 0.33); then weathering: streaks run down from
  // the deck edges and caps (rust and lime), blotches, a darker grime low on the faces
  let wq = vec2f(q.x + q.z, q.y);
  var alb = vec3f(0.44, 0.40, 0.335) * (0.86 + 0.24 * fbm2(wq * 1.3, 4));
  let streak = smoothstep(0.55, 0.85, vnoise2(vec2f(wq.x * 7.0, wq.y * 0.35))) * smoothstep(0.3, 0.7, fbm2(wq * 0.25 + 3.0, 2));
  alb = mix(alb, alb * vec3f(0.78, 0.72, 0.64), streak * 0.6);
  alb = mix(alb, vec3f(0.6, 0.58, 0.53), smoothstep(0.7, 0.9, fbm2(wq * 0.8 + 7.0, 3)) * 0.35);   // lime bloom
  var rough = 0.8; var f0 = 0.03;
  if (part > 3.5 && part < 4.5) { alb = vec3f(0.5, 0.51, 0.5) * (0.9 + 0.2 * vnoise2(wq * 3.0)); rough = 0.45; f0 = 0.3; }
  // ---- (5 Nov, pier head build) the fascia, deck top and the head parts (part 5+): pierMat in walk/pier.js
  if (part < 1.5 || part > 4.5) { let pm = pierMat(part, p, n, alb, rough, f0); alb = pm.alb; rough = pm.rough; f0 = pm.f0; }
  // ---- (end pier head block)
  if (part > 2.5 && part < 3.5) {
    // the tide band (v108 levels): MLLW at about -0.07 m NAVD88 (La Jolla 9410230), barnacles up to MLLW + 2 m,
    // mussels in the middle, weed and green-black growth below MLLW + 0.3 m; wet and dark up to the splash line
    // (v108 check) the coordinate round the pile: x on the faces looking along z, z on those looking along x, blended.
    // v108 took atan2 about the local origin, which hardly changes across a pile hundreds of metres out, so every
    // wobble, barnacle cell and weed patch was drawn as a horizontal ring
    let wx = abs(n.x) / (abs(n.x) + abs(n.z) + 1e-4);
    let ua = q.x; let ub = q.z;
    let y = p.y + mix(0.12 * vnoise2(vec2f(ua * 6.0, q.y)) + 0.05 * vnoise2(vec2f(ua * 24.0, q.y * 3.0)),
                      0.12 * vnoise2(vec2f(ub * 6.0, q.y)) + 0.05 * vnoise2(vec2f(ub * 24.0, q.y * 3.0)), wx);
    let lw = -0.07; let hw = lw + 2.0;
    let band = smoothstep(hw + 0.7, hw + 0.1, y);
    let n1 = mix(fbm2(vec2f(ua * 4.0, y * 5.0), 3), fbm2(vec2f(ub * 4.0, y * 5.0), 3), wx);
    let cells = 1.0 - smoothstep(0.0, 0.18, mix(cellEdge(vec2f(ua * 30.0, y * 30.0)), cellEdge(vec2f(ub * 30.0, y * 30.0)), wx));
    let barn = smoothstep(hw + 0.05, hw - 0.25, y) * smoothstep(lw + 0.6, lw + 1.0, y);
    let mus = smoothstep(lw + 1.3, lw + 0.9, y) * smoothstep(lw + 0.1, lw + 0.4, y);
    alb = mix(alb, alb * 0.8, smoothstep(hw + 1.6, hw + 0.7, y));   // the splash zone above, faintly stained
    alb = mix(alb, alb * 0.38, band);
    alb = mix(alb, mix(vec3f(0.30, 0.29, 0.26), vec3f(0.46, 0.44, 0.40), cells), barn * smoothstep(0.3, 0.55, n1 + 0.15));
    alb = mix(alb, mix(vec3f(0.03, 0.035, 0.045), vec3f(0.10, 0.10, 0.09), cells), mus * smoothstep(0.3, 0.5, n1 + 0.25));
    // (v108 check) below MLLW a thick living coat in clumps a hand wide (mussels, strawberry anemones, scallops and
    // brown weed on the Scripps piles), dark in the crevices between clumps; v108 had one smooth olive coat, which
    // under water read as clean green tubes brighter than the water round them
    let sub = smoothstep(lw + 0.35, lw + 0.05, y);
    if (sub > 0.0) {
      let ce = mix(cellEdge(vec2f(ua * 11.0, y * 9.0) + 3.0), cellEdge(vec2f(ub * 11.0, y * 9.0) + 3.0), wx);
      let sel = mix(vnoise2(vec2f(ua * 11.0, y * 9.0) + 7.0), vnoise2(vec2f(ub * 11.0, y * 9.0) + 7.0), wx);
      var col = mix(vec3f(0.03, 0.035, 0.045), vec3f(0.09, 0.07, 0.035), smoothstep(0.3, 0.45, sel));   // mussels, weed
      col = mix(col, vec3f(0.30, 0.09, 0.11), smoothstep(0.62, 0.72, sel));                              // anemones
      col = mix(col, vec3f(0.30, 0.29, 0.26), smoothstep(0.86, 0.92, sel));                              // scallops, barnacles
      col *= 0.75 + 0.5 * n1;
      col *= mix(0.3, 1.0, smoothstep(0.02, 0.22, ce));   // the crevices between clumps
      alb = mix(alb, col, sub);
    }
    rough = mix(rough, 0.35, band);
  }
  // (v126) rain on the concrete: the deck's top wets first, the faces with the driven rain and the drips [estimate]
  if (R.sh[3].x > 0.0) {
    let pk = R.sh[3].x * mix(0.55, 1.0, smoothstep(0.2, 0.8, n.y));
    alb *= mix(1.0, 0.62, pk); rough = mix(rough, 0.25, pk); f0 = mix(f0, 0.04, pk);
  }
  let ao = pierAO(p, n);
  let sh = gSV;
  let sun = R.sunCol.rgb * sh;
  // (v108 check) under water: the refracted sun, and light from the water round about (mostly from above, a little
  // welling up) instead of the open sky and the lit sand; the caller attenuates both with depth
  // (v110) under the moving surface, not the still level: between the still level and a crest the pile is under water,
  // and lit as above water it drew as bright cyan caps seen from below (DV-02)
  var wl = R.wat.x - 0.05;
  if (abs(p.y - R.wat.x) < 1.5 * (R.wat.z + R.wat2.x) + 0.2) { wl = waterH(p.xz) - 0.03; }
  if (p.y < wl) {
    let Lw = sunW();
    let amb = skyIrr(vec3f(0.0, 1.0, 0.0)) * (0.36 + 0.34 * n.y) * ao;
    return alb * (sun * max(R.sunMap.y, 0.0) * max(dot(n, -Lw), 0.0) / max(-Lw.y, 0.2) + amb);
  }
  var c = alb * (sun * max(dot(n, L), 0.0) + skyAmb(n) * ao + ltE(p, n));   // (v127: + the lightning's light)
  c += sun * ggx(n, V, L, rough, f0);
  return c;
}
// ---- the robot's white plastic: base, subsurface wrap and backlit rim, a clear coat; the LEDs glow through the shell
fn ledFace(p: vec3f) -> vec3f {
  if (R.rhP.w <= 0.0) { return vec3f(0.0); }
  let h = toHead(p);
  if (h.z < 0.02) { return vec3f(0.0); }
  let uv = vec2f(h.x, h.y - 0.006) - R.rEye.xy * 0.006;
  var E = 0.0;
  let r = 0.0055;   // blur: gap 4 mm + shell 2 mm
  for (var s = -1; s <= 1; s += 2) {
    let sx = f32(s);
    var e = uv - vec2f(sx * 0.05, 0.0);
    // a slight tilt, inner ends up: an original face, not a copy
    let a = sx * 0.12;
    e = vec2f(e.x * cos(a) + e.y * sin(a), -e.x * sin(a) + e.y * cos(a));
    let hh = mix(0.016, 0.0012, R.rArm.z);
    let ab = vec2f(0.024, hh);
    let k = length(e / ab);
    var d = (k - 1.0) * min(ab.x, ab.y);
    // mood: a happy arc cuts the lower part
    if (R.rArm.w > 0.5) { d = max(d, -(length((e - vec2f(0.0, -0.012)) / vec2f(0.022, 0.016)) - 1.0) * 0.016); }
    E += smoothstep(r, -r, d) + 0.16 * exp(-max(d, 0.0) / (3.0 * r));
  }
  if (R.rEye.z > 0.0) {
    let dm = sdBox2(uv - vec2f(0.0, -0.04), vec2f(0.03 * R.rEye.z, 0.003)) - 0.002;
    E += smoothstep(r, -r, dm) + 0.16 * exp(-max(dm, 0.0) / (3.0 * r));
  }
  return vec3f(0.35, 0.82, 1.0) * 3.0 * E * R.rhP.w * R.rEye.w;
}
fn shadeRobot(p: vec3f, rd: vec3f, part: f32, clean: f32) -> vec3f {
  let n = robotNormal(p);
  let V = -rd;
  // (v108) reflections see the lit ground below the horizon, not the sky map's lower half; the clear coat is sharp (level 0)
  var L = R.sunMap.xyz; var sunC = R.sunCol.rgb; var amb = skyAmb(n); var env = envAt(reflect(rd, n), 3.0); var envC = envAt(reflect(rd, n), 0.0);
  var sh = 1.0;
  if (clean > 0.5) {
    L = normalize(vec3f(-0.5, 0.75, 0.45)); sunC = vec3f(2.6);
    let bg = select(vec3f(0.03), vec3f(1.2), clean < 1.5);
    amb = mix(bg * 0.45, bg * 0.9, n.y * 0.5 + 0.5) + vec3f(0.06);
    // on black: a soft fill from the camera's other side and a rim from behind, so the white still reads as white plastic
    if (clean > 1.5) {
      let Lf = normalize(vec3f(0.6, 0.25, -0.5));
      amb += vec3f(0.5) * max((dot(n, Lf) + 0.4) / 1.4, 0.0) + vec3f(0.9) * pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
    }
    env = amb * 1.1; envC = mix(bg, vec3f(1.4), smoothstep(0.2, 0.9, reflect(rd, n).y));
  } else {
    sh = gSV;
  }
  // the seams: the gap between parts reads as a thin dark line
  let b = toBody(p);
  let s2 = 1.0 + 0.13 * clamp(b.y / 0.31, -1.0, 1.0);
  let dBody = sdEll(b, vec3f(0.19 * s2, 0.31, 0.19 * s2));
  let dArm = armsD(b);
  var seam = 1.0;
  if (part < 10.5) { seam = smoothstep(0.0, 0.008, dArm); } else if (part > 11.5) { seam = smoothstep(0.0, 0.008, dBody); }
  if (part > 10.5 && part < 11.5) { seam = smoothstep(0.0, 0.05, dBody) * 0.5 + 0.5; }
  if (part < 10.5) { seam *= 0.55 + 0.45 * smoothstep(0.0, 0.06, sdEll(toHead(p), vec3f(0.15, 0.11, 0.12))); }
  // (v108) USGS splib07 HDPE GDS384 white opaque, 400-700 nm under D65: linear sRGB (0.775, 0.785, 0.761)
  let alb = vec3f(0.775, 0.785, 0.761);
  let ndl = dot(n, L);
  let wrap = max((ndl + 0.3) / 1.3, 0.0);
  let sss = vec3f(1.0, 0.93, 0.85);
  var c = alb * (sunC * sh * mix(vec3f(max(ndl, 0.0)), wrap * sss, 0.25) + amb * seam);
  // light through the thin shell toward the eye when the sun is behind (backlit rim)
  let back = pow(clamp(dot(rd, L), 0.0, 1.0), 4.0) * pow(1.0 - max(dot(n, V), 0.0), 2.0);
  c += sunC * sh * vec3f(1.0, 0.86, 0.68) * back * 0.5;
  // the LEDs, under the specular layers so sky reflections sit on top of the eyes; 48% through the shell
  if (part > 10.5 && part < 11.5) { c += ledFace(p) * 0.48; }
  // (v126) rain on the shell: beads that sit on the top and run down the sides (their speed grows with the slope),
  // each a small lens: a sharp mirror of the sky with its own glint; in rain the whole coat carries a film
  let rainS = R.sh[3].w; let wetS = select(clamp(max(R.sh[3].x * 0.6, rainS * 0.5), 0.0, 1.0), 0.0, clean > 0.5);
  var dropK = 0.0; var nD = n;
  if (wetS > 0.0) {
    let az = atan2(b.z, b.x);
    for (var k = 0; k < 2; k++) {
      let sc = select(0.034, 0.022, k == 1);
      let u = az * 0.19 / sc + f32(k) * 0.5;
      let col = floor(u);
      let slope = 1.0 - abs(n.y);
      let v = (b.y + R.camPos.w * (0.01 + 0.05 * fract(sin(col * 12.9898) * 43758.5)) * slope * smoothstep(0.3, 1.0, rainS)) / sc + fract(sin(col * 78.233) * 4375.85) * 9.0;
      let cell = vec2f(col, floor(v)); let f = vec2f(fract(u), fract(v)) - 0.5;
      let hh = fract(sin(dot(cell, vec2f(39.3, 17.1)) + f32(k) * 3.7) * 43758.5);
      if (hh > wetS * 0.4) { continue; }
      let rad = 0.1 + 0.14 * fract(hh * 7.31);
      let o = vec2f(fract(hh * 13.7) - 0.5, fract(hh * 5.3) - 0.5) * (0.9 - 2.0 * rad);
      let e = (f - o) / vec2f(rad, rad * mix(1.0, 1.6, slope));
      let r2 = dot(e, e);
      if (r2 < 1.0) { dropK = max(dropK, smoothstep(1.0, 0.7, r2)); let tg = normalize(cross(n, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-4)); let bt = cross(tg, n); nD = normalize(n + (tg * e.x + bt * e.y) * 0.8); }
    }
  }
  if (dropK > 0.0) {
    let frD = 0.02 + 0.98 * pow(1.0 - max(dot(nD, V), 0.0), 5.0);
    c += sunC * sh * ggx(nD, V, L, 0.03, 0.02) * dropK + envAt(reflect(rd, nD), 0.0) * frD * dropK * 0.5;
  }
  // base gloss and clear coat (IOR 1.57: F0 0.05)
  let fr = 0.05 + 0.95 * pow(1.0 - max(dot(n, V), 0.0), 5.0);
  c = mix(c, env, fr * (0.35 + 0.2 * wetS));
  c += sunC * sh * ggx(n, V, L, 0.24, 0.05);
  c = mix(c, envC, fr * 0.3);
  c += sunC * sh * ggx(n, V, L, 0.05, 0.04) * 0.3;
  return c * mix(1.0, seam, 0.6);
}
// ---- the water surface: ray march inside the slab of possible heights, then shade
struct WHit { t: f32, ok: bool };
// (v122) the swell as the pixel can resolve it: seen from above, its height is faded toward the still level as the
// pixel's footprint along the view (t * pixel angle / |rd.y|) grows from 1 to 6 m (try 1 faded from 6 to 30 m and left
// the rips: they sit 50-250 m out from a beach eye, where the footprint is 1-15 m and one sample a pixel lands on a crest
// front or the trough behind it at random along each row). At a low sun the eye looks along the sea at grazing angles; past a few hundred metres the
// march's steps (up to 0.05 + 0.03 t) were longer than the crests, so it hit crest tops and trough backs at random row
// by row (the stair-stepped rips), and the 6 m finite-difference normal kept the full swell slopes, several times the
// grazing angle, so the mirror swung between sky and sea (the bright bands) (PC-03, PC-09).
fn swellFade(foot: f32) -> f32 { return smoothstep(6.0, 1.0, foot); }
fn waterTrace(ro: vec3f, rd: vec3f, tEnd: f32) -> WHit {
  let kF = select(0.0, R.camFwd.w / max(-rd.y, 0.002), rd.y < 0.0 && ro.y > R.wat.x);
  let top = R.wat.x + 1.15 * (R.wat.z + R.wat2.x) + R.wat2.z + 0.1; let bot = R.wat.x - 1.15 * (R.wat.z + R.wat2.x) - 0.1;
  var o = WHit(-1.0, false);
  var t0 = 0.0; var t1 = tEnd;
  if (abs(rd.y) < 1e-5) { if (ro.y > top || ro.y < bot) { return o; } }
  else {
    let ta = (top - ro.y) / rd.y; let tb = (bot - ro.y) / rd.y;
    t0 = max(min(ta, tb), 0.0); t1 = min(max(ta, tb), tEnd);
  }
  if (t1 <= t0) { return o; }
  var t = t0; var prev = t0;
  gPlRough = false;   // (v123 check, cost: the march steps on the smooth section; the throat roughness and the roller's lumps (under 1% of Hs) only in the bisection)
  var fPrev = wFieldF(ro + rd * t, swellFade(t * kF));   // (v109: the height field with the barrel's tube cut out and its lip added)
  if (fPrev < 0.0 && t0 <= 0.0) { gPlRough = true; return o; }
  // step by the height above the surface (wave slopes stay under about 0.4), growing with distance; bisect on a crossing
  var f = fPrev;
  for (var i = 0; i < 200; i++) {
    // (v123) in the surf band (20-250 m) at grazing views the shoaled swell's fronts are steeper than the 0.4 slope bound:
    // a step could jump a crest and land on the next back face (the torn, stair-stepped bright rips at a low sun)
    let kSl = 0.4 + ${o.ksl0 ? '0.0' : '0.7'} * smoothstep(20.0, 50.0, t) * smoothstep(250.0, 150.0, t) * (1.0 - smoothstep(0.04, 0.15, abs(rd.y)));
    var dt = clamp(f / (abs(rd.y) + kSl), 0.03, 0.05 + t * 0.03);
    if (gBrlNear) { dt = clamp(abs(f), 0.025 + t * 0.002, dt); }   // (v123 check, cost: 1.0 x the distance, at least 2.5 cm + 0.2% of t; was 0.9 and 1.2 cm + 0.15%)   // (v112: the swept field is Lipschitz-scaled)   // (near a barrel the field is a distance: step by it)
    prev = t; t = min(t + dt, t1);
    let p = ro + rd * t;
    f = wFieldF(p, swellFade(t * kF));
    if (f < 0.0) {
      var a = prev; var b = t; gPlRough = true;
      for (var k = 0; k < 7; k++) { let m = 0.5 * (a + b); let q = ro + rd * m; if (wFieldF(q, swellFade(m * kF)) < 0.0) { b = m; } else { a = m; } }
      let fk = wField(ro + rd * b);   // (sets gWKind, gWSlot for the shading)
      o.t = b; o.ok = true; return o;
    }
    if (t >= t1) { gPlRough = true; return o; }
  }
  gPlRough = true;
  // the march ran out inside the slab (only far out at grazing angles): the still-water plane, never nearer than the march
  if (rd.y < 0.0) { let tp = max((R.wat.x - ro.y) / rd.y, t); if (tp < tEnd) { o.t = tp; o.ok = true; } }
  return o;
}
// ---- shaders.js:6790 seaGlitter (R.sunTrue -> R.sunMap, gSun -> R.sunCol)
fn seaGlitterW(rd: vec3f, xz: vec2f, foot: f32) -> vec3f {
  let L = R.sunMap.xyz;
  if (L.y < -0.01) { return vec3f(0.0); }
  let hv = normalize(L - rd);
  let t2 = dot(hv.xz, hv.xz) / max(hv.y * hv.y, 1e-4);
  let s2 = 0.02;
  let D = exp(-t2 / s2) / (PI * s2 * pow(max(hv.y, 0.05), 4.0));
  if (D < 0.02) { return vec3f(0.0); }
  let t = R.camPos.w;
  let n = vnoise2(xz * vec2f(2.3, 15.0) + vec2f(t * 0.5, t * 1.3)) * 0.6 + vnoise2(xz * vec2f(6.1, 37.0) - vec2f(t * 0.9, t * 2.1)) * 0.4;
  // past a few cm of footprint the facet noise is finer than a pixel and averages to its mean, which the 0.56-0.78 step keeps
  // dark: there the twinkle is openSea's, in view angles (shaders.js:8291), as the diorama's sea beyond its box draws it
  let ang = vec2f(atan2(rd.z, rd.x) * 90.0, asin(clamp(-rd.y, -1.0, 1.0)) * 900.0);
  let nA = vnoise2(ang + vec2f(t * 0.5, t * 1.3));
  let tw = mix(n, nA, smoothstep(0.03, 0.12, foot));
  return R.sunCol.rgb * 0.021 * D * 3.5 / (4.0 * max(-rd.y, 0.1) * max(L.y, 0.1)) * (0.15 + 5.0 * smoothstep(0.56, 0.78, tw));
}
fn shadeWater(p: vec3f, rd: vec3f, t: f32) -> vec3f {
  let w = waveAt(p.xz);
  let swl = swLoc(p.xz); let sww = swWeight(swl) * smoothstep(14.0, 8.0, w.dep);   // (v109) the surf window (v120: surf depths only, as waveAt)
  let foot = t * R.camFwd.w / max(abs(rd.y), 0.03);
  let e = clamp(foot * 1.5, 0.04, 6.0);
  let hx = waterH(p.xz + vec2f(e, 0.0)) - waterH(p.xz - vec2f(e, 0.0));
  let hz = waterH(p.xz + vec2f(0.0, e)) - waterH(p.xz - vec2f(0.0, e));
  // (v122) the swell's slopes as far as the pixel resolves them (swellFade, as the march); the rest is roughness below
  let footV = t * R.camFwd.w / max(abs(rd.y), 0.002);
  let swA = select(1.0, swellFade(footV), rd.y < 0.0);
  var g = vec2f(hx, hz) / (2.0 * e) * swA;
  let gHF = g;
  g += chopN(p.xz - ORG, foot) * (1.0 - w.wS * 0.7);
  var wakeF = 0.0;
  for (var i = 0; i < 8; i++) {
    let wk = R.wake[i]; if (wk.w <= 0.0) { continue; }
    let dv = p.xz - wk.xy; let dd = length(dv); let rr = 0.35 + 0.9 * wk.z;
    let env = exp(-pow((dd - rr) / (0.25 + 0.15 * wk.z), 2.0)) * wk.w * exp(-wk.z * 0.7);
    let kk = 6.2831853 / 0.35;
    g += dv / max(dd, 1e-3) * (env * 0.025 * kk * cos(kk * (dd - rr))) * (1.0 - smoothstep(0.05, 0.3, foot));
    wakeF = max(wakeF, wk.w * exp(-wk.z * 1.6) * smoothstep(0.7, 0.1, dd));
  }
  // (v126) rain on the sea: each 15 cm cell takes drops at the rain's mass flux (drops of Dm from the rate, a capillary
  // ring 3 cm long spreading at about 0.25 m/s for 0.7 s); drizzle just roughens the surface [ring speed, estimate]
  let rainW = R.sh[3].w;
  if (rainW > 0.0 && foot < 0.25 && !gUseNO) {
    let Dm = 0.9 * pow(rainW, 0.21) * 1.3e-3;
    let flux = rainW / 3.6e6 / (0.5236 * Dm * Dm * Dm);
    let fade = 1.0 - smoothstep(0.08, 0.25, foot);
    for (var k = 0; k < 2; k++) {
      let s0 = 0.15; let qq = (p.xz - ORG) / s0 + f32(k) * 0.5; let cell = floor(qq); let f = qq - cell;
      let hh = fract(sin(dot(cell, vec2f(41.3, 289.1)) + f32(k) * 7.0) * 43758.5);
      let rate = flux * s0 * s0 * 0.5; let life = 0.7;
      let ph = R.camPos.w * min(rate, 1.0 / life) + hh * 17.0;
      let age = fract(ph) * life;
      let c0 = vec2f(0.25 + 0.5 * fract(sin(floor(ph) * 12.9 + hh * 91.0) * 4375.8), 0.25 + 0.5 * fract(sin(floor(ph) * 78.2 + hh * 37.0) * 4375.8));
      let dv = (f - c0) * s0; let dd = length(dv); let rr = 0.25 * age + 0.004;
      let env = exp(-pow((dd - rr) / 0.01, 2.0)) * (1.0 - age / life) * smoothstep(0.6, 1.0, rate * life + 0.6);
      let kk = 6.2831853 / 0.03;
      g += dv / max(dd, 1e-4) * env * 0.12 * cos(kk * (dd - rr)) * fade;
    }
    if (rainW < 1.0) { g += (vec2f(vnoise2((p.xz - ORG) * 40.0 + R.camPos.w * 3.0), vnoise2((p.xz - ORG) * 40.0 + 7.0 - R.camPos.w * 3.0)) - 0.5) * 0.03 * fade; }
  }
  var n = normalize(vec3f(-g.x, 1.0, -g.y));
  if (gUseNO) { n = gNO; }   // (v109: a barrel's tube wall or cut face, from the field)
  let L = R.sunMap.xyz; let V = -rd;
  let cv = max(dot(n, V), 0.0);
  let F = 0.02 + 0.98 * pow(1.0 - cv, 5.0);
  var rr = reflect(rd, n); rr.y = abs(rr.y);
  // (v113) the sky's mirror blurred by the slopes of the chop the pixel cannot resolve (2x their rms slope, in sky-map
  // texels of 0.0123 rad): far off, a mirror of the cirrus read as long glassy streaks (WK-04, FL-02)
  let lvR = log2(1.0 + 2.0 * sqrt(2.0 * gChopVar) / 0.0123);
  let refl0 = skyMap(rr, clamp(max(foot * 2.0, lvR), 0.0, 4.0));
  // (v129) under a forced or calendar deck past the sky map's depth 9 (R.sh[0].w) the sea mirrors the real deck's base:
  // neutral and about half the clamped deck's brightness, as envAt (the sea read as a bright blue band under overcast)
  let refl = mix(refl0, dot(refl0, vec3f(0.2126, 0.7152, 0.0722)) * vec3f(0.97, 1.0, 1.05) * 0.5, R.sh[0].w);
  let sh = gSV;
  let sun = R.sunCol.rgb * sh;
  let r0 = clamp(0.07 + foot * 0.4, 0.07, 0.35);
  let rT = sqrt(sqrt(r0 * r0 * r0 * r0 + 2.0 * gChopVar * (1.0 - w.wS * 0.7)));   // (the chop's lost slopes as roughness)
  let glint = sun * ggx(n, V, L, min(rT, 0.5), 0.02);
  // through the surface: the bed along the refracted ray, light lost to absorption and the surf's suspended sand
  let wd = refract(rd, n, 0.75);
  let depthHere = max(w.h - bedAt(p.xz, phAt(p.xz)), 0.0);
  let sigma = SIG_W + vec3f(0.25, 0.22, 0.2) * w.brk;
  // (v108) body colour by depth: blue out past about 12 m, green-blue over the sand bar and in the surf (fine sand and
  // phytoplankton in the shallows), milky where it breaks. [fitted by eye to the clear-day refs IMG_1261 and IMG_9413]
  let scat0 = mix(vec3f(0.006, 0.030, 0.068), vec3f(0.022, 0.075, 0.070), smoothstep(12.0, 3.0, w.dep));
  var scat = mix(scat0, vec3f(0.06, 0.09, 0.075), clamp(w.brk + smoothstep(3.0, 1.0, w.dep) * 0.4, 0.0, 1.0));
  // (v127) the runoff's brown plume in the surf (runoff.js): silt-laden water, lighter and browner, less clear
  if (R.cw[1].x > 0.5) { let ruv = (p.xz - R.cw[0].xy) / R.cw[0].zw; if (all(ruv > vec2f(0.0)) && all(ruv < vec2f(1.0))) {
    let pl = textureSampleLevel(roB, lin, ruv, 0.0).r; scat = mix(scat, vec3f(0.11, 0.085, 0.05), smoothstep(0.0, 0.5, pl)); } }
  let Ein = sun * max(L.y, 0.0) + skyAmb(vec3f(0.0, 1.0, 0.0));
  var under = scat * Ein * 1.5;
  let tMaxB = min(40.0, depthHere * 4.0 + 2.0);
  if (depthHere < 25.0) {
    // (v123) the bed at the finest level loaded here: level 0 is a 1 km window round the eye and its texture wraps, so
    // from high up the far sea found its 'bed' in another tile's land a few cm down and drew as sand-coloured patches
    // with straight edges (the NOAA oblique poses at 2.3 km)
    let lB = lodLd(p.xz, 0.0);
    var tb = 0.0; var hitB = -1.0; var pb = tb;
    for (var i = 0; i < 20; i++) {
      pb = tb; tb += max(0.04, tMaxB / 20.0 * (0.3 + f32(i) * 0.07));
      let q = p + wd * tb;
      if (q.y < hCoarse(q.xz, lB)) {   // (v111 check: coarse, was the detail)
        var a = pb; var b = tb;
        for (var k = 0; k < 4; k++) { let m = 0.5 * (a + b); let qq = p + wd * m; if (qq.y < hCoarse(qq.xz, lB)) { b = m; } else { a = m; } }
        hitB = b; break;
      }
      if (tb > tMaxB) { break; }
    }
    let rbw = robotTrace(p, wd, select(tMaxB, hitB, hitB > 0.0));
    if (rbw.x > 0.0) {
      let q = p + wd * rbw.x;
      let tr = exp(-sigma * rbw.x);
      under = shadeRobot(q, wd, rbw.y, 0.0) * exp(-KD_W * max(w.h - q.y, 0.0)) * tr + under * (vec3f(1.0) - tr);
    } else if (hitB > 0.0) {
      let q = p + wd * hitB;
      let nb = normalAt(q.xz, lB, t);
      let down = max(w.h - q.y, 0.0) / max(L.y, 0.2);
      let bedA = pow(sandAlbedo(q.xz - ORG), vec3f(1.15)) * 0.6;
      let bed = bedA * (sun * max(dot(nb, L), 0.0) * exp(-sigma * down) * caustic(q.xz, max(w.h - q.y, 0.0), hitB * R.camFwd.w + foot) + skyAmb(nb) * exp(-sigma * max(w.h - q.y, 0.0)));
      let tr = exp(-sigma * hitB);
      under = bed * tr + under * (vec3f(1.0) - tr);
    }
  }
  // light through a breaking crest toward the eye when the sun is behind it [estimate]
  // (v108) the breaker's face and lip: on the steep face just ahead of a breaking crest the water is thin, so light
  // comes through it green (more when the sun is behind the wave); a dark trough at the foot of the face
  var thF = w.thA - 6.2831853 * round(w.thA / 6.2831853);
  // (v109) in the surf window the face is where the sim's surface falls steeply toward the shore
  let face = mix(w.brk * smoothstep(0.02, 0.12, thF) * smoothstep(0.75, 0.25, thF), smoothstep(0.25, 0.8, -dot(gHF, SWU[1].xy)), sww);
  let lipK = smoothstep(0.15, 0.6, w.h - R.wat.x);
  let back = pow(clamp(dot(rd, L), 0.0, 1.0), 3.0);
  under += (sun * (0.18 + back * 1.1) + skyAmb(vec3f(0.0, 1.0, 0.0)) * 0.35) * vec3f(0.05, 0.30, 0.22) * face * lipK * 0.6;
  under *= 1.0 - 0.35 * w.brk * smoothstep(0.6, 1.2, thF) * smoothstep(1.8, 1.2, thF);
  var c = mix(under, refl, F) + glint * (1.0 - w.brk * 0.5);
  // (v122) debug views of the water (window.__dbgW): 1 swell fade, 2 the mirror, 3 the normal, 4 Fresnel, 5 under, 6 hit distance
  if (R.fog.z > 0.5) { let dk = i32(R.fog.z + 0.5);
    if (dk == 1) { return vec3f(swA, 1.0 - swA, 0.0) * 0.3; } if (dk == 2) { return refl; } if (dk == 3) { return (n * 0.5 + 0.5) * 0.3; }
    if (dk == 4) { return vec3f(F) * 0.3; } if (dk == 5) { return under; } if (dk == 6) { return vec3f(fract(t / 25.0), fract(t / 200.0), 0.0) * 0.3; } }
  // (v122) past the swell's footprint the diorama's far sea (sky_wgsl.js openSea: the mean facet tilted 0.07 toward the
  // eye at grazing views, its Fresnel, the sky it sees above the horizon, the deep-water body): the even far sea
  let farK = (1.0 - swA) * (1.0 - w.brk) * smoothstep(8.0, 20.0, w.dep);
  if (farK > 0.0) {
    let ny = max(-rd.y, 0.0); let nyw = clamp(ny, 0.002, 1.0);
    let nyE = nyw + 0.07 * (1.0 - smoothstep(0.0, 0.5, ny));
    let frO = 0.02 + 0.98 * pow(1.0 - min(nyE, 1.0), 5.0);
    let upO = normalize(vec3f(rd.x, nyE + nyw * 0.6, rd.z));
    let lumO = vec3f(0.3, 0.59, 0.11);
    let EO = dot(R.sunCol.rgb, lumO) * max(L.y, 0.0) + dot(skyMap(vec3f(0.0, 1.0, 0.0), 4.0), lumO) * 0.8;
    let bodyO = vec3f(0.018, 0.075, 0.13) * EO * 0.38;
    c = mix(c, mix(bodyO, skyMap(upO, clamp(lvR, 1.0, 4.0)), frO), farK);
  }
  // (v121) shaders.js seaGlitter: the Cox-Munk glitter path (s2 0.02) flashing on facets the swell cannot resolve; the walk had
  // only the resolved GGX lobe, so a low sun left the sea matte where the diorama shows a column under it
  c += seaGlitterW(rd, p.xz, foot) * sh * (1.0 - w.brk);
  // foam
  let film = max(w.h - bedAt(p.xz, phAt(p.xz)), 0.0);
  let swF = select(swFoam(p.xz, swl), 0.0, gUseNO || sww <= 0.0);
  let fo = max(mix(foamAt(p.xz, w, film), swF, sww), wakeF * smoothstep(0.45, 0.7, foamTex(p.xz * 2.0)));
  // (v123) the bubbles' domes tilt the foam's normal, thick foam shades its own cells, small bubbles glint
  let nF = normalize(n + vec3f(gFP.nb.x, 0.0, gFP.nb.y) * 0.6 * sww);
  let shF = mix(1.0, gFP.sh, sww);
  // (v123: + light through the thin foam toward a low sun behind it: bubble mats are translucent, backlit foam glows)
  let fl = vec3f(0.82, 0.83, 0.82) * shF * (sun * (0.55 + 0.45 * max(dot(nF, L), 0.0) + 0.6 * pow(max(dot(rd, L), 0.0), 3.0)) + skyAmb(vec3f(0.0, 1.0, 0.0)));
  c = mix(c, fl, fo);
  c += sun * gFP.gl * sww * 2.5 * pow(max(dot(reflect(rd, nF), L), 0.0), 8.0);
  // spray haze over the breaking crests: a veil of droplets, lit like the foam [estimate]
  let spray = w.brk * smoothstep(-0.5, -0.05, thF) * smoothstep(0.6, 0.1, thF) * lipK * 0.22 * (1.0 - sww);
  c = mix(c, fl * 0.85, spray);
  return c;
}

// ---- under water (new for v107). The column: absorption and scattering by distance, light by depth (the diorama's
// water-column idea: sigma T for the view, Kd for the light coming down; constants from the view from above, so the two
// sides agree at the crossing), sun shafts from the surface's caustic pattern, caustics on the bed, the surface from
// below (Snell's window, total internal reflection outside it). [own model; the constants are estimates for the Shores]
const SIG_W = vec3f(0.42, 0.09, 0.065);   // extinction per m (the view from above uses the same)
const SCAT_W = vec3f(0.010, 0.05, 0.06);  // the column's colour as a fraction of the light into it (as above, times 1.5)
const KD_W = vec3f(0.36, 0.075, 0.06);    // diffuse attenuation of the light coming down
var<private> gMenisc: f32 = 1.0;
// the sun's direction in the water (refracted at a flat surface) and its cosine
fn sunW() -> vec3f { let L = R.sunMap.xyz; let t = refract(-L, vec3f(0.0, 1.0, 0.0), 1.0 / 1.333); return -t; }
// caustics: light focused by the surface's small waves on a plane at depth z. The surface is a few wind waves round the
// wind; a ray refracted at slope grad h lands displaced by z (1 - 1/n) grad h, so the light on the bed is 1/|det J|
// with J = I + z (1 - 1/n) Hess h, from the waves' own Hessian. Faded by the pixel's footprint and by depth. [own model]
fn caustic(xz: vec2f, z: f32, foot: f32) -> f32 {
  if (z < 0.05) { return 1.0; }
  let wd = normalize(R.wind.xy + vec2f(1e-4, 0.0));
  var hxx = 0.0; var hzz = 0.0; var hxz = 0.0;
  let zf = min(z, 6.0) * 0.25;
  for (var i = 0; i < 6; i++) {
    let fi = f32(i);
    let lam = 0.55 * pow(1.4, fi);
    let a = (hash2i(vec2i(i, 11)) - 0.5) * 2.2;
    let dir = vec2f(wd.x * cos(a) - wd.y * sin(a), wd.x * sin(a) + wd.y * cos(a));
    let k = 6.2831853 / lam; let w = sqrt(9.81 * k);
    let amp = 0.55 / (k * k) / 6.0 * (0.6 + 0.4 * R.wat2.w);
    let ph = dot(xz - ORG, dir) * k - w * R.camPos.w + hash2i(vec2i(i, 5)) * 6.28;
    let s = -amp * k * k * sin(ph) * (1.0 - smoothstep(0.1, 0.42, foot / lam));   // (v107 check: per wave, before Nyquist; the lattice of bright dots on the bed seen from height)
    hxx += s * dir.x * dir.x; hzz += s * dir.y * dir.y; hxz += s * dir.x * dir.y;
  }
  let j11 = 1.0 + zf * hxx; let j22 = 1.0 + zf * hzz; let j12 = zf * hxz;
  let det = abs(j11 * j22 - j12 * j12);
  let I = 1.0 / max(det, 0.12);
  let fade = (1.0 - smoothstep(0.05, 0.4, foot)) * exp(-z / 18.0);
  return mix(1.0, clamp(I, 0.0, 6.0), fade);
}
// the light in the water at a point: the sun brought down by Kd along its refracted path, and the sky's
fn sunAt(z: f32) -> vec3f { let Lw = sunW(); return R.sunCol.rgb * max(R.sunMap.y, 0.0) * exp(-KD_W * z / max(-Lw.y, 0.2)); }
fn ambAt(z: f32) -> vec3f { return skyAmb(vec3f(0.0, 1.0, 0.0)) * exp(-KD_W * z); }
// the column's source at a point (radiance per unit optical depth): scattered sun with a forward lobe and the shafts,
// and the scattered sky
fn colSrc(q: vec3f, rd: vec3f) -> vec3f {
  let z = max(R.wat.x - q.y, 0.0);
  let Lw = sunW();
  // the shafts: the low-frequency caustic where this point's sun ray left the surface, blurred with depth
  let s = q.xz + Lw.xz / max(-Lw.y, 0.2) * z;
  let sh = mix(1.0, caustic(s * 0.35, 3.0, 0.0), 0.75 * exp(-z / 10.0));
  let lobe = 0.45 + 2.4 * pow(max(dot(rd, -Lw), 0.0), 6.0);
  return SCAT_W * 1.5 * (sunAt(z) * lobe * sh + ambAt(z));
}
fn column(ro: vec3f, rd: vec3f, tEnd: f32, cHit: vec3f, jit: f32) -> vec3f {
  let tm = min(tEnd, 45.0);
  let N = 12; let dt = tm / f32(N);
  var T = vec3f(1.0); var L = vec3f(0.0);
  let tr = exp(-SIG_W * dt);
  for (var i = 0; i < N; i++) {
    let q = ro + rd * ((f32(i) + jit) * dt);
    L += T * colSrc(q, rd) * (vec3f(1.0) - tr); T *= tr;
  }
  if (tEnd > tm) { let tr2 = exp(-SIG_W * (tEnd - tm)); L += T * colSrc(ro + rd * tEnd, rd) * (vec3f(1.0) - tr2); T *= tr2; }
  return cHit * T + L;
}
// the surface from below, marching up by the depth under it
fn waterTraceUp(ro: vec3f, rd: vec3f, tEnd: f32) -> f32 {
  if (rd.y <= 0.002) { return -1.0; }
  var t = 0.0; var prev = 0.0;
  var f = waterH(ro.xz) - ro.y;
  let te = min(tEnd, 400.0);
  for (var i = 0; i < 160; i++) {
    let dt = clamp(f / (rd.y + 0.4), 0.02, 0.05 + t * 0.04);
    prev = t; t = min(t + dt, te);
    let p = ro + rd * t;
    f = waterH(p.xz) - p.y;
    if (f < 0.0) {
      var a = prev; var b = t;
      for (var k = 0; k < 8; k++) { let m = 0.5 * (a + b); let q = ro + rd * m; if (waterH(q.xz) - q.y < 0.0) { b = m; } else { a = m; } }
      return b;
    }
    if (t >= te) { break; }
  }
  return -1.0;
}
fn shadeUnderside(p: vec3f, rd: vec3f, t: f32) -> vec3f {
  let foot = t * R.camFwd.w / max(abs(rd.y), 0.05);
  let e = clamp(foot * 1.5, 0.04, 4.0);
  let hx = waterH(p.xz + vec2f(e, 0.0)) - waterH(p.xz - vec2f(e, 0.0));
  let hz = waterH(p.xz + vec2f(0.0, e)) - waterH(p.xz - vec2f(0.0, e));
  // (v107 check: the window edge was a hard switch on the per-pixel chop normal, so every chop crest flipped between sky
  // and total internal reflection and the surface read as a patchwork of bright and dark blotches. The window is now
  // decided on the swell's normal, its edge softened by the chop's slope spread; the chop only bends the sky inside it.)
  let g0 = vec2f(hx, hz) / (2.0 * e);
  let gc = chopN(p.xz - ORG, foot);
  let n0 = normalize(vec3f(-g0.x, 1.0, -g0.y));   // (up, out of the water)
  let n = normalize(vec3f(-(g0.x + gc.x), 1.0, -(g0.y + gc.y)));
  let L = R.sunMap.xyz;
  // inside the window: the sky (and the sun) bent into a 97 degree cone; outside it, the water below mirrored
  // (outside the window the surface mirrors the water below: the column's own limit along the mirrored ray)
  let down = colSrc(p - vec3f(0.0, 1.5, 0.0), reflect(rd, -n0));
  let ci0 = dot(rd, n0);
  let sig = 0.16 * R.wat2.w;   // (the chop's rms slope, sum of its nine sines)
  // (v120) the window and TIR decided on the footprint-filtered swell normal n0, the chop's slope spread only softening
  // the edge (as the diorama's water does): v113's 70% per-pixel chop normal flipped single pixels and whole crest
  // flanks between sky and mirror, the speckle and the bright ribs hanging from the crests at the user's DIVE view
  let wf = smoothstep(0.6614 - (0.06 + 1.2 * sig), 0.6614 + (0.06 + 1.2 * sig), ci0);
  if (wf <= 0.0) { return down; }
  var tdir = refract(rd, -n, 1.333);
  if (dot(tdir, tdir) < 1e-6) { tdir = refract(rd, -n0, 1.333); }
  if (dot(tdir, tdir) < 1e-6) { tdir = normalize(vec3f(rd.x, max(rd.y, 0.02), rd.z)); }
  let ci = max(ci0, 0.0); let ct = sqrt(max(1.0 - 1.333 * 1.333 * (1.0 - ci * ci), 0.0));
  let rs = (1.333 * ci - ct) / (1.333 * ci + ct + 1e-5); let rp = (ci - 1.333 * ct) / (ci + 1.333 * ct + 1e-5);
  let F = clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
  let sky = skyMap(tdir, clamp(foot * 2.0, 0.0, 3.0));
  // (v113) the sun's disc and its glow (the water's forward scatter near the surface), so the window has a bright side
  let cs = max(dot(tdir, L), 0.0);
  let sunD = R.sunCol.rgb * (60.0 * pow(cs, 1500.0) + 0.9 * pow(cs, 60.0) + 0.15 * pow(cs, 8.0)) * sunVis(p, vec3f(0.0, 1.0, 0.0), L, t > 300.0, false);
  var c = mix(down, (sky + sunD) * (1.0 - F) + down * F, wf);
  // foam on the crests and the wake, dark from below
  let w = waveAt(p.xz);
  let fo = foamAt(p.xz, w, max(w.h - bedAt(p.xz, phAt(p.xz)), 0.0));
  c = mix(c, down * 0.6 + sky * 0.25, fo);
  return c;
}
// bubbles: the nearest along the ray; silvery at the rim (total internal reflection inside the bubble's edge)
fn bubbleTrace(ro: vec3f, rd: vec3f, tmax: f32) -> vec4f {
  var best = vec4f(-1.0, 0.0, 0.0, 0.0);
  var tb = tmax;
  for (var i = 0; i < 24; i++) {
    let b = R.bub[i]; if (b.w <= 0.0) { continue; }
    let oc = ro - b.xyz; let bb = dot(oc, rd); let cc = dot(oc, oc) - b.w * b.w; let h = bb * bb - cc;
    if (h < 0.0) { continue; }
    let t = -bb - sqrt(h);
    if (t > 0.0 && t < tb) { tb = t; let n = normalize(oc + rd * t); best = vec4f(t, n); }
  }
  return best;
}
fn underPixel(ro: vec3f, rd: vec3f, px: vec2f) -> vec4f {
  let jit = fract(52.9829189 * fract(dot(px + vec2f(R.res.w * 0.37, R.res.w * 0.71), vec2f(0.06711056, 0.00583715))));
  let tMaxU = 140.0;
  gFoot = 0.0;
  let h = trace(ro, rd, 0.02, tMaxU, 200, true);
  var tOp = tMaxU; var kind = 0;
  if (h.t > 0.0) { tOp = h.t; kind = 1; }
  let pr = pierTrace(ro, rd, tOp);
  if (pr.x > 0.0) { tOp = pr.x; kind = 2; }
  let rb = robotTrace(ro, rd, tOp);
  if (rb.x > 0.0) { tOp = rb.x; kind = 3; }
  let ts = waterTraceUp(ro, rd, tOp);
  if (ts > 0.0) { tOp = ts; kind = 4; }
  let bu = bubbleTrace(ro, rd, tOp);
  var c = vec3f(0.0);
  let L = R.sunMap.xyz; let Lw = sunW();
  gFoot = tOp * R.camFwd.w;
  let p = ro + rd * tOp;
  let z = max(R.wat.x - p.y, 0.0);
  if (bu.x > 0.0) {
    let n = bu.yzw; let q = ro + rd * bu.x; let zq = max(R.wat.x - q.y, 0.0);
    let rim = pow(1.0 - abs(dot(n, rd)), 2.0);
    let env = SCAT_W * 1.5 * (sunAt(zq) + ambAt(zq)) * 2.0 + ambAt(zq) * 0.35;
    c = column(ro, rd, bu.x, env * (0.25 + 1.6 * rim) + sunAt(zq) * pow(max(dot(reflect(rd, n), -Lw), 0.0), 40.0) * 2.0, jit);
    return vec4f(max(c, vec3f(0.0)), bu.x);
  }
  if (kind == 4) {
    c = shadeUnderside(p, rd, tOp);
  } else if (kind == 1) {
    let n0 = normalAt(p.xz, h.lod, tOp);
    let s = groundSurf(p, n0, tOp);
    let vis = pierShadow(p + n0 * 0.02, L) * robotShadow(p + n0 * 0.01, L);
    let alb = pow(s.alb, vec3f(1.1)) * 0.75;   // (wet sand under water, darker)
    c = alb * (sunAt(z) * max(dot(s.n, -Lw), 0.0) * vis * caustic(p.xz, z, gFoot) + ambAt(z) * (0.55 + 0.45 * s.n.y));
  } else if (kind == 2) {
    gPN = pierNormal(p); shadowOnce(p, gPN, tOp > 400.0, false);   // (v113: the shadow ray in the branch that uses it)
    c = shadePier(p, rd, pr.y, tOp) * exp(-KD_W * z) * mix(1.0, caustic(p.xz, z, gFoot), 0.5);
  } else if (kind == 3) {
    shadowOnce(p, robotNormal(p), false, false);
    // (v120) lit by the water column's own light, as the bed and the piles: the refracted sun brought down by Kd and the
    // light from the water round about; reflections see the water, not the sky. v107 shaded it as in air (sun, sky,
    // sky reflections) times Kd with 15% unattenuated, so it glowed cyan at depth (the user's DIVE view)
    let nR = robotNormal(p); let VR = -rd;
    let frR = 0.05 + 0.95 * pow(1.0 - max(dot(nR, VR), 0.0), 5.0);
    let envR = SCAT_W * 1.5 * (sunAt(z) + ambAt(z)) * 2.0 + ambAt(z) * 0.35;
    c = vec3f(0.775, 0.785, 0.761) * (sunAt(z) * max(dot(nR, -Lw), 0.0) * gSV + ambAt(z) * (0.55 + 0.45 * nR.y));
    if (rb.y > 10.5 && rb.y < 11.5) { c += ledFace(p) * 0.48; }
    c = mix(c, envR, frR * 0.5) + sunAt(z) * gSV * ggx(nR, VR, -Lw, 0.24, 0.05);
  } else {
    c = vec3f(0.0); tOp = 1e4;
  }
  c = column(ro, rd, tOp, c, jit);
  c += snowU(ro, rd, tOp);
  return vec4f(max(c, vec3f(0.0)), min(tOp, 4e4));
}
// (v123) marine snow: the suspended particles (detritus, plankton, fine sand) that fill the coastal water, 0.3-2 mm,
// lit by the water's own light and the forward-scattered sun, fading into the column with distance. Fixed in the water
// (no drift texture): cells of a 3D grid in shells along the ray, one particle per cell, drawn as a soft disc a pixel or
// more wide. [own model; density by eye from the DIVE references]
fn snowU(ro: vec3f, rd: vec3f, tEnd: f32) -> vec3f {
  var acc = vec3f(0.0);
  let Lw = sunW();
  for (var k = 0; k < 6; k++) {
    let cs = 0.18 * pow(1.65, f32(k));          // cell size of this shell (m)
    let t0 = cs * 2.2;                          // the shell's distance
    if (t0 > tEnd) { break; }
    for (var j = 0; j < 2; j++) {
      let t = t0 * (1.0 + 0.5 * f32(j));
      let q = ro + rd * t; let ci = floor(q / cs);
      for (var m = 0; m < 2; m++) {
        let cc = ci + select(vec3f(0.0), sign(rd) * vec3f(f32(m)), m == 1);
        let h3 = vec3f(fract(sin(dot(cc, vec3f(127.1, 311.7, 74.7))) * 43758.5), fract(sin(dot(cc, vec3f(269.5, 183.3, 246.1))) * 43758.5), fract(sin(dot(cc, vec3f(113.5, 271.9, 124.6))) * 43758.5));
        if (h3.x > 0.55) { continue; }
        let pc = (cc + 0.15 + 0.7 * h3) * cs;
        let tp = dot(pc - ro, rd);
        if (tp <= 0.05 || tp > tEnd) { continue; }
        let dd = length(pc - (ro + rd * tp));
        let r = 0.0004 + 0.0012 * h3.y;
        let pix = tp * R.camFwd.w;
        let rr = max(r, pix * 0.7);
        let cov = (r * r) / (rr * rr) * exp(-dd * dd / (rr * rr));
        let z = max(R.wat.x - pc.y, 0.0);
        let lit = sunAt(z) * (0.15 + 1.6 * pow(max(dot(rd, -Lw), 0.0), 4.0)) + ambAt(z) * 0.9;
        acc += lit * 0.55 * cov * exp(-SIG_W * tp) * (0.4 + 0.6 * h3.z);
      }
    }
  }
  return acc;
}
// ---- the pixel
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(vec2f(f32(i & 1u), f32(i >> 1u)) * 4.0 - 1.0, 0.0, 1.0); }
${surfW}
${o.cityW || CITY_STUB}
// (v123) the surf window's foam: the Barrel Lab's bubbly foam (breaker_wgsl.js foamPat: patches, threads, bubble domes,
// popping as it thins, twinkling glints, every scale faded by the pixel footprint) at the water's material point, which
// the sim's advected field carries (surf_wgsl.js foam: the displacement d, the age, the churn), so the foam moves and
// stretches with the water and nothing scrolls. Thin foam is part-covering, so the water's colour shows through it.
var<private> gFP: FP = FP(0.0, 1.0, vec2f(0.0), 0.0);
fn swFoam(p: vec2f, l: vec2f) -> f32 {
  gFP = FP(0.0, 1.0, vec2f(0.0), 0.0);
  let pk = swPk0(l); let F = pk.z;
  if (F < 0.01) { return 0.0; }
  let d = swPk1(l);
  let dW = SWU[0].zw * d.x + SWU[1].xy * d.y;
  let fp = foamPat(p - dW - ORG, F * 5.0, d.z, d.w, max(gFoot, 0.002), R.camPos.w);   // (v123 check: x5, was x2.5: at x2.5 the swash drew 10-20% cover where the Scripps foam fields read 60-70%) (the walk's foam density runs 0.1-0.8 where the lab's runs 0.3-2.6)
  gFP = fp;
  return fp.a;
}
var<private> gUseNO: bool = false;
const DBGK = false;   // (v112 debug: true colours water hits by kind, red tube wall, green drawn-down face, blue over a lip)
var<private> gNO: vec3f = vec3f(0.0, 1.0, 0.0);
struct LipW { col: vec3f, w: vec3f, tNext: f32 };
// (v112) a barrel's water seen up close: light through the sheet green-cyan by its thickness (more with the sun behind
// it), Fresnel sky, the opposite wall in the reflection inside the tube, streaks along the flow, foam as the lip throws
// and whitewash as it collapses. [own model; tint fitted by eye to refs_local barrels_01 (GoPro in a tube, clear sky)]
// (v112: no shadow trace on the barrel: in the surf nothing but the wave itself shades it, and the sheet's transmission
// stands for that; the pier's shadow on a barrel under it is lost)
fn brlSun(p: vec3f) -> vec3f { return R.sunCol.rgb; }
fn brlLight(sun: vec3f, rd: vec3f, thick: f32) -> vec3f {
  let L = R.sunMap.xyz;
  let E = sun * max(L.y, 0.05) + skyAmb(vec3f(0.0, 1.0, 0.0));
  let Tr = exp(-(SIG_W + vec3f(0.55)) * thick);
  let back = 1.0 + 2.5 * pow(max(dot(rd, L), 0.0), 3.0);
  // sun through the sheet (strong when it is behind it), the sky's light scattered in the sheet; deep water dark teal
  let thin = vec3f(0.06, 0.45, 0.40) * (sun * max(L.y, 0.05) * (Tr * 0.45 * back + (vec3f(1.0) - Tr) * 0.08) + skyAmb(vec3f(0.0, 1.0, 0.0)) * (vec3f(1.0) - Tr) * 0.22);
  let deep = vec3f(0.012, 0.05, 0.055) * E * 1.5;
  return mix(deep, thin, smoothstep(1.4, 0.25, thick));
}
fn brlFlowN(n: vec3f, t: f32) -> vec3f {
  // streaks drawn up the face by the flow: long round the tube, short along the shore; faded before they alias
  let fade = 1.0 - smoothstep(0.004, 0.02, t * R.camFwd.w);
  // (on the drawn-down face and trough the round-the-tube arc length fans out from the tube's axis: use u there)
  // (v118: along the baked surface's own flow, at its speed)
  let s = fbm2(vec2f(gBQ.z * 2.6, gBQ.y * 0.35), 3) - 0.5;   // (v123: fixed on the section, no scrolling)
  let ax = vec3f(SWU[0].z, 0.0, SWU[0].w);
  return normalize(n + ax * s * 0.1 * fade);
}
fn brlFoam(l: vec2f, t: f32) -> f32 {
  // (v118) from the baked signals: white water born at the thrown lip's edge, and the baked foam (the jet's impact, the
  // splash-up, the bore's roller), broken up by noise carried along the surface flow
  let ax = brAux();
  // (v123) the whitewater and the lip's torn edge as the lab's bubbly foam on the section (churning, nothing scrolls)
  let st = fbm2(vec2f(gBQ.z * 1.7, gBQ.y * 0.9), 3);
  let lipF = smoothstep(0.3, 0.9, ax.y) * smoothstep(0.5, 0.85, st + 0.3 * ax.y);
  var wash = 0.0;
  if (ax.x > 0.01) { let fp = foamPat(vec2f(gBQ.z, gBQ.y) + vec2f(3.7, 1.3), 0.6 + 2.0 * ax.x, 1.0, 1.0, max(t * R.camFwd.w, 0.002), R.camPos.w); wash = fp.a * smoothstep(0.0, 0.25, ax.x); }
  return clamp(max(lipF, wash), 0.0, 1.0) * smoothstep(0.3, 0.7, gBP.z);
}
fn shadeTube(p: vec3f, rd: vec3f, t: f32, n0: vec3f) -> vec3f {
  let face = gWKind > 1.5 && gWKind < 2.5;   // (the drawn-down face and trough: no flow streaks, no lip foam)
  let n = select(brlFlowN(n0, t), n0, face);
  let L = R.sunMap.xyz; let V = -rd;
  let F = 0.02 + 0.98 * pow(1.0 - max(dot(n, V), 0.0), 5.0);
  // (v123) the water's thickness behind the surface (the lab's: step in along the normal and place the far surface
  // between the last two samples), so the face glows green where it is thin near the crest and in the lip
  let kS = gWKind; let sS = gWSlot; let bpS = gBP; let bqS = gBQ; let baS = gBA;
  var thk = 2.5 * baS.w;
  { var d0 = 0.0; var f0 = -0.01 * baS.w;
    gPlRough = false;
    for (var i = 0; i < 3; i++) { let d = 0.04 * pow(3.2, f32(i)) * baS.w; let f = wField(p - n0 * d); if (f > 0.0) { thk = d0 + (d - d0) * clamp(-f0 / max(f - f0, 1e-5), 0.0, 1.0); break; } d0 = d; f0 = f; } }
  // and the sun's path through the water to this point (the lab's ls): a lip or crest with the sun behind it glows
  var ls = 0.0;
  if (L.y > -0.02 && dot(rd, L) > 0.0) { var dp = 0.0; var fq = -0.01 * baS.w;   // (only toward the sun: the glow is seen against it)
    for (var i = 1; i <= 3; i++) { let d = 0.1 * f32(i * i) * baS.w; let f = wField(p + L * d);
      if (f < 0.0 && fq < 0.0) { ls += d - dp; } else if ((f < 0.0) != (fq < 0.0)) { let w = clamp(-fq / (f - fq), 0.0, 1.0); ls += select(w, 1.0 - w, f < 0.0) * (d - dp); }
      dp = d; fq = f; }
    if (fq < 0.0) { ls += baS.w; } }
  gPlRough = true;
  gWKind = kS; gWSlot = sS; gBP = bpS; gBQ = bqS; gBA = baS;
  gBP.x = min(gBP.x, min(thk, ls + 0.15 * thk));
  var rr = reflect(rd, n);
  // inside the tube a reflection mostly meets the far wall (its own glow); only rays leaving up or out see the sky
  let sun = brlSun(p);
  let wall = brlLight(sun, rr, 0.6);
  let open = select(smoothstep(-0.1, 0.5, rr.y), 1.0, gWKind > 1.5 && gWKind < 2.5);
  rr.y = abs(rr.y);
  let refl = mix(wall, skyMap(rr, 0.6), open);
  var c = mix(brlLight(sun, rd, gBP.x), refl, F);
  c += R.sunCol.rgb * ggx(n, V, L, 0.08, 0.02) * open;
  let l = swLoc(p.xz);
  // (v123) the sim's foam is a 2D field: on the tube's walls and the steep face it smeared into vertical stripes, so it
  // lies only on the surfaces that face up; the walls carry the section's own whitewater (brlFoam)
  var fo = swFoam(p.xz, l) * smoothstep(0.55, 0.85, n0.y);
  if (!face) { fo = max(fo, brlFoam(l, t)); }
  let wrap = clamp((dot(n, L) + 0.6) / 1.6, 0.0, 1.0);
  let fl = vec3f(0.82, 0.83, 0.82) * gFP.sh * (R.sunCol.rgb * (0.25 + 0.6 * wrap + 0.9 * pow(max(dot(rd, L), 0.0), 3.0)) + skyAmb(vec3f(0.0, 1.0, 0.0)));   // (v123: backlit whitewater glows)
  return mix(c, fl, fo);
}
fn shadeLipW(p: vec3f, rd: vec3f, t: f32) -> LipW {
  let fk = wField(p);   // (the barrel's params at the hit)
  let n0 = wFieldN(p); let n = brlFlowN(select(n0, -n0, dot(n0, rd) > 0.0), t);
  let l = swLoc(p.xz);
  let L = R.sunMap.xyz; let V = -rd;
  let F = 0.02 + 0.98 * pow(1.0 - max(dot(n, V), 0.0), 5.0);
  var rr = reflect(rd, n); rr.y = abs(rr.y);
  let refl = skyMap(rr, 0.6);
  let spec = R.sunCol.rgb * ggx(n, V, L, 0.08, 0.02);
  let thick = gBP.x; let tr = gBP.y;
  let path = thick / max(abs(dot(n, rd)), 0.25);
  let Tl = exp(-(SIG_W + vec3f(1.2)) * path);   // (the lip is aerated: more loss than clear water)
  var col = F * refl + spec + (1.0 - F) * brlLight(brlSun(p), rd, thick);
  var w = (1.0 - F) * Tl;
  // the thrown lip's edge breaks into a curtain of drops: holes in the sheet and bright beads, streaked down the throw
  let cur = smoothstep(0.82, 0.98, tr) * smoothstep(0.03, 0.2, gBP.w);   // (v118: lip at its thinnest, once the baked spray starts)
  let dr = fbm2(vec2f(gBQ.z * 7.0, gBQ.y * 5.0), 3);   // (beads, not drips: near isotropic)
  let hole = cur * smoothstep(0.45, 0.6, dr);
  let fm = brlFoam(l, t);
  let wrap = clamp((dot(n, L) + 0.6) / 1.6, 0.0, 1.0);
  let fcol = vec3f(0.82, 0.83, 0.82) * (R.sunCol.rgb * (wrap * 0.7 + 0.2) + skyAmb(vec3f(0.0, 1.0, 0.0)) * 0.6);
  col = mix(col, fcol, max(fm, cur * (1.0 - hole) * 0.35)); w *= 1.0 - max(fm, cur * 0.35);
  col *= 1.0 - hole; w = mix(w, vec3f(1.0), hole);
  return LipW(col, w, t + thick * 1.2 + 0.01);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let res = R.res.xy;
  let ndc = vec2f((pos.x + R.uw.x) / res.x * 2.0 - 1.0, 1.0 - (pos.y + R.uw.y) / res.y * 2.0);
  let rd = normalize(R.camFwd.xyz + R.camRight.xyz * ndc.x * R.camRight.w * R.camUp.w + R.camUp.xyz * ndc.y * R.camRight.w);
  var ro = R.camPos.xyz;
  // the lens has a size: each pixel's ray starts at its own height on it, so a camera half in the water splits along the
  // waterline (with a dark meniscus) instead of the whole frame flipping at the crossing
  if (R.mode.x < 0.5) {
    ro += R.camUp.xyz * ndc.y * R.uw.z;
    var md = 1.0;
    if (UW != 0) { md = wField(ro); }   // (v109: inside a barrel's tube the eye is in air)
    if (UW == 2 || md < 0.0) {
      let u = underPixel(ro, rd, pos.xy);
      return vec4f(u.rgb * mix(0.45, 1.0, smoothstep(0.0, 0.006, -md)), -u.a);
    }
    gMenisc = mix(0.45, 1.0, smoothstep(0.0, 0.006, md));
  }
  // the clean room: the robot alone on white or black, no ground, no sky, one key light
  if (R.mode.x > 0.5) {
    gFoot = 0.0;
    let hr = robotTrace(ro, rd, 50.0);
    if (hr.x > 0.0) { return vec4f(shadeRobot(ro + rd * hr.x, rd, hr.y, R.mode.x), hr.x); }
    return vec4f(select(vec3f(0.0), vec3f(1.0, 1.0, 1.0) * 6.0, R.mode.x < 1.5), 1e4);
  }
  var tMax = 15000.0;
  let cyh = cityPix(pos.xy);   // (v124) the city pass's hit: colour, distance (-1 none)
  if (cyh.w > 0.0) { tMax = cyh.w + 0.5; }
  gWBot = R.wat.x - 1.15 * (R.wat.z + R.wat2.x) - 0.1;   // (waterTrace's slab bottom)
  let h = trace(ro, rd, 0.05, tMax, 320, true);
  gWBot = -1e9;
  var tOp = tMax; var kind = 0;
  if (h.t > 0.0) { tOp = h.t; kind = 1; }
  let pr = pierTrace(ro, rd, tOp);
  if (pr.x > 0.0) { tOp = pr.x; kind = 2; }
  if (cyh.w > 0.0 && cyh.w < tOp) { tOp = cyh.w; kind = 4; }   // (v124) buildings, trees, far blocks
  let rb = robotTrace(ro, rd, tOp);
  if (rb.x > 0.0) { tOp = rb.x; kind = 3; }
  var wh = waterTrace(ro, rd, tOp);
  // (v109) a barrel's lip: shade the thin sheet, then march on behind it (the diorama's deferred lip)
  var lipC = vec3f(0.0); var lipW = vec3f(1.0); var lipT = -1.0;
  if (wh.ok && gWKind > 2.5) {
    let lo = shadeLipW(ro + rd * wh.t, rd, wh.t);
    lipC = lo.col; lipW = lo.w; lipT = wh.t;
    gNoShell = true;
    let w2 = waterTrace(ro + rd * lo.tNext, rd, max(tOp - lo.tNext, 0.0));
    wh = WHit(w2.t + lo.tNext, w2.ok);
  }
  var c = vec3f(0.0); var dOut = tOp;
  gFoot = tOp * R.camFwd.w;
  // (v113) the pixel's one shadow ray
  if (wh.ok) { if (gWKind < 0.5) { gFoot = wh.t * R.camFwd.w; shadowOnce(ro + rd * wh.t, vec3f(0.0, 1.0, 0.0), wh.t > 300.0, false); gFoot = tOp * R.camFwd.w; } }
  else if (kind == 1) { let pg = ro + rd * tOp; gN0 = normalAt(pg.xz, h.lod, tOp); shadowOnce(pg, gN0, tOp > 400.0, true); }
  else if (kind == 2) { let pp = ro + rd * tOp; gPN = pierNormal(pp); shadowOnce(pp, gPN, tOp > 400.0, false); }
  else if (kind == 3) { let pq = ro + rd * tOp; shadowOnce(pq, robotNormal(pq), false, false); }
  if (wh.ok) {
    gFoot = wh.t * R.camFwd.w;
    let pwh = ro + rd * wh.t;
    if (gWKind > 0.5) {
      // the tube's wall: the field's normal; light comes through the lip and the face, green (sun behind: brighter)
      // (v112) the tube's wall and the face the barrel draws down: the field's normal, the barrel's own shading
      gNO = wFieldN(pwh); gNO = select(gNO, -gNO, dot(gNO, rd) > 0.0);
      c = shadeTube(pwh, rd, wh.t, gNO);
      // spit: spray blown along the tube and off the lip, thicker as the tube closes [estimate]
      // (v118: the baked spray rate: spit from the jet's impact and the collapsing tube)
      let mist = (1.0 - exp(-0.35 * min(wh.t, 4.0) * gBP.w)) * gBP.z * (0.6 + 0.8 * fbm2(vec2f(gBQ.z * 0.8 - R.camPos.w * 1.2, pwh.y * 1.5), 2));
      c = mix(c, (R.sunCol.rgb * 0.45 + skyAmb(vec3f(0.0, 1.0, 0.0))) * 0.8, clamp(mist, 0.0, 0.35));
    } else {
      c = shadeWater(pwh, rd, wh.t);
    }
    dOut = -wh.t;
  } else if (kind == 1) {
    c = shadeGround(ro + rd * tOp, rd, tOp, h.lod);
  } else if (kind == 2) {
    c = shadePier(ro + rd * tOp, rd, pr.y, tOp);
  } else if (kind == 3) {
    c = shadeRobot(ro + rd * tOp, rd, rb.y, 0.0);
  } else if (kind == 4) {
    c = cyh.rgb;
  } else {
    return vec4f(0.0, 0.0, 0.0, 60000.0);
  }
  if (lipT > 0.0) { c = lipC + lipW * c; dOut = -lipT; }
  if (wh.ok && DBGK) { c = select(select(vec3f(0.3), vec3f(1.0,0.1,0.1), gWKind > 0.5 && gWKind < 1.5), vec3f(0.1,1.0,0.1), gWKind > 1.5) * (0.3 + 0.7 * fract(gBQ.w)) + select(vec3f(0.0), vec3f(0.0,0.0,0.6), gBQ.w < 0.0); if (lipT > 0.0) { c += vec3f(0.0, 0.0, 1.0); } }
  ${o.dbgw ? 'c = select(select(vec3f(0.0), vec3f(1.0, 0.0, 0.0), kind == 1), vec3f(0.0, 0.0, 1.0), wh.ok) * 2.0 + vec3f(0.0, 1.0, 0.0) * f32(kind == 2); return vec4f(c, dOut);' : ''}   // (v123 test: ?dbgw=1 colours what the march hit: blue water, red ground)
  c = airHaze(c, abs(dOut), rd) * gMenisc;
  return vec4f(max(c, vec3f(0.0)), dOut);   // (alpha: distance; negative on water, for the TAA's rejection)
}
`;
}

// The sky for pixels the scene missed, then exposure and AgX: the last pass, at the canvas size.
import { WU_STRUCT, wxCompositeLib } from './weather_wgsl.js';
import { SU_STRUCT, stormCompositeLib } from './storm_wgsl.js';
export function compositeWGSL({ hashLib, toneLib, atmLib, skyBody }) {
  const fogStub = /* wgsl */`
fn fogFront(xz: vec2f) -> f32 { return 0.0; }
fn fogSky(rd: vec3f, c: vec3f) -> vec3f { return c; }
`;
  return hashLib + RU_STRUCT + WU_STRUCT + SU_STRUCT + toneLib + atmLib + skyBody(fogStub) + wxCompositeLib + stormCompositeLib + /* wgsl */`
@group(0) @binding(7) var sceneT: texture_2d<f32>;
// (v122) the bloom levels (post_wgsl.js bloomWGSL) and the post settings: pu0 = (bloom share, sun glare share, glare
// core angle rad, 0)
@group(0) @binding(8) var bloomT: texture_2d<f32>;
struct PU { pu0: vec4f, pu1: vec4f };
@group(0) @binding(9) var<uniform> P: PU;
// skyFull from shaders.js without the painted land silhouette: the walk has the real hills
fn skyWalk(rd: vec3f) -> vec3f {
  if (rd.y < 0.0) { return openSea(rd, false); }
  var c = skyS(rd) + nightSky(rd);
  let bg = cloudLayers(c, rd, 22);
  c = bg.rgb; let tr = bg.a;
  c += (sunDiscAt(rd) + moonDisc(rd)) * tr;
  c += stars(rd, 1.0) * tr;
  c += milky(rd) * tr;
  c += sunRGB(R0 + 0.005, rd.y) * A.sunL.w * hgP(dot(rd, A.sunL.xyz), 0.975) * 0.018 * tr;
  return c;
}
fn hashN(p: vec2f, s: f32) -> f32 { return fract(sin(dot(p, vec2f(12.9898, 78.233)) + s * 17.17) * 43758.5453); }
struct VO { @builtin(position) pos: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  var o: VO; o.pos = vec4f(vec2f(f32(i & 1u), f32(i >> 1u)) * 4.0 - 1.0, 0.0, 1.0); return o;
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let full = vec2f(textureDimensions(sceneT));
  let canv = R.res.xy;   // (the canvas size here; the scene may be smaller)
  let uv = i.pos.xy / canv;
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let rdm = normalize(R.camFwd.xyz + R.camRight.xyz * ndc.x * R.camRight.w * R.camUp.w + R.camUp.xyz * ndc.y * R.camRight.w);
  // bilinear upscale of the scene (four taps); taps that missed the scene take the sky, so the skyline is filtered too
  let sp = uv * full - 0.5; let si = vec2i(floor(sp)); let sf = sp - floor(sp);
  let mx = vec2i(full) - 1;
  var acc = vec3f(0.0); var wSky = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let s = textureLoad(sceneT, clamp(si + o, vec2i(0), mx), 0);
    let w = select(1.0 - sf.x, sf.x, o.x == 1) * select(1.0 - sf.y, sf.y, o.y == 1);
    // (v122) sky pixels may hold a blurred foreground from the depth of field, premultiplied, its coverage in alpha
    if (s.a > 5e4) { let cv = clamp((s.a - 6e4) / 1000.0, 0.0, 1.0); wSky += w * (1.0 - cv); acc += s.rgb * w; } else { acc += s.rgb * w; }
  }
  var c = acc;
  // (v126) the weather needs the pixel's distance and, for splashes, its world point and a normal from the screen derivatives
  let s0 = textureLoad(sceneT, clamp(vec2i(floor(sp + 0.5)), vec2i(0), mx), 0);
  let dW = abs(s0.a);
  let Pw = R.camPos.xyz + rdm * min(dW, 5e4);
  let nW0 = cross(dpdy(Pw), dpdx(Pw));
  if (wSky > 1e-4) {
    gPix = 2.0 * R.camRight.w / canv.y;
    gJit = fract(52.9829189 * fract(dot(i.pos.xy + vec2f(R.res.w * 0.37, R.res.w * 0.71), vec2f(0.06711056, 0.00583715))));
    var cs = skyWalk(vec3f(-rdm.z, rdm.y, rdm.x));
    if (R.fog.w > 0.5) { cs = skyS(vec3f(-rdm.z, rdm.y, rdm.x)); }
    cs *= SKY_K;
    if (R.fog.w > 1.5) { cs = vec3f(1.0, 0.0, 0.0); }
    c += cs * wSky;
  }
  // (v110, playbook) a little lateral chromatic aberration (red out, blue in, about 0.6 px at the corners) from the scene
  // taps, natural vignetting (cos^4 off axis, 40%), and sensor noise before the tone curve (shot noise about 1.5% at
  // middle grey plus a small read noise, mostly in luminance)
  if (wSky < 0.5) {
    let dca = (uv - 0.5) * 0.0013 * full;
    let pr = clamp(vec2i(floor(sp + dca + 0.5)), vec2i(0), mx); let pb = clamp(vec2i(floor(sp - dca + 0.5)), vec2i(0), mx);
    let sr = textureLoad(sceneT, pr, 0); let sb = textureLoad(sceneT, pb, 0);
    if (sr.a < 5e4) { c.r = mix(c.r, sr.r, 0.5); }
    if (sb.a < 5e4) { c.b = mix(c.b, sb.b, 0.5); }
  }
  // (v127) the thunderstorm cell (storm_wgsl.js, its own low-res pass) over what lies beyond it, then the lightning
  // channel and its mirror in the sea (water pixels carry a negative distance), stretched by the waves
  var lbolt = 0.0;   // (added after the weather's veil, attenuated by the visibility itself)
  if (R.mode.x < 0.5) {
    let dS = select(dW, 6e4, wSky > 0.5);
    c = stormApply(c, R.camPos.xyz, rdm, dS, uv);
    if (cbC.col.w > 0.0 || cbC.inf.x > 0.0) {
      let pixA = 2.0 * R.camRight.w / canv.y;
      var lb = boltLine(i.pos.xy, dS, pixA, false, 1.0);
      if (s0.a < 0.0 && cbC.inf.x > 0.0) {
        let fr = 0.02 + 0.98 * pow(1.0 - clamp(-rdm.y, 0.0, 1.0), 5.0);
        let st = 6.0 + 30.0 * R.wat2.w;
        lb += boltLine(i.pos.xy, dS, pixA, true, st) * fr / sqrt(st);
      }
      lbolt = lb;
    }
    // the deck overhead lit by the flash, seen directly and in the sea
    if (R.lt[0].w > 0.0) {
      if (wSky > 0.5) { c += deckGlow(R.camPos.xyz, rdm); }
      if (s0.a < 0.0) { let fr = 0.02 + 0.98 * pow(1.0 - clamp(-rdm.y, 0.0, 1.0), 5.0); c += deckGlow(Pw, vec3f(rdm.x, -rdm.y, rdm.z)) * fr; }
    }
  }
  // (v126) the weather over scene and sky (weather_wgsl.js): deck volume, fog, rain, splashes, lightning
  if ((X.deck.x > 0.0 || X.fog.x > 0.0 || X.rain.x > 0.0 || X.wind.z > 0.0) && R.mode.x < 0.5) {   // (not in the clean room)
    var nW = normalize(nW0 + vec3f(0.0, 1e-6, 0.0)); if (dot(nW, rdm) > 0.0) { nW = -nW; }
    let jW = fract(52.9829189 * fract(dot(i.pos.xy + vec2f(R.res.w * 0.61, R.res.w * 0.13), vec2f(0.06711056, 0.00583715))));
    wxWater = s0.a < 0.0 && wSky < 0.5;
    c = wxApply(c, rdm, select(dW, 6e4, wSky > 0.5), wSky > 0.5, Pw, nW, jW);
  }
  c += lbolt * cbC.col.rgb;
  // (v120) the diorama's post (shaders.js present): its cos^4 vignette of a ~28 mm-equivalent lens, 1/(1 + 0.36 r2)^2 on
  // the frame's own radius, and AgX's saturation following the light, 1.22 by day rising to 1.42 at a low sun
  // (main.js pu[11]; the fog term is zero, the walk has no fog bank)
  // (v122) bloom: the image's own highlights through the lens's glare, six half-size levels added with weights that fall
  // slowly (a long tail, as a real lens's spread function has, not one Gaussian); a few per cent of the energy [estimate]
  if (P.pu0.x > 0.0) {
    var bw = array<f32, 6>(0.30, 0.24, 0.18, 0.13, 0.09, 0.06);
    var bl = vec3f(0.0);
    for (var k = 0; k < 6; k++) { bl += textureSampleLevel(bloomT, ls, uv, f32(k)).rgb * bw[k]; }
    c += (bl - acc) * P.pu0.x;   // (the scene's own share moves into the spread; the sky is not in the chain and keeps all of its)
  }
  // (v122) the sun's (or moon's) own glare: the sky pixels carry no colour into the bloom chain, so the disc's glare is
  // analytic, a spread function p(th) = (1 + th^2 / th0^2)^-1.5 / (2 pi th0^2) holding P.pu0.y of the disc's light,
  // seen through the scene where the disc is (its visibility from the scene's sky pixels round it) [estimate]
  if (P.pu0.y > 0.0 && R.sunMap.y > -0.02) {
    let Ls = R.sunMap.xyz; let zf = dot(Ls, R.camFwd.xyz);
    if (zf > 0.05) {
      let sn = vec2f(dot(Ls, R.camRight.xyz) / (zf * R.camRight.w * R.camUp.w), dot(Ls, R.camUp.xyz) / (zf * R.camRight.w));
      if (abs(sn.x) < 1.1 && abs(sn.y) < 1.1) {
        let suv = vec2f(sn.x * 0.5 + 0.5, 0.5 - sn.y * 0.5);
        let rpx = 0.0047 / (2.0 * R.camRight.w) * full.y;
        var vis = 0.0;
        for (var k = 0; k < 9; k++) {
          let o = select(vec2f(cos(f32(k) * 0.785398), sin(f32(k) * 0.785398)) * rpx * 0.7, vec2f(0.0), k == 8);
          let q = clamp(vec2i(suv * full + o), vec2i(0), mx);
          let s = textureLoad(sceneT, q, 0);
          let inside = all(suv * full + o >= vec2f(0.0)) && all(suv * full + o < full);
          vis += select(0.0, select(0.0, 1.0 - clamp((s.a - 6e4) / 1000.0, 0.0, 1.0), s.a > 5e4), inside);
        }
        vis /= 9.0;
        let th = acos(clamp(dot(rdm, Ls), -1.0, 1.0)); let t0 = P.pu0.z;
        let psf = pow(1.0 + th * th / (t0 * t0), -1.5) / (6.2831853 * t0 * t0);
        c += R.sunCol.rgb * P.pu0.y * psf * vis * (1.0 - R.uw.w) * smoothstep(-0.02, 0.01, Ls.y);
      }
    }
  }
  let dd = (uv - 0.5) * vec2f(canv.x / canv.y, 1.0);
  let vg = 1.0 / (1.0 + 0.36 * dot(dd, dd));
  c *= vg * vg;
  let elS = R.sunTrue.w * 57.29578;
  gSat = 1.22 + 0.2 * smoothstep(0.35, 0.02, max(R.sunTrue.y, 0.0)) * (1.0 - 0.6 * smoothstep(4.0, 14.0, -elS));
  var e = c * R.res.z * mix(vec3f(1.0), vec3f(1.15, 1.0, 0.95), R.uw.w);   // (shaders.js camWB: the camera's white balance under water)
  let lumE = max(dot(e * EXPO_K * 0.63, vec3f(0.2126, 0.7152, 0.0722)), 0.0);
  let g1 = hashN(i.pos.xy + 11.0, R.res.w * 0.13) + hashN(i.pos.xy + 23.0, R.res.w * 0.17) - 1.0;
  let g3 = vec3f(hashN(i.pos.xy + 31.0, R.res.w * 0.19), hashN(i.pos.xy + 37.0, R.res.w * 0.23), hashN(i.pos.xy + 41.0, R.res.w * 0.29)) - 0.5;
  let sig = sqrt(lumE * 4e-5 + 2e-7) / max(EXPO_K * 0.63, 1e-4);
  e = max(e + sig * (g1 * 1.2 + g3 * 0.5), vec3f(0.0));
  var m = tonemapPhoto(e);
  let n = hashN(i.pos.xy, R.res.w * 0.1) + hashN(i.pos.xy + 5.0, R.res.w * 0.1 + 1.0) - 1.0;
  return vec4f(m + n / 255.0, 1.0);
}
`;
}

// TAA (new for v107): the scene is rendered with a sub-pixel jitter (Halton 2,3, 8 frames); each pixel's marched distance
// (alpha) gives its world point, which the previous camera projects into the history. The history is clipped to the
// current 3x3 neighbourhood (variance clip in YCoCg on a tonemapped scale), rejected when its stored distance does not
// match the reprojected one (disocclusion, the robot), and weighted down on water (alpha < 0 from the scene: moving
// waves have no motion vectors here, so the clip there is tighter and the current frame counts more). Output 0: the
// history (unsharpened); output 1: the same with a mild unsharp mask, for the composite.
export const taaWGSL = /* wgsl */`
struct TU { pos: vec4f, right: vec4f, up: vec4f, fwd: vec4f, ppos: vec4f, pright: vec4f, pup: vec4f, pfwd: vec4f, res: vec4f, jit: vec4f };
@group(0) @binding(0) var<uniform> T: TU;
@group(0) @binding(1) var curT: texture_2d<f32>;
@group(0) @binding(2) var histT: texture_2d<f32>;
@group(0) @binding(3) var lin: sampler;
struct FO { @location(0) hist: vec4f, @location(1) outc: vec4f };
fn tm(c: vec3f) -> vec3f { let e = c * T.jit.z; return e / (1.0 + max(max(e.r, e.g), e.b)); }
fn itm(c: vec3f) -> vec3f { return c / max(1.0 - max(max(c.r, c.g), c.b), 1e-3) / T.jit.z; }
fn toY(c: vec3f) -> vec3f { return vec3f(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b); }
fn fromY(y: vec3f) -> vec3f { return vec3f(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z); }
struct VO { @builtin(position) pos: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO { var o: VO; o.pos = vec4f(vec2f(f32(i & 1u), f32(i >> 1u)) * 4.0 - 1.0, 0.0, 1.0); return o; }
// (PB-0188) 5-tap Catmull-Rom history sample: sharper than bilinear, and it does not drift with the reprojection's
// sub-pixel offset. Alpha (the stored distance) comes from the centre bilinear tap.
fn histCR(uv: vec2f, res: vec2f) -> vec4f {
  let sp = uv * res - 0.5; let t1 = floor(sp) + 0.5; let f = sp - floor(sp);
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f)); let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f)); let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2; let t12 = (t1 + w2 / w12) / res; let t0 = (t1 - 1.0) / res; let t3 = (t1 + 2.0) / res;
  let c = textureSampleLevel(histT, lin, t12, 0.0);
  var r = textureSampleLevel(histT, lin, vec2f(t12.x, t0.y), 0.0).rgb * (w12.x * w0.y)
        + textureSampleLevel(histT, lin, vec2f(t0.x, t12.y), 0.0).rgb * (w0.x * w12.y)
        + c.rgb * (w12.x * w12.y)
        + textureSampleLevel(histT, lin, vec2f(t3.x, t12.y), 0.0).rgb * (w3.x * w12.y)
        + textureSampleLevel(histT, lin, vec2f(t12.x, t3.y), 0.0).rgb * (w12.x * w3.y);
  let ws = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return vec4f(max(r / ws, vec3f(0.0)), c.a);
}
// (5 Nov, PB-0188b, user: "there is still a very clear and distinct jitter") the coverage-aware resolve. A jitter heat
// map showed the shake on every silhouette against the sky (deck, rails, piles, lamps, trees): the sky is drawn after
// TAA, and a sky sample passed straight through, so each edge pixel flipped between object and sky with the Halton
// jitter and nothing averaged it. Here every pixel keeps a premultiplied colour and a coverage (the history's alpha:
// a distance < 5e4 means full cover; 6e4 + cover * 1000 is partial, the encoding the DOF pass and the composite already
// use). The current frame's colour and coverage are rebuilt at the pixel centre from the 3x3 (Gaussian at o + jitter),
// and both are blended with the reprojected history.
fn covOf(a: f32) -> f32 { return select(1.0, clamp((a - 6e4) / 1000.0, 0.0, 1.0), abs(a) > 5e4); }
var<private> gHd: f32 = 1e9;
fn histBil(pp: vec2f) -> vec4f {
  let sp = pp - 0.5; let i0 = vec2i(floor(sp)); let f = sp - floor(sp); let mx = vec2i(T.res.xy) - 1;
  var c = vec3f(0.0); var cv = 0.0; gHd = 1e9;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let s = textureLoad(histT, clamp(i0 + o, vec2i(0), mx), 0);
    let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
    c += s.rgb * w; cv += covOf(s.a) * w;
    if (s.a < 5e4) { gHd = min(gHd, s.a); }
  }
  return vec4f(c, cv);
}
fn taaCov(i: VO) -> FO {
  let res = T.res.xy; let p = vec2i(i.pos.xy); let mx = vec2i(res) - 1;
  let cur = textureLoad(curT, p, 0);
  var o: FO;
  let d0 = abs(cur.a);
  let water = cur.a < 0.0 && d0 < 5e4;
  var m1 = vec3f(0.0); var m2 = vec3f(0.0); var n = 0.0; var cross = vec3f(0.0); var nc = 0.0;
  var yf = vec3f(0.0); var wf = 0.0; var wAll = 0.0; var wCov = 0.0; var dn = 0.0;
  for (var k = 0; k < 9; k++) {
    let o2 = vec2i(k % 3 - 1, k / 3 - 1);
    let s = textureLoad(curT, clamp(p + o2, vec2i(0), mx), 0);
    let dj = vec2f(o2) + T.jit.xy; let wk = exp(-2.29 * dot(dj, dj));
    wAll += wk; wCov += wk * covOf(s.a);
    if (abs(s.a) > 5e4) { continue; }
    let y = toY(tm(s.rgb)); m1 += y; m2 += y * y; n += 1.0; dn += abs(s.a);
    yf += y * wk; wf += wk;
    if (abs(o2.x) + abs(o2.y) == 1) { cross += y; nc += 1.0; }
  }
  // pure sky round this pixel: nothing to resolve (the composite draws the sky)
  if (n < 0.5 && d0 > 5e4 && covOf(cur.a) <= 0.0) { o.hist = vec4f(0.0, 0.0, 0.0, 6e4); o.outc = o.hist; return o; }
  let covC = wCov / max(wAll, 1e-4);
  let d = select(d0, dn / max(n, 1.0), d0 > 5e4);
  var mu = vec3f(0.0); var sig = vec3f(0.0); var yc = vec3f(0.0);
  if (n > 0.5) { mu = m1 / n; sig = sqrt(max(m2 / n - mu * mu, vec3f(0.0))); yc = yf / max(wf, 1e-4); }
  else { yc = toY(tm(cur.rgb / max(covOf(cur.a), 1e-3))); mu = yc; }
  let ndc = vec2f(i.pos.x / res.x * 2.0 - 1.0, 1.0 - i.pos.y / res.y * 2.0);
  let rd = normalize(T.fwd.xyz + T.right.xyz * ndc.x * T.right.w * T.up.w + T.up.xyz * ndc.y * T.right.w);
  let wp = T.pos.xyz + rd * d;
  let v = wp - T.ppos.xyz; let z = dot(v, T.pfwd.xyz);
  var a = select(0.1, 0.3, water);
  var yo = yc; var cov = covC;
  if (z > 0.01) {
    let pn = vec2f(dot(v, T.pright.xyz) / (z * T.right.w * T.up.w), dot(v, T.pup.xyz) / (z * T.right.w));
    let pp = vec2f((pn.x + 1.0) * 0.5 * res.x, (1.0 - pn.y) * 0.5 * res.y);
    let uv = pp / res;
    if (uv.x > 0.0 && uv.y > 0.0 && uv.x < 1.0 && uv.y < 1.0) {
      let hb = histBil(pp);
      let hc = hb.w;
      let dExp = length(wp - T.ppos.xyz);
      // an edge pixel's history counts if it held some cover; a full one must also be the same surface
      let vel = length(pp - i.pos.xy);
      // (5 Nov, user: "still showing up on the distant pier poles") a pile thinner than a pixel is hit by one jittered
      // ray and missed by the next (the sea behind it), so the distance test threw the history away on alternate frames.
      // When the history barely moved (under ~0.75 px) it is kept, and the colour clip guards against stale colour; the
      // distance test still rejects real disocclusions while the camera moves.
      let ok = hc > 0.02 && (hc < 0.999 || abs(gHd - dExp) < 0.04 * dExp + 0.08 || vel < 0.75);
      a = clamp(a + vel * 0.01, a, 0.25);
      if (ok) {
        var hrgb = hb.rgb / max(hc, 1e-3);
        if (hc >= 0.999) { hrgb = histCR(uv, res).rgb; }
        let g = select(1.0, 0.75, water);
        let lo = max(mu - sig * g, vec3f(-1e3)); let hi = mu + sig * g;
        var yh = toY(tm(hrgb));
        let dlt = yh - mu; let ext = max(hi - mu, vec3f(1e-4));
        let r = max(max(abs(dlt.x) / ext.x, abs(dlt.y) / ext.y), abs(dlt.z) / ext.z);
        if (r > 1.0 && n > 0.5) { yh = mu + dlt / r; }
        yo = mix(yh, yc, a);
      }
      // coverage: the history's (including 0, an edge that was sky) blended with this frame's at a slower rate
      cov = mix(hc, covC, max(a, 0.15));
    }
  }
  let ch = itm(clamp(fromY(yo), vec3f(0.0), vec3f(0.999)));
  var ys = yo;
  if (nc > 0.0) { ys = yo + T.res.w * (yo - cross / nc); ys.x = max(ys.x, 0.0); }
  let co = itm(clamp(fromY(ys), vec3f(0.0), vec3f(0.999)));
  if (cov >= 0.995 && d0 < 5e4) {
    o.hist = vec4f(ch, d); o.outc = vec4f(co, d);
  } else {
    let cq = clamp(cov, 0.0, 1.0);
    o.hist = vec4f(ch * cq, 6e4 + cq * 1000.0); o.outc = vec4f(co * cq, 6e4 + cq * 1000.0);
  }
  return o;
}
@fragment fn fs(i: VO) -> FO {
  let res = T.res.xy; let p = vec2i(i.pos.xy); let mx = vec2i(res) - 1;
  let cur = textureLoad(curT, p, 0);
  var o: FO;
  if (T.jit.w > 0.5 && T.res.z < 0.5) { return taaCov(i); }
  let d = abs(cur.a);
  if (d > 5e4 || T.res.z > 0.5) { o.hist = vec4f(cur.rgb, d); o.outc = o.hist; return o; }
  let water = cur.a < 0.0;
  // the neighbourhood (scene pixels only), on the tonemapped scale
  var m1 = vec3f(0.0); var m2 = vec3f(0.0); var n = 0.0; var cross = vec3f(0.0); var nc = 0.0;
  var yf = vec3f(0.0); var wf = 0.0;   // (PB-0188) the current frame rebuilt at the pixel centre
  for (var k = 0; k < 9; k++) {
    let o2 = vec2i(k % 3 - 1, k / 3 - 1);
    let s = textureLoad(curT, clamp(p + o2, vec2i(0), mx), 0);
    if (abs(s.a) > 5e4) { continue; }
    let y = toY(tm(s.rgb)); m1 += y; m2 += y * y; n += 1.0;
    let dj = vec2f(o2) + T.jit.xy; let wk = exp(-2.29 * dot(dj, dj)); yf += y * wk; wf += wk;
    if (abs(o2.x) + abs(o2.y) == 1) { cross += y; nc += 1.0; }
  }
  let mu = m1 / n; let sig = sqrt(max(m2 / n - mu * mu, vec3f(0.0)));
  let yc = select(toY(tm(cur.rgb)), yf / max(wf, 1e-4), T.jit.w > 0.5 && wf > 0.0);   // (PB-0188) unjittered when on
  // reproject the sample's world point (the jittered ray it was marched along) into the previous frame
  let jr = T.jit.xy * (1.0 - step(0.5, T.jit.w));   // (PB-0188) reproject the pixel centre when the fix is on
  let ndc = vec2f((i.pos.x + jr.x) / res.x * 2.0 - 1.0, 1.0 - (i.pos.y + jr.y) / res.y * 2.0);
  let rd = normalize(T.fwd.xyz + T.right.xyz * ndc.x * T.right.w * T.up.w + T.up.xyz * ndc.y * T.right.w);
  let wp = T.pos.xyz + rd * d;
  let v = wp - T.ppos.xyz; let z = dot(v, T.pfwd.xyz);
  var a = select(0.1, 0.3, water);
  var yo = yc;
  if (z > 0.01) {
    let pn = vec2f(dot(v, T.pright.xyz) / (z * T.right.w * T.up.w), dot(v, T.pup.xyz) / (z * T.right.w));
    let pp = vec2f((pn.x + 1.0) * 0.5 * res.x, (1.0 - pn.y) * 0.5 * res.y);   // (the history holds pixel centres)
    let uv = pp / res;
    if (uv.x > 0.0 && uv.y > 0.0 && uv.x < 1.0 && uv.y < 1.0) {
      let h = select(textureSampleLevel(histT, lin, uv, 0.0), histCR(uv, res), T.jit.w > 0.5);
      let dExp = length(wp - T.ppos.xyz);
      let ok = abs(h.a - dExp) < 0.04 * dExp + 0.08 && h.a < 5e4;
      if (ok) {
        let g = select(1.0, 0.75, water);
        let lo = max(mu - sig * g, vec3f(-1e3)); let hi = mu + sig * g;
        var yh = toY(tm(h.rgb));
        // clip toward the mean (not a per-channel clamp), so hues do not shift
        let dlt = yh - mu; let ext = max(hi - mu, vec3f(1e-4));
        let r = max(max(abs(dlt.x) / ext.x, abs(dlt.y) / ext.y), abs(dlt.z) / ext.z);
        if (r > 1.0) { yh = mu + dlt / r; }
        let vel = length(pp - i.pos.xy);
        a = select(clamp(a + vel * 0.02, a, 0.5), clamp(a + vel * 0.01, a, 0.25), T.jit.w > 0.5);
        yo = mix(yh, yc, a);
      }
    }
  }
  let ch = itm(clamp(fromY(yo), vec3f(0.0), vec3f(0.999)));
  o.hist = vec4f(ch, d);
  // mild sharpen: unsharp mask against the current cross mean
  var ys = yo;
  if (nc > 0.0) { ys = yo + T.res.w * (yo - cross / nc); ys.x = max(ys.x, 0.0); }
  o.outc = vec4f(itm(clamp(fromY(ys), vec3f(0.0), vec3f(0.999))), d);
  return o;
}
`;
// (v116) the sun shadow height map's build: appended to the scene code (it reuses the clipmap and M1 sampling) and
// compiled as its own compute pipeline. One dispatch writes rows SB[0].w .. +64 of one cascade's back layer.
export const SM_BUILD_WGSL = /* wgsl */`
@group(0) @binding(16) var smW: texture_storage_2d<rgba32float, write>;
@group(0) @binding(17) var<uniform> SB: array<vec4f, 3>;   // origin xz, texel, first row; L xyz, top of the ground; first d, last d, N, -
@compute @workgroup_size(8, 8) fn smMain(@builtin(global_invocation_id) g: vec3u) {
  let N = i32(SB[2].z);
  let ij = vec2i(i32(g.x), i32(g.y) + i32(SB[0].w));
  if (ij.x >= N || ij.y >= N) { return; }
  let L = SB[1].xyz; let hor = length(L.xz);
  if (L.y <= -0.02 || hor < 1e-4) { textureStore(smW, ij, vec4f(-1e4, 1e4, 1e4, -1e4)); return; }
  let dir = L.xz / hor; let tanE = L.y / hor; let invCos = 1.0 / hor;
  let tx = SB[0].z; let r0 = CL.win[0].z;
  let p0 = SB[0].xy + (vec2f(ij) + 0.5) * tx;
  let h0 = max(hCoarse(p0, lodLd(p0, max(log2(max(tx / r0, 1.0)), 0.0))), cityTopH(p0));
  var Hs = -1e4; var tO = 1e4; var d = SB[2].x;
  // (v130) the crown layer: of the crowns met along the ray, the band [lo, hi] nearest the ground here (the points lit
  // are the ground, walls and low things; a union of bands from two trees would fill the gap between them)
  var cb = vec2f(1e4, -1e4); var cbD = 1e4;
  let cTop = SB[1].w + 40.0;
  for (var s = 0; s < 700; s++) {
    if (d > SB[2].y) { break; }
    if (SB[1].w - d * tanE < max(Hs, h0 - 40.0)) { break; }
    let q = p0 + dir * d;
    if (!inMap(q)) { break; }
    let st = max(tx * 0.75, d * 0.012);
    let tc = cityTopC(q, tx);
    let h = max(hCoarse(q, lodLd(q, max(log2(max(st / r0, 1.0)), 0.0))), tc.x);   // (v124) roofs and crowns cast
    let hs = h - d * tanE;
    if (hs > Hs) { Hs = hs; tO = d * invCos; }
    if (tc.z > tc.y) {
      let bl = tc.y - d * tanE; let bh = tc.z - d * tanE;
      let gap = max(max(bl - h0, h0 - bh), 0.0);
      if (gap < cbD) { cbD = gap; cb = vec2f(bl, bh); }
    }
    d += st;
  }
  textureStore(smW, ij, vec4f(Hs, tO, cb));
}
`;
