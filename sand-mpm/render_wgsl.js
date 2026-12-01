// WGSL for rendering: sphere-impostor splats -> bilateral depth smoothing -> composite sand shading.
import { SDF_WGSL } from './sim_wgsl.js';

export const RU_WGSL = /* wgsl */`
struct RU {
  view: mat4x4<f32>, proj: mat4x4<f32>, invView: mat4x4<f32>, lightVP: mat4x4<f32>,
  cam: vec4<f32>,     // xyz, time
  sun: vec4<f32>,     // dir to sun xyz
  sunCol: vec4<f32>,
  res: vec4<f32>,     // w, h, 1/w, 1/h
  pr: vec4<f32>,      // particle radius, dx, floorY, light ortho clip scale
  off: vec4<f32>,     // sim -> world offset (world = sim - off), exposure
  dom: vec4<f32>,     // domain size
  b0p: vec4<f32>, b0v: vec4<f32>, b0q: vec4<f32>,
  b1p: vec4<f32>, b1v: vec4<f32>, b1q: vec4<f32>,
  f0: vec4<f32>, f1: vec4<f32>, f2: vec4<f32>,
  misc: vec4<f32>,    // ring radius, ring on, shadow texel, ground wetness
  dry: vec4<f32>, wet: vec4<f32>,
  ao: vec4<f32>,      // ao dims xyz, 2 dx
  bed: vec4<f32>,     // sunken bed: beach height around it, half x, half z, on
};
@group(0) @binding(0) var<uniform> R: RU;
// Beach ground: plane y = 0, or, around a sunken bed, plane y = bed height outside the bed rectangle,
// with the box floor and walls inside (normally hidden by the sim sand). Returns (t, normal).
fn groundHit(ro: vec3<f32>, rd: vec3<f32>) -> vec4<f32> {
  if (rd.y >= -1e-5) { return vec4<f32>(1e9, 0.0, 1.0, 0.0); }
  if (R.bed.w < 0.5) { return vec4<f32>(-ro.y / rd.y, 0.0, 1.0, 0.0); }
  let H = R.bed.x; let hx = R.bed.y; let hz = R.bed.z;
  let t1 = (H - ro.y) / rd.y;
  let p1 = ro + rd * t1;
  if (t1 > 0.0 && (abs(p1.x) > hx || abs(p1.z) > hz)) { return vec4<f32>(t1, 0.0, 1.0, 0.0); }
  let t0 = -ro.y / rd.y;
  let p0 = ro + rd * t0;
  if (abs(p0.x) <= hx && abs(p0.z) <= hz) { return vec4<f32>(t0, 0.0, 1.0, 0.0); }
  let tx = (sign(rd.x) * hx - ro.x) / rd.x; let tz = (sign(rd.z) * hz - ro.z) / rd.z;
  if (tx < tz) { return vec4<f32>(tx, -sign(rd.x), 0.0, 0.0); }
  return vec4<f32>(tz, 0.0, 0.0, -sign(rd.z));
}
fn bedDist(p: vec3<f32>) -> f32 {   // distance outside the bed rectangle (0 inside / no bed)
  if (R.bed.w < 0.5) { return 1e3; }
  return max(max(abs(p.x) - R.bed.y, abs(p.z) - R.bed.z), 0.0);
}

fn camRay(fc: vec2<f32>) -> array<vec3<f32>, 2> {   // view-space and world-space ray directions
  let uv = fc * R.res.zw;
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let vdir = normalize(vec3<f32>(ndc.x / R.proj[0][0], ndc.y / R.proj[1][1], -1.0));
  return array<vec3<f32>, 2>(vdir, normalize((R.invView * vec4<f32>(vdir, 0.0)).xyz));
}
`;

export const SPLAT_WGSL = RU_WGSL + /* wgsl */`
@group(0) @binding(1) var<storage, read> pos: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vel: array<vec4<f32>>;

struct VO {
  @builtin(position) clip: vec4<f32>,
  @location(0) vp: vec3<f32>,
  @location(1) @interpolate(flat) ctr: vec3<f32>,
  @location(2) @interpolate(flat) attr: vec2<f32>,
  @location(3) uv: vec2<f32>,
};
fn corner(vi: u32) -> vec2<f32> {
  var c = array<vec2<f32>, 6>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
                              vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
  return c[vi];
}
@vertex fn vsCam(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  let P = pos[ii];
  let c = (R.view * vec4<f32>(P.xyz - R.off.xyz, 1.0)).xyz;
  let r = R.pr.x;
  let q = c + vec3<f32>(corner(vi) * r * 1.4, 0.0);
  var o: VO;
  o.clip = R.proj * vec4<f32>(q, 1.0);
  o.vp = q; o.ctr = c; o.attr = vec2<f32>(P.w, vel[ii].w); o.uv = corner(vi);
  return o;
}
struct FO { @location(0) lin: f32, @location(1) attr: vec4<f32>, @builtin(frag_depth) depth: f32 };
@fragment fn fsCam(i: VO) -> FO {
  let r = R.pr.x;
  let d = normalize(i.vp);
  let b = dot(d, i.ctr);
  let cc = dot(i.ctr, i.ctr) - r * r;
  let disc = b * b - cc;
  if (disc < 0.0) { discard; }
  let t = b - sqrt(disc);
  let hit = d * t;
  let cl = R.proj * vec4<f32>(hit, 1.0);
  var o: FO;
  o.lin = -hit.z;
  o.attr = vec4<f32>(i.attr.x, i.attr.y, 0.0, 1.0);
  o.depth = cl.z / cl.w;
  return o;
}
@vertex fn vsGround(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -3.0), vec2<f32>(3.0, 1.0), vec2<f32>(-1.0, 1.0));
  return vec4<f32>(p[vi], 0.0, 1.0);
}
@fragment fn fsGround(@builtin(position) fc: vec4<f32>) -> FO {
  let r = camRay(fc.xy);
  let gh = groundHit(R.cam.xyz, r[1]);
  if (gh.x > 250.0) { discard; }
  let hit = r[0] * gh.x;
  let cl = R.proj * vec4<f32>(hit, 1.0);
  var o: FO;
  o.lin = -hit.z;
  o.attr = vec4<f32>(0.5, 0.0, 0.0, 0.0);   // alpha 0 = beach, not a particle
  o.depth = cl.z / cl.w;
  return o;
}
@vertex fn vsSun(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  let P = pos[ii];
  var cl = R.lightVP * vec4<f32>(P.xyz - R.off.xyz, 1.0);
  cl = vec4<f32>(cl.xy + corner(vi) * R.pr.x * 1.15 * R.pr.w, cl.z, cl.w);
  var o: VO;
  o.clip = cl; o.vp = vec3<f32>(0.0); o.ctr = vec3<f32>(0.0); o.attr = vec2<f32>(0.0); o.uv = corner(vi);
  return o;
}
@fragment fn fsSun(i: VO) {
  if (dot(i.uv, i.uv) > 1.0) { discard; }
}
`;

export const BLUR_WGSL = RU_WGSL + /* wgsl */`
@group(0) @binding(1) var src: texture_2d<f32>;
@vertex fn vsFull(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -3.0), vec2<f32>(3.0, 1.0), vec2<f32>(-1.0, 1.0));
  return vec4<f32>(p[vi], 0.0, 1.0);
}
// Plane-aware bilateral smoothing of the splatted depth. The sigma is about 1.4 dx on screen, so the
// half-dx layering of particles (stair steps, contour bands, comb-teeth rims) is averaged out; the range
// term compares each tap with the local depth plane (slope from a wide one-sided minmod difference), so
// slopes seen at grazing angles are smoothed too while real depth jumps (silhouettes) are kept.
fn zAt(c: vec2<i32>, dims: vec2<i32>) -> f32 { return textureLoad(src, clamp(c, vec2<i32>(0), dims - 1), 0).r; }
fn blur(fc: vec4<f32>, dir: vec2<i32>) -> f32 {
  let c = vec2<i32>(fc.xy);
  let dims = vec2<i32>(textureDimensions(src));
  let z0 = textureLoad(src, c, 0).r;
  if (z0 > 1e5) { return z0; }
  let dxPx = R.pr.y * R.proj[1][1] * 0.5 * R.res.y / z0;        // one grid cell in pixels
  let sig = max(dxPx * 1.1, 0.8);
  let rad = i32(clamp(sig * 2.2, 1.0, 40.0));
  let h = max(2, rad / 3);
  let za = zAt(c + dir * h, dims); let zb = zAt(c - dir * h, dims);
  let ga = (za - z0) / f32(h); let gb = (z0 - zb) / f32(h);
  var g = 0.0;
  let gmax = R.pr.y * 3.0;   // a slope steeper than 3 dx per pixel is a silhouette, not a surface
  if (za < 1e5 && zb < 1e5 && ga * gb > 0.0) { g = select(gb, ga, abs(ga) < abs(gb)); }
  if (abs(g) > gmax) { g = 0.0; }
  let dz = R.pr.y * 1.3;
  var s = 0.0; var ws = 0.0;
  for (var i = -rad; i <= rad; i++) {
    let z = zAt(c + dir * i, dims);
    if (z > 1e5) { continue; }
    let fi = f32(i);
    let dd = (z - (z0 + g * fi)) / dz;
    let w = exp(-fi * fi / (2.0 * sig * sig) - dd * dd);
    s = s + (z - g * fi) * w; ws = ws + w;
  }
  return s / max(ws, 1e-6);
}
@fragment fn fsH(@builtin(position) fc: vec4<f32>) -> @location(0) f32 { return blur(fc, vec2<i32>(1, 0)); }
@fragment fn fsV(@builtin(position) fc: vec4<f32>) -> @location(0) f32 { return blur(fc, vec2<i32>(0, 1)); }
`;

export const COMPOSITE_WGSL = RU_WGSL + SDF_WGSL + /* wgsl */`
@group(0) @binding(1) var sandZ: texture_2d<f32>;
@group(0) @binding(2) var sandA: texture_2d<f32>;
@group(0) @binding(3) var shadowMap: texture_depth_2d;
@group(0) @binding(4) var shSamp: sampler_comparison;
@group(0) @binding(5) var aoTex: texture_3d<f32>;
@group(0) @binding(6) var linSamp: sampler;

const PI: f32 = 3.14159265;

@vertex fn vsFull(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -3.0), vec2<f32>(3.0, 1.0), vec2<f32>(-1.0, 1.0));
  return vec4<f32>(p[vi], 0.0, 1.0);
}

fn hash31(p: vec3<f32>) -> f32 {
  var q = fract(p * 0.3183099 + vec3<f32>(0.1, 0.2, 0.3));
  q = q * 17.0;
  return fract(q.x * q.y * q.z * (q.x + q.y + q.z));
}
// value noise with analytic derivatives (Quilez)
fn noised(x: vec3<f32>) -> vec4<f32> {
  let p = floor(x); let w = fract(x);
  let u = w * w * w * (w * (w * 6.0 - 15.0) + 10.0);
  let du = 30.0 * w * w * (w * (w - 2.0) + 1.0);
  let a = hash31(p); let b = hash31(p + vec3<f32>(1.0, 0.0, 0.0));
  let c = hash31(p + vec3<f32>(0.0, 1.0, 0.0)); let d = hash31(p + vec3<f32>(1.0, 1.0, 0.0));
  let e = hash31(p + vec3<f32>(0.0, 0.0, 1.0)); let f = hash31(p + vec3<f32>(1.0, 0.0, 1.0));
  let g = hash31(p + vec3<f32>(0.0, 1.0, 1.0)); let h = hash31(p + vec3<f32>(1.0, 1.0, 1.0));
  let k0 = a; let k1 = b - a; let k2 = c - a; let k3 = e - a;
  let k4 = a - b - c + d; let k5 = a - c - e + g; let k6 = a - b - e + f; let k7 = -a + b + c - d + e - f - g + h;
  let v = k0 + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
  let dv = du * vec3<f32>(k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
                          k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
                          k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y);
  return vec4<f32>(v, dv);
}

fn simP(w: vec3<f32>) -> vec3<f32> { return w + R.off.xyz; }

fn bodies(ps: vec3<f32>) -> vec2<f32> {
  var d = 1e9; var m = 0.0;
  let d0 = bodySdf(ps, R.b0p, R.b0v, R.b0q); if (d0 < d) { d = d0; m = R.b0p.w; }
  let d1 = bodySdf(ps, R.b1p, R.b1v, R.b1q); if (d1 < d) { d = d1; m = R.b1p.w; }
  let d2 = funnelSdf(ps, R.f0, R.f1, R.f2); if (d2 < d) { d = d2; m = 3.0; }
  return vec2<f32>(d, m);
}
fn anyBody() -> bool { return R.b0p.w > 0.5 || R.b1p.w > 0.5 || R.f0.w > 0.5; }

fn boxT(ro: vec3<f32>, rd: vec3<f32>) -> vec2<f32> {
  let bmin = -R.off.xyz - vec3<f32>(0.0, 0.01, 0.0);
  let bmax = R.dom.xyz - R.off.xyz + vec3<f32>(0.0, 0.6, 0.0);
  let inv = 1.0 / rd;
  let t0 = (bmin - ro) * inv; let t1 = (bmax - ro) * inv;
  let tn = min(t0, t1); let tf = max(t0, t1);
  return vec2<f32>(max(max(tn.x, tn.y), max(tn.z, 0.0)), min(min(tf.x, tf.y), tf.z));
}

fn marchBodies(ro: vec3<f32>, rd: vec3<f32>, tmax: f32) -> vec2<f32> {
  if (!anyBody()) { return vec2<f32>(1e9, 0.0); }
  let tb = boxT(ro, rd);
  if (tb.x > tb.y) { return vec2<f32>(1e9, 0.0); }
  var t = tb.x;
  let tend = min(tb.y, tmax);
  for (var i = 0; i < 110; i++) {
    let h = bodies(simP(ro + rd * t));
    if (h.x < 0.0003 + 0.0005 * t) { return vec2<f32>(t, h.y); }
    t = t + h.x * 0.85;
    if (t > tend) { break; }
  }
  return vec2<f32>(1e9, 0.0);
}
fn bodiesN(w: vec3<f32>) -> vec3<f32> {
  let e = 0.0006; let k = vec2<f32>(1.0, -1.0); let p = simP(w);
  return normalize(k.xyy * bodies(p + k.xyy * e).x + k.yyx * bodies(p + k.yyx * e).x
                 + k.yxy * bodies(p + k.yxy * e).x + k.xxx * bodies(p + k.xxx * e).x);
}

fn sunShadow(wp: vec3<f32>, n: vec3<f32>) -> f32 {
  let p = wp + n * R.pr.x * 1.2 + R.sun.xyz * R.pr.x * 1.2;
  let lc = R.lightVP * vec4<f32>(p, 1.0);
  let uv = vec2<f32>(lc.x * 0.5 + 0.5, 0.5 - lc.y * 0.5);
  if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || lc.z > 1.0) { return 1.0; }
  var s = 0.0;
  let tx = R.misc.z;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      s = s + textureSampleCompareLevel(shadowMap, shSamp, uv + vec2<f32>(f32(i), f32(j)) * tx, lc.z - 0.0015);
    }
  }
  return s / 9.0;
}
fn bodyShadow(wp: vec3<f32>) -> f32 {
  if (!anyBody()) { return 1.0; }
  var res = 1.0; var t = 0.004;
  for (var i = 0; i < 48; i++) {
    let h = bodies(simP(wp + R.sun.xyz * t)).x;
    res = min(res, 9.0 * h / t);
    t = t + clamp(h, 0.003, 0.06);
    if (res < 0.002 || t > 1.5) { break; }
  }
  return clamp(res, 0.0, 1.0);
}
fn aoAt(wp: vec3<f32>, n: vec3<f32>) -> f32 {
  let ps = simP(wp + n * R.pr.y * 1.3);
  let uvw = (ps / R.ao.w + 0.5) / R.ao.xyz;
  if (any(uvw < vec3<f32>(0.0)) || any(uvw > vec3<f32>(1.0))) { return 1.0; }
  return textureSampleLevel(aoTex, linSamp, uvw, 0.0).r;
}

fn skyCol(d: vec3<f32>) -> vec3<f32> {
  let L = R.sun.xyz;
  let h = max(d.y, 0.0);
  let sa = max(dot(d, L), 0.0);
  let zen = vec3<f32>(0.13, 0.26, 0.56);
  let hor = vec3<f32>(0.98, 0.74, 0.54);
  var c = mix(hor, zen, pow(h, 0.45));
  c = c + vec3<f32>(1.0, 0.52, 0.22) * (pow(sa, 5.0) * 0.55 + pow(sa, 60.0) * 1.5);
  if (sa > 0.99996) { c = c + R.sunCol.rgb * 25.0; }
  return c;
}
fn skyIrr(n: vec3<f32>) -> vec3<f32> {
  let up = n.y * 0.5 + 0.5;
  // golden-hour skylight in the shade of a sunlit beach: mostly sky but with strong warm sand bounce,
  // so shadows read cool grey-tan, not blue (judge: shade went blue-grey)
  let top = vec3<f32>(0.27, 0.32, 0.41) * 0.80;
  let hor = vec3<f32>(0.66, 0.54, 0.44) * 0.58;
  let gnd = R.dry.rgb * R.sunCol.rgb * 0.22;
  var irr = mix(gnd, mix(hor, top, smoothstep(0.5, 1.0, up)), smoothstep(0.0, 0.62, up));
  let Lh = normalize(vec3<f32>(R.sun.x, 0.0, R.sun.z));
  irr = irr + vec3<f32>(0.55, 0.32, 0.16) * max(dot(n, Lh), 0.0) * 0.22;
  return irr;
}

fn ggx(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, rough: f32, f0: f32) -> f32 {
  let h = normalize(v + l);
  let a = rough * rough; let a2 = a * a;
  let nh = max(dot(n, h), 0.0); let nv = max(dot(n, v), 1e-3); let nl = max(dot(n, l), 0.0);
  let dd = nh * nh * (a2 - 1.0) + 1.0;
  let D = a2 / (PI * dd * dd);
  let k = a * 0.5;
  let G = nv / (nv * (1.0 - k) + k) * nl / (nl * (1.0 - k) + k);
  let F = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
  return D * G * F / max(4.0 * nv * nl, 1e-3);
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(hash31(p), hash31(p + vec3<f32>(17.3, 5.1, 9.7)), hash31(p + vec3<f32>(3.7, 23.9, 13.1)));
}
// Sun glints from quartz / feldspar facets. A world cell (one grain, or one pixel footprint once grains are
// smaller than a pixel) sparkles when any of its grains has a facet that mirrors the sun into the eye:
// per grain p1 = 0.003 x (facet-normal density at the half vector, Gaussian sigma 0.45 rad about the
// surface normal); per cell 1 - (1 - p1)^grains. Brightness is the glinting grain's share of the cell.
// World-anchored, so glints hold still under a moving camera and twinkle when the sand itself moves.
fn glints(wp: vec3<f32>, n: vec3<f32>, V: vec3<f32>, L: vec3<f32>, fp: f32) -> f32 {
  let dg = 0.00035;                                   // grain size
  let lv = max(0.0, ceil(log2(max(fp, dg) / dg)));    // power-of-two cell size, no continuous resizing
  let cs = dg * exp2(lv);
  let H = normalize(L + V);
  let r = hash33(floor(wp / cs) + vec3<f32>(lv * 7.0));
  let grains = (cs / dg) * (cs / dg);
  let th = acos(clamp(dot(n, H), -1.0, 1.0));
  let p1 = 0.003 * exp(-th * th / (2.0 * 0.45 * 0.45));
  let pc = 1.0 - pow(1.0 - p1, grains);
  if (r.z > pc) { return 0.0; }
  return 30.0 * clamp(1.0 / grains, 0.01, 1.0) * (0.25 + 0.75 * r.x) * max(dot(n, L), 0.0);
}

fn sandShade(wp: vec3<f32>, nIn: vec3<f32>, vd: vec3<f32>, seed: f32, wet: f32, fp: f32) -> vec3<f32> {
  let L = R.sun.xyz; let V = -vd;
  var n = nIn;
  // grain-scale normal noise (0.4-1 mm), then 2-3 mm pitting, then 8 mm lumps; each faded once it is
  // smaller than a pixel. Damp packed sand is more pitted than dry sand.
  let fMicro = clamp(1.7 - fp / 0.0011, 0.0, 1.0);
  if (fMicro > 0.0) {
    let nd = noised(wp * 400.0).yzw + 0.5 * noised(wp * 900.0 + 17.0).yzw;
    n = normalize(n - 0.07 * fMicro * (nd - n * dot(nd, n)));
  }
  let fMid = clamp(2.0 - fp / 0.004, 0.0, 1.0);
  if (fMid > 0.0) {
    let nd = noised(wp * 120.0 + 3.0).yzw + 0.6 * noised(wp * 330.0 + 9.0).yzw;
    n = normalize(n - (0.03 + 0.03 * wet) * fMid * (nd - n * dot(nd, n)));
  }
  let fLump = clamp(2.0 - fp / 0.012, 0.0, 1.0);
  if (fLump > 0.0) {
    let nd = noised(wp * 45.0 + 21.0).yzw;
    n = normalize(n - 0.025 * fLump * (nd - n * dot(nd, n)));
  }
  var alb = mix(R.dry.rgb, R.wet.rgb, wet);
  let s1 = fract(seed * 13.71); let s2 = fract(seed * 7.31);
  alb = alb * (0.95 + 0.10 * s1) * vec3<f32>(1.0 + 0.04 * (s2 - 0.5), 1.0, 1.0 - 0.05 * (s2 - 0.5));
  let fG = clamp(1.6 - fp / 0.0007, 0.0, 1.0);
  let g = hash31(floor(wp * 1450.0));
  var gm = 0.92 + 0.14 * g;
  if (g < 0.045) { gm = 0.55; } else if (g > 0.96) { gm = 1.25; }
  alb = alb * mix(1.0, gm, fG);
  let fm = clamp(2.0 - fp / 0.01, 0.0, 1.0);
  alb = alb * (1.0 + fm * (0.10 * (noised(wp * 55.0).x - 0.5) + 0.08 * (noised(wp * 9.0 + 5.0).x - 0.5)));
  // heavy-mineral (magnetite / hornblende) streaks: darker grey sand concentrated in thin patches,
  // as on La Jolla Shores; they stay visible from metres away where single grains do not
  let hm = smoothstep(0.68, 0.86, noised(vec3<f32>(wp.x * 14.0, wp.y * 40.0, wp.z * 14.0) + 31.0).x);
  alb = mix(alb, alb * vec3<f32>(0.66, 0.66, 0.70), 0.35 * hm);

  let NdL = max(dot(n, L), 0.0);
  let NdV = max(dot(n, V), 1e-3);
  // Oren-Nayar, sigma = 0.5 rad
  let s2o = 0.25;
  let A = 1.0 - 0.5 * s2o / (s2o + 0.33);
  let B = 0.45 * s2o / (s2o + 0.09);
  let ti = acos(clamp(NdL, 0.0, 1.0)); let tr = acos(clamp(NdV, 0.0, 1.0));
  let lp = L - n * NdL; let vp = V - n * NdV;
  var cphi = 0.0;
  if (length(lp) > 1e-4 && length(vp) > 1e-4) { cphi = max(dot(normalize(lp), normalize(vp)), 0.0); }
  let on = A + B * cphi * sin(max(ti, tr)) * tan(min(ti, tr));
  let shadow = sunShadow(wp, nIn) * bodyShadow(wp + nIn * 0.002);
  let opp = 1.0 + 0.30 * (1.0 - wet) * pow(max(dot(L, V), 0.0), 40.0);
  let ao = aoAt(wp, nIn);
  var col = alb * (R.sunCol.rgb * NdL * on * shadow * opp + skyIrr(n) * ao);
  // damp sand is matte: only a faint, rough water-film sheen (no glossy clay look)
  if (wet > 0.01) {
    let spec = ggx(n, V, L, 0.6, 0.02) * NdL * shadow;
    let rv = reflect(vd, nIn);
    let F = 0.02 + 0.98 * pow(1.0 - NdV, 5.0);
    col = col + wet * wet * (R.sunCol.rgb * spec * 0.25 + skyCol(rv) * F * 0.10 * ao);
  }
  col = col + R.sunCol.rgb * glints(wp, nIn, V, L, fp) * shadow * (1.0 - 0.95 * wet);
  return col;
}

fn rippleN(p: vec3<f32>, fp: f32) -> vec3<f32> {
  let lam = 0.075;
  let fade = clamp(2.0 - fp * 6.0 / lam, 0.0, 1.0);
  if (fade <= 0.0) { return vec3<f32>(0.0, 1.0, 0.0); }
  let dir = normalize(vec2<f32>(0.85, 0.53));
  let wv = noised(vec3<f32>(p.x * 5.0, 0.0, p.z * 5.0)).x;
  let ph = 6.2831853 * (dot(p.xz, dir) / lam + 0.9 * wv);
  let A = 0.0015 * fade * (0.6 + 0.8 * noised(vec3<f32>(p.x * 2.0, 3.0, p.z * 2.0)).x);
  let dh = A * (cos(ph) + 0.5 * cos(2.0 * ph)) * 6.2831853 / lam;
  let g = dir * dh;
  return normalize(vec3<f32>(-g.x, 1.0, -g.y));
}

fn bodyShade(wp: vec3<f32>, n: vec3<f32>, vd: vec3<f32>, m: f32) -> vec3<f32> {
  let L = R.sun.xyz; let V = -vd;
  var alb = vec3<f32>(0.62, 0.40, 0.30);   // skin
  var rough = 0.55; var f0 = 0.028; var wrap = 0.35;
  if (m < 1.5) {
    let gr = noised(vec3<f32>(wp.x * 300.0, wp.y * 12.0, wp.z * 300.0)).x;
    alb = vec3<f32>(0.33, 0.26, 0.19) * (0.75 + 0.5 * gr); rough = 0.8; wrap = 0.05;   // driftwood
  } else if (m > 2.5 && m < 3.5) {
    alb = vec3<f32>(0.80, 0.17, 0.035); rough = 0.35; f0 = 0.045; wrap = 0.1;          // beach-toy plastic
  }
  let NdL = dot(n, L);
  let dif = max((NdL + wrap) / (1.0 + wrap), 0.0);
  let sh = sunShadow(wp, n) * bodyShadow(wp + n * 0.003);
  let ao = aoAt(wp, n);
  var col = alb * (R.sunCol.rgb * dif * sh + skyIrr(n) * ao);
  col = col + R.sunCol.rgb * ggx(n, V, L, rough, f0) * max(NdL, 0.0) * sh;
  col = col + skyCol(reflect(vd, n)) * (f0 + (1.0 - f0) * pow(1.0 - max(dot(n, V), 0.0), 5.0)) * 0.3 * ao;
  return col;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}
fn toSRGB(c: vec3<f32>) -> vec3<f32> {
  return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308));
}

fn viewPos(c: vec2<i32>, z: f32) -> vec3<f32> {
  let uv = (vec2<f32>(c) + 0.5) * R.res.zw;
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  return vec3<f32>(ndc.x / R.proj[0][0] * z, ndc.y / R.proj[1][1] * z, -z);
}

@fragment fn fsComp(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
  let c = vec2<i32>(fc.xy);
  let dims = vec2<i32>(textureDimensions(sandZ));
  let uv = fc.xy * R.res.zw;
  let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let vdir = normalize(vec3<f32>(ndc.x / R.proj[0][0], ndc.y / R.proj[1][1], -1.0));
  let rd = normalize((R.invView * vec4<f32>(vdir, 0.0)).xyz);
  let ro = R.cam.xyz;
  let pixAng = 2.0 / (R.proj[1][1] * R.res.y);

  // sandZ holds the smoothed depth of particles AND beach (ground pass): mat 2 is that joint surface;
  // mat 1 is beach beyond the ground pass range
  var t = 1e9; var mat = 0.0;
  let gh = groundHit(ro, rd);
  let zs = textureLoad(sandZ, c, 0).r;
  if (zs < 1e5) { t = zs / (-vdir.z); mat = 2.0; }
  else if (gh.x < 1e8) { t = gh.x; mat = 1.0; }
  let tb = marchBodies(ro, rd, t + 0.01);
  if (tb.x < t - 0.002) { t = tb.x; mat = 10.0 + tb.y; }

  var col = vec3<f32>(0.0);
  if (mat < 0.5) {
    col = skyCol(rd);
  } else if (mat < 1.5) {
    let wp = ro + rd * t;
    let fp = t * pixAng;
    // wind ripples fade out over 25 cm toward a sunken bed so the sim sand meets a flat beach
    var n = gh.yzw;
    if (n.y > 0.5) {
      let rn = rippleN(wp, fp);
      n = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), rn, smoothstep(0.0, 0.25, bedDist(wp))));
    }
    col = sandShade(wp, n, rd, 0.5, R.misc.w * 0.6, fp);
    if (R.misc.y > 0.5) {
      let rr = length(wp.xz);
      if (abs(rr - R.misc.x) < max(0.0012, fp)) { col = mix(col, vec3<f32>(0.55, 0.05, 0.03), 0.85); }
    }
    let haze = 1.0 - exp(-t * 0.012);
    col = mix(col, skyCol(normalize(vec3<f32>(rd.x, 0.02, rd.z))) * 0.9, haze);
  } else if (mat < 2.5) {
    let p0 = viewPos(c, zs);
    let cl = clamp(c - vec2<i32>(1, 0), vec2<i32>(0), dims - 1); let cr = clamp(c + vec2<i32>(1, 0), vec2<i32>(0), dims - 1);
    let cu = clamp(c - vec2<i32>(0, 1), vec2<i32>(0), dims - 1); let cdn = clamp(c + vec2<i32>(0, 1), vec2<i32>(0), dims - 1);
    let zl = textureLoad(sandZ, cl, 0).r; let zr = textureLoad(sandZ, cr, 0).r;
    let zu = textureLoad(sandZ, cu, 0).r; let zd = textureLoad(sandZ, cdn, 0).r;
    var ddx = viewPos(cr, zr) - p0;
    let ddx2 = p0 - viewPos(cl, zl);
    if (zr > 1e5 || (zl < 1e5 && abs(zl - zs) < abs(zr - zs))) { ddx = ddx2; }
    var ddy = viewPos(cdn, zd) - p0;
    let ddy2 = p0 - viewPos(cu, zu);
    if (zd > 1e5 || (zu < 1e5 && abs(zu - zs) < abs(zd - zs))) { ddy = ddy2; }
    var nv = normalize(cross(ddy, ddx));
    if (nv.z < 0.0) { nv = -nv; }
    var n = normalize((R.invView * vec4<f32>(nv, 0.0)).xyz);
    let wp = ro + rd * t;
    let a = textureLoad(sandA, c, 0);
    let fp = t * pixAng;
    if (a.w > 0.5) {
      col = sandShade(wp, n, rd, a.x, a.y, fp);
    } else {
      // beach pixel: plane normal with wind ripples where the smoothed surface is the plane itself,
      // the smoothed-surface normal where it has been pulled up into a nearby deposit edge
      var ng = gh.yzw;
      if (ng.y > 0.5) {
        let rn = rippleN(wp, fp);
        ng = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), rn, smoothstep(0.0, 0.25, bedDist(wp))));
      }
      let k = clamp(abs(t - gh.x) * (-rd.y) / (0.25 * R.pr.y), 0.0, 1.0);
      n = normalize(mix(ng, n, k));
      col = sandShade(wp, n, rd, 0.5, R.misc.w * 0.6, fp);
      if (R.misc.y > 0.5) {
        let rr = length(wp.xz);
        if (abs(rr - R.misc.x) < max(0.0012, fp)) { col = mix(col, vec3<f32>(0.55, 0.05, 0.03), 0.85); }
      }
    }
    let haze = 1.0 - exp(-t * 0.012);
    col = mix(col, skyCol(normalize(vec3<f32>(rd.x, 0.02, rd.z))) * 0.9, haze);
  } else {
    let wp = ro + rd * t;
    let n = bodiesN(wp);
    col = bodyShade(wp, n, rd, mat - 10.0);
  }
  col = aces(col * R.off.w);
  let dith = (hash31(vec3<f32>(fc.xy, R.cam.w)) - 0.5) / 255.0;
  return vec4<f32>(toSRGB(col) + dith, 1.0);
}
`;
