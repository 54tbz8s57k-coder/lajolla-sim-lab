// Barrel Lab WGSL. Two programs: the sky LUT (rebuilt only when the light changes) and the scene (one ray-marched pass).
// Shading ideas copied from the walk page and simplified for a single wave:
//   walk/scene_wgsl.js  shadeTube / shadeLipW / brlLight (light through the lip by thickness, Fresnel sky, the far wall
//                       in reflections inside the tube, aerated lip), ggx, SIG_W, foamTex (turbulent patches + lace)
//   walk/sky_wgsl.js    the idea of a computed single-scattering sky with a cloud deck (re-derived here, much smaller)
// World: x east = shoreward (La Jolla's sea is to the west), y up (0 = still water at the current tide), z south.

const COMMON = /* wgsl */`
const PI = 3.14159265;
fn hash12(p: vec2f) -> f32 { var p3 = fract(vec3f(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
fn vnoise2(p: vec2f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash12(i), hash12(i + vec2f(1.0, 0.0)), u.x), mix(hash12(i + vec2f(0.0, 1.0)), hash12(i + vec2f(1.0, 1.0)), u.x), u.y);
}
fn fbm2(p: vec2f, o: i32) -> f32 {
  var a = 0.5; var s = 0.0; var q = p; var n = 0.0;
  for (var i = 0; i < o; i++) { s += a * vnoise2(q); n += a; q = mat2x2f(1.6, 1.2, -1.2, 1.6) * q + vec2f(3.1, 1.7); a *= 0.5; }
  return s / n;
}
`;

export const SKY_WGSL = COMMON + /* wgsl */`
struct SkyU { sun: vec4f, p: vec4f, sunC: vec4f, amb: vec4f };
@group(0) @binding(0) var<uniform> S: SkyU;
const RE = 6360e3; const RA = 6420e3;
const BR = vec3f(5.802e-6, 13.558e-6, 33.1e-6);
const BOZ = vec3f(0.65e-6, 1.881e-6, 0.085e-6);
fn sph(o: vec3f, d: vec3f, R: f32) -> f32 { let b = dot(o, d); let c = dot(o, o) - R * R; let h = b * b - c; if (h < 0.0) { return -1.0; } return -b + sqrt(h); }
fn earth(o: vec3f, d: vec3f) -> bool { let b = dot(o, d); let c = dot(o, o) - RE * RE; let h = b * b - c; return h > 0.0 && -b - sqrt(h) > 0.0; }
fn odep(o: vec3f, d: vec3f) -> vec3f {
  let T = sph(o, d, RA); let ds = T / 8.0; var r = vec3f(0.0);
  for (var i = 0; i < 8; i++) {
    let p = o + d * ((f32(i) + 0.5) * ds); let h = length(p) - RE;
    r += vec3f(exp(-h / 8000.0), exp(-h / 1200.0), max(0.0, 1.0 - abs(h - 25000.0) / 15000.0)) * ds;
  }
  return r;
}
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) fp: vec4f) -> @location(0) vec4f {
  let uv = fp.xy / vec2f(512.0, 256.0);
  let az = (uv.x - 0.5) * 2.0 * PI;
  let vv = 1.0 - uv.y;
  let el = -0.15 + (PI * 0.5 + 0.15) * vv * vv;
  let d = vec3f(cos(el) * sin(az), sin(el), cos(el) * cos(az));
  let L = S.sun.xyz; let haze = S.p.x;
  let bm = 3.0e-6 * (1.0 + 9.0 * haze);
  let o = vec3f(0.0, RE + 20.0, 0.0);
  let dd = vec3f(d.x, max(d.y, 0.0005), d.z);
  let T = sph(o, normalize(dd), RA); let N = 20; let ds = T / f32(N);
  let mu = dot(normalize(dd), L);
  let pr = 3.0 / (16.0 * PI) * (1.0 + mu * mu);
  let g = 0.76; let g2 = g * g;
  let pm = 3.0 / (8.0 * PI) * (1.0 - g2) * (1.0 + mu * mu) / ((2.0 + g2) * pow(1.0 + g2 - 2.0 * g * mu, 1.5));
  var acc = vec3f(0.0); var tv = vec3f(0.0);
  for (var i = 0; i < N; i++) {
    let p = o + normalize(dd) * ((f32(i) + 0.5) * ds); let h = length(p) - RE;
    let dr = exp(-h / 8000.0); let dm = exp(-h / 1200.0); let dz = max(0.0, 1.0 - abs(h - 25000.0) / 15000.0);
    var ts = vec3f(0.0);
    if (!earth(p, L)) { let od = odep(p, L); ts = exp(-(BR * od.x + bm * 1.11 * od.y + BOZ * od.z)); }
    acc += exp(-tv) * (BR * dr * pr + bm * dm * pm) * ts * ds * PI;
    tv += (BR * dr + bm * 1.11 * dm + BOZ * dz) * ds;
  }
  var c = acc;
  // below the horizon (only seen in reflections of a rough sea): the sea's own dim colour
  if (d.y < 0.0) { c = mix(c, S.amb.rgb * vec3f(0.25, 0.42, 0.5), smoothstep(0.0, -0.06, d.y)); }
  // the cloud deck: a flat layer about 1.5 km up, cover from the slider; lit by the sun with a forward glow
  let cov = S.p.y;
  if (d.y > 0.0 && cov > 0.001) {
    let tc = 1500.0 / max(d.y, 0.02);
    let q = d.xz * tc / 2600.0 + S.p.zw;
    let n = fbm2(q, 6) * 0.7 + fbm2(q * 3.1 + 7.0, 3) * 0.3;
    let dens = smoothstep(1.02 - cov * 0.75, 1.18 - cov * 0.62, n + 0.18) * smoothstep(0.0, 0.07, d.y);
    let fwd = pow(max(dot(d, L), 0.0), 8.0);
    let thick = smoothstep(0.3, 1.0, cov);
    let lit = S.sunC.rgb * max(L.y, 0.04) * (0.55 + 1.6 * fwd) * (1.0 - 0.75 * thick) + S.amb.rgb * (1.1 - 0.4 * thick);
    let cc = lit * mix(vec3f(1.0), vec3f(0.92, 0.94, 1.0), thick);
    // the clouds fade into the haze toward the horizon
    let fade = exp(-tc / (90000.0 / (1.0 + 3.0 * haze)));
    c = mix(c, cc, dens * fade);
  }
  return vec4f(c, 1.0);
}
`;

export const SCENE_WGSL = COMMON + /* wgsl */`
struct Uq {
  res: vec4f,      // w, h, time (s), frame
  camPos: vec4f,   // eye, tan(fov/2)
  camFwd: vec4f,   // forward, aspect
  camRight: vec4f,
  camUp: vec4f,
  sun: vec4f,      // direction to the sun, sun disc gain
  sunCol: vec4f,   // sunlight E/pi (cloud-dimmed)
  amb: vec4f,      // sky light (average radiance on a horizontal surface)
  wave: vec4f,     // Hb (m), c_b (m/s), stage at z = 0 (s since t = 0 of the atlas), peel speed (m/s)
  wave2: vec4f,    // X0 (world x of the crest frame at z = 0), crest radius (m), beach slope, shoreline x at this tide
  wave3: vec4f,    // height taper along the shoulder, swell wavelength (m), next-crest height (m), atlas t0
  wave4: vec4f,    // atlas t47, atlas touchdown time, lip bias (m), tide (m above MLLW)
  look: vec4f,     // foam, spray, translucency, chop
  look2: vec4f,    // clarity, hue (0 green .. 1 blue), exposure, haze
  look3: vec4f,    // cloud, stake row z, spit strength, debug
  mouth: vec4f,    // tube cavity at touchdown (cx, cy, a, b) in Hb, for the spit plume
  tab: array<vec4f, 32>,
};
@group(0) @binding(0) var<uniform> U: Uq;
@group(0) @binding(1) var atlasT: texture_2d_array<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read> sig: array<vec4f>;
@group(0) @binding(4) var skyT: texture_2d<f32>;
@group(0) @binding(5) var sampW: sampler;

const G = 9.81;
const SIG_W = vec3f(0.42, 0.09, 0.065);   // walk/scene_wgsl.js: clear-water extinction per m

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

fn skyL(d: vec3f) -> vec3f {
  let el = asin(clamp(d.y, -1.0, 1.0));
  let az = atan2(d.x, d.z);
  let v = sqrt(clamp((el + 0.15) / (PI * 0.5 + 0.15), 0.0, 1.0));
  return textureSampleLevel(skyT, sampW, vec2f(az / (2.0 * PI) + 0.5, 1.0 - v), 0.0).rgb;
}
fn sunDisc(d: vec3f) -> vec3f {
  let c = dot(d, U.sun.xyz);
  return U.sunCol.rgb * U.sun.w * smoothstep(0.999986, 0.999992, c);
}

// ---------------------------------------------------------------- the sweep: a crest section at each alongshore z
struct Sec { X: f32, H: f32, ta: f32, fi: f32, amp: f32 };
fn tabAt(k: u32) -> f32 { return U.tab[k >> 2u][k & 3u]; }
fn sec(z: f32) -> Sec {
  var s: Sec;
  // the shoulder (z > 0, not yet broken) loses height away from the peak; the stage runs back along the crest at the
  // peel speed, so +z is earlier (steepening face) and -z later (tube, collapse, bore)
  s.H = U.wave.x * (1.0 - U.wave3.x * smoothstep(20.0, 70.0, z));
  let ts = U.wave.z - z / U.wave.w;
  s.ta = ts / sqrt(s.H / G);
  s.X = U.wave2.x - z * z / (2.0 * U.wave2.y);
  let t0 = U.wave3.w; let t1 = U.wave4.x;
  s.amp = 1.0 - 0.45 * smoothstep(0.0, 10.0, t0 - s.ta);
  let k = clamp((s.ta - t0) / (t1 - t0), 0.0, 1.0) * 127.0;
  let k0 = u32(k); let k1 = min(k0 + 1u, 127u);
  s.fi = mix(tabAt(k0), tabAt(k1), k - f32(k0));
  return s;
}
fn atl(u: f32, v: f32, fi: f32) -> vec4f {
  let uv = vec2f((clamp(u, -3.0, 1.5) + 3.0) / 4.5, (clamp(v, -0.75, 1.5) + 0.75) / 2.25);
  let f0 = floor(fi); let i0 = i32(f0); let i1 = min(i0 + 1, 47);
  let a = textureSampleLevel(atlasT, samp, uv, i0, 0.0);
  let b = textureSampleLevel(atlasT, samp, uv, i1, 0.0);
  return mix(a, b, fi - f0);
}
fn sigF(fi: f32, row: u32) -> vec4f {
  let k0 = u32(fi); let k1 = min(k0 + 1u, 47u);
  return mix(sig[k0 * 4u + row], sig[k1 * 4u + row], fi - f32(k0));
}
// the incoming swell behind the breaker: peaked crests every swell wavelength, none within half a wavelength
fn swell(d: f32) -> f32 {
  let L = U.wave3.y; let x = d / L;
  let c = pow(0.5 + 0.5 * cos(2.0 * PI * x), 4.0) - 0.27;
  return U.wave3.z * c * smoothstep(0.35, 0.7, x) * (1.0 - 0.5 * smoothstep(1.5, 3.0, x));
}
var<private> gFar: bool = true;
// the water: a signed distance in metres (negative in water), the atlas inside the frame box joined to the far surface
fn fWater(p: vec3f) -> f32 {
  let s = sec(p.z);
  let Ha = s.H * s.amp;
  let u = (p.x - s.X) / s.H;
  let v = p.y / Ha;
  let e = sigF(s.fi, 3u);
  var eta: f32;
  if (u < -0.75) { eta = e.z * exp(min(u + 3.0, 0.0) * 1.1); } else { eta = e.w * exp(-max(u - 1.5, 0.0) * 1.8); }
  let sw = swell(s.X - p.x);
  let far = (p.y - eta * Ha - sw) * 0.9;
  let wA = smoothstep(-3.0, -2.6, u) * smoothstep(1.5, 1.0, u);
  gFar = wA <= 0.0;
  if (wA <= 0.0) { return far - U.wave4.z; }
  if (v > 1.62) { return mix(far, (v - 1.5) * Ha, wA) - U.wave4.z; }
  var a = atl(u, v, s.fi).x;
  a += max(v - 1.5, 0.0) - max(-0.75 - v, 0.0);
  // ahead of the toe the BEM domain can end; still water fills in below the still-water line
  if (u > 0.0) { a = min(a, v + 0.02); }
  return mix(far, a * Ha, wA) - U.wave4.z;
}
fn bedY(x: f32) -> f32 { return U.wave2.z * (x - U.wave2.w); }
fn nW(p: vec3f, e: f32) -> vec3f {
  let k = vec2f(1.0, -1.0);
  return normalize(k.xyy * fWater(p + k.xyy * e) + k.yyx * fWater(p + k.yyx * e) + k.yxy * fWater(p + k.yxy * e) + k.xxx * fWater(p + k.xxx * e));
}

struct Hit { t: f32, k: i32 };   // k: 0 nothing, 1 water, 2 sand
fn march(ro: vec3f, rd: vec3f, tmax0: f32, under: bool) -> Hit {
  let sl = U.wave2.z;
  // the sand is a plane: solve it, then march the water up to it
  var tS = 1e9;
  let den = rd.y - sl * rd.x;
  if (abs(den) > 1e-6) { let ts = (bedY(ro.x) - ro.y) / den; if (ts > 0.0) { tS = ts; } }
  let tmax = min(tmax0, tS);
  let yTop = U.wave.x * 1.62 + max(U.wave3.z, 0.0) * 0.8 + 0.3;
  var t = 0.0;
  if (!under && ro.y > yTop) { if (rd.y >= 0.0) { return Hit(tmax0, 0); } t = (ro.y - yTop) / -rd.y; }
  var esc = false;
  for (var i = 0; i < 240; i++) {
    if (t > tmax) { esc = true; break; }
    let p = ro + rd * t;
    if (!under && p.y > yTop && rd.y > 0.0) { esc = true; t = tmax0; break; }
    var fw = fWater(p);
    let far = gFar;
    if (under) { fw = -fw; }
    let eps = 0.0012 + 0.0009 * t;
    if (fw < eps) { return Hit(t, 1); }
    var st = fw * 0.72;
    if (far) { st = max(st, fw / 0.9 / (abs(rd.y) + 0.22)); }
    t += st;
  }
  if (tS < tmax0 && t >= tS) { return Hit(tS, 2); }
  if (!esc && !under) { return Hit(t, 1); }   // (out of steps at grazing: call it the surface)
  return Hit(tmax0, 0);
}

// survey stakes every 25 m across the beach, red/white bands every 0.5 m above MLLW (a scale for height and the tide)
fn stakes(ro: vec3f, rd: vec3f, tmax: f32) -> vec3f {
  var best = vec3f(-1.0, 0.0, 0.0);
  let zs = U.look3.y; let r = 0.07;
  let a = rd.x * rd.x + rd.z * rd.z;
  if (a < 1e-8) { return best; }
  var tb = tmax;
  for (var k = 0; k < 15; k++) {
    let xk = -250.0 + 25.0 * f32(k);
    let oc = vec2f(ro.x - xk, ro.z - zs);
    let b = dot(oc, rd.xz); let c = dot(oc, oc) - r * r;
    let disc = b * b - a * c;
    if (disc < 0.0) { continue; }
    let t = (-b - sqrt(disc)) / a;
    if (t <= 0.0 || t >= tb) { continue; }
    let y = ro.y + rd.y * t;
    if (y < bedY(xk) || y > 4.5 - U.wave4.w) { continue; }
    tb = t; best = vec3f(t, xk, y);
  }
  return best;
}
fn ggx(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: f32) -> f32 {   // walk/scene_wgsl.js ggx
  let hv = normalize(v + l);
  let nl = max(dot(n, l), 0.0); let nv = max(dot(n, v), 1e-4); let nh = max(dot(n, hv), 0.0); let vh = max(dot(v, hv), 0.0);
  let a = rough * rough; let a2 = a * a;
  let dd = nh * nh * (a2 - 1.0) + 1.0;
  let D = a2 / (PI * dd * dd);
  let vis = 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2) + 1e-5);
  let F = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
  return min(D * vis * F * nl, 60.0);
}
// walk/scene_wgsl.js foamTex, cut down: turbulent patches with holes, a lattice of bubble cells inside them
fn foamTex(q: vec2f) -> f32 {
  let warp = vec2f(fbm2(q * 0.6 + 1.7, 2), fbm2(q * 0.6 + 9.2, 2)) * 1.8;
  let a = fbm2(q * vec2f(0.9, 1.4) + warp, 4);
  let c = vnoise2(q * 7.0 + warp * 3.0);
  let cell = 1.0 - smoothstep(0.0, 0.35, abs(vnoise2(q * 3.2 + warp * 2.0) - 0.5) * 2.0);
  return a * 0.68 + c * 0.16 + cell * 0.16;
}
fn waterSigma() -> vec3f { return SIG_W / U.look2.x + vec3f(0.03, 0.035, 0.04) / U.look2.x; }
fn scatCol() -> vec3f { return mix(vec3f(0.06, 0.45, 0.40), vec3f(0.035, 0.26, 0.52), U.look2.y); }   // walk brlLight

// sand: dry above the swash, dark and glossy where wet, ripples and caustics under water
fn shadeSand(p: vec3f, rd: vec3f, depth: f32) -> vec3f {
  let L = U.sun.xyz; let sl = U.wave2.z;
  let q = p.xz;
  let rip = sin(q.x * 7.0 + fbm2(q * 0.35, 3) * 9.0) * smoothstep(0.1, 0.6, depth + 0.2);
  var n = normalize(vec3f(-sl + rip * 0.08, 1.0, fbm2(q * 2.0, 2) * 0.06 - 0.03));
  let wet = 1.0 - smoothstep(0.05, 0.6, p.y);
  var alb = mix(vec3f(0.62, 0.53, 0.40), vec3f(0.33, 0.27, 0.20), wet) * (0.85 + 0.3 * fbm2(q * 1.3, 3));
  var sunL = U.sunCol.rgb * max(dot(n, L), 0.0);
  var c: vec3f;
  if (depth > 0.0) {
    let sg = waterSigma();
    let Ls = depth / max(L.y, 0.15);
    let cq = q * 0.9 + vec2f(U.res.z * 0.35, U.res.z * 0.2);
    let ca = 1.0 - abs(vnoise2(cq) * 2.0 - 1.0); let cb = 1.0 - abs(vnoise2(cq * 1.7 + 3.0) * 2.0 - 1.0);
    let caus = 0.55 + 1.4 * pow(ca * cb, 3.0) * smoothstep(4.0, 0.3, depth);
    c = alb * (sunL * exp(-sg * Ls) * caus + U.amb.rgb * exp(-sg * depth) * 0.8);
  } else {
    c = alb * (sunL + U.amb.rgb);
    let V = -rd;
    c += U.sunCol.rgb * PI * ggx(n, V, L, 0.25, 0.02) * wet * 0.5;
    let r = reflect(rd, n);
    c = mix(c, skyL(r), wet * 0.25 * pow(1.0 - max(dot(n, V), 0.0), 3.0));
  }
  return c;
}
fn shadeStake(p: vec3f, xk: f32) -> vec3f {
  let n = normalize(vec3f(p.x - xk, 0.0, p.z - U.look3.y));
  let ya = p.y + U.wave4.w;
  let band = fract(ya * 1.0) < 0.5;
  var alb = select(vec3f(0.70, 0.08, 0.05), vec3f(0.80, 0.80, 0.76), band);
  if (abs(ya - round(ya)) < 0.03) { alb = vec3f(0.05); }
  return alb * (U.sunCol.rgb * max(dot(n, U.sun.xyz), 0.0) + U.amb.rgb);
}

struct WS { col: vec3f, tr: vec3f, exit: vec3f, thin: bool };
// the water seen from the air: Fresnel sky (or the tube's own wall), sun glint, light through the water by its
// thickness (green-cyan in a thin lip, brighter with the sun behind it), the bed through shallow water, foam
fn shadeWater(p: vec3f, rd: vec3f, allowThin: bool, t: f32) -> WS {
  var o: WS; o.thin = false; o.tr = vec3f(0.0); o.exit = p;
  let s = sec(p.z); let H = s.H;
  var n = nW(p, 0.01 * H + 0.0006 * t);
  if (dot(n, rd) > 0.0) { n = -n; }
  // chop: wind ripples on the normal, fading with distance before they alias
  let ch = U.look.w * (1.0 - smoothstep(30.0, 160.0, t));
  if (ch > 0.0) {
    let q = vec2f(p.x - s.X * 0.15, p.z);
    var g = vec2f(0.0);
    for (var i = 0; i < 5; i++) {
      let fi = f32(i);
      let dir = vec2f(cos(fi * 1.9 + 0.4), sin(fi * 1.9 + 0.4));
      let k = 2.2 * pow(1.7, fi);
      let ph = dot(q, dir) * k + U.res.z * sqrt(G * k) + fbm2(q * 0.4 + fi, 2) * 6.0;
      g += dir * cos(ph) * (0.16 / pow(1.6, fi));
    }
    n = normalize(n + vec3f(g.x, 0.0, g.y) * ch * 0.6);
  }
  let L = U.sun.xyz; let V = -rd;
  let u = (p.x - s.X) / H; let v = p.y / (H * s.amp);
  let wA = smoothstep(-3.0, -2.6, u) * smoothstep(1.5, 1.0, u);
  var A = vec4f(0.0, 0.0, 0.0, 0.5);
  if (wA > 0.0) { A = atl(u, v, s.fi); }
  let sg = waterSigma(); let sc = scatCol(); let amb = U.amb.rgb;
  // how deep the water is under this point along the normal (a thin lip vs the face)
  var th = 2.5 * H;
  for (var i = 0; i < 5; i++) { let d = 0.03 * pow(2.2, f32(i)) * H; if (fWater(p - n * d) > 0.0) { th = d; break; } }
  // the sun's path through the wave to this point
  var ls = 0.0;
  if (L.y > -0.02) {
    var dp = 0.0;
    for (var i = 1; i <= 5; i++) { let d = 0.06 * f32(i * i) * H; if (fWater(p + L * d) < 0.0) { ls += d - dp; } dp = d; }
  }
  let Tsun = exp(-(sg + 0.5) * ls);
  let back = 1.0 + 2.5 * U.look.z * pow(max(dot(rd, L), 0.0), 3.0);
  var r = reflect(rd, n);
  var occl = 0.0;
  if (fWater(p + r * 0.2 * H) < 0.0 || fWater(p + r * 0.6 * H) < 0.0) { occl = 1.0; }
  r.y = abs(r.y) + 0.005;
  let glow = sc * (U.sunCol.rgb * Tsun * 0.55 * back * U.look.z + amb * 0.35);
  let refl = mix(skyL(normalize(r)) + sunDisc(normalize(r)) * 0.15, glow * 1.3 + sc * amb * 0.2, occl);
  let F = 0.02 + 0.98 * pow(1.0 - max(dot(n, V), 0.0), 5.0);
  let rough = 0.05 + 0.25 * U.look.w;
  let spec = U.sunCol.rgb * PI * ggx(n, V, L, rough, 0.02) * Tsun * (1.0 - occl);
  // foam: born on the lip and at impact (the atlas channel), the bore and the mat it leaves behind
  let tT = U.wave4.y;
  let broken = smoothstep(tT - 0.2, tT + 2.5, s.ta);
  let trail = broken * exp(min(u + 2.8, 0.0) * 0.55) * (1.0 - smoothstep(-1.8, 0.2, u)) * 0.45;
  let cover = clamp((pow(A.y, 1.6) * wA * 1.2 + trail * (1.0 - 0.5 * wA)) * U.look.x, 0.0, 2.0);
  let flow = U.res.z * 0.25;
  let qq = vec2f(u * 2.4 + A.w * 9.0 * wA - flow, p.z / H * 1.5);
  let tex = foamTex(qq);
  // (coverage sets how much of the lace is filled: sparse cells where it is old and thin, solid where fresh)
  var fm = smoothstep(1.0 - cover, 1.2 - cover, tex) * (0.55 + 0.45 * clamp(cover, 0.0, 1.0));
  fm = clamp(fm, 0.0, 1.0);
  // foam relief: lumps from the lace texture's slope tilt the foam's normal, and the hollows between them are shaded
  let tx = foamTex(qq + vec2f(0.12, 0.0)) - tex; let tz = foamTex(qq + vec2f(0.0, 0.12)) - tex;
  let tg = normalize(cross(n, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-4, 0.0, 0.0));
  let nf = normalize(n - (tg * tx + vec3f(0.0, 1.0, 0.0) * tz) * 6.0 * fm);
  let wrap = clamp((dot(nf, L) + 0.5) / 1.5, 0.0, 1.0);
  let cav = 0.62 + 0.38 * smoothstep(0.3, 0.75, tex);
  let fcol = vec3f(0.84, 0.85, 0.84) * cav * (U.sunCol.rgb * (0.12 + 0.88 * wrap) * mix(vec3f(1.0), Tsun, 0.6) + amb * (0.6 + 0.4 * nf.y));
  if (allowThin && th < 0.3 * H) {
    // a thin sheet: go through it to its back face and keep marching behind it (walk shadeLipW's deferred lip)
    var tt = 0.004;
    for (var i = 0; i < 12; i++) { let f = fWater(p + rd * tt); if (f > 0.0) { break; } tt += max(-f, 0.008 * H); }
    let Tv = exp(-(sg + 0.9) * tt);   // (the lip is aerated: more loss than clear water)
    o.thin = true; o.exit = p + rd * (tt + 0.01 * H);
    o.tr = (1.0 - F) * Tv * (1.0 - fm);
    var c = F * refl + spec + (1.0 - F) * glow * (1.0 - Tv) * 1.8;
    o.col = mix(c, fcol, fm);
    return o;
  }
  let deep = sc * 0.07 * (U.sunCol.rgb * max(L.y, 0.05) + amb);
  var body = deep + glow * 0.45 * smoothstep(1.4 * H, 0.15 * H, th) + sc * U.sunCol.rgb * Tsun * back * U.look.z * 0.08;
  // the bed through the water (refracted ray, plane bed)
  let rt = refract(rd, n, 0.75);
  if (dot(rt, rt) > 0.0) {
    let den = rt.y - U.wave2.z * rt.x;
    if (den < 0.0) {
      let sb = (bedY(p.x) - p.y) / den;
      if (sb > 0.0 && sb < 30.0) {
        let pb = p + rt * sb;
        let Tb = exp(-sg * sb);
        body = shadeSand(pb, rt, max(-pb.y, 0.0)) * Tb + body * (1.0 - Tb);
      }
    }
  }
  var c = F * refl + spec + (1.0 - F) * body;
  o.col = mix(c, fcol, fm);
  return o;
}

// spray and mist: the splash sheet thrown from the impact (the atlas's spray signal and direction), the spit blown out
// of the tube's mouth as it closes (its trapped air), a light haze over the bore
fn mist(ro: vec3f, rd: vec3f, tEnd: f32, jit: f32) -> vec4f {
  let H = U.wave.x; let X0 = U.wave2.x;
  let bmin = vec3f(X0 - 4.0 * H - 14.0, -0.2 * H, -45.0);
  let bmax = vec3f(X0 + 2.5 * H, 2.4 * H, 45.0);
  let ir = 1.0 / rd;
  let t0 = (bmin - ro) * ir; let t1 = (bmax - ro) * ir;
  let tn = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
  let tf = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  let a = max(tn, 0.0); let b = min(tf, tEnd);
  if (b <= a || (U.look.y <= 0.0)) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let N = 16; let ds = (b - a) / f32(N);
  let L = U.sun.xyz; let mu = dot(rd, L);
  let g = 0.6; let ph = (1.0 - g * g) / (4.0 * PI * pow(1.0 + g * g - 2.0 * g * mu, 1.5));
  let light = U.sunCol.rgb * ph * 4.0 * PI * 0.55 + U.amb.rgb * 0.9;
  var T = 1.0; var acc = vec3f(0.0);
  let tT = U.wave4.y;
  for (var i = 0; i < N; i++) {
    let p = ro + rd * (a + (f32(i) + jit) * ds);
    let s = sec(p.z);
    let u = (p.x - s.X) / s.H; let v = p.y / s.H;
    let s0 = sigF(s.fi, 0u); let s1 = sigF(s.fi, 1u); let s2 = sigF(s.fi, 2u); let s3 = sigF(s.fi, 3u);
    var den = 0.0;
    // the splash sheet: a plume from spray_at along spray_vel
    let vd = normalize(s1.zw + vec2f(1e-4, 0.0));
    let dq = vec2f(u, v) - s1.xy;
    let al = dot(dq, vd); let pe = dq.x * vd.y - dq.y * vd.x;
    den += s0.x * exp(-pe * pe / (0.012 + 0.06 * max(al, 0.0)) - (al - 0.25) * (al - 0.25) / 0.45) * 1.6;
    // spit: mist in the closing tube, blown out of its mouth (the open curl just before touchdown, on the +z side)
    let cav = select(U.mouth, s2, s3.y > 0.5);
    let ca = cos(s3.x); let sa = sin(s3.x);
    let dc = vec2f(u, v) - cav.xy;
    let ex = vec2f(ca * dc.x + sa * dc.y, -sa * dc.x + ca * dc.y) / max(cav.zw * 1.15, vec2f(0.04));
    let e2 = dot(ex, ex);
    let inTube = s3.y * s0.y * 1.5;
    let mouth = smoothstep(tT - 1.6, tT - 0.5, s.ta) * smoothstep(tT + 0.4, tT - 0.05, s.ta);
    den += (inTube + mouth * U.look3.z * 0.3) * smoothstep(1.4, 0.3, e2) * (0.8 + 0.4 * sin(U.res.z * 3.0 + p.z * 0.8));
    // over the bore: a low haze of fine drops
    den += smoothstep(tT + 0.5, tT + 2.5, s.ta) * smoothstep(-2.5, -0.5, u) * smoothstep(1.4, 0.2, u) * smoothstep(1.1, 0.4, v) * smoothstep(0.0, 0.3, v) * 0.15 * s0.z;
    if (den > 0.002) {
      let nz = fbm2(vec2f(u * 3.0 + p.z * 0.45 - U.res.z * 0.5, v * 3.0 - U.res.z * 0.9), 3);
      let d = den * U.look.y * smoothstep(0.25, 0.75, nz) * 0.8 / s.H;
      let tr = exp(-d * ds);
      acc += T * (1.0 - tr) * light;
      T *= tr;
    }
  }
  return vec4f(acc, T);
}

fn fogA(c: vec3f, t: f32, rd: vec3f) -> vec3f {
  let hz = U.look2.w;
  let k = 1.0 - exp(-t * (0.00008 + 0.0005 * hz * hz + 0.00012 * hz));
  let hc = skyL(normalize(vec3f(rd.x, 0.02, rd.z)));
  return mix(c, hc, k);
}

fn underwater(ro: vec3f, rd: vec3f) -> vec3f {
  let h = march(ro, rd, 400.0, true);
  let sg = waterSigma(); let sc = scatCol(); let L = U.sun.xyz;
  let fogC = sc * (U.sunCol.rgb * max(L.y, 0.03) * 0.45 + U.amb.rgb * 0.45);
  var c = fogC;
  let p = ro + rd * h.t;
  if (h.k == 1) {
    let n = nW(p, 0.01 * U.wave.x);
    let tr = refract(rd, -n, 1.33);
    if (dot(tr, tr) < 1e-4) {
      c = fogC * 0.9;   // total internal reflection: the surface mirrors the water below
    } else {
      let F = 0.02 + 0.98 * pow(1.0 - max(dot(n, rd), 0.0), 5.0);
      c = (1.0 - F) * (skyL(tr) + sunDisc(tr) * 0.3) + F * fogC;
    }
    let s = sec(p.z); let u = (p.x - s.X) / s.H;
    let wA = smoothstep(-3.0, -2.6, u) * smoothstep(1.5, 1.0, u);
    var fo = 0.0;
    if (wA > 0.0) { fo = atl(u, p.y / (s.H * s.amp), s.fi).y * wA * U.look.x; }
    c = mix(c, (U.sunCol.rgb * max(L.y, 0.05) + U.amb.rgb) * 0.35, clamp(fo, 0.0, 1.0) * 0.8);
  } else if (h.k == 2) {
    c = shadeSand(p, rd, max(-p.y, 0.0));
  }
  let T = exp(-sg * h.t);
  // the bubble cloud under a broken section
  return c * T + fogC * (1.0 - T);
}

fn aces(x: vec3f) -> vec3f { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)); }

@fragment fn fs(@builtin(position) fp: vec4f) -> @location(0) vec4f {
  let res = U.res.xy;
  let ndc = vec2f(fp.x / res.x * 2.0 - 1.0, 1.0 - fp.y / res.y * 2.0);
  let th = U.camPos.w; let asp = U.camFwd.w;
  let rd = normalize(U.camFwd.xyz + U.camRight.xyz * ndc.x * th * asp + U.camUp.xyz * ndc.y * th);
  let ro = U.camPos.xyz;
  let jit = hash12(fp.xy + vec2f(fract(U.res.w * 0.618) * 91.0, 0.0));
  if (U.look3.w > 0.5) {
    // debug: the field's cross-section at z = look3.w - 100 (x across, y up), water blue, sand brown, 0.5 m grid
    let Hd = U.wave.x;
    let pd = vec3f(U.wave2.x + mix(-5.0, 3.0, ndc.x * 0.5 + 0.5) * Hd, mix(-1.5, 2.0, ndc.y * 0.5 + 0.5) * Hd, U.look3.w - 100.0);
    let f = fWater(pd);
    var c = select(vec3f(0.9), vec3f(0.1, 0.3, 0.7), f < 0.0);
    if (pd.y < bedY(pd.x)) { c = vec3f(0.5, 0.4, 0.25); }
    c *= 0.75 + 0.25 * smoothstep(0.0, 0.02, abs(f));
    if (abs(fract(pd.x * 2.0)) < 0.02 || abs(fract(pd.y * 2.0)) < 0.02) { c *= 0.7; }
    return vec4f(c, 1.0);
  }
  var col = vec3f(0.0);
  let under = fWater(ro) < 0.0 && ro.y > bedY(ro.x);
  if (under) {
    col = underwater(ro, rd);
  } else {
    var acc = vec3f(0.0); var thr = vec3f(1.0); var o = ro; var tTot = 0.0; var firstT = -1.0;
    for (var layer = 0; layer < 2; layer++) {
      let h = march(o, rd, 4000.0, false);
      let st = stakes(o, rd, select(h.t, 4000.0, h.k == 0));
      if (st.x > 0.0) {
        let ps = o + rd * st.x;
        if (firstT < 0.0) { firstT = tTot + st.x; }
        acc += thr * shadeStake(ps, st.y);
        break;
      }
      if (h.k == 0) {
        var sk = skyL(rd) + sunDisc(rd);
        if (rd.y < 0.0) {
          // past the march: the open sea as a flat mirror
          let tp = -o.y / rd.y;
          let F = 0.02 + 0.98 * pow(1.0 - (-rd.y), 5.0);
          let rr = vec3f(rd.x, -rd.y, rd.z);
          sk = F * skyL(rr) + (1.0 - F) * scatCol() * 0.07 * (U.sunCol.rgb * max(U.sun.y, 0.05) + U.amb.rgb);
          if (firstT < 0.0) { firstT = tTot + tp; }
        }
        acc += thr * sk;
        if (firstT < 0.0) { firstT = 1e5; }
        break;
      }
      let p = o + rd * h.t;
      tTot += h.t;
      if (firstT < 0.0) { firstT = tTot; }
      if (h.k == 2) { acc += thr * shadeSand(p, rd, 0.0); break; }
      let w = shadeWater(p, rd, layer == 0, tTot);
      acc += thr * w.col;
      if (!w.thin) { break; }
      thr *= w.tr;
      if (max(thr.x, max(thr.y, thr.z)) < 0.01) { break; }
      tTot += length(w.exit - p);
      o = w.exit;
    }
    col = fogA(acc, min(firstT, 20000.0), rd);
    let m = mist(ro, rd, firstT, jit);
    col = col * m.a + m.rgb;
  }
  col = aces(col * U.look2.z);
  col = pow(col, vec3f(1.0 / 2.2)) + (jit - 0.5) / 255.0;
  return vec4f(col, 1.0);
}
`;
