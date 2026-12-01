// (v127, M4 storm) GPU side of storm.js: the cumulonimbus as a ray-marched volume in its own low-resolution pass (a third
// of the canvas, temporally accumulated with reprojection), the composite's use of it (the cell over the scene, the
// lightning channel as a line of light with its glow, its mirror in the sea), and the lightning's light on the scene.
import { NSEG } from './storm.js';
export const SU_STRUCT = /* wgsl */`
struct SUF {
  // c[0] cell centre x, z (map m), base, top (m); c[1] tower radius, anvil radius, anvil offset x, z (m);
  // c[2] rain shaft radius m, rain extinction /m, virga share, summer 0/1; c[3] weather time s, on, shelf (winter), seed
  c: array<vec4f, 4>,
  glow: vec4f,   // in-cloud glow centre xyz, intensity
  col: vec4f,    // channel colour rgb, segment count
  inf: vec4f,    // mirror segment count, frame, low-res width, height
  pf: vec4f, pr: vec4f, pu: vec4f,   // previous camera fwd; right, tan(fov/2); up, aspect
  rs: vec4f,     // reset history
  pad: array<vec4f, 5>,
  seg: array<vec4f, ${NSEG * 2}>,
  mir: array<vec4f, ${NSEG * 2}>,
};
`;
// ---- the cell's density, shared by the volume pass and the composite's bounding test
const CELL_LIB = /* wgsl */`
fn cbH(p: vec3i) -> f32 {
  var x = (bitcast<u32>(p.x) * 73856093u) ^ (bitcast<u32>(p.y) * 19349663u) ^ (bitcast<u32>(p.z) * 83492791u);
  x = (x ^ (x >> 16u)) * 0x7feb352du; x = (x ^ (x >> 15u)) * 0x846ca68bu; x = x ^ (x >> 16u);
  return f32(x) * 2.3283064e-10;
}
fn cbN(p: vec3f) -> f32 {
  let i = vec3i(floor(p)); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  let a = mix(mix(cbH(i), cbH(i + vec3i(1, 0, 0)), u.x), mix(cbH(i + vec3i(0, 1, 0)), cbH(i + vec3i(1, 1, 0)), u.x), u.y);
  let b = mix(mix(cbH(i + vec3i(0, 0, 1)), cbH(i + vec3i(1, 0, 1)), u.x), mix(cbH(i + vec3i(0, 1, 1)), cbH(i + vec3i(1, 1, 1)), u.x), u.y);
  return mix(a, b, u.z);
}
// billowed fbm (cauliflower: the abs of signed noise, inverted), n octaves
fn cbF(p0: vec3f, n: i32) -> f32 {
  var p = p0; var a = 0.5; var s = 0.0; var w = 0.0;
  for (var i = 0; i < n; i++) { s += a * (1.0 - abs(2.0 * cbN(p) - 1.0)); w += a; p = p * 2.03 + vec3f(1.7, 9.2, 3.1); a *= 0.5; }
  return s / w;
}
// plain fbm (rounded lobes)
fn cbS(p0: vec3f, n: i32) -> f32 {
  var p = p0; var a = 0.5; var s = 0.0; var w = 0.0;
  for (var i = 0; i < n; i++) { s += a * cbN(p); w += a; p = p * 2.03 + vec3f(1.7, 9.2, 3.1); a *= 0.5; }
  return s / w;
}
// the bounding cylinder of the cell (map frame): entry and exit along the ray
fn cbBox(ro: vec3f, rd: vec3f) -> vec2f {
  let C = cbC.c[0]; let rad = max(cbC.c[1].x * 1.8, cbC.c[1].y + length(cbC.c[1].zw)) + 500.0;
  let cen = C.xy + 0.5 * cbC.c[1].zw;
  let rr = rad + 0.5 * length(cbC.c[1].zw);
  let o = ro.xz - cen; let d = rd.xz;
  let a = dot(d, d); let b = dot(o, d); let cc = dot(o, o) - rr * rr;
  let disc = b * b - a * cc;
  if (disc < 0.0 || a < 1e-9) { return vec2f(1e9, -1.0); }
  let sq = sqrt(disc);
  var t0 = (-b - sq) / a; var t1 = (-b + sq) / a;
  let ytop = C.w + 2500.0;
  if (abs(rd.y) > 1e-5) { let ta = (0.0 - ro.y) / rd.y; let tb = (ytop - ro.y) / rd.y; t0 = max(t0, min(ta, tb)); t1 = min(t1, max(ta, tb)); }
  t0 = max(t0, 0.0);
  return vec2f(t0, t1);
}
// density at P: x cloud (droplets and ice, /m), y rain (/m); lod 0 full, 1 coarse (the light march)
fn cbDen(P: vec3f, lod: i32) -> vec2f {
  let C = cbC.c[0]; let base = C.z; let top = C.w;
  let Rt = cbC.c[1].x; let Ra = cbC.c[1].y; let AD = cbC.c[1].zw;
  let tm = cbC.c[3].x;
  let q = P.xz - C.xy; let h = P.y;
  let u = clamp((h - base) / (top - base), 0.0, 1.0);
  var cl = 0.0;
  let no = select(4, 2, lod > 0);
  // the updraft tower: a column widening above the base, rounded at the top, leaning downwind with the shear
  let qc = q - AD * (u * u * 0.12);
  // the outline lobed by a slow warp (the column is several updrafts merged), then the core column (flat base, near
  // its full width from the base up) and four turrets round it, each a column with its own domed top lower than the core's
  let wp = vec2f(cbN(vec3f(P.x / 3500.0, h / 2500.0, P.z / 3500.0) + 3.1), cbN(vec3f(P.x / 3500.0, h / 2500.0, P.z / 3500.0) + 7.7)) - 0.5;
  let qw = qc + wp * Rt * 0.6;
  let rt = Rt * (0.95 + 0.15 * smoothstep(0.0, 0.25, u)) * (1.0 - 0.38 * smoothstep(0.3, 1.0, u));
  let r = length(qw);
  var sh = min(1.0 - r / rt, (top - (r / rt) * (r / rt) * 2500.0 - h) / 700.0);
  let sd = cbC.c[3].w * 6.283;
  for (var k = 0; k < 4; k++) {
    let a = sd + f32(k) * 1.7 + 0.4 * f32(k * k);
    let ck = vec2f(cos(a), sin(a)) * Rt * (0.75 + 0.15 * f32(k & 1));
    let rk = Rt * (0.5 - 0.06 * f32(k));
    let hk = base + (top - base) * (0.3 + 0.12 * f32((k * 7) % 4));
    let rr = length(qw - ck) / rk;
    sh = max(sh, min(1.0 - rr, (hk - rr * rr * 1400.0 - h) / 500.0));
  }
  sh = min(sh, (h - base) / 100.0 + 0.5);
  if (sh > -0.5 && h > base - 150.0) {
    // (v129) the shape, then erosion at its edge only (Schneider 2015): the slow lobes (950 m) shape the outline, the
    // billowed octaves (cauliflower, 400 m and down) bite only where the shape is thin, so the turrets' rims are crisp and
    // the inside is solid. (v127's +-0.55 noise through the whole column cut holes inside it: the dark marbled tower
    // with the sunlit inside showing through.)
    let np = vec3f(P.x, P.y - tm * 1.2, P.z) / 950.0;
    let n = cbS(np, no);
    let s0 = sh + (n - 0.5) * 0.7;
    if (s0 > -0.3) {
      let nb = cbF(np * 2.4 + vec3f(0.0, tm * 0.0004, 0.0), select(3, 1, lod > 0));
      let ero = 1.0 - smoothstep(0.0, 0.45, s0);
      let s = s0 - (1.0 - nb) * 0.45 * ero;
      cl = max(cl, smoothstep(0.0, 0.08, s) * smoothstep(base - 40.0, base + 60.0, h));
    }
  }
  // the overshooting top (a dome 1-2 km over the anvil in strong cells: the summer type)
  if (cbC.c[2].w > 0.5) { let d = length(vec3f(qc.x, (h - top) * 1.3, qc.y)) / 1600.0; cl = max(cl, smoothstep(1.0, 0.7, d + (cbF(P / 700.0, no) - 0.5) * 0.35)); }
  // the anvil: a flat ice sheet near the top, spread downwind, fibrous along the drift; lower density, high albedo
  let za = top - 500.0; let th = select(500.0, 1100.0, cbC.c[2].w > 0.5);   // (v129: a thinner sheet, 0.7 -> 0.5 km half-depth)
  if (abs(h - za) < th * 1.4) {
    let qa = q - AD;
    let ad = normalize(AD + vec2f(1e-3, 0.0));
    let along = dot(qa, ad); let across = dot(qa, vec2f(-ad.y, ad.x));
    let ell = length(vec2f(along / (Ra * 1.15), across / Ra));
    let fib = cbF(vec3f(along / 4000.0 - tm * 0.01, h / 500.0, across / 900.0), no);
    let vert = 1.0 - abs(h - za) / th;
    // (v129) a flat spreading sheet: its depth nearly even out to the rim (not a dome), the rim frayed along the drift
    // by the fibres (streaks 4 km long, 0.9 km across), more toward the edge
    let s = (1.0 - ell) * 1.6 + (fib - 0.5) * (0.6 + 0.9 * ell) + smoothstep(0.0, 0.4, vert) * 0.5 - 0.45;
    var an = smoothstep(0.0, 0.2, s) * smoothstep(0.0, 0.25, vert) * 0.45;
    // mammatus: hanging lobes 0.5-1 km wide under the anvil's base
    let mb = za - th;
    if (false && h < mb + 300.0 && h > mb - 700.0 && ell < 0.9) {   // (v129: off; a regular lattice of round pouches read as spots. Mammatus are a decaying anvil's, not every cell's)
      let lc = qa / 800.0; let ci = vec3i(vec2i(floor(lc)).xyy);
      let jh = vec2f(cbH(ci + vec3i(0, 0, 11)), cbH(ci + vec3i(0, 0, 23)));
      let cf = fract(lc) - 0.25 - 0.5 * jh; let sz = 0.6 + 0.6 * cbH(ci + vec3i(0, 0, 37));
      let lobe = 1.0 - length(vec3f(cf.x, (h - mb + 200.0 * sz) / (900.0 * sz), cf.y)) * 2.2 / sz;
      // (v129) every cell a lobe of its own size (a field of pouches, not a few isolated balls), faint and soft: v127's
      // one-in-three lobes stood alone under the sheet and caught the low sun as round bright spots
      an = max(an, smoothstep(0.0, 0.5, lobe + (cbS(P / 300.0, 2) - 0.5) * 0.5) * 0.04 * smoothstep(0.8, 0.5, ell) * (0.4 + 0.6 * cbH(ci + vec3i(0, 0, 5))));
    }
    cl = max(cl, an);
  }
  // scud and the shelf under the base on the leading side (winter: the gust front's low wedge, layered underside)
  if (h < base && h > 150.0) {
    let lead = -normalize(AD + vec2f(1e-3, 0.0));
    let ql = dot(q, lead) - Rt * 0.9;
    if (cbC.c[3].z > 0.5) {
      let wedge = 1.0 - abs(ql) / 900.0 - (base - h) / max(base - 150.0, 50.0) * (0.6 + 0.4 * smoothstep(-400.0, 600.0, ql));
      let lat = 1.0 - abs(dot(q, vec2f(-lead.y, lead.x))) / (Rt * 1.6);
      let n = cbF(vec3f(P.x / 700.0, P.y / 260.0, P.z / 700.0) + tm * 0.002, no);
      cl = max(cl, smoothstep(0.0, 0.2, min(wedge, lat) + (n - 0.55) * 0.6) * 0.7);
    }
    let sc = cbF(P / 350.0 + vec3f(tm * 0.004, 0.0, 0.0), no);
    let near = 1.0 - length(q) / (Rt * 1.3);
    cl = max(cl, smoothstep(0.66, 0.82, sc) * smoothstep(0.0, 0.3, near) * smoothstep(base - 500.0, base - 150.0, h) * 0.35);
  }
  // the rain shaft: a column under the core, darker than the cloud, its edge sharp near the ground and curling out in a
  // rain foot; it leans with the low-level wind. Summer: much of it virga, gone before the ground
  var rn = 0.0;
  if (h < base + 100.0) {
    let lean = (base - h) * 0.25;
    let qs = q - normalize(AD + vec2f(1e-3, 0.0)) * (Rt * 0.2 - lean);
    let rs = cbC.c[2].x * (1.0 + 0.7 * exp(-max(h, 0.0) / 220.0));
    let e = 1.0 - length(qs) / rs;
    let st = cbF(vec3f(qs.x / 500.0, P.y / 2000.0 + tm * 0.01, qs.y / 500.0), 2);
    let k = smoothstep(0.0, mix(0.35, 0.12, smoothstep(base, 0.0, h)), e + (st - 0.5) * 0.5);
    let vir = select(1.0, smoothstep(base * (1.0 - cbC.c[2].z), base * (1.0 - cbC.c[2].z) + 800.0, h), cbC.c[2].z > 0.0);
    rn = cbC.c[2].y * k * vir;
  }
  return vec2f(cl * 0.045, rn);
}
`;
// ---- the volume pass: one third of the canvas, 2 outputs (scattered light + transmittance with history; the flash glow)
export const stormPassWGSL = (RU_STRUCT, WU_STRUCT) => RU_STRUCT + WU_STRUCT + SU_STRUCT + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<uniform> X: WU;
@group(0) @binding(2) var<uniform> cbC: SUF;
@group(0) @binding(3) var depthT: texture_2d<f32>;
@group(0) @binding(4) var histT: texture_2d<f32>;
@group(0) @binding(5) var ls: sampler;
` + CELL_LIB + /* wgsl */`
fn hg(c: f32, g: f32) -> f32 { let g2 = g * g; return (1.0 - g2) / (12.566371 * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5)); }
// the sunlight at height h for the sun at L.y (rgb): Rayleigh, aerosol and ozone along the path; below the horizon the
// ray grazes the earth at its tangent height (the tops of a tower stay lit after sunset; the earth's shadow below)
fn sunAt(h: f32, mu: f32) -> vec3f {
  let Re = 6.371e6;
  var ht = h;
  if (mu < 0.0) { ht = (Re + h) * sqrt(max(1.0 - mu * mu, 0.0)) - Re; }
  if (ht < -30.0) { return vec3f(0.0); }
  var mR: f32; var mA: f32;
  if (mu >= 0.0) { let el = asin(clamp(mu, 0.0, 1.0)) * 57.29578; let m = 1.0 / (mu + 0.50572 * pow(el + 6.07995, -1.6364)); mR = m * exp(-h / 8000.0); mA = m * exp(-h / 1200.0); }
  else { mR = 35.4 * max(2.0 * exp(-max(ht, 0.0) / 8000.0) - exp(-h / 8000.0), 0.0); mA = 91.0 * max(2.0 * exp(-max(ht, 0.0) / 1200.0) - exp(-h / 1200.0), 0.0); }
  let aod = max(R.fog2.x, 0.03);
  let tau = vec3f(0.044, 0.100, 0.236) * mR + aod * vec3f(0.78, 1.0, 1.28) * mA + vec3f(0.021, 0.035, 0.003) * mR * 0.6;
  return R.sunCol.w * vec3f(1.04, 1.0, 0.97) * exp(-tau) * smoothstep(-30.0, 60.0, ht);
}
struct VO { @builtin(position) pos: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO { var o: VO; o.pos = vec4f(vec2f(f32(i & 1u), f32(i >> 1u)) * 4.0 - 1.0, 0.0, 1.0); return o; }
struct FO { @location(0) c: vec4f, @location(1) g: vec4f };
@fragment fn fs(i: VO) -> FO {
  var o: FO; o.c = vec4f(0.0, 0.0, 0.0, 1.0); o.g = vec4f(0.0);
  let res = cbC.inf.zw;
  let uv = i.pos.xy / res;
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let rd = normalize(R.camFwd.xyz + R.camRight.xyz * ndc.x * R.camRight.w * R.camUp.w + R.camUp.xyz * ndc.y * R.camRight.w);
  let ro = R.camPos.xyz;
  let bx = cbBox(ro, rd);
  // the scene's distance here (the nearest of the taps under this low-res pixel: a cliff in front stops the march)
  let dims = vec2f(textureDimensions(depthT));
  var dS = 1e9;
  for (var k = 0; k < 4; k++) { let q = vec2i((uv + (vec2f(f32(k & 1), f32(k >> 1)) - 0.5) * 0.6 / res) * dims); let s = abs(textureLoad(depthT, clamp(q, vec2i(0), vec2i(dims) - 1), 0).a); dS = min(dS, select(s, 1e9, s > 5e4)); }
  // (only ground inside the cell's box stops the march: the sea under it; anything nearer is the composite's to mask,
  // so birds and the robot leave no holes in the history)
  let t1 = select(bx.y, min(bx.y, dS), dS > bx.x + 50.0 || bx.x < 1.0);
  // history: the same direction in the last frame's camera (the cell is kilometres off: rotation only)
  let pz = dot(rd, cbC.pf.xyz);
  var hist = vec4f(-1.0);
  if (pz > 0.01 && cbC.rs.x < 0.5) {
    let pn = vec2f(dot(rd, cbC.pr.xyz) / (pz * cbC.pr.w * cbC.pu.w), dot(rd, cbC.pu.xyz) / (pz * cbC.pr.w));
    let puv = vec2f(pn.x * 0.5 + 0.5, 0.5 - pn.y * 0.5);
    if (all(puv > vec2f(0.0)) && all(puv < vec2f(1.0))) { hist = textureSampleLevel(histT, ls, puv, 0.0); }
  }
  var cur = vec4f(0.0, 0.0, 0.0, 1.0); var glow = 0.0;
  if (t1 > bx.x) {
    let fr = cbC.inf.y;
    let jit = fract(52.9829189 * fract(dot(i.pos.xy + vec2f(fr * 5.588238, fr * 1.618034), vec2f(0.06711056, 0.00583715))));
    let L = R.sunMap.xyz;
    let cs = dot(rd, L);
    let amb = 0.5 * R.sh[0].xyz + 0.25 * (R.sh[1].xyz + R.sh[2].xyz);
    let n = 40;
    let len = t1 - bx.x;
    var Tr = 1.0; var acc = vec3f(0.0);
    let G = cbC.glow;
    let ext0 = max(abs(rd.y), 0.02);
    for (var s = 0; s < n; s++) {
      // steps denser near the entry (the edge facing the eye carries the detail)
      let f0 = (f32(s) + jit) / f32(n);
      let t = bx.x + len * f0 * (0.4 + 0.6 * f0);
      let dt = len * (0.4 + 1.2 * f0) / f32(n);
      let P = ro + rd * t;
      let d = cbDen(P, 0);
      let sig = d.x + d.y;
      if (sig < 1e-6) { continue; }
      // the sun through the cell: five taps growing toward it (coarse density), the multiple scattering of a thick cloud
      // as three octaves (Wrenninge 2013: a, b, c = 0.5)
      var od = 0.0; var ts = 40.0;
      for (var k = 0; k < 4; k++) { let Q = P + L * ts; let dq = cbDen(Q, 1); od += (dq.x + dq.y) * ts * 1.1; ts *= 3.2; }
      let sunC = mix(sunAt(P.y, L.y), R.sunCol.rgb, R.sunMap.w);   // (at night the moon: the scene's own light)
      var ms = 0.0; var aa = 1.0; var bb = 1.0; var gg = 1.0;
      for (var k = 0; k < 4; k++) { ms += aa * exp(-od * bb) * (0.6 * hg(cs, 0.75 * gg) + 0.4 * hg(cs, -0.25 * gg)); aa *= 0.5; bb *= 0.5; gg *= 0.5; }
      // (v129) a fourth octave (deep inside a thick tower the light that diffused in keeps it grey, not black), and the
      // powder term (Schneider 2015): a thin edge seen away from the sun has little cloud to scatter back from, so it is
      // darker than the dense body; toward the sun it is the silver lining and stays bright
      let pw = 1.0 - exp(-d.x * 500.0);
      ms *= mix(1.0, 0.35 + 0.65 * pw, 0.5 - 0.5 * cs);
      // the sky's light from above, less deep in the cloud and under its base (the base dark, the top bright);
      // rain lit like the cloud's base, a little less (its drops forward-scatter)
      let hu = clamp((P.y - cbC.c[0].z) / (cbC.c[0].w - cbC.c[0].z), 0.0, 1.0);
      let ambK = select(0.22 + 0.25 * exp(-max(cbC.c[0].z - P.y, 0.0) / 1500.0), 0.3 + 0.9 * hu, P.y > cbC.c[0].z);
      let rf = d.y / max(sig, 1e-6);
      // the sky's light reaching in from above: two coarse taps up (the outer bumps lit, the folds between in shade)
      let du = cbDen(P + vec3f(0.0, 250.0, 0.0), 1).x * 400.0;
      // (v129) a tower's side sees half the sky whatever lies above it: the up tap only takes the folds down to 0.45
      // (v127 took every point under cloud to 0.25 of an already dim base share: the sides went black, marbled where
      // the noise thinned them). The light that diffuses through a few hundred metres of cloud from the sunlit faces
      // (albedo 0.999: it is not lost, it spreads) is the floor term, falling slowly with the optical depth to the sun.
      let aoU = mix(0.45, 1.0, exp(-du * 0.15));
      let ambK2 = select(ambK, 0.55 + 0.6 * hu, P.y > cbC.c[0].z);
      let dif = 0.16 * exp(-od * 0.02) * smoothstep(-0.05, 0.1, L.y + 0.1);
      let Ls = sunC * (ms * 2.0 + dif) + amb * mix(ambK2 * aoU, 0.6, rf) * 1.6;
      let alb = mix(0.98, 0.9, d.y / max(sig, 1e-6));
      let a = 1.0 - exp(-sig * dt);
      acc += Tr * a * Ls * alb;
      // the flash's light inside the cloud: a source at G spread by the volume's multiple scattering (falls off over
      // about a kilometre) [estimate]
      if (G.w > 0.0) { let r = length(P - G.xyz); glow += Tr * a * exp(-r / 900.0) / (1.0 + r * r / 2.0e6); }
      Tr *= 1.0 - a;
      if (Tr < 0.01) { break; }
    }
    cur = vec4f(acc, Tr);
  }
  // accumulate: 85% history where it is valid (the march's jitter averages over about 7 frames)
  if (hist.a >= 0.0) { o.c = mix(hist, cur, 0.15); } else { o.c = cur; }
  o.g = vec4f(glow, 0.0, 0.0, 1.0);
  return o;
}
`;
// ---- the composite's part: bindings 11 (cell light + transmittance), 12 (glow), 13 (SUF)
export const stormCompositeLib = /* wgsl */`
@group(0) @binding(11) var stormT: texture_2d<f32>;
@group(0) @binding(12) var glowT: texture_2d<f32>;
@group(0) @binding(13) var<uniform> cbC: SUF;
` + CELL_LIB + /* wgsl */`
// the cell over the scene (only where the scene lies past the cell's bounding cylinder) and its flash glow
fn stormApply(c0: vec3f, ro: vec3f, rd: vec3f, dS: f32, uv: vec2f) -> vec3f {
  var c = c0;
  if (cbC.c[3].y < 0.5) { return c; }
  let bx = cbBox(ro, rd);
  if (bx.y <= bx.x || dS < bx.x) { return c; }
  let s = textureSampleLevel(stormT, ls, uv, 0.0);
  c = c * s.a + s.rgb;
  if (cbC.glow.w > 0.0) { c += textureSampleLevel(glowT, ls, uv, 0.0).r * cbC.glow.w * cbC.col.rgb * 0.08; }
  return c;
}
// the channel's light at a point in the air, all directions (for the fog, the rain and the rain's veil it lights)
fn ltIso(p: vec3f) -> vec3f {
  let J = R.lt[0].w; let Jd = R.lt[1].w;
  if (J <= 0.0 && Jd <= 0.0) { return vec3f(0.0); }
  var E = 0.0;
  if (J > 0.0) {
    let A = R.lt[0].xyz; let B = R.lt[1].xyz; let ab = B - A; let len = max(length(ab), 1.0); let u = ab / len;
    let s = dot(p - A, u); let d = max(length(p - A - u * s), 3.0);
    E += J * (atan((len - s) / d) - atan(-s / d)) / d;
  }
  if (Jd > 0.0) { let G = R.lt[2].xyz; E += Jd / (dot(G - p, G - p) + R.lt[2].w * R.lt[2].w); }
  return R.lt[3].rgb * E;
}
// the sky's low deck lit from under by the channel: the deck's base (WU deck base, its cover) at the ray, irradiance from
// the channel below it as a half-infinite line (J pi / 2 d), seen as a diffuse reflector (albedo 0.9 / pi)
fn deckGlow(ro: vec3f, rd: vec3f) -> vec3f {
  let J = R.lt[0].w;
  if (J <= 0.0 || rd.y <= 0.01 || X.deck.x <= 0.0) { return vec3f(0.0); }
  let t = (X.deck.y - ro.y) / rd.y;
  if (t <= 0.0) { return vec3f(0.0); }
  let P = ro + rd * t;
  let d = max(length(P - R.lt[0].xyz), 150.0);
  return R.lt[3].rgb * J * 0.45 * X.deck.x / d * exp(-t / 30000.0);
}
// the lightning channel: each segment's core (a line of width max(channel, 0.7 px), its pixel radiance J / (d * pixel
// angle) so its light and its look come from the same J) and two halos (scattering in the air and rain, and the lens),
// the strongest segment at each pixel (no beads at the joints); hidden where the scene is nearer
fn boltLine(px: vec2f, dS: f32, pixA: f32, mir: bool, stretch: f32) -> f32 {
  let n = min(select(u32(cbC.col.w), u32(cbC.inf.x), mir), ${NSEG}u);   // (crash fix: the count from the uniform capped at the arrays' size)
  var best = 0.0;
  for (var k = 0u; k < n; k++) {
    var A: vec4f; var B: vec4f;
    if (mir) { A = cbC.mir[2u * k]; B = cbC.mir[2u * k + 1u]; } else { A = cbC.seg[2u * k]; B = cbC.seg[2u * k + 1u]; }
    let a = A.xy; let ab = A.zw - A.xy;
    var dv = px - a; var abv = ab;
    if (mir) { dv.y /= stretch; abv.y /= stretch; }
    let t = clamp(dot(dv, abv) / max(dot(abv, abv), 1e-6), 0.0, 1.0);
    let dp = length(dv - abv * t);
    if (dp > 90.0) { continue; }
    let dist = mix(B.x, B.y, t);
    if (!mir && dist > dS * 1.01 && dS < 5e4) { continue; }
    let rad = B.z / (dist * pixA) * exp(-3.912 * dist / max(X.air.y, 50.0));   // (through the rain and fog veil: the visibility)
    let w = max(B.w / (dist * pixA), 0.7);
    let core = exp(-0.5 * dp * dp / (w * w)) / (2.5066 * w);
    let halo = 0.04 * exp(-dp / 5.0) / 10.0 + 0.008 * exp(-dp / 28.0) / 56.0;
    best = max(best, rad * (core + halo));
  }
  return best;
}
`;
// ---- the scene's part: the lightning's light (RU.lt), for the ground, the pier, the city
export const LT_LIB = /* wgsl */`
// the channel below the cloud base as a line light: irradiance from a uniform line of intensity J per metre, exact for
// the inverse square along the segment ((atan(b / d) - atan(a / d)) / d), with the cosine to the nearest point; the
// cloud base above it glowing as a broad diffuse source (falls off with distance squared beyond its radius). No shadows.
fn ltE(p: vec3f, n: vec3f) -> vec3f {
  let J = R.lt[0].w; let Jd = R.lt[1].w;
  if (J <= 0.0 && Jd <= 0.0) { return vec3f(0.0); }
  var E = 0.0;
  if (J > 0.0) {
    let A = R.lt[0].xyz; let B = R.lt[1].xyz; let ab = B - A; let len = max(length(ab), 1.0); let u = ab / len;
    let s = dot(p - A, u); let d = max(length(p - A - u * s), 3.0);
    let ang = (atan((len - s) / d) - atan(-s / d)) / d;
    let q = A + u * clamp(s, 0.0, len);
    // (v129) its shadows: one ray toward the channel's nearest point (where most of its light on p comes from) against
    // the pier and the robot, so the piles and the robot throw the flash's shadows on the sand. Flash frames only
    let lq = normalize(q - p); let nl = max(dot(n, lq), 0.0);
    var shq = 1.0;
    if (nl > 0.0 && length(q - p) < 8000.0) { let o = p + n * 0.05; shq = pierShadow(o, lq) * robotShadow(o, lq); }
    E += J * ang * nl * shq;
  }
  if (Jd > 0.0) {
    let G = R.lt[2].xyz; let r2 = dot(G - p, G - p) + R.lt[2].w * R.lt[2].w;
    E += Jd / r2 * (0.5 + 0.5 * max(dot(n, normalize(G - p)), 0.0));
  }
  return R.lt[3].rgb * E;
}
`;
