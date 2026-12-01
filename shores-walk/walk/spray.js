// (v123) Spray particles off the surf window's breakers: the Barrel Lab v2 emitters (lab_v2.js "emitters", v2_wgsl.js
// PSPAWN/PSIM/PRENDER) moved to the GPU and driven by the walk's own crest state (brkTex): per crest column and emitter
// the parametric section (breaker_wgsl.js) gives the spawn point and rate, so spray comes off the throwing lip, bursts
// where it lands, is thrown up over the collapse and off the bore, spits out of a closing tube and mist rises off the
// whitewater, all scaled by the column's own strength (the lidar bed under it). Droplets fly ballistic with drag, die in
// the sim's water (pk0); drawn as soft, velocity-stretched splats into the scene before the depth of field and TAA, soft
// against the scene's depth (its alpha), lit by the sun (Henyey-Greenstein forward scatter) and the sky.
import { paramLib } from './breaker_wgsl.js';
import { RU_STRUCT } from './scene_wgsl.js';

export async function makeSpray({ device, surf, RUbuf, Q }) {
  const NP = +(Q.get('sprayN') ?? 12288), NE = 6, STRIDE = 3;
  const NT = Math.ceil(surf.NX / STRIDE) * 2 * NE;
  const BU = GPUBufferUsage;
  const PB = device.createBuffer({ size: NP * 32, usage: BU.STORAGE | BU.COPY_DST });
  const CB = device.createBuffer({ size: 16, usage: BU.STORAGE | BU.COPY_DST });
  const UB = device.createBuffer({ size: 48, usage: BU.UNIFORM | BU.COPY_DST });
  const f = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v));
  const common = /* wgsl */`
const PI: f32 = 3.14159265; const G: f32 = 9.81;   // (v125: the last 1024 particles are the birds' dive splashes, their own ring)
const NX: u32 = ${surf.NX}u; const NZ: u32 = ${surf.NZ}u; const DX: f32 = ${f(surf.DX)}; const NP: u32 = ${NP}u;
struct Part { a: vec4f, b: vec4f };
struct SU { a: vec4f, w: vec4f, c: vec4f };   // (dt, time, seed, on), (wind xyz m/s, rate gain), (still water level, -, -, -)
fn rnd(s: ptr<function, u32>) -> f32 { *s = *s * 747796405u + 2891336453u; var w = ((*s >> ((*s >> 28u) + 4u)) ^ *s) * 277803737u; w = (w >> 22u) ^ w; return f32(w) / 4294967296.0; }
`;
  const spawn = common + paramLib + /* wgsl */`
@group(0) @binding(0) var<uniform> U: SU;
@group(0) @binding(1) var<storage, read_write> PA: array<Part>;
@group(0) @binding(2) var<uniform> SWU: array<vec4f, 3>;
@group(0) @binding(3) var brkT: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> CNT: array<atomic<u32>, 4>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= ${NT}u || U.a.w < 0.5 || SWU[1].z < 0.5) { return; }
  let e = i32(gid.x % ${NE}u); let s = i32((gid.x / ${NE}u) % 2u); let col = i32(gid.x / ${2 * NE}u) * ${STRIDE};
  let BA = textureLoad(brkT, vec2i(col, s * 2), 0); let BM = textureLoad(brkT, vec2i(col, s * 2 + 1), 0);
  if (BM.x < 0.5) { return; }
  let BC = textureLoad(brkT, vec2i(col, 4 + s * 2), 0); let BD = textureLoad(brkT, vec2i(col, 5 + s * 2), 0);
  let x0 = (f32(col) + 0.5) * DX;
  let sp = plState(BA.z, BA.w, BC.z, (BD.x - BA.y) / BA.z);
  let g = plGeom(sp, x0);
  let H = sp.H; let cb = 1.6 * sqrt(G * H); let sq = sqrt(G * H); let dz = f32(${STRIDE}) * DX; let be = sp.be;
  var uv = vec2f(0.0); var v = vec3f(0.0); var spread = 0.0; var kind = 0.0; var size = 0.5; var life = 1.0; var jit = 0.1; var rate = 0.0;
  let ui = g.cu + 0.6 * g.a;
  if (e == 0) {   // spray off the throwing lip
    if (g.cav > 0.2 && g.tau > 0.15 && g.post < 0.05) {
      let ft = PI - g.psT; let k = mix(0.6, 1.0, g.cav) * smoothstep(0.01, 0.45, g.cav); let bt = select(g.bl, g.bu, sin(ft) > 0.0) * k;
      uv = vec2f(g.cu + (g.a * k + 0.5 * g.thT) * cos(ft), g.cv + (bt + 0.5 * g.thT) * sin(ft));
      v = vec3f(cb * 1.05, -0.6 * sq * g.tau, 0.0); spread = 0.22; kind = 0.0; size = 0.6; life = 1.4; jit = 0.06 * H; rate = 2600.0 * H * dz * be * 0.8;
    }
  } else if (e == 1) {   // the touchdown splash-up
    if (sp.tl > sp.td - 0.1 && sp.tl < sp.td + 0.7 * sp.tc && be > 0.25) {
      uv = vec2f(ui, 0.04); v = vec3f(cb * 0.55, 1.6 * sq, 0.0); spread = 0.55; kind = 0.0; size = 0.7; life = 1.8; jit = 0.18 * H; rate = 12000.0 * H * dz * be;
    }
  } else if (e == 2) {   // thrown up over the collapsing whitewater
    if (g.post > 0.05 && g.bore < 0.5 && g.mh > 0.3 * g.A && be > 0.25) {
      uv = vec2f(g.mu - 0.1 * g.mw, 0.72 * g.mh); v = vec3f(cb * 0.75, 0.9 * sq, 0.0); spread = 0.55; kind = 0.0; size = 0.6; life = 1.6; jit = 0.25 * H; rate = 2400.0 * H * dz * be * (1.0 - g.bore);
    }
  } else if (e == 3) {   // off the rolling bore (and the spilling roller)
    if (g.mh > 0.12 * g.A) {
      uv = vec2f(g.mu + 0.3 * g.mw, 0.8 * g.mh); v = vec3f(cb * 0.95, 0.5 * sq, 0.0); spread = 0.6; kind = 0.0; size = 0.45; life = 1.0; jit = 0.15 * H;
      rate = 1500.0 * H * dz * (1.0 - g.bore) * (g.mh / max(g.A, 0.05));
    }
  } else if (e == 4) {   // spit: the closing tube blows spray out along the crest, toward the open shoulder
    if (g.post > 0.2 && g.post < 0.9 && be > 0.45) {
      uv = vec2f(g.cu, g.cv); v = vec3f(cb * 0.6, 0.15 * sq, select(1.0, -1.0, BD.w > 0.0) * 1.7 * cb); spread = 0.25; kind = 2.0; size = 0.6; life = 1.2; jit = 0.1 * H; rate = 3500.0 * H * dz * be;
    }
  } else {   // mist rising off the whitewater
    if (g.mh > 0.3 * g.A && g.bore < 0.7) {
      uv = vec2f(g.mu - 0.2 * g.mw, 0.9 * g.mh); v = vec3f(cb * 0.7, 0.6, 0.0); spread = 0.5; kind = 1.0; size = 0.9; life = 3.0; jit = 0.3 * H; rate = 120.0 * H * dz;
    }
  }
  rate *= BM.x * U.w.w;
  if (rate <= 0.0) { return; }
  var sd = gid.x * 9781u + u32(U.a.z) * 6271u + 1u;
  let n = min(u32(floor(rate * U.a.x + rnd(&sd))), 24u);
  if (n == 0u) { return; }
  let head = atomicAdd(&CNT[0], n);
  let uOff = g.uc + 0.7071 * g.wf;
  for (var k = 0u; k < n; k++) {
    let xa = x0 + (rnd(&sd) - 0.5) * dz;
    let ly = BA.x + (uv.x - uOff) * H;
    let y = BA.y + (uv.y + 0.05 * g.A) * H;
    let j3 = (vec3f(rnd(&sd), rnd(&sd), rnd(&sd)) - 0.5) * jit;
    let pxz = SWU[0].xy + SWU[0].zw * (xa + j3.z) + SWU[1].xy * (ly + j3.x);
    let pos = vec3f(pxz.x, y + j3.y, pxz.y);
    let spd = length(v) * spread;
    let dir = normalize(vec3f(rnd(&sd), rnd(&sd), rnd(&sd)) * 2.0 - 1.0 + vec3f(1e-4));
    let vl = v * (0.75 + 0.5 * rnd(&sd)) + dir * spd * pow(rnd(&sd), 0.5);
    let vw = SWU[1].xy * vl.x + SWU[0].zw * vl.z;
    let lf = life * (0.5 + rnd(&sd));
    let sz = clamp(size * (0.4 + 0.6 * rnd(&sd)), 0.0, 0.999);
    PA[(head + k) % (NP - 1024u)] = Part(vec4f(pos, lf), vec4f(vw.x, vl.y, vw.y, kind + sz));
  }
}
`;
  const sim = common + /* wgsl */`
@group(0) @binding(0) var<uniform> U: SU;
@group(0) @binding(1) var<storage, read_write> PA: array<Part>;
@group(0) @binding(2) var<uniform> SWU: array<vec4f, 3>;
@group(0) @binding(3) var pk0: texture_2d<f32>;
fn etaAt(p: vec2f) -> vec2f {   // (sim surface height, inside the window 0/1)
  let d = p - SWU[0].xy; let l = vec2f(dot(d, SWU[0].zw), dot(d, SWU[1].xy)) / DX - 0.5;
  if (l.x < 0.0 || l.y < 0.0 || l.x > f32(NX) - 2.0 || l.y > f32(NZ) - 2.0) { return vec2f(-1e3, 0.0); }
  let i = vec2i(floor(l)); let t = l - floor(l);
  let a = textureLoad(pk0, i, 0).x; let b = textureLoad(pk0, i + vec2i(1, 0), 0).x; let c = textureLoad(pk0, i + vec2i(0, 1), 0).x; let e = textureLoad(pk0, i + vec2i(1, 1), 0).x;
  return vec2f(mix(mix(a, b, t.x), mix(c, e, t.x), t.y), 1.0);
}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= NP) { return; }
  var p = PA[i];
  if (p.a.w <= 0.0) { return; }
  let dt = U.a.x;
  let kind = floor(p.b.w); let size = fract(p.b.w);
  if (kind == 5.0) { PA[i] = Part(vec4f(p.a.xyz + U.w.xyz * 0.015 * U.a.x, p.a.w - U.a.x), p.b); return; }   // (v130: a dive's foam patch: it lies on the water, drifting a little with the wind)
  // drag toward the wind: big drops barely feel it, mist rides it
  let kd = select(select(select(0.25, 2.2, kind == 1.0), 0.9, kind == 2.0), 1.6, kind == 3.0) * (1.2 - size);
  let rel = U.w.xyz - p.b.xyz;
  var v = p.b.xyz + (vec3f(0.0, -G * select(1.0, 0.25, kind == 1.0), 0.0) + rel * kd * (0.4 + 0.6 * min(length(rel) / 8.0, 1.5))) * dt;
  let x = p.a.xyz + v * dt;
  var life = p.a.w - dt;
  let et = etaAt(x.xz);
  if (et.y < 0.5) { if (kind < 3.5 || x.y < U.c.x - 3.0) { life = 0.0; } }   // (v125: kind 4, the birds' dive splashes, also flies outside the window; under the surface the depth test hides it, its life ends it (a swell trough is below the still level))
  else if (x.y < et.x) { if (kind != 1.0) { life = 0.0; } else { v = vec3f(v.x * 0.5, max(v.y, 0.3), v.z * 0.5); } }
  PA[i] = Part(vec4f(x, life), vec4f(v, p.b.w));
}
`;
  const render = RU_STRUCT + common + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<storage, read> PA: array<Part>;
@group(0) @binding(2) var DEP: texture_2d<f32>;
struct VO { @builtin(position) pos: vec4f, @location(0) q: vec2f, @location(1) col: vec4f, @location(2) dist: f32, @location(3) soft: f32 };
fn hh2(p: vec2f) -> f32 { var p3 = fract(vec3f(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
fn vn2(p: vec2f) -> f32 { let i = floor(p); let f = p - i; let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hh2(i), hh2(i + vec2f(1.0, 0.0)), u.x), mix(hh2(i + vec2f(0.0, 1.0)), hh2(i + vec2f(1.0, 1.0)), u.x), u.y); }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var o: VO;
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0); o.q = vec2f(0.0); o.col = vec4f(0.0); o.dist = 0.0; o.soft = 1.0;
  let p = PA[ii];
  if (p.a.w <= 0.0 || R.mode.x > 0.5) { return o; }
  let kind = floor(p.b.w); let size = fract(p.b.w);
  var cs = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let corner = cs[vi];
  let rel = p.a.xyz - R.camPos.xyz;
  let zf = dot(rel, R.camFwd.xyz);
  if (zf < 0.05) { return o; }
  let th = R.camRight.w; let asp = R.camUp.w;
  var r = select(select(select(select(0.035, 0.45, kind == 1.0), 0.09, kind == 2.0), 0.18, kind == 3.0), 0.085, kind == 4.0) * (0.5 + size);
  if (kind == 5.0) { return o; }   // (v130: a dive's foam patch is drawn by vsDec/fsDec)
  if (kind == 1.0 || kind == 3.0) { r *= 1.0 + 1.5 * clamp(1.0 - p.a.w / 3.0, 0.0, 1.0); }
  let pixel = 2.0 * zf * th / R.res.y;
  let rPix = r;
  r = max(r, pixel * 1.2);
  let vel = p.b.xyz;
  let vs2 = vec2f(dot(vel, R.camRight.xyz), dot(vel, R.camUp.xyz));
  let stretch = select(1.0, clamp(1.0 + length(vs2) * 0.02 / r, 1.0, 5.0), kind == 0.0 || kind == 2.0 || kind == 4.0);
  let ax = select(vec2f(1.0, 0.0), normalize(vs2), length(vs2) > 1e-3);
  let off = (ax * corner.x * stretch + vec2f(-ax.y, ax.x) * corner.y) * r;
  let wp = p.a.xyz + R.camRight.xyz * off.x + R.camUp.xyz * off.y;
  let rw = wp - R.camPos.xyz; let z2 = dot(rw, R.camFwd.xyz);
  o.pos = vec4f(dot(rw, R.camRight.xyz) / (z2 * th * asp) - 2.0 * R.uw.x / R.res.x, dot(rw, R.camUp.xyz) / (z2 * th) + 2.0 * R.uw.y / R.res.y, 0.5, 1.0);
  o.q = corner; o.dist = length(rel); o.soft = r;
  let L = R.sunMap.xyz;
  let mu = dot(normalize(rel), L);
  let gq = 0.72; let ph = (1.0 - gq * gq) / (4.0 * PI * pow(1.0 + gq * gq - 2.0 * gq * mu, 1.5));
  let amb = (R.sh[0].xyz + R.sh[1].xyz + R.sh[2].xyz) / 3.0;   // (v125: RU.sh holds three sky colours since v120 (up, sunward, away); the old (sh[0].x, sh[1].x, sh[2].x) mixed their red channels into a green)
  let lit = R.sunCol.rgb * max(L.y, 0.0) * (ph * 4.0 * PI * 0.5 + 0.25) + amb * 1.05;
  let fade = smoothstep(0.0, 0.35, p.a.w);
  // (sub-pixel drops spread their coverage over the pixel they are held to)
  var a = select(select(select(select(0.75, 0.035, kind == 1.0), 0.32, kind == 2.0), 0.03, kind == 3.0), 0.85, kind == 4.0) * fade / stretch * min(1.0, (rPix / r) * (rPix / r) * 1.5 + select(0.08, 0.45, kind == 4.0));   // (v130: a dive's crown: sheet fragments that stay visible as a white burst far off)
  a *= smoothstep(0.4, 2.5, zf);
  o.col = vec4f(lit * a, a);
  return o;
}
@fragment fn fs(v: VO) -> @location(0) vec4f {
  let r2 = dot(v.q, v.q);
  if (r2 > 1.0) { discard; }
  let d = abs(textureLoad(DEP, vec2i(v.pos.xy), 0).w);   // (v125: the scene's alpha is negative on water; read as a distance)
  let g = exp(-r2 * 3.0);
  let soft = clamp((d - v.dist) / max(v.soft * 1.5, 0.05), 0.0, 1.0);
  return v.col * g * soft;
}
// (v130) a dive's foam patch, its own pass over the birds' ring only (in the splats' shader it slowed every splat): a
// camera-facing square round the patch, and per pixel the scene's own water under it
@vertex fn vsDec(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var o: VO;
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0); o.q = vec2f(0.0); o.col = vec4f(0.0); o.dist = 0.0; o.soft = 1.0;
  let p = PA[ii];
  if (p.a.w <= 0.0 || R.mode.x > 0.5) { return o; }
  let kind = floor(p.b.w); let size = fract(p.b.w);
  if (kind != 5.0) { return o; }
  var cs = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let corner = cs[vi];
  let th = R.camRight.w; let asp = R.camUp.w;
  let L0 = select(9.0, 6.0, size < 0.8); let ag = L0 - p.a.w;
  let rad = (0.45 + 1.3 * (1.0 - exp(-ag / 1.6))) * size;
  let rb = rad * 1.25 + 0.8;
  let wp5 = p.a.xyz + (R.camRight.xyz * corner.x + R.camUp.xyz * corner.y) * rb;
  let rw5 = wp5 - R.camPos.xyz; let z5 = dot(rw5, R.camFwd.xyz);
  if (z5 < 0.1) { return o; }
  o.pos = vec4f(dot(rw5, R.camRight.xyz) / (z5 * th * asp) - 2.0 * R.uw.x / R.res.x, dot(rw5, R.camUp.xyz) / (z5 * th) + 2.0 * R.uw.y / R.res.y, 0.5, 1.0);
  let L5 = R.sunMap.xyz; let amb5 = (R.sh[0].xyz + R.sh[1].xyz + R.sh[2].xyz) / 3.0;
  // (packed in the splat outputs: q the centre's xz, dist its
  // height, soft -1 - age, col.a the radius, negative for the 6 s patch)
  o.col = vec4f(R.sunCol.rgb * max(L5.y, 0.0) * 0.85 + amb5 * 1.1, select(rad, -rad, size < 0.8));
  o.q = p.a.xz; o.dist = p.a.y; o.soft = -1.0 - ag;
  return o;
}
@fragment fn fsDec(v: VO) -> @location(0) vec4f {
  let dw = textureLoad(DEP, vec2i(v.pos.xy), 0).w;
  if (dw >= 0.0) { discard; }   // (the scene's alpha is negative on water only)
  let ndc = vec2f((v.pos.x + R.uw.x) / R.res.x * 2.0 - 1.0, 1.0 - (v.pos.y + R.uw.y) / R.res.y * 2.0);
  let rd = normalize(R.camFwd.xyz + R.camRight.xyz * ndc.x * R.camRight.w * R.camUp.w + R.camUp.xyz * ndc.y * R.camRight.w);
  let P = R.camPos.xyz + rd * (-dw);
  if (abs(P.y - v.dist) > 1.5) { discard; }
  let ag = -v.soft - 1.0; let rad = abs(v.col.a); let left = select(9.0, 6.0, v.col.a < 0.0) - ag;
  let d = P.xz - v.q;
  let pix = -dw * 2.0 * R.camRight.w / R.res.y;
  let n1 = vn2(d * 2.2 + v.q * 7.0); let n2 = vn2(d * 7.0 + 3.1); let n3 = vn2(d * 19.0 + 9.7);
  let r = length(d) / rad + (n1 - 0.5) * 0.45;
  var a = 1.0 - smoothstep(0.75, 1.0, r);
  // dense and white at first, then thinning to lace from the middle outward, bubbles fine-grained
  let lace = smoothstep(1.5, 6.0, ag);
  a *= mix(1.0, smoothstep(0.35, 0.65, n2 * 0.7 + n3 * 0.3 + 0.25 * (1.0 - r)), lace);
  a *= mix(1.0, 0.75 + 0.25 * n3, smoothstep(0.02, 0.006, pix));
  a *= smoothstep(0.0, 1.5, left) * 0.92;
  if (a < 0.004) { discard; }
  return vec4f(v.col.rgb * (0.85 + 0.15 * n2) * a, a);

}
`;
  const mod = (c, l) => device.createShaderModule({ code: c, label: l });
  const blendT = [{ format: 'rgba16float', writeMask: GPUColorWrite.RED | GPUColorWrite.GREEN | GPUColorWrite.BLUE,
    blend: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } } }];
  const [pSpawn, pSim, pDraw, pDec] = await Promise.all([
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: mod(spawn, 'spray spawn'), entryPoint: 'main' } }),
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: mod(sim, 'spray sim'), entryPoint: 'main' } }),
    device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: mod(render, 'spray draw'), entryPoint: 'vs' },
      fragment: { module: mod(render, 'spray draw'), entryPoint: 'fs', targets: [{ format: 'rgba16float', writeMask: GPUColorWrite.RED | GPUColorWrite.GREEN | GPUColorWrite.BLUE,
        blend: { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } } }] },
      primitive: { topology: 'triangle-list' } }),
    device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: mod(render, 'spray decal'), entryPoint: 'vsDec' },
      fragment: { module: mod(render, 'spray decal'), entryPoint: 'fsDec', targets: blendT }, primitive: { topology: 'triangle-list' } }),
  ]);
  const gSpawn = device.createBindGroup({ layout: pSpawn.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: UB } }, { binding: 1, resource: { buffer: PB } }, { binding: 2, resource: { buffer: surf.swu } }, { binding: 3, resource: surf.brkTex.createView() }, { binding: 4, resource: { buffer: CB } }] });
  const gSim = device.createBindGroup({ layout: pSim.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: UB } }, { binding: 1, resource: { buffer: PB } }, { binding: 2, resource: { buffer: surf.swu } }, { binding: 3, resource: surf.pk0.createView() }] });
  let depTex = null, gDraw = null, gDec = null, seed = 1;
  const S = { on: Q.get('spray') !== '0', gain: +(Q.get('sprayK') ?? 1), NP, PB, CB, levFn: null };   // (v125: PB, CB for the birds' splashes; levFn the still level)
  // per frame: step the particles by dt (0 when frozen), before the scene pass
  S.step = (enc, dt, time) => {
    if (!S.on) return;
    device.queue.writeBuffer(UB, 0, new Float32Array([Math.min(dt, 0.05), time, seed++, dt > 0 ? 1 : 0, 0, 0, 0, S.gain, S.levFn ? S.levFn() : 0.77, 0, 0, 0]));
    if (!(dt > 0)) return;
    const cp = enc.beginComputePass();
    cp.setPipeline(pSim); cp.setBindGroup(0, gSim); cp.dispatchWorkgroups(Math.ceil(NP / 256));
    cp.setPipeline(pSpawn); cp.setBindGroup(0, gSpawn); cp.dispatchWorkgroups(Math.ceil(NT / 64));
    cp.end();
  };
  // a still frame's spray: clear, then spawn and fly for secs from the crest as it is now (the sim held)
  S.prime = async (secs) => {
    if (!S.on) return; S.reset();
    for (let k = 0; k < Math.round(secs * 60); k++) { const enc = device.createCommandEncoder(); S.step(enc, 1 / 60, k / 60); device.queue.submit([enc.finish()]); }
    device.queue.writeBuffer(UB, 0, new Float32Array([0, 0, seed, 0, 0, 0, 0, S.gain, S.levFn ? S.levFn() : 0.77, 0, 0, 0]));
    await device.queue.onSubmittedWorkDone();
  };
  // (v130) run the particles on for secs from a frozen crest (a still frame some time after a dive's splash)
  S.advance = async (secs) => {
    if (!S.on) return;
    for (let k = 0; k < Math.round(secs * 60); k++) { const enc = device.createCommandEncoder(); S.step(enc, 1 / 60, k / 60); device.queue.submit([enc.finish()]); }
    device.queue.writeBuffer(UB, 0, new Float32Array([0, 0, seed, 0, 0, 0, 0, S.gain, S.levFn ? S.levFn() : 0.77, 0, 0, 0]));
    await device.queue.onSubmittedWorkDone();
  };
  S.put = (k, a) => device.queue.writeBuffer(PB, k * 32, new Float32Array(a));   // (v130 test: write particle k)
  S.reset = () => { device.queue.writeBuffer(PB, 0, new Float32Array(NP * 8)); };
  // after the scene pass: the scene's depth copied, then the splats drawn over it
  S.draw = (enc, sceneTex) => {
    if (!S.on) return;
    if (!depTex || depTex.width !== sceneTex.width || depTex.height !== sceneTex.height) {
      depTex?.destroy();
      depTex = device.createTexture({ size: [sceneTex.width, sceneTex.height], format: 'rgba16float', usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING });
      gDraw = device.createBindGroup({ layout: pDraw.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: RUbuf } }, { binding: 1, resource: { buffer: PB } }, { binding: 2, resource: depTex.createView() }] });
      gDec = device.createBindGroup({ layout: pDec.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: RUbuf } }, { binding: 1, resource: { buffer: PB } }, { binding: 2, resource: depTex.createView() }] });
    }
    enc.copyTextureToTexture({ texture: sceneTex }, { texture: depTex }, [sceneTex.width, sceneTex.height]);
    const rp = enc.beginRenderPass({ colorAttachments: [{ view: sceneTex.createView(), loadOp: 'load', storeOp: 'store' }] });
    rp.setPipeline(pDraw); rp.setBindGroup(0, gDraw); rp.draw(6, NP);
    rp.setPipeline(pDec); rp.setBindGroup(0, gDec); rp.draw(6, 1024, 0, NP - 1024); rp.end();   // (v130: the birds' ring: dive foam patches)
  };
  return S;
}
