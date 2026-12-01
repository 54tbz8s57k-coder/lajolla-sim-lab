// (v125) Brown pelicans and gulls in 3D (plan M3), driven by datasets/creature_daily_movement.json. Only the five in3d
// species: brown pelican, western, Heermann's, California and ring-billed gull.
//
// CPU (a director, every 2 s): how many of each species are here by date and hour (local count x monthly index x the
// hour's relative abundance, the dataset's hours moved to the date's real sunrise and sunset), how many fly (airborne
// fraction), and where (the dataset's "where" and "activity" text read for places: cliff roosts, wet sand, the pier
// rail, lifeguard towers, Kellogg Park, water outside the break; lines along the shore, foraging bouts, wave-slope
// soaring, beach patrols, cliff soaring). Birds live in groups of up to 32 (a flock with a route and formation, or a
// perch site with one spot per bird); the director moves flock anchors along their routes and picks dives.
// GPU (compute, every frame): each bird's flight. Formation slots (single-file lines, echelons, Vs; loose for gulls)
// with spacing and wobble, steering with banking, a flap/glide energy cycle tuned to the dataset's glide fractions and
// wingbeat rates (ground effect lowers the cost when skimming, the air rising ahead of a swell face lowers it more,
// formation followers 13% less), the flap bout passed back down a line 0.3-0.5 s per bird, the height held over the
// actual sea surface (the refracted swell, the surf window's sim inside it). Landing, standing, walking, being flushed
// by the walker, taking off; plunge dives with a splash into the spray system. Then the draw lists (near meshes, far
// impostors, ground shadows from the scene's depth, mirror images on the water).
// Research: skim 0.33 m (Hainsworth 1988 via Stokes & Lucas 2021); wave-slope soaring about 0.5-2 m over the swell
// face, filmed at La Jolla (Stokes & Lucas 2021, CC BY 4.0); 12 m/s; formation saves 11-14% (Weimerskirch 2001); dives
// start under 18 m (Arnqvist 1992). Local counts are estimates (below).
import { buildBirdMeshes } from './birds_mesh.js';
import { RU_STRUCT } from './scene_wgsl.js';

export const BIRD_SPECIES = ['brown_pelican', 'western_gull', 'heermanns_gull', 'california_gull', 'ring_billed_gull'];
// birds of each species in the map at its daily peak in its peak month [estimate: pelicans up to about 150 (La Jolla
// maximum 26 Dec 1998, Atlas); gulls "several hundred" (Atlas counts nearby: 775 western, 560 Heermann's, 1430
// California at Torrey Pines; 40 ring-billed at La Jolla in May)]
const LOCAL = [150, 300, 120, 200, 80];
const JUV = [0.2, 0.25, 0.2, 0.25, 0.3];   // share in juvenile or first-year plumage [estimate]
const SPAN = [2.1, 1.4, 1.3, 1.3, 1.2];
const NG = 48, GS = 32, NB = NG * GS;

const f = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v));
const clamp = (x, a, b) => Math.min(Math.max(x, a), b);

export async function makeBirds({ device, RUbuf, surf, phTex, PH, MSL, groundH, lev, pier, city, spray, skyView, samp, Q, ROOT, sunPosition, utcMsOf, state, bot }) {
  const data = await (await fetch(ROOT + 'datasets/creature_daily_movement.json', { cache: 'no-store' })).json();
  const SP = BIRD_SPECIES.map((id) => data.species.find((s) => s.id === id));
  const mesh = buildBirdMeshes();
  const BU = GPUBufferUsage;
  const SNP = spray ? spray.NP : 16;
  const dummyPB = spray ? null : device.createBuffer({ size: 64 * 32, usage: BU.STORAGE });
  const dummyCB = spray ? null : device.createBuffer({ size: 16, usage: BU.STORAGE });
  const SB = [0, 1].map(() => device.createBuffer({ size: NB * 5 * 16, usage: BU.STORAGE | BU.COPY_DST | BU.COPY_SRC }));
  const CF = device.createBuffer({ size: (NB * 5 + NG * 4) * 16, usage: BU.STORAGE | BU.COPY_DST });
  const UB = device.createBuffer({ size: 64, usage: BU.UNIFORM | BU.COPY_DST });
  const LIST = device.createBuffer({ size: NB * 6 * 4, usage: BU.STORAGE });
  const ARGS = device.createBuffer({ size: 6 * 16, usage: BU.STORAGE | BU.INDIRECT | BU.COPY_DST });
  const MESH = device.createBuffer({ size: mesh.data.byteLength, usage: BU.STORAGE | BU.COPY_DST });
  device.queue.writeBuffer(MESH, 0, mesh.data);
  const RB = device.createBuffer({ size: NB * 5 * 16, usage: BU.MAP_READ | BU.COPY_DST });
  const cfg = new Float32Array((NB * 5 + NG * 4) * 4);
  const IMP_PX = +(Q.get('birdImp') ?? 14);

  // ---------------------------------------------------------------- WGSL
  const common = /* wgsl */`
const PI: f32 = 3.14159265; const GR: f32 = 9.81;
const NB: u32 = ${NB}u; const GS: u32 = ${GS}u; const NG: u32 = ${NG}u;
const MSL: f32 = ${f(MSL)};
const PHO = vec2f(${f(PH.X0)}, ${f(PH.Z0)}); const PHC: f32 = ${f(PH.cell)}; const PHN = vec2i(${PH.nx}, ${PH.nz});
const SNX: f32 = ${f(surf.NX)}; const SNZ: f32 = ${f(surf.NZ)}; const SDX: f32 = ${f(surf.DX)};
struct BUt { a: vec4f, b: vec4f, c: vec4f, d: vec4f };   // (dt, time, seed, on), (walker xyz, walker on), (month 0-11, night 0-1, spray NP, imp px), (lev, -, -, -)
var<private> SPAN: array<f32, 5> = array<f32, 5>(2.1, 1.4, 1.3, 1.3, 1.2);
var<private> CRUISE: array<f32, 5> = array<f32, 5>(12.0, 11.0, 11.0, 11.0, 10.5);
var<private> FHZ: array<f32, 5> = array<f32, 5>(2.7, 2.5, 2.9, 2.7, 3.0);
var<private> GLIDE: array<f32, 5> = array<f32, 5>(0.45, 0.35, 0.35, 0.35, 0.35);
var<private> LEGH: array<f32, 5> = array<f32, 5>(0.3, 0.16, 0.15, 0.15, 0.14);
var<private> FLUSH: array<f32, 5> = array<f32, 5>(9.0, 4.5, 4.5, 4.5, 4.0);
fn h11(n: f32) -> f32 { return fract(sin(n * 12.9898 + 4.1414) * 43758.5453); }
fn vn1(x: f32) -> f32 { let i = floor(x); let t = x - i; let u = t * t * (3.0 - 2.0 * t); return mix(h11(i), h11(i + 1.0), u) * 2.0 - 1.0; }
fn scaleOf(sp: u32) -> f32 { return select(SPAN[sp] / 1.4, 1.0, sp == 0u); }
`;
  // the sea surface: swell.js / scene_wgsl.js waveAt without the swash, the surf window's sim surface blended in
  const seaLib = /* wgsl */`
struct Ph { s: vec2f, gA: vec2f, gB: vec2f, dep: f32 };
fn phAt(p: vec2f) -> Ph {
  let q = clamp((p - PHO) / PHC - 0.5, vec2f(0.0), vec2f(PHN - vec2i(2)));
  let i = vec2i(floor(q)); let f = q - vec2f(i);
  let a = textureLoad(phT, i, 0); let b = textureLoad(phT, i + vec2i(1, 0), 0);
  let c = textureLoad(phT, i + vec2i(0, 1), 0); let d = textureLoad(phT, i + vec2i(1, 1), 0);
  var o: Ph; let v = mix(mix(a, b, f.x), mix(c, d, f.x), f.y); o.s = v.xy; o.dep = v.z;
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
fn swellH(p: vec2f, tm: f32) -> vec2f {   // (height, still depth)
  let ph = phAt(p);
  let inPh = all(p > PHO + PHC) && all(p < PHO + vec2f(PHN) * PHC - PHC);
  let d = select(30.0, R.wat.x - (MSL - ph.dep), inPh);
  let edge = min(min(p.x - PHO.x, PHO.x + f32(PHN.x) * PHC - p.x), min(p.y - PHO.y, PHO.y + f32(PHN.y) * PHC - p.y));
  let fadeE = smoothstep(0.0, 300.0, edge);
  let sh = select(1.0, clamp(pow(30.0 / max(d, 0.4), 0.25), 1.0, 2.2), d < 30.0);
  let kA = max(length(ph.gA), 1e-4); let aRawA = 0.5 * R.wat.z * sh; let aA = min(aRawA, 0.39 * max(d, 0.0)) * fadeE;
  let brkA = smoothstep(0.62, 0.92, 2.0 * aRawA / max(d, 0.05));
  var eta = aA * profileW(ph.s.x - R.wat.w * tm, min(aA * kA * 3.0, 1.0), brkA * 1.6);
  let kB = max(length(ph.gB), 1e-4); let aRawB = 0.5 * R.wat2.x * sh; let aB = min(aRawB, 0.39 * max(d, 0.0)) * fadeE;
  let brkB = smoothstep(0.62, 0.92, 2.0 * aRawB / max(d, 0.05));
  eta += aB * profileW(ph.s.y - R.wat2.y * tm, min(aB * kB * 3.0, 1.0), brkB * 1.6);
  return vec2f(R.wat.x + eta, d);
}
fn swLoc(p: vec2f) -> vec2f { let d = p - SWU[0].xy; return vec2f(dot(d, SWU[0].zw), dot(d, SWU[1].xy)); }
fn seaH(p: vec2f, tm: f32) -> vec2f {
  var o = swellH(p, tm);
  if (SWU[1].z > 0.5) {
    let l = swLoc(p);
    let e = min(min(l.x, SNX * SDX - l.x), min(l.y, SNZ * SDX - l.y));
    let w = smoothstep(1.2, 4.2, e) * smoothstep(14.0, 8.0, o.y);
    if (w > 0.0) {
      let q = l / SDX - 0.5; let i = vec2i(floor(q)); let t = q - floor(q);
      let a = textureLoad(pk0, i, 0).x; let b = textureLoad(pk0, i + vec2i(1, 0), 0).x; let c = textureLoad(pk0, i + vec2i(0, 1), 0).x; let d = textureLoad(pk0, i + vec2i(1, 1), 0).x;
      o.x = mix(o.x, mix(mix(a, b, t.x), mix(c, d, t.x), t.y), w);
    }
  }
  return o;
}
`;
  // ---- the simulation
  const simCode = RU_STRUCT + common + seaLib + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<uniform> U: BUt;
@group(0) @binding(2) var<storage, read> SI: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> SO: array<vec4f>;
@group(0) @binding(4) var<storage, read> CF: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> LIST: array<u32>;
@group(0) @binding(6) var<storage, read_write> ARGS: array<atomic<u32>>;
@group(0) @binding(7) var phT: texture_2d<f32>;
@group(0) @binding(8) var pk0: texture_2d<f32>;
@group(0) @binding(9) var<uniform> SWU: array<vec4f, 3>;
struct Part { a: vec4f, b: vec4f };
@group(0) @binding(10) var<storage, read_write> SPA: array<Part>;
@group(0) @binding(11) var<storage, read_write> SCNT: array<atomic<u32>, 4>;
fn rnd(s: ptr<function, u32>) -> f32 { *s = *s * 747796405u + 2891336453u; var w = ((*s >> ((*s >> 28u) + 4u)) ^ *s) * 277803737u; w = (w >> 22u) ^ w; return f32(w) / 4294967296.0; }
fn yawDir(y: f32) -> vec3f { return vec3f(sin(y), 0.0, cos(y)); }
fn put(k: u32, i: u32) { let n = atomicAdd(&ARGS[k * 4u + 1u], 1u); LIST[k * NB + n] = i; }
// a splash where a plunging pelican hits the water: a crown thrown out and up, a narrow jet, into the spray particles
fn splash(p: vec3f, v: vec3f, sd0: u32) {
  if (U.c.z < 2048.0) { return; }   // (no spray system)
  // (v130) a plunging pelican (8-12 m/s) throws a crown of sheet and drops about 1-2 m high and as wide, and a jet
  // follows the cavity's collapse; then a white patch of bubbles and foam 1-3 m across lies on the water for several
  // seconds [heights and times: estimates from dive footage]. Crown and jet are spray particles (kind 4); the patch is
  // two decals on the water (kind 5: a disc drawn onto the scene's own water surface, growing and thinning to lace)
  let spd = length(v); let n = u32(clamp(220.0 + 30.0 * spd, 220.0, 620.0));
  let head = atomicAdd(&SCNT[1], n + 2u); var sd = sd0; let NR = 1024u; let base = u32(U.c.z) - NR;   // (the spray's last 1024 particles: the breakers' ring stops short of them)
  let kv = clamp(spd / 11.0, 0.6, 1.3);
  for (var k = 0u; k < n; k++) {
    let a = rnd(&sd) * 2.0 * PI; let jet = rnd(&sd) < 0.1;
    let r = select(0.2 + 0.25 * rnd(&sd), 0.06 * rnd(&sd), jet);
    let up = select(2.2 + 2.6 * rnd(&sd), 4.0 + 2.5 * rnd(&sd), jet) * kv;
    let out = select(0.9 + 1.6 * rnd(&sd), 0.25 * rnd(&sd), jet);
    let pos = p + vec3f(cos(a) * r, 0.03, sin(a) * r);
    let vel = vec3f(cos(a) * out, up, sin(a) * out) + vec3f(v.x, 0.0, v.z) * 0.12;
    let life = select(0.7 + 0.8 * rnd(&sd), 1.0 + 0.6 * rnd(&sd), jet);
    SPA[base + (head + k) % NR] = Part(vec4f(pos, life), vec4f(vel, 4.0 + clamp(0.35 + 0.64 * rnd(&sd), 0.0, 0.999)));
  }
  for (var k = 0u; k < 2u; k++) {   // the foam patch: the first lasts about 9 s, the second (smaller, offset) 6 s
    let o = vec3f(rnd(&sd) - 0.5, 0.0, rnd(&sd) - 0.5) * 0.6 * f32(k);
    SPA[base + (head + n + k) % NR] = Part(vec4f(p + o, select(9.0, 6.0, k == 1u)), vec4f(0.0, 0.0, 0.0, 5.0 + select(0.95, 0.6, k == 1u)));
  }
}
@compute @workgroup_size(64) fn sim(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x; if (i >= NB) { return; }
  var s0 = SI[i * 5u]; var s1 = SI[i * 5u + 1u]; var s2 = SI[i * 5u + 2u]; var s3 = SI[i * 5u + 3u]; var s4 = SI[i * 5u + 4u];
  let a0 = CF[i * 5u]; let a1 = CF[i * 5u + 1u]; let a2 = CF[i * 5u + 2u]; let a3 = CF[i * 5u + 3u]; let a4 = CF[i * 5u + 4u];
  let gi = i / GS; let slot = i % GS; let gb = NB * 5u + gi * 4u;
  let G0 = CF[gb]; let G1 = CF[gb + 1u]; let G2 = CF[gb + 2u]; let G3 = CF[gb + 3u];
  let sp = u32(a0.x); let seed = a0.z; let alive = a0.w > 0.5;
  let dt = U.a.x; let t = U.a.y; let tw = R.camPos.w;
  var mode = u32(s0.w);
  var p = s0.xyz; var v = s1.xyz;
  let task = u32(G1.w);   // 0 none, 1 flock, 2 perch
  let scl = scaleOf(sp); let span = SPAN[sp]; let legH = LEGH[sp] * scl;
  let vC = CRUISE[sp] * (0.95 + 0.1 * h11(seed * 7.1));
  let fz = FHZ[sp] * (0.95 + 0.1 * h11(seed * 3.3));
  var sd = u32(seed * 1e6) ^ (u32(U.a.z) * 2654435761u) ^ (i * 97u);
  let wd = normalize(R.wind.xy + vec2f(1e-4, 0.0));
  let faceWind = atan2(-wd.x, -wd.y);
  // ---- spawn and despawn
  if (mode == 0u) {
    if (alive && (dt > 0.0 || U.a.w > 1.5)) {
      if (a4.w < 0.5) {   // appear in place
        if (task == 2u) {
          let sit = a1.w > 0.5 && a1.w < 1.5;
          p = a1.xyz + vec3f(0.0, select(legH, 0.06 * scl, sit), 0.0); v = vec3f(0.0); mode = select(3u, 4u, sit);
          s3.x = select(faceWind, a3.x, a3.x < 50.0) + (h11(seed * 5.0) - 0.5) * 0.8; s4 = vec4f(0.0, 1.0, 0.0, 1.0); s2 = vec4f(0.0, 0.0, 2.0 + 10.0 * h11(seed), 0.0);
        } else if (task == 1u) {
          p = G0.xyz; v = G1.xyz; mode = 1u; s2 = vec4f(h11(seed * 9.0), 0.0, 0.0, -10.0); s4 = vec4f(0.0, 0.0, 0.0, 0.0);
        }
      } else { p = a4.xyz; v = normalize(vec3f(a1.x - a4.x, 0.0, a1.z - a4.z) + vec3f(1e-3, 0.0, 0.0)) * vC; mode = 1u; s2 = vec4f(0.5, 0.0, 0.0, -10.0); s4 = vec4f(0.0); }
      s3.w = a2.w;
    }
  }
  if (mode != 0u && dt > 0.0) {
    let sh = seaH(p.xz, tw); let surfY = sh.x; let overSea = sh.y > 0.3;
    s3.z = select(-1e4, surfY, overSea);
    // a new dive order
    let newDive = a2.w != s3.w && sp == 0u && mode == 1u;
    if (a2.w != s3.w && !(sp == 0u && mode == 1u)) { s3.w = a2.w; }
    if (newDive) { s3.w = a2.w; mode = 6u; }
    // ---- the steering target for flying modes
    var T = p; var VT = vec3f(0.0); var yT = p.y; var clr = 0.45; var lift = 0.0; var inForm = false; var skimMode = false;
    var leave = !alive;
    if (task == 1u && !leave) {
      // formation slot: forward f, right r of the anchor heading; leader at the anchor
      let fw = yawDir(G0.w); let rt = vec3f(fw.z, 0.0, -fw.x);
      let form = u32(G2.x); let along = G3.x; let across = G3.y;
      var off = vec3f(0.0); let k = f32(slot);
      if (form == 0u) { off = -fw * k * along + rt * vn1(t * 0.05 + seed * 9.0) * 0.6 * min(k, 3.0); }
      else if (form == 1u || form == 2u) { let sg = select(-1.0, 1.0, form == 1u); off = -fw * k * along + rt * sg * k * across; }
      else if (form == 3u) { let r = f32((slot + 1u) / 2u); let sg = select(1.0, -1.0, slot % 2u == 1u); off = -fw * r * along + rt * sg * r * across; }
      else { // loose: a spread cloud
        let q = vec3f(h11(seed * 1.3) - 0.5, h11(seed * 2.7) - 0.5, h11(seed * 4.1) - 0.5);
        off = fw * q.z * G3.x * 2.0 + rt * q.x * G3.y * 2.0 + vec3f(0.0, q.y * 6.0, 0.0);
        off += vec3f(vn1(t * 0.07 + seed * 13.0), 0.0, vn1(t * 0.06 + seed * 17.0)) * G3.y * 0.6;
      }
      // wobble: loose spacing and no fixed slot (Hainsworth 1988)
      off += fw * vn1(t * 0.31 + seed * 31.0) * 0.45 + rt * vn1(t * 0.23 + seed * 37.0) * 0.3;
      T = G0.xyz + off; VT = G1.xyz; inForm = form < 4u && slot > 0u;
      let cm = u32(G2.y);
      if (cm == 0u) { skimMode = true; clr = G2.z + 0.12 + vn1(t * 0.4 + seed * 5.0) * 0.05; yT = surfY + clr; }
      else if (cm == 1u) { skimMode = true; clr = G2.z * (0.6 + 0.8 * h11(seed * 8.0)) + 0.12; yT = surfY + clr; }
      else { yT = T.y + vn1(t * 0.2 + seed * 3.0) * 0.4; }
      lift = G2.w;
    }
    let perchP = a1.xyz + vec3f(0.0, legH, 0.0);
    let sitWater = a1.w > 0.5 && a1.w < 1.5;
    // ---- modes
    var flying = mode == 1u || mode == 2u || mode == 5u || mode == 6u || mode == 9u;
    var wantFlap = 0.0; var foldT = 0.0; var legT = 0.0; var ampMul = 1.0; var fMul = 1.0;
    if (mode == 3u || mode == 4u) {   // standing or floating
      foldT = 1.0; legT = select(1.0, 0.0, mode == 4u);
      if (mode == 4u) { p.y = surfY + 0.06 * scl; }
      // walk: a short step now and then, within the perch's radius (a rail: along it)
      s2.z -= dt;
      var tgt = a1.xz + vec2f(s2.x, s2.w);
      if (task == 1u || leave || (task == 2u && dot(p.xz - a1.xz, p.xz - a1.xz) > 25.0 * max(a3.y, 1.0))) {
        // take off (staggered) to join the flock, leave, or move to a far perch
        if (s2.z < -h11(seed * 2.0) * 4.0 || leave) { mode = 5u; s2 = vec4f(0.0, 1.0, 0.0, -1.0); }
      } else {
        if (s2.z < 0.0) {
          let r = a3.y * sqrt(rnd(&sd)); let an = rnd(&sd) * 2.0 * PI;
          var o = vec2f(cos(an), sin(an)) * r;
          if (a1.w > 1.5) { o = a3.zw * (rnd(&sd) - 0.5) * 2.0 * a3.y; }
          s2.x = o.x; s2.w = o.y; s2.z = 3.0 + 12.0 * rnd(&sd);
          tgt = a1.xz + o;
        }
        let dv = tgt - p.xz; let dl = length(dv);
        let ws = select(0.35, 0.25, sp == 0u) * scl;
        if (dl > 0.05 && mode == 3u) { let st = min(ws * dt, dl); p = vec3f(p.x + dv.x / dl * st, p.y, p.z + dv.y / dl * st); s4.z += dt * 2.0 * PI * 2.2; s3.x = atan2(dv.x, dv.y); }
        else { let fy = select(faceWind, a3.x, a3.x < 50.0) + vn1(t * 0.05 + seed * 3.0) * 0.6; s3.x = s3.x + (atan2(sin(fy - s3.x), cos(fy - s3.x))) * min(dt * 0.8, 1.0); }
        if (mode == 4u) { p = vec3f(p.x + (wd.x * 0.05) * dt, p.y, p.z + (wd.y * 0.05) * dt); }
        if (mode == 3u) { p.y = a1.y + legH; }
        // flushed by the walker, or a short flight now and then (gulls: about one per 5 min)
        let wk = U.b.xyz; let dw = length(wk - p);
        if ((U.b.w > 0.5 && dw < FLUSH[sp]) || (sp > 0u && rnd(&sd) < dt / 300.0)) {
          mode = 5u; s2 = vec4f(0.0, 1.0, 0.0, t + 8.0 + 14.0 * rnd(&sd));
          let aw = normalize(p.xz - wk.xz + vec2f(1e-3, 0.0)); s3.x = atan2(aw.x, aw.y);
        }
      }
      v = vec3f(0.0);
    } else if (mode == 8u) {   // under after a plunge, then up to float
      s2.z += dt; p.y = surfY - 0.35 + s2.z * 0.5; foldT = 0.8;
      if (s2.z > 0.8) { mode = 4u; s2 = vec4f(0.0, 0.0, -(3.0 + 6.0 * rnd(&sd)), 0.0); }
    } else if (mode == 7u) {   // plunge: wings swept back, near vertical
      foldT = 0.75; v = vec3f(v.x * exp(-2.0 * dt), v.y - GR * dt * 0.9, v.z * exp(-2.0 * dt));
      let tgt = vec2f(a2.x, a2.y); let dh = tgt - p.xz; v = vec3f(v.x + dh.x * dt, v.y, v.z + dh.y * dt);
      p += v * dt;
      if (p.y < surfY) { splash(vec3f(p.x, surfY, p.z), v, sd); mode = 8u; s2.z = 0.0; p.y = surfY - 0.3; v = vec3f(0.0); }
    }
    if (mode == 4u && task == 1u && s2.z < 0.0) {   // floating after a dive, the flock still out: back up
      s2.z += dt; if (s2.z > -0.01) { mode = 5u; s2 = vec4f(0.0, 1.0, 0.0, -1.0); }
    }
    flying = mode == 1u || mode == 2u || mode == 5u || mode == 6u || mode == 9u;
    if (flying) {
      var spdT = vC; var kp = 0.55; var landing = false;
      if (mode == 5u) {   // take off: strong flaps, climb, legs up
        s2.z += dt; ampMul = 1.25; fMul = 1.15; legT = 1.0 - smoothstep(0.3, 1.0, s2.z);
        let hd = yawDir(s3.x); let sp0 = length(v.xz);
        v = vec3f(hd.x * min(sp0 + 4.5 * dt, 8.0), min(v.y + 4.0 * dt, 2.5), hd.z * min(sp0 + 4.5 * dt, 8.0));
        p += v * dt; wantFlap = 1.0;
        if (s2.z > 1.3) { mode = select(1u, 9u, task == 2u && t < s2.w); s2.x = 0.7; }
      } else {
        if (leave) { T = a4.xyz;
          // (checker) an exit point near the walker: fly straight on away from the walker instead, so nobody vanishes in view
          if (length(a4.xz - R.camPos.xz) < 450.0) { let aw = normalize(p.xz - R.camPos.xz + vec2f(1e-3, 0.0)); T = vec3f(p.x + aw.x * 300.0, a4.y, p.z + aw.y * 300.0); }
          VT = normalize(vec3f(T.x - p.x, 0.0, T.z - p.z) + vec3f(1e-3, 0.0, 0.0)) * vC; yT = max(T.y, MSL + 8.0); }
        else if (mode == 6u) {   // to the dive point at the search height
          T = vec3f(a2.x, surfY + a2.z, a2.y); yT = T.y; VT = vec3f(0.0); spdT = 9.0; kp = 0.8;
          let dh = length(T.xz - p.xz);
          // over the spot, or just past it (it cannot hover): fold and drop
          let past = dot(T.xz - p.xz, v.xz) < 0.0 && dh < 12.0;
          if ((dh < 6.0 || past) && p.y > surfY + 1.5) { mode = 7u; v = vec3f(v.x * 0.5, -2.0, v.z * 0.5); }
        } else if (task == 2u) {
          if (mode == 9u) {   // flushed: circle off and come back
            let an = t * vC / 18.0 + seed * 6.0; T = perchP + vec3f(cos(an) * 18.0, 6.0 + 3.0 * h11(seed), sin(an) * 18.0); yT = T.y; VT = vec3f(-sin(an), 0.0, cos(an)) * vC * 0.8;
            if (t > s2.w) { mode = 1u; }
          } else {
            let dh = perchP.xz - p.xz; let dl = length(dh);
            if (dl < 14.0 && mode == 1u) { mode = 2u; }
            if (mode == 2u) { landing = true; }
            else { T = perchP + vec3f(0.0, 3.0, 0.0); yT = max(perchP.y + 3.0 + dl * 0.08, select(perchP.y, surfY + 2.0, overSea)); VT = vec3f(0.0); }
          }
        } else if (task == 1u) { }
        else { landing = false; leave = true; T = a4.xyz; yT = MSL + 10.0; }
        if (landing) {   // decelerate onto the spot, flare, legs out, hover flaps
          let d3 = perchP - p; let dl = length(d3);
          let vd = d3 / max(dl, 1e-3) * min(dl * 1.3 + 0.2, 8.0);
          v += (vd - v) * min(dt * 3.0, 1.0); p += v * dt; legT = smoothstep(4.0, 1.5, dl); ampMul = 0.7; fMul = 1.3;
          wantFlap = select(0.0, 1.0, dl < 3.0);
          if (dl < 0.15 || (sitWater && p.y < surfY + 0.1 && dl < 1.0)) { mode = select(3u, 4u, sitWater); p = select(perchP, vec3f(p.x, surfY + 0.06 * scl, p.z), sitWater); /* (checker) on water: touch down where it is, no sideways jump onto the spot */ v = vec3f(0.0); s2 = vec4f(0.0, 0.0, 1.0 + 4.0 * rnd(&sd), 0.0); s3.x = atan2(d3.x, d3.z); }
        } else {
          // cruise steering: toward the target point at the target velocity, height from the altitude law
          var vd = VT + (T - p) * kp; vd.y = 0.0;
          let hs = length(vd.xz); let vmin = vC * 0.6; let vmax = vC * 1.35;
          if (hs > vmax) { vd = vd * (vmax / hs); } else if (hs < vmin) { vd = select(vd * (vmin / max(hs, 1e-3)), vec3f(v.x, 0.0, v.z) * vmin / max(length(v.xz), 1e-3), hs < 1e-3); }
          vd.y = clamp((yT - p.y) * 1.2, -4.0, 3.0);
          var acc = (vd - v) * 1.6;
          let ah = acc.xz; let al = length(ah); if (al > 0.8 * GR) { acc = vec3f(ah.x / al * 0.8 * GR, acc.y, ah.y / al * 0.8 * GR); }
          acc.y = clamp(acc.y, -4.0, 4.0);
          v += acc * dt; p += v * dt;
          if (skimMode && overSea) { p.y = max(p.y, surfY + 0.22); }
          if (overSea) { p.y = max(p.y, surfY + 0.2); }
          // bank into the turn from the lateral acceleration
          let vh = normalize(v.xz + vec2f(1e-4, 0.0)); let lat = acc.x * vh.y - acc.z * vh.x;
          s3.y += (clamp(atan(lat / GR), -0.8, 0.8) - s3.y) * min(dt * 4.0, 1.0);
        }
      }
      // ---- flap / glide: an energy budget. Flapping fills it (one bout ~ 1.5 s), gliding drains it at a rate set by
      // the cost of flight now: ground effect (McCormick's induced-drag factor, span b, height h), the rising air in
      // front of a swell face (the surface's rate of rise, decaying with height), cliff lift, and formation (-13%)
      let hAbove = max(p.y - surfY, 0.05);
      let r16 = 16.0 * hAbove / span; let ige = select(0.0, 1.0 - r16 * r16 / (1.0 + r16 * r16), overSea);
      var demand = 1.0 - 0.6 * ige;
      let rise = (seaH(p.xz, tw + 0.1).x - surfY) / 0.1;
      let wUp = select(0.0, max(rise, 0.0) * exp(-0.08 * hAbove), overSea && hAbove < 6.0);
      demand -= wUp / 0.9 + lift;
      if (inForm) { demand *= 0.87; }
      demand += max(v.y, 0.0) * 0.35 + max(vC * 0.8 - length(v.xz), 0.0) * 0.12;
      let gf = GLIDE[sp]; let kf = 1.0 / select(1.2, 1.5, sp == 0u); let kd = kf * (1.0 - gf) / gf;
      var e = s2.x; var on = s2.y > 0.5;
      if (on) { e += kf * dt; if (e > 1.0 && wantFlap < 0.5 && mode != 5u) { on = false; } }
      else { e -= kd * max(demand, 0.0) * dt; if (e < 0.0 || wantFlap > 0.5) { on = true; if (mode == 1u) { s2.w = t; } } }
      // the flap bout passed back down the line: follow the bird ahead's last bout start, 0.3-0.5 s later
      if (inForm && mode == 1u && !on) {
        let pj = (i - 1u) * 5u; let pBout = SI[pj + 2u].w;
        if (pBout > s2.w + 0.05 && t > pBout + 0.3 + 0.2 * h11(seed * 11.0) && e < 0.85) { on = true; s2.w = t; }
      }
      s2.x = clamp(e, -0.1, 1.2); s2.y = select(0.0, 1.0, on || wantFlap > 0.5);
      if (mode == 6u) { s2.y = select(s2.y, 1.0, p.y < yT - 1.0); }
      wantFlap = s2.y;
      // (checker) despawn only out of the walker's sight: past 450 m, or at the exit when it is 350 m or more away
      let dCam = length(p.xz - R.camPos.xz);
      if (!alive && ((length(p - a4.xyz) < 40.0 && dCam > 350.0) || dCam > 450.0)) { mode = 0u; }
    }
    // ---- pose: flap amplitude, fold, legs
    let ampT = select(0.0, ampMul, wantFlap > 0.5 && (flying || mode == 5u));
    s4.x += (ampT - s4.x) * min(dt * 6.0, 1.0);
    if (s4.x > 0.01) { s1.w = fract(s1.w + dt * fz * fMul); } else { s1.w = mix(s1.w, select(0.25, 1.25, s1.w > 0.75), min(dt * 3.0, 1.0)); s1.w = fract(s1.w); }
    if (flying) { foldT = 0.0; }
    s4.y += (foldT - s4.y) * min(dt * select(3.0, 8.0, mode == 7u), 1.0);
    s4.w += (legT - s4.w) * min(dt * 4.0, 1.0);
    if (flying && length(v.xz) > 0.5) { s3.x = atan2(v.x, v.z); }
    if (!flying) { s3.y *= 0.9; }
    // out of the map or lost: back to the spawn
    if (any(abs(p - R.camPos.xyz) > vec3f(9000.0)) || p.y < -50.0) { mode = 0u; }
    if (!alive && !flying && mode != 0u && mode != 8u) { mode = 5u; s2 = vec4f(0.0, 1.0, 0.0, -1.0); }
  }
  if (mode == 0u && !alive) { p = vec3f(0.0, -1e4, 0.0); }
  s0 = vec4f(p, f32(mode)); s1 = vec4f(v, s1.w);
  SO[i * 5u] = s0; SO[i * 5u + 1u] = s1; SO[i * 5u + 2u] = s2; SO[i * 5u + 3u] = s3; SO[i * 5u + 4u] = s4;
  // ---- draw lists: 0 pelican meshes, 1 gull meshes, 2 impostors, 3 shadows, 4 pelican mirrors, 5 gull mirrors
  if (mode == 0u || R.mode.x > 0.5 || U.a.w < 0.5) { return; }
  let rel = p - R.camPos.xyz; let dist = length(rel);
  if (dist > 3000.0) { return; }
  let span2 = SPAN[sp];
  let zf = dot(rel, R.camFwd.xyz); let th = R.camRight.w; let asp = R.camUp.w;
  let spanPx = span2 / max(dist * R.camFwd.w, 1e-6);
  let camWet = R.camPos.y < R.wat.x - 0.2;
  if (zf > -span2) {
    let m = span2 / max(zf * th, 1e-3);
    let x = dot(rel, R.camRight.xyz) / max(zf * th * asp, 1e-3); let y = dot(rel, R.camUp.xyz) / max(zf * th, 1e-3);
    if ((abs(x) < 1.05 + m && abs(y) < 1.05 + m) || zf < 2.0) {
      if (spanPx > U.c.w || dist < 6.0) { put(select(1u, 0u, sp == 0u), i); } else { put(2u, i); }
    }
  }
  let floorY = select(select(max(R.wat.x, p.y - 6.0), s3.z, s3.z > -1e3), a1.y, mode == 3u);
  if (dist < 260.0 && R.sunMap.y > 0.02 && p.y - floorY < 12.0 && !camWet && mode != 8u) { put(3u, i); }
  if (dist < 500.0 && s3.z > -1e3 && p.y - R.wat.x < 45.0 && !camWet && mode != 8u && mode != 4u && spanPx > 2.0) { put(select(5u, 4u, sp == 0u), i); }
}
`;
  // ---- drawing
  const drawCode = RU_STRUCT + common + /* wgsl */`
@group(0) @binding(0) var<uniform> R: RU;
@group(0) @binding(1) var<uniform> U: BUt;
@group(0) @binding(2) var<storage, read> S: array<vec4f>;
@group(0) @binding(3) var<storage, read> CF: array<vec4f>;
@group(0) @binding(4) var<storage, read> LIST: array<u32>;
@group(0) @binding(5) var<storage, read> MESH: array<vec4f>;
@group(0) @binding(6) var DEP: texture_2d<f32>;
@group(0) @binding(7) var skyTex: texture_2d<f32>;
@group(0) @binding(8) var lin: sampler;
override LB: u32 = 0u;
override MIR: u32 = 0u;
const GND_A = vec3f(0.42, 0.37, 0.29);
fn toD(d: vec3f) -> vec3f { return vec3f(-d.z, d.y, d.x); }
fn skyMap(dm: vec3f, lvl: f32) -> vec3f {
  let d = toD(dm); let u = atan2(d.z, d.x) * 0.15915494 + 0.5; let v = acos(clamp(d.y, -1.0, 1.0)) * 0.31830989;
  let hr = 0.5 * exp2(ceil(lvl)) / 256.0;
  return textureSampleLevel(skyTex, lin, vec2f(u, clamp(v, hr, 1.0 - hr)), lvl).rgb;
}
fn skyIrr(dm: vec3f) -> vec3f {
  let n = toD(dm); let side = dot(normalize(n.xz + vec2f(1e-5, 0.0)), R.sh[3].xy) * 0.5 + 0.5;
  return mix(mix(R.sh[2].xyz, R.sh[1].xyz, side), R.sh[0].xyz, clamp(abs(n.y) * 1.2, 0.0, 1.0));
}
fn eUp() -> vec3f { return (R.sunCol.rgb * max(R.sunMap.y, 0.0) + R.sh[0].xyz * 0.5) * 0.85; }
fn skyAmb(n: vec3f) -> vec3f { return mix(GND_A * eUp(), skyIrr(n), smoothstep(0.0, 1.0, n.y * 0.5 + 0.5)); }
fn airHaze(c: vec3f, d: f32, rd: vec3f) -> vec3f {
  var hz = skyMap(normalize(vec3f(rd.x, max(rd.y, 0.015), rd.z)), 2.0);
  hz *= mix(vec3f(1.0), vec3f(0.72, 0.7, 0.64), smoothstep(-0.02, -0.25, rd.y));
  let lam = vec3f(0.61, 0.55, 0.465); let bR = vec3f(5.8e-6, 13.5e-6, 33.1e-6);
  let bA = R.fog2.x / max(R.fog2.y * 1000.0, 200.0) * pow(lam / 0.5, vec3f(-R.fog2.z));
  let hm = max(R.camPos.y + rd.y * d * 0.5, 0.0);
  let tau = (bR * exp(-hm / 8000.0) + bA * exp(-hm / max(R.fog2.y * 1000.0, 200.0))) * d;
  return mix(hz, c, exp(-tau));
}
fn proj(w: vec3f) -> vec4f {
  let rw = w - R.camPos.xyz; let z2 = max(dot(rw, R.camFwd.xyz), 1e-3); let th = R.camRight.w; let asp = R.camUp.w;
  let x = dot(rw, R.camRight.xyz) / (th * asp) - 2.0 * R.uw.x / R.res.x * z2;
  let y = dot(rw, R.camUp.xyz) / th + 2.0 * R.uw.y / R.res.y * z2;
  return vec4f(x, y, z2 - 0.05, z2);
}
fn pixRay(px: vec2f) -> vec3f {
  let nd = vec2f(px.x / R.res.x * 2.0 - 1.0 + 2.0 * R.uw.x / R.res.x, 1.0 - px.y / R.res.y * 2.0 - 2.0 * R.uw.y / R.res.y);
  return normalize(R.camFwd.xyz + R.camRight.xyz * nd.x * R.camRight.w * R.camUp.w + R.camUp.xyz * nd.y * R.camRight.w);
}
struct Basis { f: vec3f, r: vec3f, u: vec3f };
// the body's frame: heading and pitch from the velocity when flying, bank about the heading
fn basisOf(s0: vec4f, s1: vec4f, s3: vec4f, s4: vec4f) -> Basis {
  let mode = u32(s0.w); let flying = mode == 1u || mode == 2u || mode == 5u || mode == 6u || mode == 7u || mode == 9u;
  var f = vec3f(sin(s3.x), 0.0, cos(s3.x));
  if (flying) {
    let v = s1.xyz; let sp = length(v);
    if (sp > 0.5) { var pitch = asin(clamp(v.y / sp, -1.0, 1.0)); if (mode != 7u) { pitch = clamp(pitch, -0.5, 0.5); }
      if (mode == 2u) { pitch += 0.55 * s4.w; } if (mode == 5u) { pitch += 0.3 * s4.w; }
      f = vec3f(sin(s3.x) * cos(pitch), sin(pitch), cos(s3.x) * cos(pitch)); }
  }
  var r = normalize(cross(vec3f(0.0, 1.0, 0.0), f) + vec3f(1e-5, 0.0, 0.0)); var u = cross(f, r);
  let b = s3.y; let cb = cos(b); let sb = sin(b);
  let r2 = r * cb + u * sb; let u2 = u * cb - r * sb;
  var o: Basis; o.f = f; o.r = r2; o.u = u2; return o;
}
fn rotZ(p: vec2f, a: f32) -> vec2f { let c = cos(a); let s = sin(a); return vec2f(p.x * c - p.y * s, p.x * s + p.y * c); }
// a wing point's pose: shoulder and wrist angles from the flap phase, the hand folded in on the upstroke; folded
// along the body when standing
fn wingPose(lp: vec3f, ln: vec3f, sp: u32, ph: f32, amp: f32, fold: f32, outN: ptr<function, vec3f>) -> vec3f {
  let pel = sp == 0u; let x0 = select(0.06, 0.11, pel); let uw = select(0.27, 0.42, pel); let ys = select(0.035, 0.05, pel);
  let sg = select(-1.0, 1.0, lp.x > 0.0); var u = abs(lp.x) - x0; var y = lp.y - ys; var z = lp.z;
  let ny = ln.y; var nx = ln.x * sg;
  let phi = ph * 2.0 * PI;
  let dihA = select(0.1, 0.02, pel); let dihH = select(-0.16, -0.06, pel);   // gull wing: arm up, hand down; pelican flat, the hand a little drooped
  let thS = amp * select(0.62, 0.55, pel) * sin(phi) + dihA * (1.0 - amp * 0.5);
  let up = max(-cos(phi), 0.0) * amp;   // upstroke share
  let thH = amp * 0.35 * sin(phi - 0.9) + dihH * (1.0 - amp * 0.5) - up * 0.25;
  var q = vec2f(u, y); var nq = vec2f(nx, ny);
  if (u > uw) {
    var h = vec2f(u - uw, y) * vec2f(1.0 - 0.22 * up, 1.0);
    h = rotZ(h, thH); nq = rotZ(nq, thH); q = vec2f(uw, 0.0) + h;
    z -= (u - uw) * 0.35 * up;   // the hand sweeps back on the upstroke
  }
  q = rotZ(q, thS); nq = rotZ(nq, thS);
  var P = vec3f(sg * (x0 + q.x), ys + q.y, z); var N = vec3f(sg * nq.x, nq.y, ln.z);
  if (fold > 0.0) {   // folded: span laid back along the body, chord turned down the flank
    // a Z fold: the arm back, the forearm forward, the hand back along the flank to just past the tail
    let span = abs(lp.x) - x0; let cz = lp.z - select(0.06, 0.11, pel); let ua = select(0.12, 0.2, pel);
    var zf = 0.0; var lay = 0.0;
    if (span <= ua) { zf = span * 0.9; } else if (span <= uw) { zf = ua * 0.9 - (span - ua) * 0.6; lay = 1.0; } else { zf = ua * 0.9 - (uw - ua) * 0.6 + (span - uw) * 0.95; lay = 2.0; }
    let fP = vec3f(sg * (x0 * 0.9 + 0.012 + lay * 0.006 - cz * 0.1), ys + 0.015 + lay * 0.006 + cz * 0.28, select(0.05, 0.12, pel) - zf + cz * 0.12);
    let fN = normalize(vec3f(sg * 0.8, 0.55 + ln.y * 0.2, 0.0));
    P = mix(P, fP, fold); N = normalize(mix(N, fN * select(-1.0, 1.0, ln.y >= 0.0), fold));
  }
  *outN = N; return P;
}
fn srgb(c: vec3f) -> vec3f { return pow(c, vec3f(2.2)); }
fn hash3(p: vec3f) -> f32 { return fract(sin(dot(p, vec3f(12.9898, 78.233, 37.719))) * 43758.5453); }
fn vn3(p: vec3f) -> f32 {
  let i = floor(p); let f = p - i; let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash3(i), hash3(i + vec3f(1, 0, 0)), u.x), mix(hash3(i + vec3f(0, 1, 0)), hash3(i + vec3f(1, 1, 0)), u.x), u.y),
             mix(mix(hash3(i + vec3f(0, 0, 1)), hash3(i + vec3f(1, 0, 1)), u.x), mix(hash3(i + vec3f(0, 1, 1)), hash3(i + vec3f(1, 1, 1)), u.x), u.y), u.z);
}
// plumage by species, age and season [field guides; estimates of tone in sRGB]
fn albedo(sp: u32, juv: bool, part: u32, w: f32, s: f32, lp: vec3f, ln: vec3f, mon: f32) -> vec3f {
  let top = ln.y > 0.0; let nz = vn3(lp * 38.0); let streak = vn3(vec3f(lp.x * 60.0, lp.y * 60.0, lp.z * 14.0));
  var c = vec3f(0.5);
  let breedP = mon < 5.5;                       // pelican breeding plumage Jan-Jun: dark chestnut hindneck
  let redPouch = mon > 10.5 || mon < 2.5;       // the California brown pelican's red pouch Dec-Mar
  let winterHead = mon > 6.5 || mon < 1.5;      // gulls' streaked winter heads Aug-Feb
  if (sp == 0u) {
    if (part == 0u) {
      let back = smoothstep(-0.2, 0.4, ln.y);
      c = select(mix(vec3f(0.22, 0.19, 0.17), mix(vec3f(0.4, 0.38, 0.35), vec3f(0.5, 0.48, 0.44), streak), back), mix(vec3f(0.7, 0.66, 0.58), vec3f(0.38, 0.31, 0.24), back), juv);
      if (lp.z > 0.22) {   // the neck
        let hind = smoothstep(0.0, 0.5, ln.y);
        let nb = select(select(vec3f(0.9, 0.88, 0.82), vec3f(0.3, 0.16, 0.1), breedP), vec3f(0.42, 0.35, 0.28), juv);
        c = mix(select(vec3f(0.3, 0.24, 0.2), vec3f(0.5, 0.44, 0.36), juv), nb, hind);
      }
    } else if (part == 1u) {
      if (top) { c = select(select(mix(vec3f(0.44, 0.42, 0.39), vec3f(0.54, 0.52, 0.48), streak), vec3f(0.15, 0.13, 0.12), w > 0.55 || s > 0.6), select(vec3f(0.36, 0.3, 0.24), vec3f(0.13, 0.11, 0.1), w > 0.6 || s > 0.62), juv); if (s > 0.8) { c = vec3f(0.09, 0.085, 0.08); } }
      else { c = select(vec3f(0.27, 0.24, 0.21), vec3f(0.44, 0.41, 0.37), w < 0.35 && s < 0.6); if (s > 0.75) { c = vec3f(0.12, 0.11, 0.1); } }
    } else if (part == 2u) {
      c = select(select(vec3f(0.93, 0.9, 0.8), vec3f(0.95, 0.88, 0.62), breedP && lp.y > 0.165), vec3f(0.42, 0.35, 0.28), juv);
      if (length(vec2f(abs(lp.x) - 0.05, lp.y - 0.15)) < 0.012 && abs(lp.z - 0.43) < 0.012) { c = vec3f(0.7, 0.68, 0.6); if (length(vec2f(abs(lp.x) - 0.05, lp.y - 0.15)) < 0.006) { c = vec3f(0.03); } }
    } else if (part == 3u) { c = select(mix(vec3f(0.62, 0.55, 0.45), vec3f(0.72, 0.35, 0.2), smoothstep(0.7, 0.78, lp.z)), vec3f(0.45, 0.42, 0.38), juv); }
    else if (part == 4u) { c = select(select(vec3f(0.32, 0.31, 0.25), vec3f(0.6, 0.18, 0.12), redPouch), vec3f(0.4, 0.37, 0.32), juv); }
    else if (part == 5u) { c = vec3f(0.32, 0.3, 0.28); }
    else { c = vec3f(0.07); }
    c *= 0.92 + 0.16 * nz;
    return srgb(c);
  }
  // gulls
  var mantle = vec3f(0.3, 0.31, 0.34); var legs = vec3f(0.85, 0.62, 0.58); var bill = vec3f(0.92, 0.76, 0.22); var headStreak = 0.15; var white = vec3f(0.9, 0.9, 0.88);
  if (sp == 2u) { mantle = vec3f(0.24, 0.25, 0.27); legs = vec3f(0.05); bill = vec3f(0.75, 0.12, 0.1); white = vec3f(0.36, 0.37, 0.39); }
  if (sp == 3u) { mantle = vec3f(0.4, 0.42, 0.46); legs = vec3f(0.72, 0.74, 0.36); headStreak = 0.5; }
  if (sp == 4u) { mantle = vec3f(0.62, 0.65, 0.69); legs = vec3f(0.88, 0.78, 0.3); headStreak = 0.45; }
  if (juv) { let jb = select(vec3f(0.42, 0.37, 0.31), vec3f(0.22, 0.17, 0.14), sp == 2u); mantle = mix(jb * 0.85, jb * 1.15, streak); white = mix(jb, jb * 1.2, nz); legs = select(vec3f(0.6, 0.5, 0.48), vec3f(0.1), sp == 2u); bill = vec3f(0.2, 0.17, 0.16); if (sp == 4u) { mantle = vec3f(0.6, 0.62, 0.66); } }
  if (part == 0u) {
    let back = smoothstep(0.35, 0.6, ln.y) * step(-0.16, lp.z) * step(lp.z, 0.15);
    c = mix(white, mantle, back);
    if (sp == 2u && !juv) { c = mix(vec3f(0.44, 0.44, 0.46), mantle, smoothstep(-0.3, 0.5, ln.y)); }
  } else if (part == 1u) {
    if (top) {
      c = mantle;
      if (w > 0.86 && s < 0.82) { c = select(vec3f(0.85), mantle * 1.1, juv); }
      if (s > 0.8) { c = vec3f(0.05); if (s > 0.975 && !juv) { c = vec3f(0.85); } if (sp != 2u && !juv && s > 0.88 && s < 0.93 && w > 0.3 && w < 0.7) { c = vec3f(0.82); } }
    } else {
      c = select(select(vec3f(0.84), vec3f(0.4, 0.41, 0.43), sp == 2u), mantle, juv);
      if (w > 0.55) { c *= select(0.6, 0.9, sp == 4u); }
      if (s > 0.82) { c = vec3f(0.08); }
    }
  } else if (part == 2u) {
    c = white;
    if (sp == 2u && !juv) { c = select(mix(vec3f(0.5, 0.48, 0.46), vec3f(0.62, 0.6, 0.58), streak), vec3f(0.9), mon < 6.5); }
    if (winterHead && !juv && sp != 2u) { c = mix(c, vec3f(0.55, 0.5, 0.45), headStreak * smoothstep(0.55, 0.85, streak)); }
    if (length(vec2f(abs(lp.x) - 0.032, lp.y - 0.085)) < 0.007 && abs(lp.z - 0.27) < 0.008) { c = select(vec3f(0.85, 0.8, 0.4), vec3f(0.04), sp == 2u); if (length(vec2f(abs(lp.x) - 0.032, lp.y - 0.085)) < 0.0035) { c = vec3f(0.02); } }
  } else if (part == 3u) {
    c = bill;
    if (!juv && sp != 2u && lp.y < 0.062 && lp.z > 0.35 && lp.z < 0.367) { c = select(vec3f(0.8, 0.15, 0.1), vec3f(0.05), sp == 4u); }
    if (sp == 4u && !juv && lp.z > 0.352 && lp.z < 0.362) { c = vec3f(0.05); }
    if ((sp == 2u || juv) && lp.z > 0.36) { c = vec3f(0.05); }
  } else if (part == 5u) {
    c = white; if (sp == 2u && !juv) { c = select(vec3f(0.05), vec3f(0.85), lp.z < -0.275); }
    if (sp == 4u && juv) { c = select(white, vec3f(0.08), lp.z < -0.25 && lp.z > -0.28); }
  } else { c = legs; }
  c *= 0.94 + 0.12 * nz;
  return srgb(c);
}
fn shade(alb: vec3f, n: vec3f, rd: vec3f, dist: f32, part: u32) -> vec3f {
  let L = R.sunMap.xyz; let sunC = R.sunCol.rgb; let ndl = dot(n, L);
  let diff = max((ndl + 0.2) / 1.2, 0.0);
  var c = alb * (sunC * diff + skyAmb(n));
  if (part == 1u || part == 5u) { c += alb * sunC * max(-ndl, 0.0) * 0.3 * vec3f(1.0, 0.9, 0.75); }   // thin feathers lit from behind
  let h = normalize(L - rd); c += sunC * pow(max(dot(n, h), 0.0), 18.0) * 0.035 * max(ndl, 0.0);
  return airHaze(c, dist, rd);
}
struct VO { @builtin(position) pos: vec4f, @location(0) n: vec3f, @location(1) lp: vec3f, @location(2) @interpolate(flat) id: vec4u, @location(3) wp: vec3f, @location(4) ws: vec2f, @location(5) ln: vec3f };
@vertex fn vsMesh(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var o: VO; o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  let i = LIST[LB + ii];
  let s0 = S[i * 5u]; let s1 = S[i * 5u + 1u]; let s3 = S[i * 5u + 3u]; let s4 = S[i * 5u + 4u]; let a0 = CF[i * 5u];
  let sp = u32(a0.x); let juv = a0.y > 0.5;
  let A = MESH[vi * 2u]; let Bv = MESH[vi * 2u + 1u];
  let part = u32(floor(A.w)); let w = fract(A.w) * 2.0; let s = Bv.w;
  var lp = A.xyz; var ln = Bv.xyz;
  var P = lp; var N = ln;
  let mode = u32(s0.w);
  if (part == 1u) { P = wingPose(lp, ln, sp, s1.w, s4.x, s4.y, &N); }
  if (part == 6u) {   // legs: out when standing or landing, swinging when walking
    let hipY = select(-0.045, -0.08, sp == 0u); let leg = s4.w;
    var q = P - vec3f(0.0, hipY, 0.0);
    let swing = sin(s4.z + select(0.0, PI, lp.x < 0.0)) * 0.35 * select(0.0, 1.0, mode == 3u);
    let fly = 1.0 - leg;   // in flight the feet trail back under the tail
    let ang = swing - fly * 1.2;
    q = vec3f(q.x, q.y * cos(ang) - q.z * sin(ang), q.y * sin(ang) + q.z * cos(ang));
    P = vec3f(0.0, hipY, 0.0) + q * mix(0.15, 1.0, leg);
    N = vec3f(N.x, N.y * cos(ang) - N.z * sin(ang), N.y * sin(ang) + N.z * cos(ang));
  }
  if (part == 2u || part == 3u || part == 4u) {   // the head bobs when walking; floating pelicans after a dive hold the bill down
    P.z += sin(s4.z * 2.0) * 0.012 * select(0.0, 1.0, mode == 3u);
  }
  let sc = scaleOf(sp);
  let B = basisOf(s0, s1, s3, s4);
  var wp = s0.xyz + (B.r * P.x + B.u * P.y + B.f * P.z) * sc;
  var wn = normalize(B.r * N.x + B.u * N.y + B.f * N.z);
  if (MIR == 1u) { wp.y = 2.0 * R.wat.x - wp.y; wn.y = -wn.y; }
  o.pos = proj(wp); o.n = wn; o.lp = lp; o.ln = ln; o.id = vec4u(i, sp, select(0u, 1u, juv), part); o.wp = wp; o.ws = vec2f(w, s);
  return o;
}
@fragment fn fsMesh(v: VO) -> @location(0) vec4f {
  let rel = v.wp - R.camPos.xyz; let dist = length(rel); let rd = rel / dist;
  let dRaw = textureLoad(DEP, vec2i(v.pos.xy), 0).w; let d = abs(dRaw);   // (the scene's alpha: distance, negative on water)
  let n = normalize(v.n);
  let alb = albedo(v.id.y, v.id.z == 1u, v.id.w, v.ws.x, v.ws.y, v.lp, v.ln, U.c.x);
  if (MIR == 0u) {
    if (dist > d) { discard; }
    return vec4f(shade(alb, n, rd, dist, v.id.w), dist);
  }
  // the mirror image: only where the scene is the water's surface in front of it
  let G = R.camPos.xyz + rd * d;
  if (d > dist || dRaw > 0.0 || rd.y > -0.002) { discard; }
  let cs = clamp(-rd.y, 0.0, 1.0); let F = 0.02 + 0.98 * pow(1.0 - cs, 5.0);
  let c = shade(alb, n, rd, dist, v.id.w);
  // broken up by the ripples (a still mirror read as glass)
  let br = smoothstep(0.25, 0.75, vn3(vec3f(G.x * 2.2, G.z * 2.2 + R.camPos.w * 0.7, R.camPos.w * 1.3)));
  let a = F * mix(0.25, 0.7, br);
  return vec4f(c * a, a);
}
// ---- far birds: a quad over the projected silhouette (body and the two wing chains, shoulder-wrist-tip)
struct VI { @builtin(position) pos: vec4f, @location(0) q: vec2f, @location(1) @interpolate(flat) A: vec4f, @location(2) @interpolate(flat) Bw: vec4f, @location(3) @interpolate(flat) C: vec4f, @location(4) @interpolate(flat) D: vec4f, @location(5) @interpolate(flat) col: vec4f, @location(6) @interpolate(flat) wd: vec4f };
fn pxOf(w: vec3f) -> vec2f { let c = proj(w); return vec2f((c.x / c.w * 0.5 + 0.5) * R.res.x, (0.5 - 0.5 * c.y / c.w) * R.res.y); }
@vertex fn vsImp(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VI {
  var o: VI; o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  let i = LIST[LB + ii];
  let s0 = S[i * 5u]; let s1 = S[i * 5u + 1u]; let s3 = S[i * 5u + 3u]; let s4 = S[i * 5u + 4u]; let a0 = CF[i * 5u];
  let sp = u32(a0.x); let juv = a0.y > 0.5; let sc = scaleOf(sp);
  let B = basisOf(s0, s1, s3, s4);
  let pel = sp == 0u; let x0 = select(0.06, 0.11, pel) * sc; let half = SPAN[sp] * 0.5;
  let phi = s1.w * 2.0 * PI; let amp = s4.x * (1.0 - s4.y);
  let thS = amp * select(0.62, 0.55, pel) * sin(phi) + select(0.1, 0.02, pel);
  let thH = thS + amp * 0.35 * sin(phi - 0.9) + select(-0.16, -0.06, pel) - max(-cos(phi), 0.0) * amp * 0.25;
  let arm = (half - x0) * select(0.42, 0.45, pel) * (1.0 - s4.y * 0.8); let hand = (half - x0) * 0.56 * (1.0 - s4.y * 0.9);
  let c0 = s0.xyz;
  let shR = c0 + B.r * x0; let shL = c0 - B.r * x0;
  let wR = shR + (B.r * cos(thS) + B.u * sin(thS)) * arm; let wL = shL + (-B.r * cos(thS) + B.u * sin(thS)) * arm;
  let tR = wR + (B.r * cos(thH) + B.u * sin(thH)) * hand - B.f * hand * 0.25; let tL = wL + (-B.r * cos(thH) + B.u * sin(thH)) * hand - B.f * hand * 0.25;
  let hd = c0 + B.f * select(0.33, 0.75, pel) * sc; let tl = c0 - B.f * select(0.27, 0.55, pel) * sc;
  let pc = pxOf(c0);
  var P = array<vec2f, 7>(pxOf(tL), pxOf(wL), pc, pxOf(wR), pxOf(tR), pxOf(hd), pxOf(tl));
  var lo = P[0]; var hi = P[0]; for (var k = 1; k < 7; k++) { lo = min(lo, P[k]); hi = max(hi, P[k]); }
  lo -= vec2f(2.0); hi += vec2f(2.0);
  var cs = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let px = mix(lo, hi, cs[vi]);
  let rel = c0 - R.camPos.xyz; let dist = length(rel); let rd = rel / dist;
  let zf = max(dot(rel, R.camFwd.xyz), 0.1);
  o.pos = vec4f(px.x / R.res.x * 2.0 - 1.0, 1.0 - px.y / R.res.y * 2.0, (zf - 0.05) / zf, 1.0); o.q = px;
  o.A = vec4f(P[0], P[1]); o.Bw = vec4f(P[2], P[3]); o.C = vec4f(P[4], P[5]); o.D = vec4f(P[6], dist, 0.0);
  // a lit colour: the side the eye sees (top or underside)
  let topSeen = dot(-rd, B.u) > 0.0;
  let ln = select(vec3f(0.0, -1.0, 0.0), vec3f(0.0, 1.0, 0.0), topSeen);
  let nW = select(-B.u, B.u, topSeen);
  let aW = albedo(sp, juv, 1u, 0.3, 0.4, vec3f(0.3, 0.05, 0.0), ln, U.c.x);
  let aB = albedo(sp, juv, 0u, 0.0, 0.0, vec3f(0.0, 0.0, 0.0), ln, U.c.x);
  let cW = shade(aW, nW, rd, dist, 1u); let cB = shade(aB, nW, rd, dist, 0u);
  o.col = vec4f(mix(cW, cB, 0.35), 1.0);
  let pxm = 1.0 / max(dist * R.camFwd.w, 1e-6);   // pixels per metre
  let chord = select(0.18, 0.37, pel) * sc;
  o.wd = vec4f(max(0.5 * chord * pxm * max(abs(dot(rd, B.u)), 0.2), 0.35), max(select(0.08, 0.16, pel) * sc * pxm, 0.4), SPAN[sp] * pxm, 0.0);
  return o;
}
fn segD(p: vec2f, a: vec2f, b: vec2f) -> f32 { let pa = p - a; let ba = b - a; let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0); return length(pa - ba * h); }
@fragment fn fsImp(v: VI) -> @location(0) vec4f {
  let d = abs(textureLoad(DEP, vec2i(v.pos.xy), 0).w);
  if (v.D.z > d) { discard; }
  let p = v.q;
  let dw = min(min(segD(p, v.A.xy, v.A.zw), segD(p, v.A.zw, v.Bw.xy)), min(segD(p, v.Bw.xy, v.Bw.zw), segD(p, v.Bw.zw, v.C.xy)));
  let db = min(segD(p, v.C.zw, v.D.xy), segD(p, v.C.zw, v.Bw.xy));
  let cov = max(clamp(v.wd.x - dw + 0.5, 0.0, 1.0), clamp(v.wd.y - db + 0.5, 0.0, 1.0));
  // a bird under a pixel: its coverage spread, not lost
  let tiny = clamp(v.wd.z * max(v.wd.x, 0.2) * 0.6, 0.0, 1.0);
  let a = cov * select(1.0, max(tiny, 0.12), v.wd.z < 2.0);
  if (a < 0.003) { discard; }
  return vec4f(v.col.rgb * a, a);
}
// ---- shadows on the ground: the scene's own surface (from its depth) traced toward the sun to the bird's height
struct VS2 { @builtin(position) pos: vec4f, @location(0) @interpolate(flat) i: u32 };
@vertex fn vsShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VS2 {
  var o: VS2; o.pos = vec4f(2.0, 2.0, 2.0, 1.0);
  let i = LIST[LB + ii]; o.i = i;
  let s0 = S[i * 5u]; let s3 = S[i * 5u + 3u]; let a0 = CF[i * 5u]; let a1 = CF[i * 5u + 1u];
  let sp = u32(a0.x); let mode = u32(s0.w); let L = R.sunMap.xyz; let ly = max(L.y, 0.05);
  let floorY = select(select(max(R.wat.x, s0.y - 6.0), s3.z, s3.z > -1e3), a1.y, mode == 3u);
  let hgt = max(s0.y - floorY, 0.0);
  let c = s0.xz - L.xz / ly * hgt;
  let r = SPAN[sp] * 0.8 + 0.6 * 6.0 / ly * select(1.0, 0.0, mode == 3u) + 0.4 + hgt * 0.15;
  var cs = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let w = vec3f(c.x + cs[vi].x * r, floorY, c.y + cs[vi].y * r);
  let pc = proj(w); o.pos = vec4f(pc.xy, 0.5 * pc.w, pc.w);
  return o;
}
@fragment fn fsShadow(v: VS2) -> @location(0) vec4f {
  let i = v.i; let s0 = S[i * 5u]; let s1 = S[i * 5u + 1u]; let s3 = S[i * 5u + 3u]; let s4 = S[i * 5u + 4u]; let a0 = CF[i * 5u];
  let sp = u32(a0.x); let sc = scaleOf(sp); let mode = u32(s0.w);
  let rd = pixRay(v.pos.xy); let dRaw = textureLoad(DEP, vec2i(v.pos.xy), 0).w; let d = abs(dRaw);
  if (d > 5000.0) { discard; }
  let G = R.camPos.xyz + rd * d;
  let L = R.sunMap.xyz; let ly = max(L.y, 0.05);
  let hb = s0.y - G.y;
  if (hb < 0.03) { discard; }
  let q = G + L * hb / ly;   // the point at the bird's height on the ray from the ground toward the sun
  let B = basisOf(s0, s1, s3, s4);
  let lq = q - s0.xyz; let lx = dot(lq, B.r) / sc; let lz = dot(lq, B.f) / sc;
  let pel = sp == 0u; let halfL = select(0.24, 0.5, pel); let bw = select(0.075, 0.15, pel);
  var sd = length(vec2f(lx / bw, max(abs(lz) - halfL * 0.6, 0.0) / (halfL * 0.5))) - 1.0;
  sd *= bw;
  let flapC = cos(s4.x * 0.6 * sin(s1.w * 6.2831853));
  let hs = SPAN[sp] / sc * 0.5 * flapC * (1.0 - 0.85 * s4.y); let ch = select(0.18, 0.37, pel);
  if (s4.y < 0.9) { let wz = lz - select(-0.03, -0.08, pel) - abs(lx) * select(-0.1, -0.15, pel); sd = min(sd, max(abs(lx) - hs, abs(wz) - ch * 0.5 * (1.0 - 0.5 * smoothstep(hs * 0.6, hs, abs(lx))))); }
  var dist = sd * sc;
  // standing: the two legs' shadows from the feet up
  if (mode == 3u) {
    let lgH = LEGH[sp] * sc; let foot = s0.xyz - vec3f(0.0, lgH, 0.0);
    for (var k = 0; k < 2; k++) {
      let f0 = foot + B.r * select(-1.0, 1.0, k == 0) * select(0.03, 0.07, pel) * sc;
      let a = f0.xz; let b = f0.xz - L.xz / ly * lgH * 0.8;
      dist = min(dist, segD(G.xz, a, b) - 0.006 * sc);
    }
  }
  let pen = 0.0047 * hb * 2.0 + 0.006;
  let cov = smoothstep(pen, -pen, dist);
  let k = 0.72 * smoothstep(0.02, 0.15, L.y) * smoothstep(12.0, 3.0, hb) * (1.0 - R.sunMap.w) * select(1.0, 0.3, dRaw < 0.0);   // (on water: a faint shadow)
  let a = cov * k;
  if (a < 0.003) { discard; }
  return vec4f(0.0, 0.0, 0.0, a);
}
`;
  // ---------------------------------------------------------------- pipelines
  const mod = (c, l) => device.createShaderModule({ code: c, label: l });
  const mSim = mod(simCode, 'birds sim'), mDraw = mod(drawCode, 'birds draw');
  for (const [m, n] of [[mSim, 'sim'], [mDraw, 'draw']]) { const ci = await m.getCompilationInfo(); const er = ci.messages.filter((x) => x.type === 'error'); if (er.length) throw new Error('birds ' + n + ': ' + er.slice(0, 6).map((x) => `${x.lineNum}:${x.linePos} ${x.message}`).join(' | ')); }
  const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
  const bgl = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: VF, buffer: { type: 'uniform' } }, { binding: 1, visibility: VF, buffer: { type: 'uniform' } },
    { binding: 2, visibility: VF, buffer: { type: 'read-only-storage' } }, { binding: 3, visibility: VF, buffer: { type: 'read-only-storage' } },
    { binding: 4, visibility: VF, buffer: { type: 'read-only-storage' } }, { binding: 5, visibility: VF, buffer: { type: 'read-only-storage' } },
    { binding: 6, visibility: VF, texture: { sampleType: 'unfilterable-float' } }, { binding: 7, visibility: VF, texture: { sampleType: 'float' } },
    { binding: 8, visibility: VF, sampler: { type: 'filtering' } }] });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  const tgt = (blend) => [{ format: 'rgba16float', ...(blend ? { blend, writeMask: GPUColorWrite.RED | GPUColorWrite.GREEN | GPUColorWrite.BLUE } : {}) }];
  const PREM = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } };
  const MULT = { color: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' } };
  const pipe = (vs, fs, consts, blend, depthWrite, label) => device.createRenderPipelineAsync({ layout, label,
    vertex: { module: mDraw, entryPoint: vs, constants: consts }, fragment: { module: mDraw, entryPoint: fs, constants: consts, targets: tgt(blend) },
    primitive: { topology: 'triangle-list' }, depthStencil: { format: 'depth32float', depthWriteEnabled: depthWrite, depthCompare: 'less' } });
  const [pSim, pMeshP, pMeshG, pImp, pShadow, pMirP, pMirG] = await Promise.all([
    device.createComputePipelineAsync({ layout: 'auto', compute: { module: mSim, entryPoint: 'sim' }, label: 'birds sim' }),
    pipe('vsMesh', 'fsMesh', { LB: 0, MIR: 0 }, null, true, 'birds pelican'),
    pipe('vsMesh', 'fsMesh', { LB: NB, MIR: 0 }, null, true, 'birds gull'),
    pipe('vsImp', 'fsImp', { LB: 2 * NB, MIR: 0 }, PREM, false, 'birds far'),
    pipe('vsShadow', 'fsShadow', { LB: 3 * NB, MIR: 0 }, MULT, false, 'birds shadow'),
    pipe('vsMesh', 'fsMesh', { LB: 4 * NB, MIR: 1 }, PREM, false, 'birds pelican mirror'),
    pipe('vsMesh', 'fsMesh', { LB: 5 * NB, MIR: 1 }, PREM, false, 'birds gull mirror'),
  ]);
  const simBG = [0, 1].map((k) => device.createBindGroup({ layout: pSim.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: RUbuf } }, { binding: 1, resource: { buffer: UB } }, { binding: 2, resource: { buffer: SB[k] } }, { binding: 3, resource: { buffer: SB[1 - k] } },
    { binding: 4, resource: { buffer: CF } }, { binding: 5, resource: { buffer: LIST } }, { binding: 6, resource: { buffer: ARGS } },
    { binding: 7, resource: phTex.createView() }, { binding: 8, resource: surf.pk0.createView() }, { binding: 9, resource: { buffer: surf.swu } },
    { binding: 10, resource: { buffer: spray ? spray.PB : dummyPB } }, { binding: 11, resource: { buffer: spray ? spray.CB : dummyCB } }] }));
  let depTex = null, depthTex = null, drawBG = null;

  // ---------------------------------------------------------------- CPU: places
  const P = {};   // site lists, built on first use (and again once the tiles round them have streamed)
  const lv = () => lev();
  const gh = (x, z) => groundH(x, z);
  // march from p along n until the ground is below the still water by depth (an isobath); null if not found
  function toDepth(p, n, depth, maxD = 2500) {
    let x = p[0], z = p[1], k = 0;
    while (gh(x, z) < lv() - 0.2 && k++ < 400) { x -= n[0] * 3; z -= n[1] * 3; }   // started in the sea: back to the land
    for (let s = 0; s < maxD; s += 3) { if (gh(x, z) < lv() - depth) return [x, z]; x += n[0] * 3; z += n[1] * 3; }
    return null;
  }
  // the coast from Point La Jolla round the Cove and the Shores to Torrey Pines; seaward normals (walk frame, metres)
  const COAST = [
    [3880, 5150, 0, -1], [4058, 5060, 0, -1], [4330, 4975, -0.3, -0.95], [4700, 4760, -0.6, -0.8], [5150, 4540, -0.8, -0.6], [5440, 4300, -0.97, -0.25],
    [5550, 3800, -0.97, -0.25], [5660, 3330, -0.95, -0.3], [5700, 2600, -1, 0], [5650, 1600, -1, 0], [5560, 700, -1, 0],
  ];
  const isobath = (depth, i0 = 0, i1 = COAST.length) => COAST.slice(i0, i1).map(([x, z, nx, nz]) => toDepth([x - nx * 150, z - nz * 150], [nx, nz], depth)).filter(Boolean);
  function sites() {
    if (P.ready && performance.now() - P.t < 20000) return P;
    P.route5 = isobath(5); P.route8 = isobath(9); P.routeSwash = isobath(0.6, 5, 8); P.route15 = isobath(16, 3, 10); P.route30 = isobath(25, 3, 10);
    // cliff ledges and rocks over the water at Point La Jolla, the Cove and Goldfish Point: the last ground 1.5-20 m up
    // before the sea along short seaward marches
    P.cliff = [];
    for (let g = 0; g < 3; g++) {
      const [x0, z0, nx, nz] = COAST[g], tx = -nz, tz = nx;
      for (let o = -90; o <= 90; o += 3) {
        let x = x0 - nx * 120 + tx * o, z = z0 - nz * 120 + tz * o, last = null;
        for (let s = 0; s < 400; s += 1) { const h = gh(x, z); if (h < lv() + 0.3) break; if (h > lv() + 1.5 && h < lv() + 20) last = [x, h, z]; x += nx; z += nz; }
        if (last) P.cliff.push({ p: last, yaw: Math.atan2(nx, nz), coveK: g === 1 ? 1 : 0 });
      }
    }
    // the beach from Kellogg Park to the pier: the still waterline per alongshore step, wet sand 2-10 m above it, dry 15-45 m
    P.wet = []; P.dry = []; P.shore = [];
    for (let k = 0; k <= 60; k++) {
      const t = k / 60, x0 = 5440 + (5660 - 5440) * t, z0 = 4300 + (3360 - 4300) * t, nx = -0.97, nz = -0.25;
      let x = x0 - nx * 200, z = z0 - nz * 200, wl = null;
      for (let s = 0; s < 500; s++) { if (gh(x, z) < lv()) { wl = [x, z]; break; } x += nx; z += nz; }
      if (!wl) continue;
      P.shore.push(wl);
      for (const [arr, a, b] of [[P.wet, 2, 10], [P.dry, 15, 45]]) { const d = a + (b - a) * ((k * 0.618) % 1); const px = wl[0] - nx * d, pz = wl[1] - nz * d; arr.push({ p: [px, gh(px, pz), pz], yaw: 99 }); }
    }
    // the pier rail: the narrow strip's top bar (1.02 m over the deck, section 0.1 m) both sides
    P.rail = [];
    for (let a = 30; a < 280; a += 1.2) for (const c of [pier.narrow[0] + 0.05, pier.narrow[1] - 0.05]) { const w = pier.world(a, c); P.rail.push({ p: [w[0], pier.deckTop(a) + 1.02 + 0.05, w[1]], yaw: 99, rail: pier.U }); }
    // lifeguard towers (world/city features, walk frame): roof from the city tiles when loaded, else the feature height
    P.tower = [];
    for (const [x, z, gz, h] of [[5417.1, 4314.3, 2.61, 10.64], [5486.7, 4136.0, 2.72, 3], [5426.8, 4250.3, 2.61, 4.24], [5363.8, 4377.1, 2.3, 3], [5309.1, 4483.4, 2.61, 3.85]]) {
      const c = city?.at?.(x, z); const roof = c && c.roof > -1e3 ? c.roof : gz + Math.max(h, 3);
      P.tower.push({ p: [x, roof, z], yaw: 99, r: 1.2 });
    }
    // Kellogg Park's lawn round its centre (5457, 4313), off the buildings
    P.park = [];
    for (let k = 0; k < 400 && P.park.length < 60; k++) { const a = k * 2.39996, r = 4 + 40 * Math.sqrt((k % 97) / 97), x = 5457 + Math.cos(a) * r, z = 4313 + Math.sin(a) * r; const c = city?.at?.(x, z); if (c && c.bsd < 2) continue; const h = gh(x, z); if (h < lv() + 1) continue; P.park.push({ p: [x, h, z], yaw: 99 }); }
    // water outside the break and off the pier end
    P.water = isobath(8, 4, 9).map((q) => ({ p: [q[0], lv(), q[1]], yaw: 99, water: true }));
    const pe = pier.world(pier.len + 25, 0); P.water.push({ p: [pe[0], lv(), pe[1]], yaw: 99, water: true });
    P.ready = true; P.t = performance.now();
    return P;
  }

  // ---------------------------------------------------------------- CPU: the dataset's day
  const S = {
    on: Q.get('birds') !== '0', groups: [], dives: 0, splashes: [], log: [], lastRec: -1e9, frame: 0, readback: null, rbState: 'idle',
    want: null, counts: null, events: [], dbg: +(Q.get('birdDbg') ?? 0), view: { meshP: 0, meshG: 0, imp: 0 }, NB, NG,
  };
  let cur = 0, seedN = 1, nextDive = 0;
  function sunTimes() {
    const day = state.day;
    if (S._sunDay === day) return S._sun;
    let sr = 6, ss = 18, prev = null;
    for (let h = 3; h <= 22; h += 0.02) { const el = sunPosition(utcMsOf(day, h)).el; if (prev !== null) { if (prev < -0.833 && el >= -0.833) sr = h; if (prev >= -0.833 && el < -0.833) ss = h; } prev = el; }
    S._sunDay = day; S._sun = { sr, ss, noon: (sr + ss) / 2 };
    return S._sun;
  }
  // the dataset's clock is an equinox day (sunrise 06:00, sunset 18:00): the date's own hour moved onto it
  function dsHour(h) {
    const { sr, ss, noon } = sunTimes();
    const k = [[0, 0], [sr, 6], [noon, 12], [ss, 18], [24, 24]];
    for (let j = 0; j < 4; j++) if (h <= k[j + 1][0]) return k[j][1] + (k[j + 1][1] - k[j][1]) * (h - k[j][0]) / Math.max(k[j + 1][0] - k[j][0], 1e-6);
    return h;
  }
  const monthOf = () => clamp(Math.floor(((state.doy ?? 300) - 1) / 30.44), 0, 11);
  const hourRow = (s, h) => s.hourly[clamp(Math.floor(h), 0, 23)];
  const lerpRow = (s, h, key) => { const a = s.hourly[clamp(Math.floor(h), 0, 23)][key] ?? 0, b = s.hourly[(Math.floor(h) + 1) % 24][key] ?? 0, t = h - Math.floor(h); return a + (b - a) * t; };
  const wetDay = () => (state.dayP?.regime === 'rain' || /rain|storm|thunder/.test(state.dayP?.name || ''));
  // where and what, read from the dataset's text for the hour (rows that say only "roost" take the night row's place)
  function plan(si, h) {
    const s = SP[si]; let row = hourRow(s, h);
    let where = (row.where || '').toLowerCase(), act = (row.activity || '').toLowerCase();
    if (/^(night )?roost$|^cliff roost$/.test(where.trim()) || where.trim() === 'roost') { where = (s.hourly[0].where || '').toLowerCase() + ' ' + where; }
    const txt = where + ' ' + act;
    const m = monthOf();
    const present = Math.round(LOCAL[si] * (s.monthly_abundance[m] ?? 0.5) * lerpRow(s, h, 'relative_abundance') * (/off map/.test(where) ? 0 : 1));
    const air = lerpRow(s, h, 'airborne_fraction') * (wetDay() ? 0.1 : 1);
    const fly = Math.round(present * air), sit = present - fly;
    const P0 = {};
    const add = (k, w) => { P0[k] = (P0[k] || 0) + w; };
    // perches
    const perch = {};
    const padd = (k, w) => { perch[k] = (perch[k] || 0) + w; };
    if (/cliff|cove rocks|point la jolla|goldfish|bird rock/.test(txt)) padd(si === 0 ? 'cliff' : 'coverocks', 2);
    if (/wet sand|swash|sand flat/.test(txt)) padd('wet', 2);
    if (/dry/.test(txt)) padd('dry', 1);
    if (/pier rail|pier end|pier\b/.test(txt) && si > 0) padd('rail', 1.2);
    if (/lifeguard/.test(txt)) padd('tower', 0.4);
    if (/kellogg|picnic|lawn|parking|boardwalk/.test(txt)) padd('park', 1.2);
    if (/water|raft|ocean|kelp/.test(txt)) padd('water', si === 0 ? 1 : 1.5);
    if (/\bbeach\b/.test(txt) && !perch.wet) padd('wet', 1);
    if (!Object.keys(perch).length) padd(si === 0 ? 'cliff' : 'wet', 1);
    // flights
    if (si === 0) {
      if (/lines|flight lines|leave roost|return to roost/.test(txt)) add(h < 12 ? 'commuteN' : 'commuteS', 2);
      if (/plunge|forag/.test(txt)) add('forage', 1.2);
      if (/wave-slope|soaring|skim/.test(txt)) add('waveslope', 1);
      if (/loafing on water/.test(txt)) add('waveslope', 0.6);
    } else if (si === 2 && /pelican|klepto/.test(txt)) add('follow', 2);
    else if (si === 3 && /ocean|sea/.test(txt)) add('atsea', 2);
    else {
      if (/soar|slope/.test(txt)) add('cliffsoar', 0.6);
      if (/swash|bathing|surf/.test(txt)) add('swash', 0.6);
      add('patrol', 1);
    }
    return { present, fly, sit, flights: P0, perches: perch, where, act };
  }
  // ---------------------------------------------------------------- CPU: groups
  const rand = () => { seedN = (seedN * 1103515245 + 12345) >>> 0; return seedN / 4294967296; };
  const newGroup = (o) => ({ id: seedN++, n: 0, cap: GS, s: 0, dir: 1, t0: 0, ...o });
  function routeFor(kind) {
    const PP = sites();
    if (kind === 'commuteN') return { pts: [...PP.route5], mode: 'once' };
    if (kind === 'commuteS') return { pts: [...PP.route5].reverse(), mode: 'roost' };
    if (kind === 'waveslope') { const r = PP.route5.slice(4, 8); return { pts: r.length > 1 ? r : PP.route5, mode: 'pingpong' }; }
    if (kind === 'patrol') { const r = PP.shore.map(([x, z]) => [x + 0.97 * 8, z + 0.25 * 8]); return { pts: r.filter((_, k) => k % 6 === 0), mode: 'pingpong' }; }
    if (kind === 'swash') return { pts: PP.routeSwash.length > 1 ? PP.routeSwash : PP.route5.slice(4, 8), mode: 'pingpong' };
    return null;
  }
  function circleFor(kind, si) {
    const PP = sites();
    if (kind === 'forage') { const pool = [...PP.route15.slice(2, 5), ...PP.route8.slice(4, 8)]; const c = pool[Math.floor(rand() * pool.length)] || [5300, 4000]; return { c, r: 30 + 25 * rand(), alt: 8 + 6 * rand() }; }
    if (kind === 'cliffsoar') { const g = COAST[Math.floor(rand() * 3)]; const e = toDepth([g[0] - g[2] * 150, g[1] - g[3] * 150], [g[2], g[3]], 1) || [g[0], g[1]]; return { c: [e[0] + g[2] * 10, e[1] + g[3] * 10], r: 35 + 20 * rand(), alt: 18 + 18 * rand(), lift: 0.9 }; }
    if (kind === 'atsea') { const pool = PP.route30.length ? PP.route30 : PP.route15; const c = pool[Math.floor(rand() * pool.length)] || [5000, 3500]; return { c: [c[0] - 300 * rand(), c[1]], r: 120 + 80 * rand(), alt: 5 + 12 * rand() }; }
    void si; return null;
  }
  const FORMS = { line: 0, echL: 1, echR: 2, V: 3, loose: 4 };
  function makeFlock(si, kind, n) {
    const g = newGroup({ si, task: 1, kind, n, cap: Math.min(GS, Math.max(n, 1)) });
    const sp = SP[si];
    if (si === 0) {
      const evening = kind === 'commuteS'; const u = rand();
      g.form = u < (evening ? 0.4 : 0.55) ? FORMS.line : u < (evening ? 0.6 : 0.8) ? (rand() < 0.5 ? FORMS.echL : FORMS.echR) : FORMS.V;
      if (kind === 'forage') g.form = FORMS.loose;
      const sp2 = sp.formation?.spacing_m || { along: [1.5, 3], across: [1, 2] };
      g.along = 1.2 + sp2.along[0] + (sp2.along[1] - sp2.along[0]) * rand();   // centre to centre: a body length plus the gap
      g.across = 1.3 + 0.5 * (sp2.across[0] + (sp2.across[1] - sp2.across[0]) * rand());
      const r = rand();
      if (kind === 'waveslope') { g.cm = 1; g.clr = 1.2; }
      else if (kind === 'forage') { g.cm = 2; }
      else { g.cm = r < 0.55 ? 0 : r < 0.8 ? 1 : 2; g.clr = g.cm === 0 ? 0.33 : 1.2; }
      g.alt = 3 + 12 * rand(); g.speed = 12 * (0.92 + 0.16 * rand());
    } else {
      g.form = FORMS.loose; g.along = 12 + 10 * rand(); g.across = 8 + 6 * rand(); g.cm = kind === 'swash' ? 1 : 2; g.clr = 1.6;
      g.alt = kind === 'patrol' ? 4 + 10 * rand() : 6 + 8 * rand(); g.speed = (sp.flight?.speed_ms?.value ?? 11) * (0.85 + 0.2 * rand());
    }
    g.lift = 0;
    const rt = routeFor(kind);
    if (rt && rt.pts.length > 1) { g.route = rt; g.s = rand() * polyLen(rt.pts) * (kind === 'commuteN' || kind === 'commuteS' ? 0.6 : 1); }
    else { const c = circleFor(kind, si); g.circle = c || { c: [5300, 4000], r: 60, alt: 10 }; g.alt = g.circle.alt; g.lift = g.circle.lift || 0; g.s = rand() * 6.28; g.cm = 2; }
    return g;
  }
  function makePerch(si, site, n) {
    const PP = sites(); const list = site === 'coverocks' ? PP.cliff.filter((c) => c.coveK) : PP[site];
    if (!list || !list.length) return null;
    const g = newGroup({ si, task: 2, kind: 'perch', site, n, cap: GS });
    // a loose flock round one place: spots 0.6-1.5 m apart (gulls), 1-2 m (pelicans); the rail one bird per post gap
    const c0 = list[Math.floor(rand() * list.length)]; g.spots = [];
    for (let k = 0; k < GS; k++) {
      let p;
      if (site === 'rail') { const j = (list.indexOf(c0) + k * (2 + Math.floor(rand() * 3))) % list.length; p = { ...list[j], r: 0.4 }; }
      else if (site === 'tower') { const tw = list[k % list.length]; const a = rand() * 6.28, r = rand() * tw.r; p = { p: [tw.p[0] + Math.cos(a) * r, tw.p[1], tw.p[2] + Math.sin(a) * r], yaw: 99, r: 0.3 }; }
      else if (site === 'cliff' || site === 'coverocks') { p = { ...list[(list.indexOf(c0) + k) % list.length], r: 0.3 }; }
      else if (site === 'water') { const a = rand() * 6.28, r = Math.sqrt(rand()) * (si === 0 ? 14 : 22); p = { p: [c0.p[0] + Math.cos(a) * r, lv(), c0.p[2] + Math.sin(a) * r], yaw: 99, water: true, r: 0 }; }
      else { const a = rand() * 6.28, r = Math.sqrt(rand()) * (si === 0 ? 6 : 9) + 0.6; const x = c0.p[0] + Math.cos(a) * r, z = c0.p[2] + Math.sin(a) * r; p = { p: [x, gh(x, z), z], yaw: 99, r: 1.2 }; }
      g.spots.push(p);
    }
    return g;
  }
  const polyLen = (pts) => { let L = 0; for (let k = 1; k < pts.length; k++) L += Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]); return L; };
  function polyAt(pts, s) {
    for (let k = 1; k < pts.length; k++) { const L = Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]); if (s <= L || k === pts.length - 1) { const t = clamp(s / Math.max(L, 1e-6), 0, 1); return { p: [pts[k - 1][0] + (pts[k][0] - pts[k - 1][0]) * t, pts[k - 1][1] + (pts[k][1] - pts[k - 1][1]) * t], d: [(pts[k][0] - pts[k - 1][0]) / Math.max(L, 1e-6), (pts[k][1] - pts[k - 1][1]) / Math.max(L, 1e-6)] }; } s -= L; }
    return { p: pts[0], d: [1, 0] };
  }
  // move the flock anchors; a flock at the end of a "roost" route lands on the cliffs; pingpong turns round in an arc
  function moveAnchors(dt) {
    for (const g of S.groups) {
      if (g.task !== 1) continue;
      if (g.follow) { const L = S.groups.find((q) => q.id === g.follow); if (L && L.anchor) { const d = L.dirv || [1, 0]; g.anchor = [L.anchor[0] - d[0] * 10, L.anchor[1] + 4, L.anchor[2] - d[1] * 10]; g.dirv = d; g.vel = L.vel; continue; } g.follow = null; g.circle = circleFor('atsea'); g.cm = 2; }
      if (g.route) {
        const pts = g.route.pts, Ltot = polyLen(pts);
        g.s += g.speed * dt * g.dir;
        if (g.s > Ltot || g.s < 0) {
          if (g.route.mode === 'pingpong') { g.dir *= -1; g.s = clamp(g.s, 0, Ltot); }
          else if (g.route.mode === 'roost') { retask(g, 'cliff'); continue; }
          else { g.route = { pts: [...pts].reverse(), mode: 'pingpong' }; g.s = 0; g.dir = 1; }
        }
        const a = polyAt(pts, g.s); const d = [a.d[0] * g.dir, a.d[1] * g.dir];
        // smooth the heading so a corner or a turn round is an arc
        const d0 = g.dirv || d; const k = Math.min(dt * 0.25, 1); let dn = [d0[0] + (d[0] - d0[0]) * k, d0[1] + (d[1] - d0[1]) * k]; const l = Math.hypot(dn[0], dn[1]) || 1; dn = [dn[0] / l, dn[1] / l];
        const prev = g.anchor;
        g.anchor = [a.p[0], g.cm >= 2 ? MSL + g.alt : lv() + g.clr, a.p[1]];
        if (prev && Math.hypot(g.anchor[0] - prev[0], g.anchor[2] - prev[2]) < 30) { g.anchor[0] = prev[0] + dn[0] * g.speed * dt + (g.anchor[0] - prev[0] - dn[0] * g.speed * dt) * 0.05; g.anchor[2] = prev[2] + dn[1] * g.speed * dt + (g.anchor[2] - prev[2] - dn[1] * g.speed * dt) * 0.05; }
        g.dirv = dn; g.vel = [dn[0] * g.speed, 0, dn[1] * g.speed];
      } else if (g.circle) {
        const c = g.circle; g.s += g.speed * dt / c.r;
        g.anchor = [c.c[0] + Math.cos(g.s) * c.r, MSL + c.alt, c.c[1] + Math.sin(g.s) * c.r];
        g.dirv = [-Math.sin(g.s), Math.cos(g.s)]; g.vel = [g.dirv[0] * g.speed, 0, g.dirv[1] * g.speed];
      }
    }
  }
  function retask(g, site) {
    const p = makePerch(g.si, site, g.n); if (!p) { g.task = 0; return; }
    Object.assign(g, { task: 2, kind: 'perch', site, spots: p.spots, route: null, circle: null });
    writeGroup(g, true);
  }
  // ---------------------------------------------------------------- CPU -> GPU
  function writeGroup(g, birdsToo, spawnFar = false) {
    const b = g.block; if (b === undefined) return;
    const o = (NB * 5 + b * 4) * 4;
    const an = g.anchor || (g.spots ? g.spots[0].p : [0, 0, 0]); const d = g.dirv || [1, 0]; const vel = g.vel || [0, 0, 0];
    cfg.set([an[0], an[1], an[2], Math.atan2(d[0], d[1]), vel[0], vel[1], vel[2], g.task, g.form ?? 4, g.cm ?? 2, g.clr ?? 1, g.lift ?? 0, g.along ?? 3, g.across ?? 2, g.si, g.n], o);
    if (!birdsToo) return;
    const cam = S.cam || [0, 0, 0];
    for (let k = 0; k < GS; k++) {
      const i = b * GS + k, q = i * 20, act = k < g.n ? 1 : 0;
      const sp = g.spots ? g.spots[k % g.spots.length] : null;
      const sd = ((i * 0.6180339) % 1) * 0.9 + 0.05;
      const juv = ((i * 0.7548776) % 1) < JUV[g.si] ? 1 : 0;
      const pp = sp ? sp.p : an;
      const far = Math.hypot(pp[0] - cam[0], pp[2] - cam[2]) > 350;
      // a bird that must arrive in view flies in from 700 m along the coast; one leaving goes back there
      const ex = [pp[0] + 600 * (k % 2 ? 1 : -0.3), MSL + 25, pp[2] + 700 * (k % 2 ? -1 : 1)];
      cfg.set([g.si, juv, sd, act], q);
      cfg.set([pp[0], pp[1], pp[2], sp ? (sp.water ? 1 : sp.rail ? 2 : 0) : 0], q + 4);
      cfg.set([cfg[q + 8], cfg[q + 9], cfg[q + 10], cfg[q + 11]], q + 8);
      cfg.set([sp && sp.yaw < 50 ? sp.yaw : 99, sp ? (sp.r ?? 1) : 1, sp && sp.rail ? sp.rail[0] : 0, sp && sp.rail ? sp.rail[1] : 0], q + 12);
      cfg.set([ex[0], ex[1], ex[2], (far || spawnFar === 'place') && spawnFar !== 'fly' ? 0 : 1], q + 16);
    }
    g.dirty = true;
  }
  let fullUpload = true;
  function upload() {
    if (fullUpload) { device.queue.writeBuffer(CF, 0, cfg); fullUpload = false; return; }
    for (const g of S.groups) {
      if (g.block === undefined) continue;
      if (g.dirty) { device.queue.writeBuffer(CF, g.block * GS * 80, cfg, g.block * GS * 20, GS * 20); g.dirty = false; }
    }
    device.queue.writeBuffer(CF, NB * 80, cfg, NB * 20, NG * 16);
  }
  const freeBlock = () => { const used = new Set(S.groups.map((g) => g.block)); for (let b = 0; b < NG; b++) if (!used.has(b)) return b; return -1; };
  function addGroup(g, spawn) { if (!g) return null; const b = freeBlock(); if (b < 0) return null; g.block = b; S.groups.push(g); moveAnchors(0); writeGroup(g, true, spawn); return g; }
  function dropGroup(g) { g.n = 0; writeGroup(g, true); g.dying = performance.now(); }
  // reconcile the groups with the dataset's numbers for now; init: place everything at once
  function reconcile(init) {
    const h = dsHour(state.time);
    const want = {}, rows = [];
    for (let si = 0; si < 5; si++) {
      const pl = plan(si, h); rows.push(pl);
      const fw = Object.values(pl.flights).reduce((a, b) => a + b, 0) || 1, pw = Object.values(pl.perches).reduce((a, b) => a + b, 0) || 1;
      for (const [k, w] of Object.entries(pl.flights)) want[`${si}|f|${k}`] = Math.round(pl.fly * w / fw);
      for (const [k, w] of Object.entries(pl.perches)) want[`${si}|p|${k}`] = Math.round(pl.sit * w / pw);
    }
    S.want = want; S.plan = rows; S.dsHour = h;
    // drop groups whose key is no longer wanted, or shrink
    const have = {};
    for (const g of S.groups) { if (g.dying || g.staged) continue; const key = `${g.si}|${g.task === 1 ? 'f' : 'p'}|${g.task === 1 ? g.kind : g.site}`; (have[key] = have[key] || []).push(g); }
    for (const [key, gs] of Object.entries(have)) {
      const w = want[key] || 0; let n = gs.reduce((a, g) => a + g.n, 0);
      while (n > w * 1.2 + 2 && gs.length) {
        const g = gs[gs.length - 1]; const ex = n - w;
        if (g.n <= ex || init) { n -= g.n; gs.pop(); if (init) { S.groups.splice(S.groups.indexOf(g), 1); } else { // a perch group at a time of day change: take off as a flock if one is wanted
            const fk = Object.keys(want).find((k) => k.startsWith(`${g.si}|f|`) && (want[k] || 0) > (have[k] || []).reduce((a, q) => a + q.n, 0) + 2);
            if (g.task === 2 && fk) { const kind = fk.split('|')[2]; const fl = makeFlock(g.si, kind, g.n); Object.assign(g, { task: 1, kind, spots: null, form: fl.form, along: fl.along, across: fl.across, cm: fl.cm, clr: fl.clr, alt: fl.alt, speed: fl.speed, lift: fl.lift, route: fl.route, circle: fl.circle, s: 0 });
              if (g.route) { const c = g.spots0 || null; void c; } (have[fk] = have[fk] || []).push(g); moveAnchors(0); writeGroup(g, true); }
            else dropGroup(g); } }
        else { g.n -= ex; n -= ex; writeGroup(g, true); }
      }
    }
    // grow or add
    for (const [key, w] of Object.entries(want)) {
      const [siS, ty, kind] = key.split('|'); const si = +siS;
      const gs = (have[key] || []).filter((g) => !g.dying); let n = gs.reduce((a, g) => a + g.n, 0);
      if (w <= n + (init ? 0 : 2)) continue;
      let need = w - n;
      for (const g of gs) { if (need <= 0) break; const room = (ty === 'f' ? g.cap : GS) - g.n; if (room > 0 && ty === 'p') { const k = Math.min(room, need); g.n += k; need -= k; writeGroup(g, true); } }
      let guard = 0;
      while (need > 0 && guard++ < 20) {
        let g;
        if (ty === 'f') {
          const gsz = SP[si].group_size || {}; const r = si === 0 ? (gsz.flying_typical || [3, 12]) : (gsz.typical || [2, 20]);
          let n2 = Math.round(r[0] + (Math.min(r[1], 30) - r[0]) * rand() ** 1.6);
          if (si === 0 && rand() < 0.06) n2 = 15 + Math.floor(15 * rand());   // now and then a big flock, up to about 30
          n2 = clamp(Math.min(n2, need), 1, GS);
          g = makeFlock(si, kind, n2);
          if (kind === 'follow') { const pel = S.groups.filter((q) => q.si === 0 && q.task === 1); if (pel.length) { g.follow = pel[Math.floor(rand() * pel.length)].id; g.route = null; g.circle = null; } }
        } else g = makePerch(si, kind, Math.min(need, GS));
        if (!g) break;
        if (!addGroup(g, init ? 'place' : null)) break;
        need -= g.n;
      }
    }
    // dead groups whose birds have gone
    S.groups = S.groups.filter((g) => !(g.dying && performance.now() - g.dying > 90000));
    for (const g of S.groups) if (g.dying && performance.now() - g.dying > 90000) g.block = undefined;
  }
  // dives: in foraging flocks, Poisson per bird [rate estimate: one dive per bird per 40 s during a bout]
  function dives(dt) {
    for (const g of S.groups) {
      if (g.task !== 1 || g.si !== 0 || (g.kind !== 'forage' && g.kind !== 'commuteN')) continue;
      const rate = g.kind === 'forage' ? 1 / 40 : 1 / 600;
      for (let k = 0; k < g.n; k++) if (rand() < rate * dt) dive(g, k);
    }
  }
  function dive(g, k, at) {
    const i = g.block * GS + k, q = i * 20 + 8;
    const an = g.anchor || [0, 0, 0];
    const p = at || [an[0] + (rand() - 0.5) * 40, an[2] + (rand() - 0.5) * 40];
    // dive heights: Arnqvist 1992 bins <2, 2-6, 6-12, 12-18 m, none from 18 m or more
    const u = rand(), hgt = u < 0.15 ? 1.5 + rand() * 0.5 : u < 0.45 ? 2 + 4 * rand() : u < 0.85 ? 6 + 6 * rand() : 12 + 6 * rand();
    cfg.set([p[0], p[1], hgt, ++nextDive], q);
    device.queue.writeBuffer(CF, q * 4, cfg, q, 4);
    S.dives++;
  }

  // ---------------------------------------------------------------- per frame
  const ub = new Float32Array(16);
  let lastKey = '';
  S.step = (enc, dt, simTime, camPos, tw) => {
    if (!S.on) return;
    S.cam = camPos; S.frame++;
    const key = `${state.day}|${Math.round(state.time * 4)}`;
    const jump = lastKey && Math.abs((S._lastT ?? state.time) - state.time) > 0.5;
    if (!lastKey || jump || S.forceInit) { S.groups = []; cfg.fill(0); fullUpload = true; S.reset(); reconcile(true); S.forceInit = false; }
    else if (performance.now() - S.lastRec > 2000 && dt > 0) { reconcile(false); S.lastRec = performance.now(); }
    lastKey = key; S._lastT = state.time;
    if (dt > 0) { moveAnchors(dt); dives(dt); }
    for (const g of S.groups) writeGroup(g, false);
    upload();
    const m = monthOf(); const sun = sunTimes(); const night = state.time < sun.sr - 0.3 || state.time > sun.ss + 0.3 ? 1 : 0;
    ub.set([Math.min(dt, 0.05), simTime, S.frame, dt > 0 ? 1 : (S.place ? 2 : 1), bot.x, bot.y, bot.z, bot ? 1 : 0, m, night, SNP, IMP_PX, lv(), 0, 0, 0]);
    device.queue.writeBuffer(UB, 0, ub);
    device.queue.writeBuffer(ARGS, 0, new Uint32Array([mesh.nP, 0, 0, 0, mesh.nG, 0, mesh.firstG, 0, 6, 0, 0, 0, 6, 0, 0, 0, mesh.nP, 0, 0, 0, mesh.nG, 0, mesh.firstG, 0]));
    const cp = enc.beginComputePass({ label: 'birds', ...(tw ? { timestampWrites: tw } : {}) });
    cp.setPipeline(pSim); cp.setBindGroup(0, simBG[cur]); cp.dispatchWorkgroups(Math.ceil(NB / 64)); cp.end();
    cur = 1 - cur;   // SB[cur] now holds this frame's state
    // read the state back now and then (positions for the sound, the splashes, the counts)
    if (S.rbState === 'idle' && S.frame % 8 === 0) { enc.copyBufferToBuffer(SB[cur], 0, RB, 0, NB * 80); S.rbState = 'copied'; }
    else if (S.rbState === 'copied') { S.rbState = 'mapping'; RB.mapAsync(GPUMapMode.READ).then(() => { const a = new Float32Array(RB.getMappedRange().slice(0)); RB.unmap(); readState(a); S.rbState = 'idle'; }).catch(() => { S.rbState = 'idle'; }); }
  };
  function readState(a) {
    const prev = S.readback; S.readback = a; S.rbTime = performance.now();
    const c = { fly: [0, 0, 0, 0, 0], stand: [0, 0, 0, 0, 0], float: [0, 0, 0, 0, 0], total: 0 };
    for (let i = 0; i < NB; i++) {
      const mode = a[i * 20 + 3]; if (!mode) continue;
      const si = cfg[i * 20]; c.total++;
      if (mode === 3) c.stand[si]++; else if (mode === 4 || mode === 8) c.float[si]++; else c.fly[si]++;
      if (prev && prev[i * 20 + 3] === 7 && mode === 8) S.events.push({ kind: 'splash', p: [a[i * 20], a[i * 20 + 1], a[i * 20 + 2]], t: performance.now() });
    }
    S.counts = c;
    if (S.events.length > 20) S.events.splice(0, S.events.length - 20);
  }
  S.draw = (enc, sceneTex, tw) => {
    if (!S.on || !S.frame) return;
    if (!depTex || depTex.width !== sceneTex.width || depTex.height !== sceneTex.height) {
      depTex?.destroy(); depthTex?.destroy();
      depTex = device.createTexture({ size: [sceneTex.width, sceneTex.height], format: 'rgba16float', usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING });
      depthTex = device.createTexture({ size: [sceneTex.width, sceneTex.height], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
      drawBG = null;
    }
    if (!drawBG || drawBG.cur !== cur) {
      drawBG = device.createBindGroup({ layout: bgl, entries: [
        { binding: 0, resource: { buffer: RUbuf } }, { binding: 1, resource: { buffer: UB } }, { binding: 2, resource: { buffer: SB[cur] } }, { binding: 3, resource: { buffer: CF } },
        { binding: 4, resource: { buffer: LIST } }, { binding: 5, resource: { buffer: MESH } }, { binding: 6, resource: depTex.createView() }, { binding: 7, resource: skyView }, { binding: 8, resource: samp }] });
      drawBG.cur = cur;
    }
    enc.copyTextureToTexture({ texture: sceneTex }, { texture: depTex }, [sceneTex.width, sceneTex.height]);
    const rp = enc.beginRenderPass({ label: 'birds', colorAttachments: [{ view: sceneTex.createView(), loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' }, ...(tw ? { timestampWrites: tw } : {}) });
    rp.setBindGroup(0, drawBG);
    const dbg = S.dbg;   // (test: 1 no mirror images, 2 no shadows, 4 no impostors, 8 no meshes)
    if (!(dbg & 1)) { rp.setPipeline(pMirP); rp.drawIndirect(ARGS, 64); rp.setPipeline(pMirG); rp.drawIndirect(ARGS, 80); }
    if (!(dbg & 2)) { rp.setPipeline(pShadow); rp.drawIndirect(ARGS, 48); }
    if (!(dbg & 8)) { rp.setPipeline(pMeshP); rp.drawIndirect(ARGS, 0); rp.setPipeline(pMeshG); rp.drawIndirect(ARGS, 16); }
    if (!(dbg & 4)) { rp.setPipeline(pImp); rp.drawIndirect(ARGS, 32); }
    rp.end();
  };
  S.reset = () => { const z = new Float32Array(NB * 20); device.queue.writeBuffer(SB[0], 0, z); device.queue.writeBuffer(SB[1], 0, z); S.readback = null; };
  // test views: a flock or a perch group placed by hand near a point (the dataset still sets everything else)
  S.stage = (o) => {
    const si = o.si ?? 0;
    let g;
    if (o.perch) { g = makePerch(si, o.perch, o.n ?? 12); if (g && o.near) { const sorted = sites()[o.perch === 'coverocks' ? 'cliff' : o.perch].slice().sort((a, b) => Math.hypot(a.p[0] - o.near[0], a.p[2] - o.near[1]) - Math.hypot(b.p[0] - o.near[0], b.p[2] - o.near[1]));
      const c0 = sorted[0]; if (o.perch === 'rail') { g.spots = sorted.slice(0, GS).map((q) => ({ ...q, r: 0.4 })).filter((_, k) => k % 2 === 0); while (g.spots.length < GS) g.spots.push(g.spots[g.spots.length - 1]); }
      else g.spots = g.spots.map((s) => { const dx = s.p[0] - g.spots[0].p[0], dz = s.p[2] - g.spots[0].p[2]; const x = c0.p[0] + dx, z = c0.p[2] + dz; return { ...s, p: [x, o.perch === 'water' ? lv() : (o.perch === 'tower' ? s.p[1] : gh(x, z)), z] }; }); } }
    else {
      g = makeFlock(si, o.kind ?? 'waveslope', o.n ?? 7);
      if (o.form !== undefined) g.form = FORMS[o.form] ?? o.form;
      if (o.cm !== undefined) g.cm = o.cm; if (o.clr !== undefined) g.clr = o.clr; if (o.alt !== undefined) g.alt = o.alt;
      if (o.from && o.dir) { const L = 3000; g.route = { pts: [[o.from[0] - o.dir[0] * 10, o.from[1] - o.dir[1] * 10], [o.from[0] + o.dir[0] * L, o.from[1] + o.dir[1] * L]], mode: 'once' }; g.s = 10; g.circle = null; g.dirv = o.dir; }
      if (o.circle) { g.route = null; g.circle = o.circle; g.alt = o.circle.alt; g.cm = 2; g.s = 0; }
    }
    if (!g) return null;
    g.staged = true;
    return addGroup(g, 'place');
  };
  S.dive = (g, k, at) => dive(g, k, at);
  S.unstage = () => {   // remove the hand-placed groups at once (their birds cleared, not flown off)
    for (const g of S.groups.filter((q) => q.staged)) {
      g.n = 0; g.task = 0; writeGroup(g, true); const z = new Float32Array(GS * 20);
      device.queue.writeBuffer(CF, g.block * GS * 80, cfg, g.block * GS * 20, GS * 20); device.queue.writeBuffer(CF, NB * 80 + g.block * 64, cfg, NB * 20 + g.block * 16, 16);
      device.queue.writeBuffer(SB[0], g.block * GS * 80, z); device.queue.writeBuffer(SB[1], g.block * GS * 80, z);
      S.groups.splice(S.groups.indexOf(g), 1);
    }
  };
  S.warm = async (secs, t0 = 0) => {   // run the birds (and the spray) on alone, the scene held, for still frames
    for (let k = 0; k < Math.round(secs * 60); k++) { const enc = device.createCommandEncoder(); S.step(enc, 1 / 60, t0 + k / 60, S.cam); if (spray) spray.step(enc, 1 / 60, t0 + k / 60); device.queue.submit([enc.finish()]); if (k % 30 === 29) await device.queue.onSubmittedWorkDone(); }
    await device.queue.onSubmittedWorkDone();
  };
  S.info = () => ({ groups: S.groups.map((g) => ({ si: g.si, task: g.task, kind: g.kind, site: g.site, n: g.n, form: g.form, cm: g.cm, block: g.block, anchor: g.anchor?.map((v) => +v.toFixed(1)) })), want: S.want, counts: S.counts, dsHour: S.dsHour, dives: S.dives, sun: sunTimes() });
  S.sites = sites; S.dsHourOf = dsHour; S.plan = null;
  S.birdsNear = (p, r, si) => {   // from the last readback: [x, y, z, mode, flapping, phase] of birds within r
    const a = S.readback; if (!a) return [];
    const out = [];
    for (let i = 0; i < NB; i++) { const m = a[i * 20 + 3]; if (!m) continue; if (si !== undefined && cfg[i * 20] !== si) continue; const dx = a[i * 20] - p[0], dy = a[i * 20 + 1] - p[1], dz = a[i * 20 + 2] - p[2]; if (dx * dx + dy * dy + dz * dz < r * r) out.push({ i, si: cfg[i * 20], p: [a[i * 20], a[i * 20 + 1], a[i * 20 + 2]], v: [a[i * 20 + 4], a[i * 20 + 5], a[i * 20 + 6]], mode: m, flap: a[i * 20 + 9], ph: a[i * 20 + 7] }); }
    return out;
  };
  return S;
}
