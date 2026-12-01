// (v124) the city layer: buildings, trees and the park ground from world/city (baked by world/city/tools/s6_walk_bake.py)
// for the ray marcher. Buildings are a 2.5D layer over the terrain (roof heights and a signed wall distance at 1 m,
// roof colours at 0.5 m from the ERI ortho crops), trees are instanced distance-field impostors (palms, broadleaf,
// conifer), both streamed by 256 m tile round the walker; far away (and in tiles not loaded yet) 4 m extruded blocks.
// Buildings (c) OpenStreetMap contributors and Microsoft, ODbL 1.0. Lidar USGS 3DEP. Imagery NOAA NGS ERI.
export const CITY_ATTRIB = 'Buildings (c) OpenStreetMap contributors and Microsoft, ODbL 1.0. Lidar USGS 3DEP. Imagery NOAA NGS ERI.';

export async function loadCity({ device, ROOT, Q }) {
  const base = ROOT + 'world/city/walk/';
  const man = await (await fetch(base + 'manifest.json', { cache: 'no-store' })).json();
  const objs = new Float32Array(await (await fetch(base + 'objects.bin')).arrayBuffer());
  const coarse = new Uint16Array(await (await fetch(base + 'coarse.bin')).arrayBuffer());
  const { X0, Z0, NTX, NTZ, CX, CZ, nb, nt } = man, T = man.tile, NTT = NTX * NTZ;
  const SLOTS = +(Q.get('cslots') ?? 24), FINE_T = +(Q.get('cfine') ?? 650);
  const SU = GPUTextureUsage, BU = GPUBufferUsage;
  // coarse 4 m map with a max-top mip chain (A: max top, G: min distance; the shader reads level 0 and level 3)
  const NM = 7, mips = [coarse];   // (levels 3 and 6: 32 m and 256 m cells)
  for (let l = 1; l < NM; l++) {
    const s = mips[l - 1], w = CX >> (l - 1), h = CZ >> (l - 1), w2 = w >> 1, h2 = h >> 1, d = new Uint16Array(w2 * h2 * 4);
    for (let j = 0; j < h2; j++) for (let i = 0; i < w2; i++) {
      let top = 0, dist = 65535;
      for (let b = 0; b < 2; b++) for (let a = 0; a < 2; a++) { const c = ((2 * j + b) * w + 2 * i + a) * 4; top = Math.max(top, s[c + 3]); dist = Math.min(dist, s[c + 1]); }
      const o = (j * w2 + i) * 4; d[o + 1] = dist; d[o + 3] = top;
    }
    mips.push(d);
  }
  const cgC = device.createTexture({ size: [CX, CZ], mipLevelCount: NM, format: 'rgba16uint', usage: SU.TEXTURE_BINDING | SU.COPY_DST });
  mips.forEach((m, l) => device.queue.writeTexture({ texture: cgC, mipLevel: l }, m, { bytesPerRow: (CX >> l) * 8 }, [CX >> l, CZ >> l]));
  const img = async (u) => createImageBitmap(await (await fetch(u)).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const ccC = device.createTexture({ size: [CX, CZ], format: 'rgba8unorm-srgb', usage: SU.TEXTURE_BINDING | SU.COPY_DST | SU.RENDER_ATTACHMENT });
  device.queue.copyExternalImageToTexture({ source: await img(base + 'coarse_col.png') }, { texture: ccC }, [CX, CZ]);
  const cgF = device.createTexture({ size: [T, T, SLOTS], format: 'rgba16uint', usage: SU.TEXTURE_BINDING | SU.COPY_DST });
  const ctF = device.createTexture({ size: [T, T, SLOTS], format: 'rgba16uint', usage: SU.TEXTURE_BINDING | SU.COPY_DST });   // (v125: rg the two nearest trees, ba the streets (s7_streets.py))
  const crF = device.createTexture({ size: [2 * T, 2 * T, SLOTS], format: 'rgba8unorm-srgb', usage: SU.TEXTURE_BINDING | SU.COPY_DST | SU.RENDER_ATTACHMENT });
  // objects: buildings (3 vec4), trees (2 vec4), then the tile table (slot per tile, -1 none)
  const TB = nb * 3, TT = TB + nt * 2, NTV = Math.ceil(NTT / 4);
  const obuf = device.createBuffer({ size: (TT + NTV) * 16, usage: BU.STORAGE | BU.COPY_DST });
  device.queue.writeBuffer(obuf, 0, objs);
  const table = new Float32Array(NTV * 4).fill(-1);
  const writeTable = () => device.queue.writeBuffer(obuf, TT * 16, table);
  writeTable();
  const has = new Set(man.tiles.map(([i, j]) => j * NTX + i));
  const slotOf = new Map(), owner = new Array(SLOTS).fill(-1), cpu = new Map(), pending = new Set();
  const st = { ver: 0, loaded: 0, fetched: 0, bytes: 0 };
  let lastWant = new Set();
  async function loadTile(k, slot) {
    const i = k % NTX, j = Math.floor(k / NTX);
    pending.add(k);
    try {
      const [g, r] = await Promise.all([fetch(`${base}fine/g_${i}_${j}.bin`).then((x) => x.arrayBuffer()), img(`${base}fine/r_${i}_${j}.png`)]);
      const a = new Uint16Array(g), geo = a.subarray(0, T * T * 4);
      let tr = a.subarray(T * T * 4);
      if (tr.length === T * T * 2) { const t4 = new Uint16Array(T * T * 4); for (let k = 0; k < T * T; k++) { t4[k * 4] = tr[k * 2]; t4[k * 4 + 1] = tr[k * 2 + 1]; } tr = t4; }   // (tiles from before the streets)
      if (owner[slot] !== -1 && owner[slot] !== k) { table[owner[slot]] = -1; slotOf.delete(owner[slot]); cpu.delete(owner[slot]); }
      device.queue.writeTexture({ texture: cgF, origin: [0, 0, slot] }, geo, { bytesPerRow: T * 8, rowsPerImage: T }, [T, T, 1]);
      device.queue.writeTexture({ texture: ctF, origin: [0, 0, slot] }, tr, { bytesPerRow: T * 8, rowsPerImage: T }, [T, T, 1]);
      device.queue.copyExternalImageToTexture({ source: r }, { texture: crF, origin: [0, 0, slot] }, [2 * T, 2 * T]);
      owner[slot] = k; slotOf.set(k, slot); table[k] = slot; cpu.set(k, geo); writeTable();
      st.ver++; st.fetched++; st.bytes += g.byteLength;
    } finally { pending.delete(k); }
  }
  // keep the SLOTS nearest baked tiles within 1.1 km of the walker loaded, two fetches at a time
  function update(pos) {
    const cand = [];
    for (const k of has) {
      const i = k % NTX, j = Math.floor(k / NTX), cx = X0 + (i + 0.5) * T, cz = Z0 + (j + 0.5) * T;
      const d = Math.max(Math.abs(pos[0] - cx), Math.abs(pos[2] - cz)) - T / 2;
      if (d < 1100) cand.push([Math.max(d, 0) + Math.hypot(pos[0] - cx, pos[2] - cz) * 1e-3, k]);
    }
    cand.sort((a, b) => a[0] - b[0]);
    const want = new Set(cand.slice(0, SLOTS).map((c) => c[1])); lastWant = want;
    for (const [, k] of cand.slice(0, SLOTS)) {
      if (slotOf.has(k) || pending.has(k) || pending.size >= 2) continue;
      let s = owner.indexOf(-1);
      if (s < 0) s = owner.findIndex((o) => o >= 0 && !want.has(o));
      if (s < 0) break;
      if (owner[s] !== -1) { table[owner[s]] = -1; slotOf.delete(owner[s]); cpu.delete(owner[s]); owner[s] = -2 - s; writeTable(); }
      else owner[s] = -2 - s;
      loadTile(k, s).catch((e) => console.error('city tile', k, e));
    }
    st.loaded = slotOf.size;
  }
  // CPU: the wall distance and roof at a point (for the walker's collision), from loaded tiles
  function at(X, Z) {
    const i = Math.floor(X - X0), j = Math.floor(Z - Z0);
    if (i < 0 || j < 0 || i >= NTX * T || j >= NTZ * T) return null;
    const g = cpu.get(Math.floor(j / T) * NTX + Math.floor(i / T)); if (!g) return null;
    const c = ((j % T) * T + (i % T)) * 4;
    return { roof: g[c] ? g[c] * 0.01 - 20 : -1e4, bsd: (g[c + 1] - 32768) / 128, bid: g[c + 2] };
  }
  const f = (v) => (Number.isInteger(v) ? v.toFixed(1) : String(v));
  const wgsl = cityWGSL({ X0, Z0, NTX, NTZ, CX, CZ, T, TB, TT, TOP: Math.ceil(man.maxTop + 2), FINE_T, f, dbg: Q.get('cdbg') === '1', prof: +(Q.get('cprof') ?? 0) });
  const idle = () => pending.size === 0 && [...has].every((k) => slotOf.has(k) || !wantNow.has(k));
  let wantNow = new Set();
  const update0 = update;
  return { man, wgsl, st, update: (pos) => { update0(pos); wantNow = lastWant; }, idle, at, SLOTS, res: { cgC: cgC.createView(), cgF: cgF.createView({ dimension: '2d-array' }), ctF: ctF.createView({ dimension: '2d-array' }), crF: crF.createView({ dimension: '2d-array' }), obuf, ccC: ccC.createView() }, counts: () => ({ buildings: nb, trees: nt, tiles: man.tiles.length, loaded: slotOf.size }) };
}

function cityWGSL(o) {
  const { X0, Z0, NTX, NTZ, CX, CZ, T, TB, TT, TOP, FINE_T, f, dbg, prof } = o;
  return /* wgsl */`
// ---- (v124) the city layer (city.js)
@group(0) @binding(18) var cgC: texture_2d<u32>;          // 4 m: block height, step distance, block id, max top (mip 3: 32 m)
@group(0) @binding(19) var cgF: texture_2d_array<u32>;    // 1 m tiles: roof, wall distance, building, ground code
@group(0) @binding(20) var ctF: texture_2d_array<u32>;    // 1 m tiles: the two nearest trees; (v125) the streets: edge distance, marks
@group(0) @binding(21) var crF: texture_2d_array<f32>;    // 0.5 m tiles: roof colour
@group(0) @binding(22) var<storage, read> CO: array<vec4f>;
@group(0) @binding(23) var ccC: texture_2d<f32>;          // 4 m block colour
const CO0 = vec2f(${f(X0)}, ${f(Z0)}); const CNT = vec2i(${NTX}, ${NTZ}); const CCN = vec2i(${CX}, ${CZ});
const CSZ = vec2f(${f(NTX * T)}, ${f(NTZ * T)});
const C_DBG: bool = ${dbg ? 'true' : 'false'};   // ?cdbg=1: red buildings, green trees, blue blocks, brighter by part
const C_PROF: i32 = ${prof | 0};   // (test: 1 no ground codes or ground AO, 2 no city trace, 3 no streets)
const C_TB: i32 = ${TB}; const C_TT: i32 = ${TT}; const C_TOP: f32 = ${f(TOP)}; const C_FINE: f32 = ${f(FINE_T)};
var<private> gCN: vec3f = vec3f(0.0, 1.0, 0.0);
fn cH(v: u32) -> f32 { return f32(v) * 0.01 - 20.0; }
fn cSlot(ti: vec2i) -> i32 {
  if (ti.x < 0 || ti.y < 0 || ti.x >= CNT.x || ti.y >= CNT.y) { return -1; }
  let k = ti.y * CNT.x + ti.x;
  return i32(CO[C_TT + k / 4][k % 4]);
}
fn cSlotP(p: vec2f) -> i32 { return cSlot(vec2i(floor((p - CO0) / ${f(T)}))); }
struct CT { g: vec4u, tr: vec2u };
fn cTex(ix: vec2i) -> CT {
  var o: CT;
  let ti = vec2i(ix.x >> 8u, ix.y >> 8u);
  let s = cSlot(ti);
  if (s < 0) { o.g = vec4u(0u, 32768u + 6400u, 0u, 0u); o.tr = vec2u(0u); return o; }
  let l = ix - ti * 256;
  o.g = textureLoad(cgF, l, s, 0); o.tr = textureLoad(ctF, l, s, 0).rg;
  return o;
}
struct FS { roof: f32, bsd: f32, bid: u32, gc: u32, t1: u32, t2: u32 };
fn cTexS(ix: vec2i, s: i32, ti: vec2i) -> CT {
  var o: CT;
  if (s < 0) { o.g = vec4u(0u, 32768u + 6400u, 0u, 0u); o.tr = vec2u(0u); return o; }
  let l = ix - ti * 256;
  o.g = textureLoad(cgF, l, s, 0); o.tr = textureLoad(ctF, l, s, 0).rg;
  return o;
}
fn fineAt(p: vec2f) -> FS {
  let q = p - CO0 - 0.5; let i = vec2i(floor(q)); let fr = q - vec2f(i);
  var a: CT; var b: CT; var c: CT; var d: CT;
  let ti = vec2i(i.x >> 8u, i.y >> 8u);
  if ((i.x & 255) != 255 && (i.y & 255) != 255) {
    let s = cSlot(ti);
    a = cTexS(i, s, ti); b = cTexS(i + vec2i(1, 0), s, ti); c = cTexS(i + vec2i(0, 1), s, ti); d = cTexS(i + vec2i(1, 1), s, ti);
  } else { a = cTex(i); b = cTex(i + vec2i(1, 0)); c = cTex(i + vec2i(0, 1)); d = cTex(i + vec2i(1, 1)); }
  var n = a;
  if (fr.y < 0.5) { if (fr.x >= 0.5) { n = b; } } else { n = c; if (fr.x >= 0.5) { n = d; } }
  var o: FS;
  let ds = (vec4f(f32(a.g.y), f32(b.g.y), f32(c.g.y), f32(d.g.y)) - 32768.0) / 128.0;
  o.bsd = mix(mix(ds.x, ds.y, fr.x), mix(ds.z, ds.w, fr.x), fr.y);
  let rv = vec4u(a.g.x, b.g.x, c.g.x, d.g.x);
  let rh = vec4f(cH(rv.x), cH(rv.y), cH(rv.z), cH(rv.w));
  let mn = min(min(rh.x, rh.y), min(rh.z, rh.w)); let mx = max(max(rh.x, rh.y), max(rh.z, rh.w));
  if (min(min(rv.x, rv.y), min(rv.z, rv.w)) == 0u || mx - mn > 0.8) { o.roof = select(-1e4, cH(n.g.x), n.g.x > 0u); }   // a step between parts stays a step
  else { o.roof = mix(mix(rh.x, rh.y, fr.x), mix(rh.z, rh.w, fr.x), fr.y); }
  o.bid = n.g.z; o.gc = n.g.w; o.t1 = n.tr.x; o.t2 = n.tr.y;
  return o;
}
fn cn3(p: vec3f) -> f32 {
  let i = vec3i(floor(p)); let fr = fract(p); let u = fr * fr * (3.0 - 2.0 * fr);
  let a = mix(hash3i(i), hash3i(i + vec3i(1, 0, 0)), u.x); let b = mix(hash3i(i + vec3i(0, 1, 0)), hash3i(i + vec3i(1, 1, 0)), u.x);
  let c = mix(hash3i(i + vec3i(0, 0, 1)), hash3i(i + vec3i(1, 0, 1)), u.x); let d = mix(hash3i(i + vec3i(0, 1, 1)), hash3i(i + vec3i(1, 1, 1)), u.x);
  return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}
// a building: walls straight up from below the ground to the roof; pitched roofs overhang 0.45 m (eaves), flat roofs
// with a parapet in the data raise a 0.3 m rim
fn cityBld(p: vec3f, fs: FS) -> vec2f {
  if (fs.roof < -1e3 || fs.bid == 0u) { return vec2f(fs.bsd, 0.0); }
  let B1 = CO[(i32(fs.bid) - 1) * 3 + 1];
  var top = fs.roof;
  if (B1.w < 0.5 && B1.z > 0.05 && fs.bsd > -0.3) { top += min(B1.z, 1.2); }
  var d = max(fs.bsd, (p.y - top) * 0.7); var part = 0.0;
  if (B1.w > 0.5) {
    let e = max(fs.bsd - 0.45, abs(p.y - (fs.roof - 0.09)) * 0.7 - 0.07);
    if (e < d) { d = e; part = 1.0; }
  }
  if (fs.bsd < 0.0 && p.y > top) { d = min(d, max(-fs.bsd, 1.0)); }   // (a taller part of the same block may stand within the footprint: at most the distance to its edge, never under the far hit threshold)
  return vec2f(d, part);
}
fn treeLean(q: vec3f, h: f32, sd: f32, pal: bool) -> vec2f {
  let hy = clamp(q.y / h, 0.0, 1.2);
  let ws = clamp(R.wind.z / 8.0, 0.15, 1.5);
  let sw = sin(R.camPos.w * (0.6 + 0.35 * sd) + sd * 40.0) * 0.6 + sin(R.camPos.w * 1.7 + sd * 17.0) * 0.4;
  let ld = vec2f(cos(sd * 23.0), sin(sd * 23.0));
  let bend = select(0.006, 0.02, pal) * h * hy * hy * ws * (0.7 + 0.5 * sw);
  return ld * select(0.015, 0.04, pal) * h * hy * hy + R.wind.xy * bend;
}
fn treeBound(p: vec3f, k: i32) -> f32 {
  let A = CO[C_TB + 2 * k]; let Bv = CO[C_TB + 2 * k + 1];
  let e = length(p.xz - A.xz) - Bv.x - 1.0 - 0.07 * A.w;
  return max(e, max(p.y - (A.y + A.w + 0.8 + 0.3 * Bv.x), A.y - 2.0 - p.y));
}
// x: distance, y: part (0 trunk, 1 leaves, 2 frond, 3 dead-frond skirt)
fn treeSD(p: vec3f, k: i32) -> vec2f {
  let A = CO[C_TB + 2 * k]; let Bv = CO[C_TB + 2 * k + 1];
  let h = A.w; let cr = Bv.x; let cb = Bv.y; let ty = i32(Bv.z + 0.5); let sd = Bv.w;
  var q = p - A.xyz;
  let pal = ty <= 2;
  let ln = treeLean(q, h, sd, pal); q.x -= ln.x; q.z -= ln.y;
  if (pal) {
    let fl = cr * select(select(1.05, 1.0, ty == 1), 1.12, ty == 2);
    let ct = h - fl * 0.22;
    let r0 = select(select(0.19, 0.4, ty == 1), 0.15, ty == 2);
    let rt = r0 + select(0.08, 0.2, ty == 0) * exp(-max(q.y, 0.0) / 0.9) - 0.03 * clamp(q.y / h, 0.0, 1.0);
    var d = max(length(q.xz) - rt, max(q.y - ct - 0.3, -q.y - 2.0)) * 0.9; var part = 0.0;
    let c = q - vec3f(0.0, ct, 0.0);
    if (length(c) < fl + 1.0) {
      if (ty == 0) {   // Washingtonia: fans on petioles, the head round, the fans held up
        let N = 20.0; let sec = 6.2831853 / N;
        let ang = atan2(c.z, c.x) + sd * 6.2831853 + 6.2831853;
        let kc = floor(ang / sec); let r = length(c.xz);
        for (var j = 0; j < 2; j++) {
          let kk = kc + f32(j);
          let hs = fract(sin(kk * 12.9898 + sd * 78.233) * 43758.547);
          let el = mix(-0.15, 1.25, hs);
          let la = ang - kk * sec;
          let rad = r * cos(la); let lat = r * sin(la);
          let s = clamp(rad, 0.0, fl); let u = s / fl;
          let yc = s * sin(el) - (0.35 + 0.3 * hs) * s * s / fl;
          let wd = 0.05 + fl * 0.22 * smoothstep(0.4, 0.8, u) * (1.0 - 0.5 * smoothstep(0.85, 1.0, u));
          // (v130) the fan's pleats and its split, drooping segment tips
          let pl = 0.035 * abs(sin(lat * 26.0)) * smoothstep(0.45, 0.7, u) * fadeK(8.0);
          let tip = smoothstep(0.82, 1.0, u) * 0.25 * fl * (u - 0.82);
          let dz = abs(c.y - yc + tip - pl) - 0.03 - 0.02 * u;
          let de = max(max(abs(lat) - wd, dz), max(-rad, rad - fl)) * 0.5;
          if (de < d) { d = de; part = 2.0; }
        }
      } else {
        // (v130) pinnate fronds (Phoenix canariensis ty 1, queen palm and the rest ty 2): a rachis that rises and arches
        // over (upper fronds steep, lower ones hanging), leaflets in rows on both sides swept toward the tip, held in a V
        // (Phoenix) or hanging (queen palm), longest at mid-frond. Four neighbouring fronds per point, so leaflets reaching
        // across a sector are not cut. Far off (the leaflet rows under a pixel) the rows merge into a band of the same shape.
        let N = select(16.0, 22.0, ty == 1); let sec = 6.2831853 / N;
        let ang = atan2(c.z, c.x) + sd * 6.2831853 + 6.2831853;
        let kc = floor(ang / sec); let r = length(c.xz);
        let kL = fadeK(6.0);
        let sp = 0.16; let sw = select(0.75, 0.55, ty == 1);   // leaflet spacing m, sweep (tan of the angle toward the tip)
        for (var j = -1; j < 3; j++) {
          let kk = kc + f32(j);
          let hs = fract(sin(kk * 12.9898 + sd * 78.233) * 43758.547);
          let hs2 = fract(hs * 91.7 + sd * 3.1);
          let el = select(mix(-0.9, 1.15, hs), mix(-0.55, 1.0, hs), ty == 1);
          let la = ang - kk * sec;
          let rad = r * cos(la); let lat = r * sin(la);
          let reach = fl * (0.5 + 0.5 * cos(el * 0.8));
          let s = clamp(rad, 0.0, reach); let u = s / reach;
          let droop = select(0.55 + 0.6 * (1.0 - hs), 0.35 + 0.35 * (1.0 - hs), ty == 1) * (0.85 + 0.3 * hs2);
          let yc = max(s * sin(el) * fl / reach - droop * s * s / reach, -0.95 * fl * u);
          let alat = abs(lat);
          // leaflet length along the frond: short at the base (Phoenix: spines), longest past mid-frond, short at the tip
          let Ll = fl * select(0.2, 0.17, ty == 1) * sin(3.14159 * clamp(u * 0.95 + 0.05, 0.0, 1.0)) * smoothstep(0.0, 0.18, u);
          // the leaflet's own fall: hanging (queen) or a V held up (Phoenix), more toward the tip
          let fall = select(-0.55 - 0.4 * u, 0.32 - 0.2 * u, ty == 1) * alat;
          let dyl = c.y - (yc + fall);
          let rach = max(length(vec2f(lat, c.y - yc)) - 0.035 * (1.0 - 0.7 * u), max(-rad, rad - reach));
          // the leaflet rows: the point's place on the rachis it hangs from (swept), its row and the distance across the blade
          let sl = rad - alat * sw;
          let q = sl / sp + select(0.0, 0.5, lat < 0.0);
          let blade = abs(fract(q) - 0.5) * sp - 0.028;   // (leaflets about 5.5 cm across in rows 16 cm apart: finer rows closed up under the march's hit threshold)
          let along = max(-sl, sl - reach);
          let ofLen = alat - Ll;
          let thick = 0.01 + 0.012 * u;
          var dl = max(max(abs(dyl) - thick, ofLen), along);
          dl = max(dl, mix(-0.03, blade, kL));   // (rows near; a band far off)
          if (kL < 1.0) { dl = max(dl, alat - Ll * mix(0.75, 1.0, kL)); }
          var de = min(rach, dl) * 0.4;
          de = max(de, -rad - 0.05);
          if (de < d) { d = de; part = 2.0; }
        }
      }
    }
    if (ty == 0 && sd > 0.45) {   // a skirt of dead fronds on about half the Washingtonia
      let sl = 0.8 + 2.4 * fract(sd * 7.7);
      let sk = max(length(q.xz) - (r0 + 0.26 + 0.06 * sin(atan2(q.z, q.x) * 9.0 + q.y * 2.0)), max(q.y - ct + 0.05, ct - sl - q.y)) * 0.85;
      if (sk < d) { d = sk; part = 3.0; }
    }
    return vec2f(d, part);
  }
  var de: f32;
  let cy = cb + (h - cb) * 0.5;
  let ry = max((h - cb) * 0.5, 0.5);
  if (ty == 4 || ty == 7) {
    let s = clamp((q.y - cb) / max(h - cb, 0.5), 0.0, 1.0);
    var rr = cr * (1.05 - s);
    if (ty == 7) { rr *= 0.5 + 0.5 * smoothstep(0.15, 0.85, fract(q.y / 1.8 + sd)); }   // Norfolk Island pine tiers
    de = max(length(q.xz) - rr, max(q.y - h, cb - q.y)) * 0.7;
  } else {
    de = sdEll(q - vec3f(0.0, cy, 0.0), vec3f(cr * select(1.0, 0.92, ty == 6), ry, cr * select(1.0, 0.92, ty == 6)));
  }
  let amp = min(cr, 3.0) * select(0.42, 0.55, ty == 6);
  var d: f32;
  if (de > amp) { d = de - amp * 0.6; }
  else {
    let w = q * select(1.0, 0.75, ty == 6) + vec3f(sd * 31.0);
    var nz = cn3(w) * 0.62 + 0.19;
    let k2 = fadeK(2.4); if (k2 > 0.0) { nz += (cn3(w * 2.4 + 7.0) - 0.5) * 0.38 * k2; }
    d = (de + amp * (nz - 0.5)) * 0.55;
  }
  var part = 1.0;
  let tr = 0.07 + 0.017 * h + select(0.0, 0.08, ty == 6);
  let dt = max(length(q.xz) - tr, max(q.y - cy, -q.y - 2.0));
  if (dt < d) { d = dt; part = 0.0; }
  return vec2f(d, part);
}
// x: distance, y: kind (1 building, 2 tree), z: tree index, w: part
fn citySD(p: vec3f, fs: FS) -> vec4f {
  let b = cityBld(p, fs);
  var o = vec4f(b.x, 1.0, 0.0, b.y);
  for (var j = 0; j < 2; j++) {
    let tk = select(fs.t2, fs.t1, j == 0);
    if (tk == 0u) { continue; }
    let k = i32(tk) - 1;
    let bd = treeBound(p, k);
    if (bd > 0.5) { o.x = min(o.x, bd); }   // (the bound only steps: within 0.5 m of it the tree itself, so the bound never reads as a hit)
    else { let t = treeSD(p, k); if (t.x < o.x) { o = vec4f(t.x, 2.0, f32(k), t.y); } }
  }
  return o;
}
fn cSDp(p: vec3f) -> f32 { return citySD(p, fineAt(p.xz)).x; }
fn cExit(p: vec2f, rd: vec2f, c0: vec2f, s: f32) -> f32 {
  let tx = select(1e9, (select(c0.x, c0.x + s, rd.x > 0.0) - p.x) / rd.x, abs(rd.x) > 1e-6);
  let tz = select(1e9, (select(c0.y, c0.y + s, rd.y > 0.0) - p.y) / rd.y, abs(rd.y) > 1e-6);
  return max(min(tx, tz), 0.0);
}
// x: t (-1 none), y: kind (1 building, 2 tree, 3 block), z: tree index / block cell, w: part
fn cityTrace(ro: vec3f, rd: vec3f, tmax: f32) -> vec4f {
  if (C_PROF == 2) { return vec4f(-1.0, 0.0, 0.0, 0.0); }
  let lo = vec3f(CO0.x, -12.0, CO0.y); let hi = vec3f(CO0.x + CSZ.x, C_TOP, CO0.y + CSZ.y);
  let inv = 1.0 / (rd + vec3f(1e-7));
  let ta = (lo - ro) * inv; let tb = (hi - ro) * inv;
  let tn = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), min(ta.z, tb.z));
  let tf = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
  if (tf < max(tn, 0.0) || tn > tmax) { return vec4f(-1.0, 0.0, 0.0, 0.0); }
  var t = max(tn, 0.0) + 1e-3; let te = min(tf, tmax);
  let hs = max(length(rd.xz), 1e-4);
  for (var i = 0; i < 200; i++) {
    let p = ro + rd * t;
    let q = (p.xz - CO0) / 4.0;
    // 256 m, then 32 m: above everything in the cell, go to its edge (or down to its top)
    let c6 = clamp(vec2i(floor(q / 64.0)), vec2i(0), (CCN >> vec2u(6u)) - 1);
    let m6 = textureLoad(cgC, c6, 6);
    if (m6.w == 0u || p.y > cH(m6.w)) {
      var s = cExit(p.xz, rd.xz, CO0 + vec2f(c6) * 256.0, 256.0);
      if (rd.y < 0.0 && m6.w != 0u) { s = min(s, (p.y - cH(m6.w)) / -rd.y); }
      s = max(s, (f32(m6.y) - 32768.0) / 16.0 / hs);
      t += max(s, 0.02) + 0.01; if (t > te) { break; } continue;
    }
    let c3 = clamp(vec2i(floor(q / 8.0)), vec2i(0), (CCN >> vec2u(3u)) - 1);
    let m3 = textureLoad(cgC, c3, 3);
    if (m3.w == 0u || p.y > cH(m3.w)) {
      var s = cExit(p.xz, rd.xz, CO0 + vec2f(c3) * 32.0, 32.0);
      if (rd.y < 0.0 && m3.w != 0u) { s = min(s, (p.y - cH(m3.w)) / -rd.y); }
      s = max(s, (f32(m3.y) - 32768.0) / 16.0 / hs);
      t += max(s, 0.02) + 0.01; if (t > te) { break; } continue;
    }
    let ci = clamp(vec2i(floor(q)), vec2i(0), CCN - 1);
    let cc = textureLoad(cgC, ci, 0);
    let c0 = CO0 + vec2f(ci) * 4.0;
    let ex = cExit(p.xz, rd.xz, c0, 4.0) + 0.01;
    let gd = (f32(cc.y) - 32768.0) / 16.0 / hs;
    if (cc.w == 0u || p.y > cH(cc.w)) {
      var s = ex;
      if (rd.y < 0.0 && cc.w != 0u) { s = min(s, (p.y - cH(cc.w)) / -rd.y + 0.01); }
      t += max(max(s, gd), 0.01); if (t > te) { break; } continue;
    }
    let slot = cSlotP(p.xz);
    if (slot < 0 || t > C_FINE) {
      if (cc.x != 0u) {
        let bh = cH(cc.x);
        if (p.y < bh) {
          let lx = p.x - c0.x; let lz = p.z - c0.y;
          let dx = select(4.0 - lx, lx, rd.x > 0.0); let dz = select(4.0 - lz, lz, rd.z > 0.0);
          gCN = select(vec3f(0.0, 0.0, -sign(rd.z)), vec3f(-sign(rd.x), 0.0, 0.0), dx < dz);
          return vec4f(t, 3.0, f32(ci.y * CCN.x + ci.x), select(0.0, 1.0, cc.z == 65535u));
        }
        if (rd.y < 0.0) { let th = (p.y - bh) / -rd.y; if (th < ex) { gCN = vec3f(0.0, 1.0, 0.0); return vec4f(t + th, 3.0, f32(ci.y * CCN.x + ci.x), select(0.0, 1.0, cc.z == 65535u)); } }
      }
      t += max(ex, gd);
    } else {
      gFoot = t * R.camFwd.w;   // (the detail fades by the footprint at the march point)
      let fs = fineAt(p.xz);
      let d = citySD(p, fs);
      if (d.x < 0.003 + t * 0.0007) { return vec4f(t, d.y, d.z, d.w); }
      t += max(d.x, 0.002 + t * 0.0004);
    }
    if (t > te) { break; }
  }
  return vec4f(-1.0, 0.0, 0.0, 0.0);
}
// (v124) the city's own pass (fsCity, before the scene pass): the march and the shading, written as colour and distance
// to a texture the scene pass reads (cityPix), so the scene shader stays small; the scene's ground march stops at it
@group(0) @binding(24) var cityT: texture_2d<f32>;
fn cityPix(pos: vec2f) -> vec4f { return textureLoad(cityT, vec2i(pos), 0); }
@fragment fn fsCity(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let res = R.res.xy;
  let ndc = vec2f((pos.x + R.uw.x) / res.x * 2.0 - 1.0, 1.0 - (pos.y + R.uw.y) / res.y * 2.0);
  let rd = normalize(R.camFwd.xyz + R.camRight.xyz * ndc.x * R.camRight.w * R.camUp.w + R.camUp.xyz * ndc.y * R.camRight.w);
  var ro = R.camPos.xyz;
  if (R.mode.x > 0.5) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  ro += R.camUp.xyz * ndc.y * R.uw.z;
  let h = cityTrace(ro, rd, 15000.0);
  if (h.x <= 0.0) { return vec4f(0.0, 0.0, 0.0, -1.0); }
  gFoot = h.x * R.camFwd.w;
  return vec4f(max(cityShade(ro + rd * h.x, rd, h.x, h), vec3f(0.0)), h.x);
}
fn cityNormal(p: vec3f, e: f32) -> vec3f {
  let k = vec2f(1.0, -1.0);
  return normalize(k.xyy * cSDp(p + k.xyy * e) + k.yyx * cSDp(p + k.yyx * e) + k.yxy * cSDp(p + k.yxy * e) + k.xxx * cSDp(p + k.xxx * e));
}
// the highest city surface over a point, for the sun shadow map: roofs, the crowns of broadleaf and conifer trees
// (palms and high-crowned trees are left out: a height map would cast their crown down to the ground)
fn treeTop(q: vec2f, tk: u32) -> f32 {
  if (tk == 0u) { return -1e4; }
  let A = CO[C_TB + 2 * (i32(tk) - 1)]; let Bv = CO[C_TB + 2 * (i32(tk) - 1) + 1];
  if (Bv.z < 2.5 || Bv.y > 0.45 * A.w) { return -1e4; }
  let r = length(q - A.xz) / max(Bv.x, 0.3);
  if (r > 1.0) { return -1e4; }
  let ry = max((A.w - Bv.y) * 0.5, 0.5);
  return A.y + Bv.y + ry + ry * sqrt(1.0 - r * r) - 0.3;
}
// (v130) the crown layer for the shadow map: at q, the height band of a palm's fronds or a high crown over it
// (lo, hi; none: lo > hi). Palms: the nearest frond's rachis height at this radius, +-0.35 m for the leaflets' fall,
// only inside the frond's width (the gaps between fronds let the sun through; at 2 m texels and coarser the fronds
// are widened to the crown's mean cover). High-crowned broadleaf trees: their ellipsoid.
fn crownBand(q: vec2f, tk: u32, tx: f32) -> vec2f {
  if (tk == 0u) { return vec2f(1e4, -1e4); }
  let A = CO[C_TB + 2 * (i32(tk) - 1)]; let Bv = CO[C_TB + 2 * (i32(tk) - 1) + 1];
  let h = A.w; let cr = Bv.x; let ty = i32(Bv.z + 0.5); let sd = Bv.w;
  if (ty <= 2) {
    let ld = vec2f(cos(sd * 23.0), sin(sd * 23.0)) * 0.04 * h;   // (the lean at the crown, treeLean's still part)
    let fl = cr * select(select(1.05, 1.0, ty == 1), 1.12, ty == 2);
    let ct = h - fl * 0.22;
    let c = q - A.xz - ld; let r = length(c);
    // the trunk (0.5 m texels only): a band from the foot to the crown, the lean taken half way up
    let rt0 = select(select(0.22, 0.42, ty == 1), 0.17, ty == 2);
    if (tx < 1.0 && length(q - A.xz - ld * 0.3) < rt0 + 0.12) { return vec2f(A.y - 0.5, A.y + ct); }
    if (r > fl) { return vec2f(1e4, -1e4); }
    let N = select(select(16.0, 22.0, ty == 1), 20.0, ty == 0); let sec = 6.2831853 / N;
    let ang = atan2(c.y, c.x) + sd * 6.2831853 + 6.2831853;
    let kc = floor(ang / sec);
    var best = vec2f(1e4, -1e4);
    for (var j = 0; j < 2; j++) {
      let kk = kc + f32(j);
      let hs = fract(sin(kk * 12.9898 + sd * 78.233) * 43758.547);
      let la = ang - kk * sec; let rad = r * cos(la); let lat = abs(r * sin(la));
      var y = 0.0; var w = 0.0;
      if (ty == 0) {
        let el = mix(-0.15, 1.25, hs); let s = clamp(rad, 0.0, fl); let u = s / fl;
        y = s * sin(el) - (0.35 + 0.3 * hs) * s * s / fl;
        w = 0.05 + fl * 0.22 * smoothstep(0.4, 0.8, u);
        if (rad > fl) { w = -1.0; }
      } else {
        let hs2 = fract(hs * 91.7 + sd * 3.1);
        let el = select(mix(-0.9, 1.15, hs), mix(-0.55, 1.0, hs), ty == 1);
        let reach = fl * (0.5 + 0.5 * cos(el * 0.8)); let s = clamp(rad, 0.0, reach); let u = s / reach;
        let droop = select(0.55 + 0.6 * (1.0 - hs), 0.35 + 0.35 * (1.0 - hs), ty == 1) * (0.85 + 0.3 * hs2);
        y = max(s * sin(el) * fl / reach - droop * s * s / reach, -0.95 * fl * u);
        w = 0.05 + fl * select(0.2, 0.17, ty == 1) * sin(3.14159 * clamp(u * 0.95 + 0.05, 0.0, 1.0)) * 0.8;
        if (rad > reach) { w = -1.0; }
      }
      w += select(0.0, 0.35 * min(tx, 4.0), tx > 1.0);
      if (lat < w && rad > -0.2) { best = vec2f(min(best.x, A.y + ct + y - 0.35), max(best.y, A.y + ct + y + 0.3)); }
    }
    return best;
  }
  if (ty >= 3 && Bv.y > 0.45 * h) {
    let rr = length(q - A.xz) / max(cr, 0.3);
    if (rr > 1.0) { return vec2f(1e4, -1e4); }
    let cy = Bv.y + (h - Bv.y) * 0.5; let ry = max((h - Bv.y) * 0.5, 0.5); let e = ry * sqrt(1.0 - rr * rr);
    return vec2f(A.y + cy - e, A.y + cy + e);
  }
  return vec2f(1e4, -1e4);
}
// the height map's top and the crown band in one fine-tile read (smMain)
fn cityTopC(q: vec2f, tx: f32) -> vec3f {
  let u = q - CO0;
  if (u.x < 0.0 || u.y < 0.0 || u.x >= CSZ.x || u.y >= CSZ.y) { return vec3f(-1e4, 1e4, -1e4); }
  let cc = textureLoad(cgC, vec2i(floor(u / 4.0)), 0);
  if (cc.w == 0u) { return vec3f(-1e4, 1e4, -1e4); }
  if (cSlotP(q) < 0) { return vec3f(select(-1e4, cH(cc.x), cc.x != 0u && cc.z != 65535u), 1e4, -1e4); }
  let fs = fineAt(q);
  var hh = -1e4;
  if (fs.bsd < 0.0 && fs.roof > -1e3) { hh = fs.roof; }
  let b1 = crownBand(q, fs.t1, tx); let b2 = crownBand(q, fs.t2, tx);
  return vec3f(max(hh, max(treeTop(q, fs.t1), treeTop(q, fs.t2))), min(b1.x, b2.x), max(b1.y, b2.y));
}
fn cityTopH(q: vec2f) -> f32 {
  let u = q - CO0;
  if (u.x < 0.0 || u.y < 0.0 || u.x >= CSZ.x || u.y >= CSZ.y) { return -1e4; }
  let cc = textureLoad(cgC, vec2i(floor(u / 4.0)), 0);
  if (cc.w == 0u) { return -1e4; }
  if (cSlotP(q) < 0) { return select(-1e4, cH(cc.x), cc.x != 0u && cc.z != 65535u); }
  let fs = fineAt(q);
  var hh = -1e4;
  if (fs.bsd < 0.0 && fs.roof > -1e3) { hh = fs.roof; }
  return max(hh, max(treeTop(q, fs.t1), treeTop(q, fs.t2)));
}
// contact darkening on the ground: walls and the shade under the crowns
fn cityGroundAO(p: vec3f) -> f32 {
  if (C_PROF == 1) { return 1.0; }
  if (cSlotP(p.xz) < 0) { return 1.0; }
  let fs = fineAt(p.xz);
  var ao = mix(0.5, 1.0, smoothstep(0.0, 2.2, fs.bsd));
  if (fs.t1 > 0u) {
    let A = CO[C_TB + 2 * (i32(fs.t1) - 1)]; let Bv = CO[C_TB + 2 * (i32(fs.t1) - 1) + 1];
    let r = length(p.xz - A.xz) / max(Bv.x, 0.3);
    ao *= mix(select(0.55, 0.8, Bv.z < 2.5), 1.0, smoothstep(0.5, 1.2, r));
  }
  return ao;
}
// the park ground: lawn, paths, parking, the seawall's concrete (features.geojson), blended over the 1 m codes
fn cityGroundAlb(c: u32, q: vec2f) -> vec4f {
  if (c == 1u) {
    let n1 = fbm2(q * 0.35, 3); let n2 = vnoise2(q * 3.1);
    var g = mix(vec3f(0.055, 0.10, 0.03), vec3f(0.10, 0.13, 0.045), n1) * (0.85 + 0.3 * n2);
    g = mix(g, vec3f(0.17, 0.15, 0.08), smoothstep(0.68, 0.82, fbm2(q * 0.09 + 3.0, 3)) * 0.6);   // dry patches
    return vec4f(g, 0.95);
  }
  if (c == 2u) { return vec4f(vec3f(0.34, 0.32, 0.29) * (0.85 + 0.25 * vnoise2(q * 1.7)) * (1.0 - 0.25 * smoothstep(0.7, 0.9, vnoise2(q * 0.5))), 0.8); }
  if (c == 3u) { return vec4f(vec3f(0.21, 0.2, 0.185) * (0.85 + 0.3 * vnoise2(q * 2.3)), 0.6); }   // (check 5 Nov) faded lot asphalt with its grazing sheen; 0.11 read black
  if (c == 5u) { return vec4f(vec3f(0.31, 0.295, 0.265) * (0.8 + 0.3 * fbm2(q * 0.8, 3)), 0.85); }
  return vec4f(-1.0);
}
fn cityGround(p: vec3f, s: ptr<function, Surf>) {
  if (C_PROF == 1) { return; }
  let q0 = p.xz - CO0 - 0.5 + (vec2f(vnoise2(p.xz * 0.9), vnoise2(p.xz * 0.9 + 7.3)) - 0.5) * 0.6;
  let i = vec2i(floor(q0)); let fr = q0 - vec2f(i);
  let w = vec4f((1.0 - fr.x) * (1.0 - fr.y), fr.x * (1.0 - fr.y), (1.0 - fr.x) * fr.y, fr.x * fr.y);
  let ti = vec2i(i.x >> 8u, i.y >> 8u); let sl = cSlot(ti);
  if (sl < 0) { return; }
  let l = clamp(i - ti * 256, vec2i(0), vec2i(254));   // (a tile's last row and column read their own edge texel)
  let cs = vec4u(textureLoad(cgF, l, sl, 0).w, textureLoad(cgF, l + vec2i(1, 0), sl, 0).w, textureLoad(cgF, l + vec2i(0, 1), sl, 0).w, textureLoad(cgF, l + vec2i(1, 1), sl, 0).w) & vec4u(15u);   // (v130: bits 4-15 are the street markings)
  let q = p.xz - ORG;
  if (max(max(cs.x, cs.y), max(cs.z, cs.w)) > 0u) {
    var acc = vec4f(0.0); var wsum = 0.0;
    for (var k = 0; k < 4; k++) { let a = cityGroundAlb(cs[k], q); if (a.x >= 0.0) { acc += a * w[k]; wsum += w[k]; } }
    if (wsum > 0.0) {
      let a = acc / wsum; let k = smoothstep(0.25, 0.6, wsum);
      (*s).alb = mix((*s).alb, a.rgb, k); (*s).rough = mix((*s).rough, a.w, k); (*s).film *= 1.0 - k;
    }
  }
  cityStreet(p, s, sl, ti);
}
// (v125) streets (world/city/tools/s7_streets.py from OSM highway=* ways): asphalt to the curb, a concrete gutter pan,
// the curb, the sidewalk with its joints; double yellow centre lines and white edge lines on the marked roads. The
// edge and centre distances are bilinear from the 1 m texels (unjittered, so the lines stay straight and sharp).
fn cityStreet(p: vec3f, s: ptr<function, Surf>, sl0: i32, ti0: vec2i) {
  if (C_PROF == 3) { return; }   // (test: ?cprof=3 no streets)
  let q0 = p.xz - CO0 - 0.5;
  let i = vec2i(floor(q0)); let fr = q0 - vec2f(i);
  let ti = vec2i(i.x >> 8u, i.y >> 8u); var sl = sl0; if (any(ti != ti0)) { sl = cSlot(ti); }
  if (sl < 0) { return; }
  let l = clamp(i - ti * 256, vec2i(0), vec2i(254));
  let t00 = textureLoad(ctF, l, sl, 0).zw; let t10 = textureLoad(ctF, l + vec2i(1, 0), sl, 0).zw;
  let t01 = textureLoad(ctF, l + vec2i(0, 1), sl, 0).zw; let t11 = textureLoad(ctF, l + vec2i(1, 1), sl, 0).zw;
  if (max(max(t00.x, t10.x), max(t01.x, t11.x)) == 0u) { return; }
  let e4 = vec4f(select(8.0, (f32(t00.x) - 32768.0) / 64.0, t00.x > 0u), select(8.0, (f32(t10.x) - 32768.0) / 64.0, t10.x > 0u),
                 select(8.0, (f32(t01.x) - 32768.0) / 64.0, t01.x > 0u), select(8.0, (f32(t11.x) - 32768.0) / 64.0, t11.x > 0u));
  let sd = mix(mix(e4.x, e4.y, fr.x), mix(e4.z, e4.w, fr.x), fr.y);
  // the nearest texel's sidewalk class
  var an = t00.y; if (fr.x > 0.5 && fr.y <= 0.5) { an = t10.y; } if (fr.x <= 0.5 && fr.y > 0.5) { an = t01.y; } if (fr.x > 0.5 && fr.y > 0.5) { an = t11.y; }
  let swC = (an >> 2u) & 3u; let swW = select(select(select(0.0, 1.8, swC == 1u), 2.5, swC == 2u), 3.5, swC == 3u);
  if (sd > 0.15 + swW + 0.05) { return; }
  let q = p.xz - ORG;
  let fw = gFoot * 0.7 + 0.006;   // (the pixel footprint: no derivatives in the march's non-uniform flow)
  // across-road direction from the edge distance's gradient; along it, the joints
  let gx = mix(e4.y - e4.x, e4.w - e4.z, fr.y); let gz = mix(e4.z - e4.x, e4.w - e4.y, fr.x);
  let nrm = normalize(vec2f(gx, gz) + vec2f(1e-4, 0.0)); let alongC = dot(p.xz, vec2f(-nrm.y, nrm.x));
  var alb: vec3f; var rough: f32;
  let n1 = vnoise2(q * 1.3); let n2 = vnoise2(q * 7.0); let n3 = fbm2(q * 0.21, 3);
  if (sd < 0.0) {
    // asphalt: aggregate grey, patched and darker down the lane centres, lighter wheel paths [tone estimate]
    alb = vec3f(0.115, 0.112, 0.108) * (0.82 + 0.3 * n1 + 0.12 * n2) * mix(0.85, 1.15, n3);
    alb = mix(alb, alb * 0.72, smoothstep(0.62, 0.8, vnoise2(q * 0.35 + 9.0)) * 0.6);   // patches and seal
    let crack = smoothstep(0.018 + gFoot * 0.2, 0.0, abs(vnoise2(q * 1.7 + 3.0) - 0.5)) * smoothstep(0.62, 0.78, vnoise2(q * 0.12));   // sealed cracks, in patches
    alb *= 1.0 - 0.22 * crack;
    rough = 0.8;
    // the gutter pan: concrete 0.45 m wide at the curb
    let gut = smoothstep(-0.47 - fw, -0.45 + fw, sd);
    alb = mix(alb, vec3f(0.2, 0.195, 0.18) * (0.85 + 0.25 * n2), gut); rough = mix(rough, 0.75, gut);
    // markings, from the centre-line distance (bilinear only where the four texels agree)
    // markings: paint coverage (yellow, white) gathered, laid on once at the end
    // (v130) with the lane lines from the same centre distance, and the transverse markings (world/city/tools/
    // s7_streets.py, geo w bits 4-15: the nearest texel's flags first, its four neighbours read only on a marking)
    let mk = an & 3u;
    var gn = textureLoad(cgF, l, sl, 0).w;
    if (fr.x > 0.5 && fr.y <= 0.5) { gn = textureLoad(cgF, l + vec2i(1, 0), sl, 0).w; } else if (fr.x <= 0.5 && fr.y > 0.5) { gn = textureLoad(cgF, l + vec2i(0, 1), sl, 0).w; } else if (fr.x > 0.5 && fr.y > 0.5) { gn = textureLoad(cgF, l + vec2i(1, 1), sl, 0).w; }
    gn = gn >> 4u;
    var pY = 0.0; var pW = 0.0;
    let wear = 0.55 + 0.45 * smoothstep(0.2, 0.6, vnoise2(q * 2.1));
    let c4 = vec4f(f32(t00.y >> 4u), f32(t10.y >> 4u), f32(t01.y >> 4u), f32(t11.y >> 4u));
    if (mk > 0u && min(min(c4.x, c4.y), min(c4.z, c4.w)) > 0.5) {
      let cd = (c4 - 2048.0) * 0.02;
      if (max(max(cd.x, cd.y), max(cd.z, cd.w)) - min(min(cd.x, cd.y), min(cd.z, cd.w)) < 2.2) {
        let cc = mix(mix(cd.x, cd.y, fr.x), mix(cd.z, cd.w, fr.x), fr.y); let c = abs(cc); let fc = gFoot * 0.7 + 0.006;
        if (mk < 3u) { pY = smoothstep(0.05 - fc, 0.05, c) * (1.0 - smoothstep(0.15, 0.15 + fc, c)); }   // two 10 cm lines, 10 cm apart
        if (mk == 2u) { pW = smoothstep(-0.62 - fw, -0.6, sd) * (1.0 - smoothstep(-0.5, -0.5 + fw, sd)); }
        if ((gn & 3u) > 0u) {
          // white lane lines, 10 cm, dashed 3.05 m on and 9.15 m off (10 ft / 30 ft), every 3.4 m from the centre line
          let nl = f32((gn & 3u) + 1u);
          let x = select(c, cc + nl * 1.7, mk == 3u);
          let kq = clamp(round(x / 3.4), 1.0, nl - 1.0); let dd = abs(x - kq * 3.4);
          let tg = normalize(vec2f(-mix(cd.z - cd.x, cd.w - cd.y, fr.x), mix(cd.y - cd.x, cd.w - cd.z, fr.y)) + vec2f(1e-4, 0.0));
          let ph = fract(dot(p.xz, tg) / 12.2); let fa = fw / 12.2;
          pW = max(pW, (1.0 - smoothstep(0.05, 0.05 + fw, dd)) * smoothstep(0.0, fa, ph) * (1.0 - smoothstep(0.25, 0.25 + fa, ph)) * smoothstep(-0.7, -0.9, sd));
        }
      }
    }
    let kd = (gn >> 2u) & 3u;
    if (kd > 0u && sd < -0.47) {
      // crosswalks (continental bars 0.6 m on 0.6 m, or two 0.3 m lines), 3 m wide, and the stop bar 0.6 m wide 1.2 m
      // behind them on the approach side; s along the road toward the junction, bilinear from the 1 m texels where all
      // four carry the same marking
      let g4 = vec4u(textureLoad(cgF, l, sl, 0).w, textureLoad(cgF, l + vec2i(1, 0), sl, 0).w, textureLoad(cgF, l + vec2i(0, 1), sl, 0).w, textureLoad(cgF, l + vec2i(1, 1), sl, 0).w) >> vec4u(4u);
      let k4 = (g4 >> vec4u(2u)) & vec4u(3u);
      if (all(k4 == vec4u(kd))) {
        let s4 = vec4f(g4 >> vec4u(5u)) * 0.05 - 4.0;
        let sv = mix(mix(s4.x, s4.y, fr.x), mix(s4.z, s4.w, fr.x), fr.y);
        var m = 0.0;
        if (kd == 1u) { let fb = abs(fract((-sd - 0.3) / 1.2) - 0.25); m = (1.0 - smoothstep(0.25 - fw / 1.2, 0.25, fb)) * (1.0 - smoothstep(1.5, 1.5 + fw, abs(sv))); }
        if (kd == 2u) { m = 1.0 - smoothstep(0.15, 0.15 + fw, abs(abs(sv) - 1.35)); }
        if (((gn >> 4u) & 1u) == 1u) { m = max(m, 1.0 - smoothstep(0.3, 0.3 + fw, abs(sv - select(-3.0, -0.3, kd == 3u)))); }
        pW = max(pW, m);
      }
    }
    alb = mix(alb, vec3f(0.5, 0.36, 0.06), pY * wear * 0.9); alb = mix(alb, vec3f(0.6, 0.6, 0.57), pW * wear * 0.9);
    rough = mix(rough, 0.6, max(pY, pW));
  } else if (sd < 0.15) {
    // the curb top, and its face as a shadowed line at the road's edge
    alb = vec3f(0.36, 0.35, 0.33) * (0.85 + 0.2 * n2); rough = 0.7;
    alb *= mix(0.55, 1.0, smoothstep(0.0, 0.05, sd));
  } else {
    // sidewalk: brushed concrete in 1.5 m panels, a joint along the back of the curb
    alb = vec3f(0.33, 0.32, 0.3) * (0.86 + 0.18 * n1 + 0.08 * n2) * mix(0.9, 1.08, n3); rough = 0.72;
    let jp = abs(fract(alongC / 1.5) - 0.5) * 1.5; let fj = gFoot * 0.7 + 0.004;
    let joint = 1.0 - smoothstep(0.006, 0.006 + fj, abs(jp - 0.75));
    let jl = 1.0 - smoothstep(0.01, 0.01 + fw, abs(sd - 0.16));
    alb *= 1.0 - 0.45 * max(joint, jl);
    alb = mix(alb, alb * 0.7, smoothstep(0.7, 0.85, vnoise2(q * 0.6 + 5.0)) * 0.5);   // stains
  }
  let edge = 1.0 - smoothstep(0.15 + swW - 0.02, 0.15 + swW + 0.05, sd);   // the sidewalk's back edge blends into what is there
  let k = select(edge, 1.0, sd < 0.15);
  (*s).alb = mix((*s).alb, alb, k); (*s).rough = mix((*s).rough, rough, k); (*s).film *= 1.0 - k;
}
// (v130) a wall's ambient: the sky it sees, less what the buildings across the street hide (the 4 m block heights at
// 5, 10 and 18 m out along the normal: the elevation of each one's top above this point, the largest wins), and the
// light bounced off the ground in front of it (one bounce: that ground's albedo from its code, the street or the lawn,
// times the sun on it, its shadow included, and the sky), the ground's view factor falling with height up the wall
fn groundAlbAt(q: vec2f) -> vec3f {
  let sl = cSlotP(q);
  if (sl < 0) { return GND_A; }
  let ti = vec2i(floor((q - CO0) / ${f(T)})); let l = clamp(vec2i(floor(q - CO0)) - ti * ${T}, vec2i(0), vec2i(${T - 1}));
  let st = textureLoad(ctF, l, sl, 0).z;
  if (st > 0u && f32(st) < 32768.0) { return vec3f(0.12, 0.117, 0.112); }   // on the roadway
  let gc = textureLoad(cgF, l, sl, 0).w & 15u;
  if (gc == 1u) { return vec3f(0.08, 0.115, 0.04); }
  if (gc == 2u || gc == 5u) { return vec3f(0.32, 0.3, 0.27); }
  if (gc == 3u) { return vec3f(0.2, 0.19, 0.18); }
  if (st > 0u) { return vec3f(0.32, 0.31, 0.29); }   // sidewalk
  return GND_A;
}
fn wallAmb(p: vec3f, n: vec3f, ao: f32, gy0: f32) -> vec3f {
  let nh = normalize(n.xz + vec2f(1e-4, 0.0));
  var occ = 0.0;
  for (var k = 0; k < 3; k++) {
    let dd = select(select(18.0, 10.0, k == 1), 5.0, k == 0);
    let q = p.xz + nh * dd; let u = q - CO0;
    if (u.x < 0.0 || u.y < 0.0 || u.x >= CSZ.x || u.y >= CSZ.y) { continue; }
    let cc = textureLoad(cgC, vec2i(floor(u / 4.0)), 0);
    if (cc.x == 0u) { continue; }
    let e = (cH(cc.x) - p.y) / dd;   // tan of the top's elevation
    occ = max(occ, clamp(atan(e) / 1.5708, 0.0, 1.0));
  }
  // a vertical wall sees half the sky dome; an obstruction to elevation a hides about sin(a) of that half's light
  let skyV = 1.0 - sin(occ * 1.5708) * 0.85;
  let gq = p.xz + nh * 2.5;
  let gy = min(gy0, p.y);   // (the building's base: the ground in front of it)
  let ga = groundAlbAt(gq);
  let L = R.sunMap.xyz;
  var gs = 0.0; if (L.y > 0.0) { gs = smVis(vec3f(gq.x, gy + 0.05, gq.y)); }
  let Eg = R.sunCol.rgb * max(L.y, 0.0) * gs + R.sh[0].xyz * 0.9 * skyV;
  let v = max(p.y - gy, 0.0);
  let fg = 0.5 * (1.0 - 0.45 * smoothstep(0.0, 14.0, v));   // the ground's share of what the wall sees
  return (skyIrr(n) * 0.5 * skyV + ga * Eg * fg) * ao;
}
fn cityShade(p: vec3f, rd: vec3f, t: f32, h: vec4f) -> vec3f {
  if (C_DBG) { return vec3f(f32(h.y < 1.5), f32(h.y > 1.5 && h.y < 2.5), f32(h.y > 2.5)) * (0.25 + 0.25 * h.w) * 4.0; }
  let L = R.sunMap.xyz; let V = -rd;
  var n: vec3f;
  if (h.y > 2.5) { n = gCN; } else { n = cityNormal(p, select(0.02, 0.035, h.y > 1.5)); }
  var alb = vec3f(0.5); var rough = 0.85; var f0 = 0.04; var ao = 1.0; var trans = 0.0; var win = 0.0; var wrapK = 0.0; var bBase = p.y;
  let q = p.xz - ORG;
  if (h.y < 1.5) {
    let fs = fineAt(p.xz);
    let bi = max(i32(fs.bid), 1) - 1;
    let B0 = CO[bi * 3]; let B1 = CO[bi * 3 + 1]; let B2 = CO[bi * 3 + 2];
    let mat = i32(B2.x + 0.5); let seed = B2.z; bBase = B1.x;
    var wc = min(B0.rgb * 1.25, vec3f(0.8));
    if (B0.w < 0.25) {   // no colour sampled: a stucco from the area's range
      // (v130) a La Jolla palette, linear albedo, by share [estimate, by eye from the Street View captures and the refs]:
      // white 28%, cream 20%, sand-beige 15%, warm grey 10%, Spanish-revival pink 8%, pale yellow 6%, sage 5%, ochre 4%,
      // blue-grey 4%; each house a little lighter or darker
      let hh = fract(seed * 7.13);
      var pc = vec3f(0.74, 0.72, 0.67);
      if (hh > 0.28) { pc = vec3f(0.72, 0.65, 0.52); }
      if (hh > 0.48) { pc = vec3f(0.6, 0.52, 0.41); }
      if (hh > 0.63) { pc = vec3f(0.55, 0.53, 0.5); }
      if (hh > 0.73) { pc = vec3f(0.66, 0.5, 0.43); }
      if (hh > 0.81) { pc = vec3f(0.74, 0.66, 0.45); }
      if (hh > 0.87) { pc = vec3f(0.5, 0.53, 0.45); }
      if (hh > 0.92) { pc = vec3f(0.66, 0.52, 0.33); }
      if (hh > 0.96) { pc = vec3f(0.55, 0.59, 0.61); }
      wc = pc * (0.9 + 0.18 * fract(seed * 31.7));
    }
    let v = p.y - B1.x;   // height above the building's base
    if (n.y > 0.5 && h.w < 0.5) {
      // roof: the ortho crop, darkened a little (it carries the sun of the survey day); tiles on pitched roofs
      let sl = cSlotP(p.xz);
      var rc = vec4f(0.0);
      if (sl >= 0) { let uv = (p.xz - CO0 - vec2f(floor((p.xz - CO0) / ${f(T)})) * ${f(T)}) / ${f(T)}; rc = textureSampleLevel(crF, lin, uv, sl, 0.0); }
      alb = select(wc * 0.5, rc.rgb * 0.82, rc.a > 0.3);
      rough = 0.8;
      if (B1.w > 0.5) {
        let tg = normalize(vec2f(-n.z, n.x) + vec2f(1e-4, 0.0));
        let tu = dot(p.xz, tg);
        let ripple = sin(tu * 6.2831853 / 0.26) * fadeK(4.0);
        n = normalize(n + vec3f(tg.x, 0.0, tg.y) * ripple * 0.12);
        alb *= 0.92 + 0.08 * ripple;
      } else {
        alb *= 0.9 + 0.2 * vnoise2(q * 0.7);
        if (fs.bsd > -0.35 && B1.z > 0.05) { alb = wc * 0.9; }   // the parapet's top
      }
    } else if (n.y < -0.4 || h.w > 0.5) {
      alb = mix(wc * 0.75, vec3f(0.3, 0.26, 0.2), 0.3); ao = 0.55; rough = 0.9;   // eaves and soffits
    } else {
      // walls: the building's colour; windows and doors from a grid per storey; weathering
      let tg = vec2f(-n.z, n.x);
      let u = dot(p.xz, tg);
      let fh = select(3.4, 3.0, mat == 0 || mat == 3);
      let fv = v / fh; let fl = floor(fv); let fy = fract(fv);
      let top = fs.roof - p.y;
      let cw = select(3.1, 1.55, mat == 2);
      let cu = u / cw + seed * 13.0; let cell = floor(cu); let fx = fract(cu);
      let hc = fract(sin(cell * 91.7 + fl * 17.3 + seed * 41.0) * 43758.5);
      var wm = 0.0; var door = 0.0;
      if (fl >= 0.0 && top > 0.5) {
        if (mat == 2) { wm = step(0.04, fx) * step(fx, 0.96) * step(0.1, fy) * step(fy, 0.9); }
        else {
          let ww = select(0.22, 0.3, hc > 0.6);
          wm = smoothstep(0.5 - ww - 0.01, 0.5 - ww, fx) * smoothstep(0.5 + ww + 0.01, 0.5 + ww, fx) * smoothstep(0.3, 0.31, fy) * smoothstep(0.8, 0.79, fy);
          if (fl < 0.5 && hc < 0.14) { door = step(0.36, fx) * step(fx, 0.64) * step(fy, 0.72); wm = 0.0; }
          if (hc > 0.9 && mat != 4) { wm = 0.0; }   // a blank bay
        }
      }
      let wk = fadeK(1.2);
      wm *= wk; door *= wk;
      var wa = wc;
      if (mat == 1) {   // brick courses
        let row = floor(v / 0.077); let bx = (u + 0.11 * (row % 2.0)) / 0.23;
        let mortar = max(step(0.86, fract(v / 0.077)), step(0.92, fract(bx)));
        wa = mix(wc * (0.8 + 0.35 * hash2i(vec2i(i32(floor(bx)), i32(row)))), vec3f(0.5, 0.48, 0.44), mortar * fadeK(14.0));
      } else if (mat == 3) {   // wood siding, the board's shadow line
        wa = wc * (1.0 - 0.3 * smoothstep(0.85, 1.0, fract(v / 0.2)) * fadeK(6.0)) * (0.9 + 0.15 * vnoise2(vec2f(u * 0.3, v * 5.0)));
      } else if (mat == 5) {   // board-formed concrete panels, stains
        wa = wc * (0.85 + 0.2 * vnoise2(vec2f(u, v) * 0.6)) * (1.0 - 0.15 * max(step(0.97, fract(u / 1.2)), step(0.96, fract(v / 0.6))) * fadeK(1.5));
      } else if (mat == 4) {   // the lifeguard tower's paint, a blue band under the windows
        wa = select(vec3f(0.72, 0.74, 0.75), vec3f(0.08, 0.2, 0.42), fy > 0.18 && fy < 0.28);
      } else {   // stucco: a trowelled texture and soft patches
        wa = wc * (0.9 + 0.12 * fbm2(vec2f(u, v) * 1.3, 3) + 0.05 * vnoise2(vec2f(u, v) * 9.0) * fadeK(9.0));
      }
      // weathering: rain streaks below the sills, a grime band at the foot, sun-faded upper wall
      let streak = smoothstep(0.55, 0.9, vnoise2(vec2f(u * 2.3, v * 0.15 + seed * 9.0))) * smoothstep(0.3, 0.0, fy) * 0.18;
      wa *= (1.0 - streak) * mix(0.72, 1.0, smoothstep(0.0, 0.9, v));
      alb = wa;
      if (door > 0.5) { alb = select(vec3f(0.16, 0.1, 0.06), vec3f(0.05, 0.06, 0.07), hc < 0.07); rough = 0.5; }
      // frame (white trim on houses) and the reveal's shadow at the head of each window
      let frame = (1.0 - wm) * smoothstep(0.5 - 0.36, 0.5 - 0.33, fx) * smoothstep(0.5 + 0.36, 0.5 + 0.33, fx) * smoothstep(0.26, 0.28, fy) * smoothstep(0.84, 0.82, fy) * wk * select(1.0, 0.0, mat == 2);
      alb = mix(alb, vec3f(0.7, 0.7, 0.68), frame * select(0.0, 0.8, mat == 0 || mat == 3));
      win = wm;
      ao *= mix(1.0, 0.6, wm * smoothstep(0.74, 0.8, fy));
      ao *= mix(0.62, 1.0, smoothstep(0.0, 2.0, v)) * mix(0.75, 1.0, smoothstep(0.0, 0.7, top));
    }
  } else if (h.y < 2.5) {
    let k = i32(h.z);
    let A = CO[C_TB + 2 * k]; let Bv = CO[C_TB + 2 * k + 1];
    let ty = i32(Bv.z + 0.5); let sd = Bv.w;
    let qq = p - A.xyz;
    let vr = fract(sd * 13.7);
    if (h.w < 0.5) {   // trunk: palms grey with leaf-scar rings (Phoenix: diamond bases), others bark
      if (ty <= 2) {
        let ring = select(smoothstep(0.6, 1.0, fract(qq.y / 0.12)), abs(sin(atan2(qq.z, qq.x) * 9.0 + qq.y * 6.0)) * abs(sin(atan2(qq.z, qq.x) * 9.0 - qq.y * 6.0)), ty == 1);
        alb = select(vec3f(0.34, 0.31, 0.27), vec3f(0.3, 0.24, 0.17), ty == 1) * (0.8 + 0.25 * ring * fadeK(8.0));
      } else { alb = vec3f(0.16, 0.13, 0.1) * (0.85 + 0.3 * vnoise2(vec2f(atan2(qq.z, qq.x) * 3.0, qq.y * 4.0))); if (ty == 6) { alb = vec3f(0.42, 0.38, 0.33); } }
      rough = 0.9;
      ao = mix(0.5, 1.0, smoothstep(Bv.y + 0.5, Bv.y - 1.5, qq.y)) * select(1.0, 0.75, ty <= 2 && qq.y > A.w - 3.0);
    } else {
      if (h.w > 2.5) { alb = vec3f(0.2, 0.15, 0.09) * (0.8 + 0.3 * vnoise2(vec2f(atan2(qq.z, qq.x) * 6.0, qq.y * 3.0))); rough = 0.95; ao = 0.7; }
      else {
        if (ty == 0) { alb = mix(vec3f(0.08, 0.095, 0.04), vec3f(0.11, 0.115, 0.05), vr); }
        else if (ty == 1) { alb = mix(vec3f(0.05, 0.075, 0.025), vec3f(0.07, 0.09, 0.035), vr); }
        else if (ty == 2) { alb = mix(vec3f(0.06, 0.09, 0.03), vec3f(0.09, 0.11, 0.04), vr); }
        else if (ty == 6) { alb = mix(vec3f(0.075, 0.085, 0.06), vec3f(0.1, 0.1, 0.07), vr); }
        else if (ty == 4 || ty == 7) { alb = mix(vec3f(0.028, 0.05, 0.028), vec3f(0.045, 0.065, 0.035), vr); }
        else { alb = mix(vec3f(0.04, 0.07, 0.025), vec3f(0.075, 0.095, 0.04), vr); }
        alb *= 0.8 + 0.4 * cn3(p * 2.7);
        rough = 0.65; f0 = 0.03; trans = 1.0; wrapK = 0.35;
        // depth into the crown: the inner leaves see less sky
        if (ty <= 2) { ao = mix(0.45, 1.0, smoothstep(-1.2, 0.6, qq.y - (A.w - Bv.x * 0.3))); }
        else {
          let cy = Bv.y + (A.w - Bv.y) * 0.5; let ry = max((A.w - Bv.y) * 0.5, 0.5);
          let de = sdEll(qq - vec3f(0.0, cy, 0.0), vec3f(Bv.x, ry, Bv.x));
          ao = clamp(0.3 + 0.7 * smoothstep(-min(Bv.x, 3.0) * 0.8, min(Bv.x, 3.0) * 0.2, de), 0.3, 1.0) * mix(0.7, 1.0, smoothstep(cy - ry, cy + ry, qq.y));
        }
      }
    }
  } else {
    let ci = vec2i(i32(h.z) % CCN.x, i32(h.z) / CCN.x);
    alb = textureLoad(ccC, ci, 0).rgb;
    if (h.w > 0.5) { alb = vec3f(0.05, 0.075, 0.03) * (0.8 + 0.4 * hash2i(ci)); trans = 0.5; wrapK = 0.3; ao = 0.75; }
    else if (n.y < 0.5) { alb = mix(alb, vec3f(0.55, 0.52, 0.47), 0.5) * 0.8; ao = 0.8; }
    else { alb *= 0.82; }
  }
  // (v126) rain on the buildings: roofs darken and gloss with the film, walls darken a little (driven rain) [estimate]
  if (R.sh[3].x > 0.0 && h.y < 1.5) {
    let rk = R.sh[3].x * smoothstep(0.3, 0.7, n.y);
    alb *= mix(1.0, 0.68, rk) * mix(1.0, 0.85, R.sh[3].x * (1.0 - smoothstep(0.3, 0.7, n.y)));
    rough = mix(rough, 0.25, rk); f0 = mix(f0, 0.05, rk);
  }
  var sv = 0.0;
  if (L.y > -0.02) { sv = smVis(p + n * 0.6 + L * 0.3); }
  let sun = R.sunCol.rgb * sv;
  let dif = max((dot(n, L) + wrapK) / (1.0 + wrapK), 0.0);
  var amb = skyAmb(n) * ao;
  if (h.y < 1.5 && abs(n.y) < 0.5) { amb = wallAmb(p, n, ao, bBase); }   // (v130: walls: sky occlusion and the ground's bounce)
  var c = alb * (sun * dif + amb + ltE(p, n));   // (v127: + the lightning's light)
  c += sun * ggx(n, V, L, rough, f0) * ao;
  if (trans > 0.0) { c += sun * alb * 2.2 * trans * pow(max(dot(rd, L), 0.0), 4.0) * 0.5; }
  if (win > 0.0) {
    // glass: the sky and the street mirrored by Fresnel, a dim interior behind
    let nv = max(dot(n, V), 0.0);
    let fr = 0.04 + 0.96 * pow(1.0 - nv, 5.0);
    let rr = reflect(rd, n);
    let env = envAt(rr, 0.5) * select(0.6, 1.0, rr.y > 0.0);
    let inner = vec3f(0.025, 0.024, 0.022) * (0.6 + 0.8 * fract(sin(dot(floor(p.xz / 3.0), vec2f(7.1, 3.3)) + floor(p.y / 3.0)) * 977.0));
    let gl = inner * skyAmb(n) * 1.5 + env * fr + sun * ggx(n, V, L, 0.06, 0.04);
    c = mix(c, gl, win);
  }
  return c;
}
`;
}
