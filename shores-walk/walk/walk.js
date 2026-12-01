// La Jolla Shores walk, M1 stage 1: walk a floating robot by Scripps Pier on the real map.
// Terrain: world/ CoNED clipmap (streaming copied from world/world.js) with the M1 0.5 m lidar block as the finest level.
// Sky: the v94 computed sky (WGSL copied into sky_wgsl.js by tools/make_sky_wgsl.py; CPU side in atmos.js).
// X east, Z south, Y up, metres, NAVD88 (UTM 11N offsets of world/tiles/world.json).
import * as SKY from './sky_wgsl.js';
import { sceneWGSL, compositeWGSL, taaWGSL, SM_BUILD_WGSL } from './scene_wgsl.js';
import { makeAtm, applyDay, skyState, sunPosition, utcMsOf, pacificOffset, sunTimeAtEl, moonLit, sunTransmit, cloudVeil, atmPack, bandData, smooth, toMap } from './atmos.js';
import { PH, bedGrid, eikonal, smoothCreases, packPhase, swellsFor, makeSampler, waterAt, kOf } from './swell.js';
import { loadPier, pierDist } from './pier.js';
import { makeSurf } from './surf.js';   // (v109) the surf window
import { surfSceneWGSL } from './surf_wgsl.js';
import { makeSpray } from './spray.js';   // (v123) spray particles off the breakers
import { dofWGSL, bloomWGSL } from './post_wgsl.js';
import { loadCity, CITY_ATTRIB } from './city.js';
import { makeBirds } from './birds.js';   // (v125) brown pelicans and gulls (plan M3)
import { makeWeather, PICK, PICK_OVER } from './weather.js';   // (v126) M4 weather core
import { makeStorm } from './storm.js';   // (v127) M4 storm: the cumulonimbus, lightning, thunder
import { stormPassWGSL } from './storm_wgsl.js';
import { makeRunoff, RO_BOX } from './runoff.js';   // (v127) rain running down the cliffs
import { autoPause } from './idle.js';   // (v124) no frames when hidden or idle 3 min   // (v124) buildings, trees, the park ground   // (v122) depth of field, motion blur, bloom

const $ = (id) => document.getElementById(id);
const errs = [];
// (v133, crash fix) device-loss recovery. This module is one "instance" of the walk. On device.lost (a driver reset,
// a GPU process crash, device.destroy()) or an out-of-memory error, recover() saves where the user was (robot, camera,
// mode, date, time, weather, settings), removes this instance's listeners and timers, and imports walk.js again
// (?gen=N, a new module instance): a new adapter and device, every pipeline and resource rebuilt. The CPU-only data
// (the world index, the pier, the M1 block, the tile cache, the swell maps) is kept in window.__walkKeep, so only the
// GPU side is redone. A "Recovering graphics" card covers the canvas until the new instance draws its first frame.
let dead = false;   // this instance was replaced: no more frames, listeners or errors from it
const GEN = (window.__walkGen = (window.__walkGen || 0) + 1);
const KEEP = (window.__walkKeep = window.__walkKeep || {});
const RESUME = window.__walkResume || null; window.__walkResume = null;
const offs = [];   // removers for this instance's listeners and timers
const on = (t, type, fn, o) => { if (dead) return; t.addEventListener(type, fn, o); offs.push(() => t.removeEventListener(type, fn, o)); };
const every = (fn, ms) => { if (dead) return; const id = setInterval(fn, ms); offs.push(() => clearInterval(id)); };
const superseded = () => { if (dead) throw new Error('walk instance ' + GEN + ' superseded after a device loss'); };
const fail = (e) => { if (dead) return; const s = String(e && e.stack || e); errs.push(s); $('err').textContent = errs.slice(-4).join('\n'); console.error(e); };
const Q = new URLSearchParams(location.search);
const ROOT = new URL('../', import.meta.url).href;   // (artifact build) the folder above walk/, wherever the page is
const gov = { k: 1, hi: 0, lo: 0, steps: 0, off: Q.get('gov') === '0' };   // (v133) the frame-time governor (govern(), by the loop)
const W = KEEP.W || (KEEP.W = await (await fetch(ROOT + 'world/tiles/world.json', { cache: 'no-store' })).json());
if (!navigator.gpu) { fail('WebGPU is not available in this browser.'); throw new Error('no webgpu'); }
// the recovery card (one element for every instance)
const recCard = $('gpuRec') || (() => { const d = document.createElement('div'); d.id = 'gpuRec';
  d.style.cssText = 'position:fixed;inset:0;display:none;align-items:center;justify-content:center;background:rgba(8,12,16,.72);z-index:2000;color:#e8eef2;font:15px/1.4 system-ui,sans-serif;pointer-events:none';
  d.innerHTML = '<div style="padding:12px 18px;background:rgba(12,18,24,.9);border:1px solid rgba(255,255,255,.18);border-radius:10px;text-align:center"><b>Recovering graphics…</b><div id="gpuRecMsg" style="color:#9fb0bb;font-size:12px;margin-top:4px"></div></div>';
  document.body.appendChild(d); return d; })();
const recShow = (msg) => { recCard.style.display = msg === null ? 'none' : 'flex'; const m = $('gpuRecMsg'); if (m && msg) m.textContent = msg; };
// an adapter and a device, retried with a back-off: after a driver reset the adapter can be missing for a few seconds
async function getDevice() {
  let lastErr = null;
  for (let k = 0; k < 16; k++) {
    try {
      const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (a) { const ct = a.features.has('timestamp-query'); return [a, await a.requestDevice({ requiredFeatures: ct ? ['timestamp-query'] : [] }), ct]; }
    } catch (e) { lastErr = e; }
    if (RESUME) recShow(`waiting for the GPU (try ${k + 2})`);
    await new Promise((r) => setTimeout(r, Math.min(250 * 2 ** k, 3000)));
  }
  throw lastErr || new Error('no WebGPU adapter');
}
const [adapter, device, canTime] = await getDevice().catch((e) => { fail('WebGPU: ' + e); recShow('The graphics device did not come back. Reload the page.'); throw e; });
window.__walkDevice = device;
device.addEventListener('uncapturederror', (e) => {
  if (dead) return;
  if (window.GPUOutOfMemoryError && e.error instanceof GPUOutOfMemoryError) { recover('out of GPU memory', true); return; }
  fail('WebGPU: ' + e.error.message);
});
device.lost.then((info) => { if (!dead) recover(`device lost (${info.reason || 'unknown'}${info.message ? ': ' + String(info.message).slice(0, 120) : ''})`); });
const canvas = $('c'), ctx = canvas.getContext('webgpu'), fmt = navigator.gpu.getPreferredCanvasFormat();
ctx.configure({ device, format: fmt, alphaMode: 'opaque' });
let pzRef = null, snapRef = null;   // the idle pauser and the state snapshot, once they exist (set further down)
function recover(why, oom = false) {
  if (dead || window.__walkNoRecover) return;
  dead = true; window.__walkRecovering = true;
  const log = (window.__walkRecoverLog = window.__walkRecoverLog || []); const mine = { t: Date.now(), gen: GEN, why }; log.push(mine);
  console.warn('walk: ' + why + ', rebuilding the GPU side (instance ' + (GEN + 1) + ')');
  let snap = null; try { snap = snapRef ? snapRef() : (RESUME || null); } catch (e) { snap = RESUME || null; }
  if (snap && oom) snap.settings.quality = Math.max(0.5, (snap.settings.quality || 0.75) - 0.25);   // out of memory: a smaller frame
  window.__walkResume = snap;
  for (const f of offs.splice(0)) { try { f(); } catch (_) {} }
  try { pzRef && pzRef.dispose(); } catch (_) {}
  try { ctx.unconfigure(); } catch (_) {}
  try { device.destroy(); } catch (_) {}
  const recent = log.filter((x) => Date.now() - x.t < 60000).length;
  if (recent > 3) { recShow('The graphics device was lost ' + recent + ' times in a minute. Reload the page to try again.'); window.__walkRecovering = false; return; }
  recShow(why);
  const again = (n) => import(new URL('walk.js?gen=' + (GEN + 1) + (n ? '_' + n : ''), import.meta.url).href).catch((e) => {
    if (log[log.length - 1] !== mine) return;   // the new instance lost its own device and is rebuilding itself
    console.error('walk: rebuild failed', e); if (n < 2) setTimeout(() => again(n + 1), 2000); else recShow('Could not rebuild the graphics. Reload the page.');
  });
  setTimeout(() => again(0), 200);
}
const SU = GPUTextureUsage, BU = GPUBufferUsage;
const settings = { dof: Q.get('dof') ?? 'robot', fnum: +(Q.get('fnum') ?? 4),   // (v123: f/4, was f/1.4: at 1.4 every close-up past the focus (the swash beyond the robot, WK-03) dissolved into haze; ?fnum=1.4 for the old look)
   bloom: Q.get('bloom') !== '0', mblur: +(Q.get('mb') ?? 0), quality: +(Q.get('q') ?? 0.75), fov: 58, sens: 0.0022, invertY: false, taa: Q.get('taa') !== '0', taafix: Q.get('taafix') !== '0', sharpen: +(Q.get('sharpen') ?? 0) };   // (v110: sharpen off by default, playbook; ?sharpen=0.18 for the old look)

// ------------------------------------------------------------------ the clipmap (world/world.js, copied)
const NL = 5, TEX = 1024, TILE = 256, CELL = 8, MTEX = TEX / CELL, MT = TILE / CELL, SLOTS = TEX / TILE, MAP = W.size;
const hTex = device.createTexture({ size: [TEX, TEX, NL], format: 'r16uint', usage: SU.TEXTURE_BINDING | SU.COPY_DST });
const mTex = device.createTexture({ size: [MTEX, MTEX, NL], format: 'r16uint', usage: SU.TEXTURE_BINDING | SU.COPY_DST });
const levels = W.levels.map((l) => ({ L: l.level, res: l.res, k: l.tiles, tx: 0, tz: 0, slot: Array.from({ length: SLOTS * SLOTS }, () => ({ id: -1, fade: 0, wanted: -1 })) }));
const cache = KEEP.tiles || (KEEP.tiles = new Map()), stats = { fetched: 0, uploaded: 0, bytes: 0, stale: 0 };
const CACHE_MAX = 900;
const key = (L, i, j) => `${L}/${i}_${j}`;
async function getTile(L, i, j) {
  const k = key(L, i, j); if (cache.has(k)) { const v = cache.get(k); cache.delete(k); cache.set(k, v); return v; }
  // (5 Nov) a failed tile request is retried with backoff instead of stopping the walk
  let a = null;
  for (let t = 0; t < 6 && !a; t++) {
    try { const r = await fetch(`${ROOT}world/tiles/L${L}/${i}_${j}.bin`); if (!r.ok) throw new Error('HTTP ' + r.status); a = new Uint16Array(await r.arrayBuffer()); }
    catch (e) { if (t === 5) { console.warn('walk: tile', k, 'failed', e); return null; } await new Promise((res) => setTimeout(res, 250 * 2 ** t)); }
  }
  const m = new Uint16Array(MT * MT);
  for (let z = 0; z < TILE; z++) for (let x = 0; x < TILE; x++) { const c = (z >> 3) * MT + (x >> 3); if (a[z * TILE + x] > m[c]) m[c] = a[z * TILE + x]; }
  const v = { a, m }; cache.set(k, v); stats.fetched++; stats.bytes += a.byteLength;
  if (cache.size > CACHE_MAX) cache.delete(cache.keys().next().value);
  return v;
}
function upload(lv, i, j, v) {
  const sx = i % SLOTS, sz = j % SLOTS;
  device.queue.writeTexture({ texture: hTex, origin: [sx * TILE, sz * TILE, lv.L] }, v.a, { bytesPerRow: TILE * 2 }, [TILE, TILE, 1]);
  device.queue.writeTexture({ texture: mTex, origin: [sx * MT, sz * MT, lv.L] }, v.m, { bytesPerRow: MT * 2 }, [MT, MT, 1]);
  stats.uploaded++;
  // (v113) the highest ground loaded, for the shader's rising rays (each tile's max map, + 3 m for the margins it adds)
  let m = 0; for (let k = 0; k < v.m.length; k++) if (v.m[k] !== 65535 && v.m[k] > m) m = v.m[k];
  hTop = Math.max(hTop, m * W.hScale + W.hOffset + lv.res + 3);
}
let hTop = 400;   // (until the first tiles: above any ground here)
const pending = [];
function want(lv, c) {
  const r = lv.res * TILE;
  const clampT = (v) => Math.max(0, Math.min(Math.max(lv.k - SLOTS, 0), v));
  lv.tx = clampT(Math.round(c[0] / r - SLOTS / 2)); lv.tz = clampT(Math.round(c[2] / r - SLOTS / 2));
  for (let j = lv.tz; j < Math.min(lv.tz + SLOTS, lv.k); j++) for (let i = lv.tx; i < Math.min(lv.tx + SLOTS, lv.k); i++) {
    const s = lv.slot[(j % SLOTS) * SLOTS + (i % SLOTS)], id = j * 1000 + i;
    if (s.id === id || s.wanted === id) continue;
    s.wanted = id; s.id = -1; s.fade = 0;
    const dist = Math.hypot((i + 0.5) * r - c[0], (j + 0.5) * r - c[2]);
    getTile(lv.L, i, j).then((v) => { if (!v) { if (s.wanted === id) s.wanted = null; return; } if (s.wanted !== id) { stats.stale++; return; } pending.push({ lv, i, j, v, s, id, dist }); }).catch(fail);
  }
}
const UPLOADS_PER_FRAME = 2, FADE_SEC = 0.6;
function stream(c, dt) {
  for (const lv of levels) want(lv, c);
  pending.sort((a, b) => (b.lv.L - a.lv.L) * 1e6 + a.dist - b.dist);
  for (let n = 0; n < UPLOADS_PER_FRAME && pending.length; n++) {
    const p = pending.shift(); if (p.s.wanted !== p.id) continue;
    upload(p.lv, p.i, p.j, p.v); p.s.id = p.id; p.s.fade = 0.0001;
  }
  for (const lv of levels) for (const s of lv.slot) if (s.id >= 0 && s.fade < 1) s.fade = Math.min(1, s.fade + dt / FADE_SEC);
}
const settled = () => pending.length === 0 && (!city || city.idle()) && levels.every((lv) => lv.slot.every((s) => s.wanted < 0 || (s.id === s.wanted && s.fade >= 1)));

// ------------------------------------------------------------------ the M1 block, whole, as one texture (14.5 MB, local)
const pier = KEEP.pier || (KEEP.pier = await loadPier(ROOT));   // (before the block: the block's fill under the deck uses the pier frame)
const m1idx = KEEP.M1 ? null : await (await fetch(ROOT + 'world/realmap/m1/L-1_index.json', { cache: 'no-store' })).json();
const m1raw = KEEP.M1 ? null : new Uint16Array(await (await fetch(ROOT + 'world/realmap/m1/L-1_tiles.bin')).arrayBuffer());
const M1 = KEEP.M1 || (KEEP.M1 = (() => {
  const tx0 = Math.min(...m1idx.tiles.map((t) => t.tx)), tz0 = Math.min(...m1idx.tiles.map((t) => t.tz));
  const ntx = Math.max(...m1idx.tiles.map((t) => t.tx)) - tx0 + 1, ntz = Math.max(...m1idx.tiles.map((t) => t.tz)) - tz0 + 1;
  const nx = ntx * 256 + 1, nz = ntz * 256 + 1, a = new Uint16Array(nx * nz).fill(65535);
  for (const t of m1idx.tiles) {
    const o = t.offset / 2, i0 = (t.tx - tx0) * 256, j0 = (t.tz - tz0) * 256;
    for (let j = 0; j < 257; j++) a.set(m1raw.subarray(o + j * 257, o + j * 257 + 257), (j0 + j) * nx + i0);
  }
  let af = null, fb = null;   // (v110) float copy, set with the steep-face blend; the 7x7 blur
  // the merged lidar carries isolated one-texel spikes of about +1 m all over the beach (returns off people or gear, or merge
  // noise): a texel more than 0.3 m off the median of its eight neighbours, above or below, takes the median. Two passes. [own filter]
  let despiked = 0;
  for (let pass = 0; pass < 2; pass++) for (let j = 1; j < nz - 1; j++) for (let i = 1; i < nx - 1; i++) {
    const c = j * nx + i, v = a[c]; if (v === 65535) continue;
    const nb = []; let bad = false;
    for (const o of [-nx - 1, -nx, -nx + 1, -1, 1, nx - 1, nx, nx + 1]) { const q = a[c + o]; if (q === 65535) { bad = true; break; } nb.push(q); }
    if (bad) continue;
    nb.sort((x, y) => x - y); const med = (nb[3] + nb[4]) >> 1;
    // on flat ground (the middle six neighbours within 0.24 m) the median test; on slopes only a true spike, above or below all eight
    // neighbours by 0.3 m. (The median test alone flattened the steep cliff faces into terraces, which shaded as
    // woodgrain contour lines.)
    const flat = nb[6] - nb[1] < 12;   // (the trimmed range, so a two-texel spike still counts as flat ground)
    if (flat ? (v > med + 15 || v < med - 15) : (v > nb[7] + 15 || v < nb[0] - 15)) { a[c] = med; despiked++; }
  }
  console.log('M1 despiked texels', despiked);
  // under the pier the merged lidar carries a ridge about 5 m wide along the axis (returns off the deck and piles, or
  // gap-filled ground): inside the deck footprint plus 3 m, the sand is lowered to a line between the sand on either side
  // (the median of 5 m of ground beyond the mask, each side), feathered over 1.5 m. Lowered only, never raised. [own fill]
  let filled = 0;
  {
    const X0 = tx0 * 128, Z0 = tz0 * 128, src = a.slice();
    const sideMed = (aa, c0, dir) => { const v = []; for (let k = 0; k <= 10; k++) { const p = pier.world(aa, c0 + dir * k * 0.5); const h = (() => { const i = Math.round((p[0] - X0) * 2), j = Math.round((p[1] - Z0) * 2); if (i < 0 || j < 0 || i >= nx || j >= nz) return null; const q = src[j * nx + i]; return q === 65535 ? null : q; })(); if (h !== null) v.push(h); } if (v.length < 4) return null; v.sort((x, y) => x - y); return v[v.length >> 1]; };
    for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
      const c = j * nx + i, v = src[c]; if (v === 65535) continue;
      const X = X0 + i / 2, Z = Z0 + j / 2, [pa, pc] = pier.local(X, Z);
      if (pa < -3 || pa > pier.len + 3) continue;
      const span = pa < pier.headX ? pier.narrow : pier.head, mid = 0.5 * (span[0] + span[1]), hw = 0.5 * (span[1] - span[0]) + 3;
      const off = Math.abs(pc - mid); if (off > hw + 1.5) continue;
      const L = sideMed(pa, mid - hw - 1.5, -1), Rr = sideMed(pa, mid + hw + 1.5, 1); if (L === null || Rr === null) continue;
      const tt = (pc - (mid - hw - 1.5)) / (2 * hw + 3), fit = L + (Rr - L) * Math.min(Math.max(tt, 0), 1);
      const w = smooth(hw + 1.5, hw, off) * smooth(-3, 0, pa) * smooth(pier.len + 3, pier.len, pa);
      if (fit < v) { a[c] = Math.round(v + (fit - v) * w); filled++; }
    }
  }
  console.log('M1 texels lowered under the pier', filled);
  // the cliff faces in the merged lidar are terraced (they shade as woodgrain contour loops, whatever the normal's
  // footprint): on slopes between about 25 and 60 degrees, blend in a 7x7 binomial blur (about 1.5 m) of the heights.
  // The beach and the deck fill are flat and keep their 0.5 m detail. [own filter]
  {
    const n = nx * nz, f = new Float32Array(n), g = new Float32Array(n), K = [1, 6, 15, 20, 15, 6, 1];
    for (let c = 0; c < n; c++) f[c] = a[c];
    const blur = (src, dst, step, len, lines, lstep) => {
      for (let l = 0; l < lines; l++) for (let k = 0; k < len; k++) {
        const c = l * lstep + k * step; if (src[c] === 65535) { dst[c] = 65535; continue; }
        let s = 0, w = 0;
        for (let o = -3; o <= 3; o++) { const kk = k + o; if (kk < 0 || kk >= len) continue; const v = src[c + o * step]; if (v === 65535) continue; s += v * K[o + 3]; w += K[o + 3]; }
        dst[c] = s / w;
      }
    };
    blur(f, g, 1, nx, nz, nx); blur(g, f, nx, nz, nx, 1);
    let smoothed = 0;
    af = new Float32Array(n); for (let c = 0; c < n; c++) af[c] = a[c];
    fb = f;   // (v110) the 7x7 blur, for the level sand below
    for (let j = 1; j < nz - 1; j++) for (let i = 1; i < nx - 1; i++) {
      const c = j * nx + i; if (a[c] === 65535 || a[c - 1] === 65535 || a[c + 1] === 65535 || a[c - nx] === 65535 || a[c + nx] === 65535) continue;
      const gr = Math.hypot(a[c + 1] - a[c - 1], a[c + nx] - a[c - nx]) * W.hScale;   // metres per metre (the pair is 1 m apart)
      const w = smooth(0.35, 0.6, gr) * smooth(2.2, 1.3, gr); if (w <= 0) continue;   // (the sheer faces above 60 degrees keep their edges)
      af[c] = a[c] + (f[c] - a[c]) * w; a[c] = Math.round(af[c]); smoothed++;   // (v110: the float copy keeps the unrounded blend)
    }
    console.log('M1 texels smoothed on steep faces', smoothed);
  }
  // (v110) the GPU block in float metres: the u16 heights step every 2 cm, which shaded as terraces on the gentle sand and
  // the toe slopes. Where the 3x3 range is within 3 steps (6 cm: level sand) a 3x3 binomial takes the steps out; elsewhere
  // the float keeps the unrounded steep-face blend. -1e4 marks no data. The shader reconstructs it with a cubic B-spline.
  const hf = new Float32Array(nx * nz).fill(-1e4);
  for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) {
    const c = j * nx + i; if (a[c] === 65535) continue;
    let v = af[c];
    if (i > 0 && j > 0 && i < nx - 1 && j < nz - 1) {
      let lo = 1e9, hi = -1e9, s = 0, w = 0, ok = true;
      for (let dj = -1; dj <= 1 && ok; dj++) for (let di = -1; di <= 1; di++) {
        const q = a[c + dj * nx + di]; if (q === 65535) { ok = false; break; }
        const k = (2 - Math.abs(di)) * (2 - Math.abs(dj)); s += af[c + dj * nx + di] * k; w += k; lo = Math.min(lo, q); hi = Math.max(hi, q);
      }
      if (ok && hi - lo <= 3) v = s / w;
      // level sand: the lidar's decimetre bumps (1-3 m, its noise and old footprints) shaded as soft humps once the
      // surface was smooth; where the 3x3 range is within 10 cm, blend to the 7x7 blur (about 1.5 m) by how level it is
      if (ok && fb[c] !== 65535) v += (fb[c] - v) * (1 - Math.min(Math.max((hi - lo - 2) / 3, 0), 1));
    }
    hf[c] = v * W.hScale + W.hOffset;
  }
  const cx = ntx * 32, cz = ntz * 32, m = new Uint16Array(cx * cz);
  for (let cj = 0; cj < cz; cj++) for (let ci = 0; ci < cx; ci++) {
    let mx = 0;
    // (v110) one texel wider each side: the cubic B-spline's 4x4 support reaches into the next cell
    for (let j = Math.max(cj * 8 - 1, 0); j <= cj * 8 + 9 && j < nz; j++) for (let i = Math.max(ci * 8 - 1, 0); i <= ci * 8 + 9 && i < nx; i++) { const v = a[j * nx + i]; if (v === 65535) { mx = 65534; break; } if (v > mx) mx = v; }
    m[cj * cx + ci] = mx;
  }
  return { X0: tx0 * 128, Z0: tz0 * 128, nx, nz, a, m, cx, cz, hf };
})());
const m1Tex = device.createTexture({ size: [M1.nx, M1.nz], format: 'r32float', usage: SU.TEXTURE_BINDING | SU.COPY_DST });   // (v110: float metres)
device.queue.writeTexture({ texture: m1Tex }, M1.hf, { bytesPerRow: M1.nx * 4 }, [M1.nx, M1.nz]);
const m1MTex = device.createTexture({ size: [M1.cx, M1.cz], format: 'r16uint', usage: SU.TEXTURE_BINDING | SU.COPY_DST });
device.queue.writeTexture({ texture: m1MTex }, M1.m, { bytesPerRow: M1.cx * 2 }, [M1.cx, M1.cz]);
// (v124) the city layer (city.js; ?city=0 leaves it out)
let cityVer = 0;
const city = Q.get('city') === '0' ? null : await loadCity({ device, ROOT, Q }).catch((e) => { fail(e); return null; });
// CPU ground height: the block, else the finest CoNED level in the cache
function groundH(X, Z) {
  const qx = (X - M1.X0) * 2, qz = (Z - M1.Z0) * 2;
  if (qx >= 0 && qz >= 0 && qx < M1.nx - 1 && qz < M1.nz - 1) {
    const i = Math.floor(qx), j = Math.floor(qz), fx = qx - i, fz = qz - j, c = j * M1.nx + i, A = M1.a;
    const a = A[c], b = A[c + 1], d = A[c + M1.nx], e = A[c + M1.nx + 1];
    if (a !== 65535 && b !== 65535 && d !== 65535 && e !== 65535) return ((a * (1 - fx) + b * fx) * (1 - fz) + (d * (1 - fx) + e * fx) * fz) * W.hScale + W.hOffset;
  }
  for (let L = 0; L < NL; L++) {
    const res = W.levels[L].res, qx2 = X / res - 0.5, qz2 = Z / res - 0.5, i = Math.floor(qx2), j = Math.floor(qz2);
    const t = cache.get(key(L, Math.floor(i / 256), Math.floor(j / 256)));
    if (!t) continue;
    const ii = Math.min(Math.max(i - Math.floor(i / 256) * 256, 0), 254), jj = Math.min(Math.max(j - Math.floor(j / 256) * 256, 0), 254);
    const fx = qx2 - i, fz = qz2 - j, A = t.a, c = jj * 256 + ii;
    return ((A[c] * (1 - fx) + A[c + 1] * fx) * (1 - fz) + (A[c + 256] * (1 - fx) + A[c + 257] * fx) * fz) * W.hScale + W.hOffset;
  }
  return W.msl - 10;
}

// ------------------------------------------------------------------ pier, swell phase map
for (const lv of levels) want(lv, [5650, 0, 3350]);
let swells = swellsFor(null), phaseCPU = null, smp = null;
const phTex = device.createTexture({ size: [PH.nx, PH.nz], format: 'rgba32float', usage: SU.TEXTURE_BINDING | SU.COPY_DST });
const bed4 = KEEP.bed4 || (KEEP.bed4 = await bedGrid(getTile, W.msl));
function buildSwell(p) {
  swells = swellsFor(p);
  const t0 = performance.now();
  const sk = JSON.stringify(swells.map((s) => [s.T, s.dir])), memo = (KEEP.phase = KEEP.phase || new Map());   // (v133: kept across a device rebuild)
  if (memo.has(sk)) phaseCPU = memo.get(sk);
  else {
    const S = swells.map((s) => eikonal(bed4, 2 * Math.PI / s.T, s.dir));
    const nCr = Q.get('nocrease') ? [0, 0] : S.map((x) => smoothCreases(x, bed4));   // WK-04's seam (swell.js)
    console.log('phase creases smoothed (cells)', nCr);
    phaseCPU = packPhase(S[0], S[1], bed4); memo.set(sk, phaseCPU); if (memo.size > 8) memo.delete(memo.keys().next().value);
  }
  smp = makeSampler(phaseCPU);
  device.queue.writeTexture({ texture: phTex }, phaseCPU, { bytesPerRow: PH.nx * 16 }, [PH.nx, PH.nz]);
  console.log(`swell phase map ${(performance.now() - t0).toFixed(0)} ms`, swells);
}

// ------------------------------------------------------------------ sky resources (main.js atmosphere block, copied)
const tex2 = (w, h, f, extra = 0) => device.createTexture({ size: [w, h], format: f, usage: SU.STORAGE_BINDING | SU.TEXTURE_BINDING | extra });
const atmTex = { tA: tex2(256, 64, 'rgba16float'), tB: tex2(256, 64, 'rgba16float'), sun: tex2(256, 64, 'rgba16float'), mA: tex2(64, 64, 'rgba16float'), mB: tex2(64, 64, 'rgba16float'),
  vA: tex2(256, 128, 'rgba16float'), vB: tex2(256, 128, 'rgba16float'), sky: tex2(256, 128, 'rgba16float') };
const atmV = Object.fromEntries(Object.entries(atmTex).map(([k, t]) => [k, t.createView()]));
const tileTex = device.createTexture({ size: [1024, 1024], format: 'rgba16float', mipLevelCount: 9, usage: SU.STORAGE_BINDING | SU.TEXTURE_BINDING });
const tileMip = Array.from({ length: 9 }, (_, i) => tileTex.createView({ baseMipLevel: i, mipLevelCount: 1 }));
const skyLUT = device.createTexture({ size: [512, 256], format: 'rgba16float', mipLevelCount: 6, usage: SU.STORAGE_BINDING | SU.TEXTURE_BINDING | SU.COPY_SRC });
const skyMipV = Array.from({ length: 6 }, (_, i) => skyLUT.createView({ baseMipLevel: i, mipLevelCount: 1 }));
const ubuf = (n) => device.createBuffer({ size: n, usage: BU.UNIFORM | BU.COPY_DST });
const atmBuf = ubuf(192), bandBuf = [ubuf(64), ubuf(64)], WUbuf = ubuf(128);   // (v126) WUbuf: the weather (weather_wgsl.js WU)
bandBuf.forEach((b, i) => device.queue.writeBuffer(b, 0, bandData(i)));
const linSamp = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
const repSamp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' });
const NBUB = 24, NWAKE = 8, RU_N = 100 + 4 + NBUB * 4 + NWAKE * 4 + 16 + 24, ru = new Float32Array(RU_N), RUbuf = ubuf(RU_N * 4);
const CU_N = (NL + NL * SLOTS + 1) * 4, cu = new Float32Array(CU_N), CUbuf = ubuf(CU_N * 4);

// ------------------------------------------------------------------ pipelines
const fogStub = 'fn fogFront(xz: vec2f) -> f32 { return 0.0; }\nfn fogSky(rd: vec3f, c: vec3f) -> vec3f { return c; }\n';
const { RU_STRUCT } = await import('./scene_wgsl.js');
const skyLibW = SKY.hashLib + RU_STRUCT + SKY.atmLib + SKY.skyBody(fogStub);
async function compute(name, code) {
  const m = device.createShaderModule({ code, label: name });
  const info = await m.getCompilationInfo();
  const e = info.messages.filter((x) => x.type === 'error'); if (e.length) fail(name + ': ' + e.map((x) => `${x.lineNum}:${x.linePos} ${x.message}`).join('\n'));
  return device.createComputePipelineAsync({ layout: 'auto', compute: { module: m, entryPoint: 'main' }, label: name });
}
async function render(name, code, format, consts) {
  const m = device.createShaderModule({ code, label: name });
  const info = await m.getCompilationInfo();
  const e = info.messages.filter((x) => x.type === 'error'); if (e.length) fail(name + ': ' + e.map((x) => `${x.lineNum}:${x.linePos} ${x.message}`).join('\n'));
  const one = (c) => device.createRenderPipelineAsync({ layout: 'auto', label: name, vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: 'fs', targets: [{ format }], ...(c ? { constants: c } : {}) }, primitive: { topology: 'triangle-list' } });
  return consts ? Promise.all(consts.map(one)) : one(null);
}
$('status').textContent = 'compiling shaders...';
// (v109) the surf window: the diorama's surf sim on a grid that follows the player (surf.js)
const surf = await makeSurf({ device, Q, PH, pier, groundH, phTex });
const spray = Q.get('spray') === '0' ? null : await makeSpray({ device, surf, RUbuf, Q });
const tC = performance.now();
const sceneCode = sceneWGSL({ NL, TEX, TILE, CELL, SLOTS, MAP, HS: W.hScale, HO: W.hOffset, MSL: W.msl, m1: { X0: M1.X0, Z0: M1.Z0, nx: M1.nx, nz: M1.nz }, PH, pierW: pier.wgsl, hashLib: SKY.hashLib, smContact: Q.get('smc') === '1', dbgw: Q.get('dbgw') === '1', ksl0: Q.get('ksl0') === '1', surfW: surfSceneWGSL({ NX: surf.NX, NZ: surf.NZ, DX: surf.DX, SP: 24, AT: surf.AT }), cityW: city ? city.wgsl : '' });
const [pTile, pMip, pTrans, pMS, pView, pSix, pMap, pScenes, pSM, pComp, pTaa] = await Promise.all([
  compute('cloudTileBake', SKY.cloudTileBake), compute('skyMip', SKY.skyMip), compute('atmTrans', SKY.atmTrans),
  compute('atmMS', SKY.atmMS), compute('atmView', SKY.atmView), compute('atmSix', SKY.atmSix),
  compute('skyMapBake', skyLibW + SKY.skyMapBakeBody),
  render('scene', sceneCode, 'rgba16float', [{ UW: 1 }]),
  (async () => { const m = device.createShaderModule({ code: sceneCode + SM_BUILD_WGSL, label: 'smBuild' }); const info = await m.getCompilationInfo(); const e = info.messages.filter((x) => x.type === 'error'); if (e.length) fail('smBuild: ' + e.map((x) => `${x.lineNum}:${x.linePos} ${x.message}`).join('\n'));
    return device.createComputePipelineAsync({ layout: 'auto', compute: { module: m, entryPoint: 'smMain' }, label: 'smBuild' }); })(),   // (v116) the sun shadow height map's build
  render('composite', compositeWGSL({ hashLib: SKY.hashLib, toneLib: SKY.toneLib, atmLib: SKY.atmLib, skyBody: SKY.skyBody }), fmt),
  (async () => { const m = device.createShaderModule({ code: taaWGSL, label: 'taa' }); const info = await m.getCompilationInfo(); const e = info.messages.filter((x) => x.type === 'error'); if (e.length) fail('taa: ' + e.map((x) => `${x.lineNum}:${x.linePos} ${x.message}`).join('\n'));
    return device.createRenderPipelineAsync({ layout: 'auto', label: 'taa', vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: 'fs', targets: [{ format: 'rgba16float' }, { format: 'rgba16float' }] }, primitive: { topology: 'triangle-list' } }); })(),
]).catch((e) => { fail(e); throw e; });
// (v122) the post passes (post_wgsl.js): DOF tile and gather, the bloom chain
const postPipe = (code, ep, label) => { const m = device.createShaderModule({ code, label }); return device.createRenderPipelineAsync({ layout: 'auto', label, vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: ep, targets: [{ format: 'rgba16float' }] }, primitive: { topology: 'triangle-list' } }); };
const [pDofTile, pDof, pBloom] = await Promise.all([postPipe(dofWGSL, 'fsTile', 'dofTile'), postPipe(dofWGSL, 'fs', 'dof'), postPipe(bloomWGSL, 'fs', 'bloom')]).catch((e) => { fail(e); throw e; });
const DUbuf = ubuf(64), du = new Float32Array(16), PUbuf = ubuf(32), pu = new Float32Array(8);
const BLOOM_N = 6;
const compileMs = performance.now() - tC;
const isBuf = (r) => r instanceof GPUBuffer;
const bgx = (pipe, res) => device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: res.flatMap((r, i) => (r == null ? [] : [{ binding: i, resource: isBuf(r) ? { buffer: r } : r }])) });   // (v118: null = a binding number not used)
const GA = {
  tile: bgx(pTile, [tileMip[0]]),
  tileMips: tileMip.slice(1).map((v, i) => bgx(pMip, [tileMip[i], v])),
  trans: [0, 1].map((i) => bgx(pTrans, [atmBuf, bandBuf[i], i ? atmV.tB : atmV.tA])),
  ms: [0, 1].map((i) => bgx(pMS, [atmBuf, bandBuf[i], i ? atmV.tB : atmV.tA, linSamp, i ? atmV.mB : atmV.mA])),
  view: [0, 1].map((i) => bgx(pView, [atmBuf, bandBuf[i], i ? atmV.tB : atmV.tA, i ? atmV.mB : atmV.mA, linSamp, i ? atmV.vB : atmV.vA])),
  sun: bgx(pSix, [atmV.tA, atmV.tB, atmV.sun]),
  sky: bgx(pSix, [atmV.vA, atmV.vB, atmV.sky]),
  map: bgx(pMap, [RUbuf, atmBuf, atmV.sun, atmV.sky, tileTex.createView(), linSamp, repSamp, skyMipV[0]]),
  skyMips: [1, 2, 3, 4, 5].map((i) => bgx(pMip, [skyMipV[i - 1], skyMipV[i]])),
};
const pScene = pScenes[0];
// (v127) the cliff runoff sim (its textures are the scene's bindings 25-27) and the storm's volume pass
const runoff = makeRunoff({ device, M1, msl: W.msl });
await runoff.build().catch((e) => fail(e));
const { WU_STRUCT: WU_S } = await import('./weather_wgsl.js');
const pStorm = await (async () => { const m = device.createShaderModule({ code: stormPassWGSL(RU_STRUCT, WU_S), label: 'storm' }); const info = await m.getCompilationInfo(); const e = info.messages.filter((x) => x.type === 'error'); if (e.length) fail('storm: ' + e.map((x) => x.lineNum + ':' + x.linePos + ' ' + x.message).join(' | '));
  return device.createRenderPipelineAsync({ layout: 'auto', label: 'storm', vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: 'fs', targets: [{ format: 'rgba16float' }, { format: 'rgba16float' }] }, primitive: { topology: 'triangle-list' } }); })().catch((e) => { fail(e); return null; });
const CB_DIV = +(Q.get('cbRes') ?? 3);   // the volume pass at a third of the canvas
let cbHist = [null, null], cbGlow = null, cbPing = 0, cbBG = null, cbSize = [0, 0], cbReset = 1;
// (v116) the sun shadow height map (scene_wgsl.js smVis / smMain): three cascades round the eye, two layers each
const SMN = 512, SM_ROWS = 64;
const smTex = device.createTexture({ size: [SMN, SMN, 6], format: 'rgba32float',   // (v130: ba the crown layer's band)
  usage: SU.TEXTURE_BINDING | SU.STORAGE_BINDING });
const SMbuf = ubuf(64), SBbuf = ubuf(48), smU = new Float32Array(16);
const SMC = [0.5, 2, 8].map((tx, c) => ({ c, tx, dmin: c === 0 ? 3 : Math.max(4, 2 * tx), front: -1, ox: -1e7, oz: -1e7, L: [0, 1, 0], up: -1, top: 0 }));
const smBG = [0, 1, 2, 3, 4, 5].map((ly) => device.createBindGroup({ layout: pSM.getBindGroupLayout(0), entries: [
  { binding: 1, resource: { buffer: CUbuf } }, { binding: 2, resource: hTex.createView() }, { binding: 4, resource: m1Tex.createView() },
  { binding: 16, resource: smTex.createView({ dimension: '2d', baseArrayLayer: ly, arrayLayerCount: 1 }) }, { binding: 17, resource: { buffer: SBbuf } },
  ...(city ? [{ binding: 18, resource: city.res.cgC }, { binding: 19, resource: city.res.cgF }, { binding: 20, resource: city.res.ctF }, { binding: 22, resource: { buffer: city.res.obuf } }] : [])] }));
const sm = { job: null, rr: 0, Lm: [0, 1, 0], builds: 0 };
// pick a cascade to rebuild (sun turned > 0.1 deg, eye moved an eighth of the cascade, tiles arrived, or never built)
// (v116 check) one test for "this cascade is stale", shared by smStep and smDone: smDone checked only tiles and the
// top, so after a time-of-day change or placeShot settle() could stop between two cascade builds; its 12 extra frames
// then left the last cascade rebuilt (often the 8 m one, the far terrain) still at the old sun or eye
function smStale(C) {
  const L = sm.Lm, cp = cam.pos, half = SMN * C.tx / 2;
  const dot = L[0] * C.L[0] + L[1] * C.L[1] + L[2] * C.L[2];
  const moved = Math.max(Math.abs(cp[0] - (C.ox + half)), Math.abs(cp[2] - (C.oz + half))) > SMN * C.tx / 8;
  return C.front < 0 || dot < Math.cos(0.1 * Math.PI / 180) || moved || C.up !== stats.uploaded || C.top !== hTop;
}
function smStep() {
  const L = sm.Lm, cp = cam.pos;
  if (!sm.job) {
    for (let k = 0; k < 3; k++) {
      const C = SMC[(sm.rr + k) % 3], half = SMN * C.tx / 2;
      if (smStale(C)) {
        const g = C.tx * 8;
        sm.job = { C, layer: C.front === 2 * C.c ? 2 * C.c + 1 : 2 * C.c, ox: Math.round(cp[0] / g) * g - half, oz: Math.round(cp[2] / g) * g - half, L: [...L], up: stats.uploaded, top: hTop, row: 0 };
        sm.rr = (sm.rr + k + 1) % 3; break;
      }
    }
  }
  const j = sm.job;
  if (j) device.queue.writeBuffer(SBbuf, 0, new Float32Array([j.ox, j.oz, j.C.tx, j.row, ...j.L, j.top, j.C.dmin, 2500, SMN, 0]));
  return j;
}
function smUniform() {
  for (const C of SMC) smU.set([C.ox, C.oz, C.tx, Math.max(C.front, 0)], C.c * 4);
  smU.set([0, 0, 0, SMN], 12); device.queue.writeBuffer(SMbuf, 0, smU);
}
const smDone = () => !sm.job && !SMC.some(smStale);
const sceneRes = [RUbuf, CUbuf, hTex.createView(), mTex.createView(), m1Tex.createView(), m1MTex.createView(), skyLUT.createView(), repSamp, phTex.createView(), surf.pk0.createView(), surf.pk1.createView(), surf.brkTex.createView(), surf.swu, linSamp, smTex.createView({ dimension: '2d-array' }), SMbuf, null, null, ...(city ? [null, city.res.cgF, city.res.ctF, null, city.res.obuf, null] : [])];   // (v124: 19, 20, 22 the city's ground codes and contact AO; 24 the city pass, set below)   // (v123: the baked atlas textures are no longer drawn)
// (v124) the city pass (city.js fsCity): its own pipeline and target; the scene pass reads the target at binding 24
sceneRes[25] = runoff.views.A; sceneRes[26] = runoff.views.B; sceneRes[27] = runoff.views.S;   // (v127)
let cityTex = city ? device.createTexture({ size: [2, 2], format: 'rgba16float', usage: SU.RENDER_ATTACHMENT | SU.TEXTURE_BINDING }) : null;
if (city) sceneRes[24] = cityTex.createView();
const pCity = city ? await (async () => { const m = device.createShaderModule({ code: sceneCode, label: 'city' });
  return device.createRenderPipelineAsync({ layout: 'auto', label: 'city', vertex: { module: m, entryPoint: 'vs' }, fragment: { module: m, entryPoint: 'fsCity', targets: [{ format: 'rgba16float' }] }, primitive: { topology: 'triangle-list' } }); })().catch((e) => { fail(e); return null; }) : null;
const cityBG = pCity ? device.createBindGroup({ layout: pCity.getBindGroupLayout(0), entries: [[0, RUbuf], [6, skyLUT.createView()], [7, linSamp], [14, smTex.createView({ dimension: '2d-array' })], [15, SMbuf], [18, city.res.cgC], [19, city.res.cgF], [20, city.res.ctF], [21, city.res.crF], [22, city.res.obuf], [23, city.res.ccC]].map(([b, r]) => ({ binding: b, resource: isBuf(r) ? { buffer: r } : r })) }) : null;
const sceneBGs = [null, bgx(pScene, sceneRes), null]; const pScenesAll = [null, pScene, null];
const remakeSceneBGs = () => { for (let i = 0; i < 3; i++) if (pScenesAll[i]) sceneBGs[i] = bgx(pScenesAll[i], sceneRes); };
// (v113) the above-water and under-water pipelines (the same code with the override UW: 0 or 2, so the compiler drops
// the other path) compile after the start; until they are ready every frame takes the one with both
const altReady = render('sceneAlt', sceneCode, 'rgba16float', [{ UW: 0 }, { UW: 2 }]).then(([a, u]) => {
  pScenesAll[0] = a; pScenesAll[2] = u; sceneBGs[0] = bgx(a, sceneRes); sceneBGs[2] = bgx(u, sceneRes);
}).catch((e) => { errs.push('sceneAlt: ' + e); });
let uwPath = 1;   // (v113) the scene pipeline for this frame: 0 above water, 1 either, 2 under water
let sceneTex = null, compBG = null, compBGtaa = null, hist = [null, null], taaOut = null, taaBG = [null, null], taaPing = 0, taaReset = 2;
let dofTex = null, dofTile = null, bloomTex = null, dofBG = null, dofTileBG = null, taaBGd = [null, null], compBGd = null, bloomBG = [], bloomViews = [];   // (v122)
const TUbuf = ubuf(160), tu = new Float32Array(40);
// (v127) the storm volume's targets: light + transmittance (two, ping-pong history) and the flash glow, a third of the canvas
const SUbuf = ubuf(16 * 16 + 256 * 64), su = new Float32Array(16 * 4 + 256 * 16);
function cbTargets(w, h) {
  const cw = Math.max(2, Math.ceil(w / CB_DIV)), ch = Math.max(2, Math.ceil(h / CB_DIV));
  if (cbSize[0] === cw && cbSize[1] === ch && cbGlow) return;
  cbHist.forEach((t) => t?.destroy()); cbGlow?.destroy();
  const rt = () => device.createTexture({ size: [cw, ch], format: 'rgba16float', usage: SU.RENDER_ATTACHMENT | SU.TEXTURE_BINDING });
  cbHist = [rt(), rt()]; cbGlow = rt(); cbSize = [cw, ch]; cbReset = 2;
}
function sizeTargets() {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const w = Math.max(2, Math.min(Math.round(canvas.clientWidth * dpr), 2560)), h = Math.max(2, Math.min(Math.round(canvas.clientHeight * dpr), 1440));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const qk = settings.quality * gov.k;   // (v133: the governor's scale on the chosen quality)
  const sw = Math.max(2, Math.round(w * qk)), sh = Math.max(2, Math.round(h * qk));
  if (!sceneTex || sceneTex.width !== sw || sceneTex.height !== sh) {
    sceneTex?.destroy();
    sceneTex = device.createTexture({ size: [sw, sh], format: 'rgba16float', usage: SU.RENDER_ATTACHMENT | SU.TEXTURE_BINDING | SU.COPY_SRC });
    if (cityTex) { cityTex.destroy(); cityTex = device.createTexture({ size: [sw, sh], format: 'rgba16float', usage: SU.RENDER_ATTACHMENT | SU.TEXTURE_BINDING }); sceneRes[24] = cityTex.createView(); remakeSceneBGs(); }
    hist.forEach((h) => h?.destroy()); taaOut?.destroy(); dofTex?.destroy(); dofTile?.destroy(); bloomTex?.destroy();
    const rt = () => device.createTexture({ size: [sw, sh], format: 'rgba16float', usage: SU.RENDER_ATTACHMENT | SU.TEXTURE_BINDING });
    hist = [rt(), rt()]; taaOut = rt(); dofTex = rt();
    // (v122) the DOF tiles (16 px) and the bloom chain (six half-size levels from half the scene size)
    dofTile = device.createTexture({ size: [Math.ceil(sw / 16), Math.ceil(sh / 16)], format: 'rgba16float', usage: SU.RENDER_ATTACHMENT | SU.TEXTURE_BINDING });
    bloomTex = device.createTexture({ size: [Math.max(1, sw >> 1), Math.max(1, sh >> 1)], mipLevelCount: BLOOM_N, format: 'rgba16float', usage: SU.RENDER_ATTACHMENT | SU.TEXTURE_BINDING });
    bloomViews = [...Array(BLOOM_N).keys()].map((k) => bloomTex.createView({ baseMipLevel: k, mipLevelCount: 1 }));
    const bloomAll = bloomTex.createView();
    dofTileBG = bgx(pDofTile, [DUbuf, null, sceneTex.createView()]);
    dofBG = bgx(pDof, [DUbuf, TUbuf, sceneTex.createView(), dofTile.createView()]);
    cbTargets(w, h);
    const cbx = (i) => [cbHist[i].createView(), cbGlow.createView(), SUbuf];
    compBG = [0, 1].map((i) => bgx(pComp, [RUbuf, atmBuf, atmV.sun, atmV.sky, tileTex.createView(), linSamp, repSamp, sceneTex.createView(), bloomAll, PUbuf, WUbuf, ...cbx(i)]));
    compBGd = [0, 1].map((i) => bgx(pComp, [RUbuf, atmBuf, atmV.sun, atmV.sky, tileTex.createView(), linSamp, repSamp, dofTex.createView(), bloomAll, PUbuf, WUbuf, ...cbx(i)]));
    taaBG = [0, 1].map((i) => bgx(pTaa, [TUbuf, sceneTex.createView(), hist[i].createView(), linSamp]));
    taaBGd = [0, 1].map((i) => bgx(pTaa, [TUbuf, dofTex.createView(), hist[i].createView(), linSamp]));
    compBGtaa = [0, 1].map((i) => bgx(pComp, [RUbuf, atmBuf, atmV.sun, atmV.sky, tileTex.createView(), linSamp, repSamp, taaOut.createView(), bloomAll, PUbuf, WUbuf, ...cbx(i)]));
    // (v127) the volume pass reads the composite's input for the scene's distance, and the other history
    cbBG = pStorm ? [sceneTex, dofTex, taaOut].map((t) => [0, 1].map((i) => bgx(pStorm, [RUbuf, null, SUbuf, t.createView(), cbHist[1 - i].createView(), linSamp]))) : null;
    // the bloom sources: [scene, dof, taa] for level 0, then each level from the one above
    bloomBG = [[sceneTex, dofTex, taaOut].map((t) => bgx(pBloom, [t.createView(), linSamp])), ...bloomViews.slice(0, -1).map((v) => bgx(pBloom, [v, linSamp]))];
    taaReset = 2;
  }
}
let qs = null, qb, qr, qBusy = false; const gpu = { sky: 0, scene: 0, taa: 0, post: 0, dof: 0, bloom: 0, city: 0, birds: 0, storm: 0, total: 0 };
if (canTime) { qs = device.createQuerySet({ type: 'timestamp', count: 20 }); qb = device.createBuffer({ size: 160, usage: BU.QUERY_RESOLVE | BU.COPY_SRC }); qr = device.createBuffer({ size: 160, usage: BU.COPY_DST | BU.MAP_READ }); }   // (v124: 12, 13 the city pass; v125: 14-17 the birds' sim and draw)
const wgs = (n, g) => Math.ceil(n / g);

// ------------------------------------------------------------------ day, time, sky state
const atm = makeAtm();
const wx = await makeWeather();   // (v126) the WeatherFrame: calendar or forced, transitions, the ground's rain history
const storm = makeStorm({ wx, pier, groundH, Q, msl: W.msl });   // (v127)
const state = { time: +(Q.get('time') ?? 18.75), day: 0, doy: 307, dayP: null, tideAuto: true, tide: W.msl, sunPower: 3.2, exposure: 0.55, simTime: 0, freeze: false, cloudOff: [0, 0], wx: Q.get('wx') ?? 'high_mid_cloud' };   // (5 Nov, user) the demo baseline is a nice summer day with the cutaway diorama's vibe: 15 Aug, 6:45 pm PDT golden hour, high and middle cloud lit warm (the diorama's regime C); ?wx=clear_sea_breeze for a clear sky, ?wx=date for the calendar
// (v120: the default is the date's own weather from sunset.js, as the diorama; ?wx=clear or the Weather menu keeps the clear day)
function setDate(str) {
  const d = str ? new Date(str + 'T12:00:00Z') : null;
  state.day = d && !isNaN(d) ? Math.floor(d.getTime() / 864e5) : window.LJSunset.dayInLaJolla();
  const p = window.LJSunset.dayParams(state.day); state.dayP = p; state.doy = p.doy;
  applyDay(atm, p);
  // weather: the date's own (sunset.js), or a clear sky with a little cirrus for the test views
  // clear: a coastal aerosol load (AOD 0.10 at 500 nm, Angstrom 1.0, unless ?aod= says otherwise), no smoke or stratospheric
  // aerosol, a little cirrus. [AOD: typical clean-maritime coastal value for San Diego, estimate]
  if (state.wx === 'clear') {
    atm.low.cover = 0; atm.mid.cover = 0; atm.high.cover = Math.min(atm.high.cover, 0.15); atm.gapKm = 0;
    atm.aod = +(Q.get('aod') ?? 0.10); atm.alpha = 1.0; atm.saod = 0; atm.smokeAod = 0; atm.dirty = true;
  }
  // (v126) the weather frame: the calendar's state for this day (its clouds stay sunset.js's), clear, or a forced state
  // (?wx=<state id>, or the picker) whose clouds go into atm
  wx.sunsetH = sunTimeAtEl(-0.83, state.day);
  // (v129) ?wx=sunsetsky: the calendar's weather with sunset.js's sky kept at every hour (the old date mode, for the sky tests)
  wx.sunsetSky = state.wx === 'sunsetsky';
  if (state.wx === 'date' || state.wx === 'clear' || state.wx === 'sunsetsky') wx.setDay(state.day, p, state.wx === 'sunsetsky' ? 'date' : state.wx, state.time);
  else { wx.day = state.day; wx.force(state.wx, state.wxo ? [state.wxo] : []); if (!state.wxT) { wx.k = 1; wx.cur = wx.to; } wx.applyAtm(atm); }
  buildSwell(p);
  $('date').value = window.LJSunset.dateFromDay(state.day).toISOString().slice(0, 10);
  $('dayName').textContent = `${p.name} · swell ${(swells[0].H).toFixed(2)} m ${swells[0].T.toFixed(1)} s from ${Math.round(p.mwd)}°`;
}
// tide: a two-constituent estimate, not a prediction (no harmonic constants are loaded yet) [estimate]
function tideAt(day, h) {
  const hrs = day * 24 + h;
  return W.msl + 0.52 * Math.cos(2 * Math.PI * (hrs / 12.4206 - 0.31)) + 0.3 * Math.cos(2 * Math.PI * (hrs / 23.9345 - 0.12));
}
// the camera's meter (main.js meterTick, verbatim in what it computes): log-average of the sky map's coarsest level,
// weighted toward the view; the same readback gives the sky light, as main.js ambSetup samples it (v120: the walk's
// SKY_K 0.5, its incident meter and its fitted sky-light share are gone: the walk meters and lights as the diorama does)
const ae = { gain: 1, target: 1, busy: false, rb: null, tick: 0, Lref: 1.15, snap: 3, sunY: 0, sunE: [0, 0, 0], sh: [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]] };
function halfF(u) { const s = u & 0x8000 ? -1 : 1, e = (u >> 10) & 31, f = u & 1023; if (e === 0) return s * f * 2 ** -24; if (e === 31) return 0; return s * (1 + f / 1024) * 2 ** (e - 15); }
// shaders.js mapAt(d, 5.0) on the CPU: bilinear in the 16 x 8 level, u repeating, v clamped to half a texel (diorama frame)
function mapAt5(u16, d) {
  const u = Math.atan2(d[2], d[0]) * 0.15915494 + 0.5, v = Math.min(Math.max(Math.acos(Math.min(Math.max(d[1], -1), 1)) * 0.31830989, 1 / 16), 1 - 1 / 16);
  const x = u * 16 - 0.5, y = v * 8 - 0.5, x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0, out = [0, 0, 0];
  for (const [dx, dy, w] of [[0, 0, (1 - fx) * (1 - fy)], [1, 0, fx * (1 - fy)], [0, 1, (1 - fx) * fy], [1, 1, fx * fy]]) {
    const xi = ((x0 + dx) % 16 + 16) % 16, yi = Math.min(Math.max(y0 + dy, 0), 7), q = yi * 128 + xi * 4;
    for (let k = 0; k < 3; k++) out[k] += w * halfF(u16[q + k]);
  }
  return out;
}
function meterTick(fwdD, dt, sunT) {
  const sunY = sunT[1];
  ae.sunY = sunY;
  if (ae.snap > 0) ae.tick = 99;
  ae.gain += (ae.target - ae.gain) * (1 - Math.exp(-dt / 0.9));
  if (ae.busy || ++ae.tick < 10) return;
  ae.tick = 0; ae.busy = true;
  if (!ae.rb) ae.rb = device.createBuffer({ size: 256 * 8, usage: BU.COPY_DST | BU.MAP_READ });
  const e = device.createCommandEncoder();
  e.copyTextureToBuffer({ texture: skyLUT, mipLevel: 5 }, { buffer: ae.rb, bytesPerRow: 256 }, [16, 8, 1]);
  device.queue.submit([e.finish()]);
  const f0 = [...fwdD], s0 = [...sunT];
  ae.rb.mapAsync(GPUMapMode.READ).then(() => {
    const u = new Uint16Array(ae.rb.getMappedRange());
    let sum = 0, wt = 0;
    for (let y = 0; y < 8; y++) for (let x = 0; x < 16; x++) {
      const th = (y + 0.5) / 8 * Math.PI, ph = ((x + 0.5) / 16 - 0.5) * 2 * Math.PI, d = [Math.cos(ph) * Math.sin(th), Math.cos(th), Math.sin(ph) * Math.sin(th)];
      const c = Math.max(d[0] * f0[0] + d[1] * f0[1] + d[2] * f0[2], 0), w = (c * c * c + 0.02) * Math.sin(th), q = (y * 128 + x * 4);
      const Y = 0.2126 * halfF(u[q]) + 0.7152 * halfF(u[q + 1]) + 0.0722 * halfF(u[q + 2]);
      sum += w * Math.log(Math.max(Y, 1e-4)); wt += w;
    }
    // shaders.js ambSetup: the sky toward the sun, away from it and overhead, k 0.55 at the horizon to 0.36 by day
    const hl = Math.hypot(s0[0], s0[2]) || 1, h = [(s0[0] + 1e-5) / hl, s0[2] / hl];
    const k = 0.55 + (0.36 - 0.55) * smooth(0, 0.35, s0[1]);
    const nz = (v) => { const l = Math.hypot(...v); return v.map((a) => a / l); };
    const up = mapAt5(u, [0, 1, 0]), aS = mapAt5(u, nz([h[0], 0.32, h[1]])).map((v) => v * k), aA = mapAt5(u, nz([-h[0], 0.32, -h[1]])).map((v) => v * k);
    const tw = 1 - smooth(0, 0.35, s0[1]);
    const aU = [0, 1, 2].map((i) => up[i] * k + ((aS[i] + aA[i]) * 0.5 * 0.8 + up[i] * k * 0.2 - up[i] * k) * tw);
    ae.sh = [[...aU, 0], [...aS, 0], [...aA, 0], [h[0], h[1], 0, 0]];   // (RU.sh: gAmbUp, gAmbSun, gAmbAway, sun's horizontal direction)
    ae.rb.unmap(); ae.busy = false;
    const Ln = Math.exp(sum / wt) / (state.sunPower / 3.2);
    const snapNow = ae.snap > 0; if (snapNow) ae.snap--;
    const depA = -Math.asin(ae.sunY || 0) * 57.3;
    ae.target = Math.min(150 - 110 * smooth(6, 14, depA), Math.max(0.3, Math.pow(ae.Lref * (1 - 0.3 * smooth(14, 2, -depA >= 0 ? -depA : 0)) / Math.max(Ln, 1e-4), 0.86)));
    if (snapNow) ae.gain = ae.target;
  }).catch(() => { ae.busy = false; });
}

// ------------------------------------------------------------------ the robot and the camera
const V3 = { add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], mul: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], len: (a) => Math.hypot(a[0], a[1], a[2]) };
V3.norm = (a) => V3.mul(a, 1 / (V3.len(a) || 1));
const pw = (a, c) => pier.world(a, c);
const START = (() => { const p = pw(15, 60); return { x: p[0], z: p[1] }; })();
const bot = { x: START.x, z: START.z, y: 0, vy: 0, vx: 0, vz: 0, yaw: 0, hover: 0.8, wl: null, sOld: null, gs: null, yeV: 0, mode: 'walk', wet: false, fly: false, flyY: 0, flyV: 0, dive: 0, yawRate: 0, bubT: 0, wakeT: 0, ax: 0, az: 0, lean: [0, 0], headYaw: 0, headYawV: 0, headLag: [0, 0, 0], arm: [0, 0], armV: [0, 0],
  blink: 0, blinkT: 2.5, idle: 0, look: 0, lookT: 3, led: 1, mood: 0, mouth: 0, hum: 0, shown: true };
const cam = { underK: 0, yaw: 0, pitch: -0.08, dist: 3.25, first: false, pos: [START.x, 3, START.z], fwd: [0, 0, -1], right: [1, 0, 0], up: [0, 1, 0], smooth: null, free: null, flyK: 0 };
{ const t = pw(130, 0); cam.yaw = Math.atan2(t[0] - START.x, -(t[1] - START.z)); bot.yaw = cam.yaw; }
const keys = {};
// keys walk with or without pointer lock (it can fail, e.g. in an embedded pane): only typing into the panel's own
// controls is left alone. Without the lock, drag on the canvas to look round.
const typing = (e) => { const t = e.target; return t && t !== document.body && t !== canvas && /^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName); };
on(window, 'keydown', (e) => {
  if (typing(e)) return;
  keys[e.code] = 1;
  if (e.code === 'KeyV') cam.first = !cam.first;
  if (e.code === 'KeyF' && !e.repeat) setFly(!bot.fly);
  if (['Space', 'KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyC', 'KeyF', 'ControlLeft'].includes(e.code)) e.preventDefault();
});
on(window, 'keyup', (e) => { keys[e.code] = 0; });
on(window, 'blur', () => { for (const k in keys) keys[k] = 0; });
let lockOK = true, drag = null;
on(canvas, 'click', async () => {
  if (document.pointerLockElement === canvas || !lockOK || (drag && drag.moved)) return;
  try { await canvas.requestPointerLock({ unadjustedMovement: true }); }
  catch (e) {
    try { await canvas.requestPointerLock(); }
    catch (e2) { lockOK = false; console.warn('pointer lock unavailable, drag to look: ' + e2.message); $('hint').textContent = 'Drag to look · WASD to walk'; }
  }
});
on(canvas, 'pointerdown', (e) => { document.activeElement?.blur?.(); if (document.pointerLockElement !== canvas && e.button === 0) { drag = { moved: false }; canvas.setPointerCapture?.(e.pointerId); } });
on(window, 'pointerup', () => { setTimeout(() => { drag = null; }, 0); });
on(document, 'pointerlockchange', () => {
  const locked = document.pointerLockElement === canvas;
  $('panel').hidden = locked; $('hint').hidden = locked;
  if (!locked) for (const k in keys) keys[k] = 0;
  cam.free = null;
});
on(window, 'mousemove', (e) => {
  if (document.pointerLockElement !== canvas) {
    if (!drag || !(e.buttons & 1)) return;
    if (Math.abs(e.movementX) + Math.abs(e.movementY) > 0) drag.moved = true;
  }
  cam.yaw += e.movementX * settings.sens;
  cam.pitch = Math.max(-1.3, Math.min(1.2, cam.pitch - e.movementY * settings.sens * (settings.invertY ? -1 : 1)));
});
on(canvas, 'wheel', (e) => { cam.dist = Math.max(1.5, Math.min(8, cam.dist * Math.exp(e.deltaY * 0.001))); e.preventDefault(); }, { passive: false });

const W_STATE = { lev: W.msl, msl: W.msl, t: 0, sw: [{ H: 0.7, w: 0.45 }, { H: 0.3, w: 0.78 }] };
const waterH = (X, Z) => (smp ? waterAt(smp, W_STATE, X, Z, groundH(X, Z)) : W_STATE.lev);
if (spray) spray.levFn = () => W_STATE.lev;
// (v125) the birds: numbers, places and times from datasets/creature_daily_movement.json; ?birds=0 leaves them out
const birds = Q.get('birds') === '0' ? null : await makeBirds({ device, RUbuf, surf, phTex, PH, MSL: W.msl, groundH, lev: () => W_STATE.lev, pier, city, spray, skyView: skyLUT.createView(), samp: linSamp, Q, ROOT, sunPosition, utcMsOf, state, bot }).catch((e) => { fail(e); return null; });
function deckUnder(X, Z, bottom) {   // the deck top if the robot is over the deck and above it
  const [a, c] = pier.local(X, Z), span = pier.deckSpan(a);
  if (!span || c < span[0] || c > span[1]) return null;
  const top = pier.deckTop(a);
  return { top, under: top - pier.struct - pier.capDepth, above: bottom > top - 0.35 };
}
const ROB_R = 0.3, BODY_H = 0.31, HEAD_UP = 0.45;
function surfaceAt(X, Z, bottom) {
  let s = groundH(X, Z);
  const d = deckUnder(X, Z, bottom); if (d && d.above) s = Math.max(s, d.top);
  return s;
}
function collidePiles(x, z, y) {
  for (const k of pier.caps) {
    if (y - BODY_H > k.top + 0.2 || y + HEAD_UP + 0.11 < k.foot - 30) continue;
    const dx = x - k.X, dz = z - k.Z, d = Math.hypot(dx, dz), m = k.r + ROB_R;
    if (d < m && d > 1e-6) { x = k.X + dx / d * m; z = k.Z + dz / d * m; }
  }
  return [x, z];
}
// where the robot may go: the swell map less 60 m (the sea is open now), inside the CoNED map
const inBounds = (x, z) => x > PH.X0 + 60 && z > PH.Z0 + 60 && x < PH.X0 + PH.nx * PH.cell - 60 && z < PH.Z0 + PH.nz * PH.cell - 60;
// movement modes (M1 "Movement modes", 3 Nov): walk (hover 0.8 m over land, no bob), swim (float on the swell, C dives,
// Space rises, drag, down to 0.8 m over the bed) and fly (F; up to 300 m above sea level). The height is a target per
// mode plus a damped spring on the error, so a change of mode, the deck step or leaving flight never snaps.
const HOVER = 0.8, FLOAT_UP = 0.06, FLY_TOP = 300;
const MV = {
  walk: { sp: 1.4, fast: 5.0, tau: 0.25, w: 2 * Math.PI / 0.9 },
  swim: { sp: 1.2, fast: 2.4, tau: 0.7, w: 2 * Math.PI / 1.8 },
  dive: { sp: 0.9, fast: 1.8, tau: 1.1, w: 2 * Math.PI / 2.2 },
  fly: { sp: 8.0, fast: 20.0, tau: 0.6, w: 2 * Math.PI / 0.7 },
};
const bubbles = [], wake = [];
function setFly(on) { if (on === bot.fly) return; bot.fly = on; if (on) { bot.flyY = bot.y + 1.0; bot.flyV = 2.0; } }
function stepRobot(dt, t) {
  const fwd = [Math.sin(cam.yaw), 0, -Math.cos(cam.yaw)], right = [Math.cos(cam.yaw), 0, Math.sin(cam.yaw)];
  let mx = 0, mz = 0;
  if (keys.KeyW) { mx += fwd[0]; mz += fwd[2]; } if (keys.KeyS) { mx -= fwd[0]; mz -= fwd[2]; }
  if (keys.KeyD) { mx += right[0]; mz += right[2]; } if (keys.KeyA) { mx -= right[0]; mz -= right[2]; }
  const ml = Math.hypot(mx, mz), shift = keys.ShiftLeft || keys.ShiftRight, up = keys.Space, down = keys.KeyC || keys.ControlLeft;
  // where it is: land, the sea (hysteresis on the still-water depth) or the air
  const bottom = bot.y - BODY_H, g = groundH(bot.x, bot.z), lev = W_STATE.lev;
  const dkNow = deckUnder(bot.x, bot.z, bottom);
  const onDeck = !!(dkNow && dkNow.above);
  const still = lev - g;
  if (!bot.fly) { if (bot.wet ? still < 0.75 : still > 1.05 && !onDeck) bot.wet = !bot.wet; if (onDeck) bot.wet = false; }
  const mode = bot.fly ? 'fly' : bot.wet ? (bot.dive > 0.35 ? 'dive' : 'swim') : 'walk';
  bot.mode = mode;
  const P = MV[mode];
  const sp = shift ? P.fast : P.sp;
  const tvx = ml ? mx / ml * sp : 0, tvz = ml ? mz / ml * sp : 0;
  const k = 1 - Math.exp(-dt / P.tau);
  const ovx = bot.vx, ovz = bot.vz;
  bot.vx += (tvx - bot.vx) * k; bot.vz += (tvz - bot.vz) * k;
  bot.ax = (bot.vx - ovx) / Math.max(dt, 1e-3); bot.az = (bot.vz - ovz) / Math.max(dt, 1e-3);
  let nx = bot.x + bot.vx * dt, nz = bot.z + bot.vz * dt;
  if (mode === 'walk') {
    // a wall: ground 0.6 m ahead rising steeper than 45 degrees above the robot's underside
    const wall = (x, z) => {
      const dx = x - bot.x, dz = z - bot.z, l = Math.hypot(dx, dz); if (l < 1e-6) return false;
      const ax = x + dx / l * 0.6, az = z + dz / l * 0.6, ahead = surfaceAt(ax, az, bottom);
      return ahead - surfaceAt(x, z, bottom) > 0.6 && ahead > bottom + 0.1;
    };
    if (wall(nx, nz)) { if (!wall(nx, bot.z)) nz = bot.z; else if (!wall(bot.x, nz)) nx = bot.x; else { nx = bot.x; nz = bot.z; } bot.vx *= 0.3; bot.vz *= 0.3; }
    // on the deck the rails are walls (centre ROB_R inside the edge; the step rail at the head)
    if (onDeck) {
      const [a0] = pier.local(bot.x, bot.z);
      let [a1, c1] = pier.local(nx, nz);
      const inN = (c) => c >= pier.narrow[0] + ROB_R && c <= pier.narrow[1] - ROB_R;
      if (a0 >= pier.headX && a1 < pier.headX && !inN(c1)) a1 = pier.headX + 0.01;
      a1 = Math.min(a1, pier.len - ROB_R);
      const sp2 = a1 < pier.headX ? pier.narrow : pier.head;
      c1 = Math.min(Math.max(c1, sp2[0] + ROB_R), sp2[1] - ROB_R);
      [nx, nz] = pier.world(a1, c1);
    }
  }
  // (v124) the buildings' walls: blocked where the wall distance is under the robot's radius and the roof is above its underside
  if (city) {
    const blk = (x, z) => { const c = city.at(x, z); return !!c && c.bsd < 0.35 && c.roof > bot.y - BODY_H + 0.3; };
    if (blk(nx, nz)) { if (!blk(nx, bot.z)) nz = bot.z; else if (!blk(bot.x, nz)) nx = bot.x; else { nx = bot.x; nz = bot.z; } bot.vx *= 0.3; bot.vz *= 0.3; }
  }
  [nx, nz] = collidePiles(nx, nz, bot.y);
  if (!inBounds(nx, nz)) { nx = bot.x; nz = bot.z; bot.vx = bot.vz = 0; }
  bot.x = nx; bot.z = nz;
  // the height target of this mode
  const g2 = groundH(bot.x, bot.z), s2 = surfaceAt(bot.x, bot.z, bot.y - BODY_H), wtr = waterH(bot.x, bot.z);
  bot.gs = bot.gs === null ? s2 : bot.gs + (s2 - bot.gs) * (1 - Math.exp(-dt / 0.05));
  if (Math.abs(s2 - bot.gs) > 0.5) bot.gs = s2;   // (a step onto or off the deck: the spring below takes it, not this filter)
  bot.wl = bot.wl === null ? wtr : bot.wl + (wtr - bot.wl) * (1 - Math.exp(-dt / 0.35));   // a heavy body: the swell low-passed
  const floorY = g2 + HOVER + BODY_H;
  let target;
  if (bot.fly) {
    const vt = (up ? 1 : 0) - (down ? 1 : 0);
    bot.flyV += (vt * (shift ? 12 : 5) - bot.flyV) * (1 - Math.exp(-dt / 0.4));
    bot.flyY += bot.flyV * dt;
    const lo = Math.max(s2, wtr) + HOVER + BODY_H, hi = W.msl + FLY_TOP;
    if (bot.flyY < lo) { bot.flyY = lo; bot.flyV = Math.max(bot.flyV, 0); }
    if (bot.flyY > hi) { bot.flyY = hi; bot.flyV = Math.min(bot.flyV, 0); }
    target = bot.flyY;
  } else if (bot.wet) {
    const maxDive = Math.max(0, lev - g2 - HOVER - BODY_H + FLOAT_UP);   // (at the bottom of the dive: HOVER over the bed)
    const rate = shift ? 1.6 : 0.8;
    if (down) bot.dive += rate * dt;
    if (up) bot.dive -= rate * dt;
    bot.dive = Math.min(Math.max(bot.dive, 0), maxDive);
    const bobW = Math.exp(-bot.dive / 0.6);   // the swell moves it only near the surface
    const ride = lev + (bot.wl - lev) * bobW;
    target = Math.max(ride + FLOAT_UP - bot.dive, floorY);
  } else {
    bot.dive = 0;
    target = bot.gs + HOVER + BODY_H;
  }
  const dk = deckUnder(bot.x, bot.z, bot.y - BODY_H);
  if (dk && !dk.above) target = Math.min(target, dk.under - (HEAD_UP + 0.12));
  if (bot.y === 0) { bot.y = target; bot.yeV = 0; }
  // the spring on the error: y = target + e. The robot rides a smoothly moving target exactly (no lag on a slope);
  // a jump of the target (the deck step, a change of mode, leaving flight) goes into e, which the spring takes out
  const jump = bot.tPrev === undefined || bot.modePrev !== (bot.fly ? 'fly' : bot.wet ? 'wet' : 'walk') || Math.abs(target - bot.tPrev) > 0.25;
  let e = bot.y - (jump ? target : bot.tPrev);
  bot.tPrev = target; bot.modePrev = bot.fly ? 'fly' : bot.wet ? 'wet' : 'walk';
  const w0 = P.w;
  bot.yeV += (-w0 * w0 * e - 2 * w0 * bot.yeV) * dt;
  bot.yeV = Math.max(-12, Math.min(12, bot.yeV));
  e += bot.yeV * dt;
  if (Math.abs(e) < 1e-5 && Math.abs(bot.yeV) < 1e-4) { e = 0; bot.yeV = 0; }
  bot.y = target + e;
  if (bot.y - BODY_H < g2 + 0.05) { bot.y = g2 + 0.05 + BODY_H; bot.yeV = Math.max(bot.yeV, 0); }
  // face the way it moves, 180 deg/s at most (fly: 120 deg/s); the yaw rate banks it in flight
  const hs = Math.hypot(bot.vx, bot.vz), oy = bot.yaw;
  const turn = bot.fly ? Math.PI * 0.67 : Math.PI;
  if (hs > 0.15) { let dy = Math.atan2(bot.vx, -bot.vz) - bot.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); bot.yaw += Math.max(-turn * dt, Math.min(turn * dt, dy)); }
  const yr = (bot.yaw - oy) / Math.max(dt, 1e-3);
  bot.yawRate += (yr - bot.yawRate) * (1 - Math.exp(-dt / 0.2));
  // lean toward the acceleration (walk and swim, up to 14 deg); in flight pitch with speed and bank into turns (to 35 deg)
  const fy = [Math.sin(bot.yaw), -Math.cos(bot.yaw)];
  const aF = bot.ax * fy[0] + bot.az * fy[1], aS = bot.ax * fy[1] * -1 + bot.az * fy[0];
  let lt;
  if (bot.fly) lt = [Math.min(0.35, hs * 0.018 + aF * 0.02), Math.max(-0.6, Math.min(0.6, bot.yawRate * hs * 0.045))];
  else {
    const g8 = mode === 'walk' ? 0.08 : 0.04;
    lt = [Math.max(-0.24, Math.min(0.24, aF * g8 + hs * 0.03)), Math.max(-0.24, Math.min(0.24, aS * g8))];
  }
  const lk = 1 - Math.exp(-dt / (bot.fly ? 0.35 : 0.18));
  bot.lean[0] += (lt[0] - bot.lean[0]) * lk; bot.lean[1] += (lt[1] - bot.lean[1]) * lk;
  // arms: damped pendulums pushed by the acceleration, flush at rest (more damped in water)
  const ad = mode === 'walk' || mode === 'fly' ? 7 : 14;
  for (let i = 0; i < 2; i++) { bot.armV[i] += (-40 * bot.arm[i] - ad * bot.armV[i] - aF * 0.9) * dt; bot.arm[i] += bot.armV[i] * dt; bot.arm[i] = Math.max(-0.6, Math.min(0.6, bot.arm[i])); }
  // idle: look round, blink
  bot.idle = ml ? 0 : bot.idle + dt;
  bot.lookT -= dt; if (bot.lookT <= 0) { bot.lookT = 2 + Math.random() * 4; bot.look = bot.idle > 3 ? (Math.random() - 0.5) * 1.2 : 0; }
  if (!ml && bot.idle < 3) bot.look = 0;
  bot.headYawV += (60 * (bot.look - bot.headYaw) - 11 * bot.headYawV) * dt; bot.headYaw += bot.headYawV * dt;
  bot.blinkT -= dt; if (bot.blinkT <= 0) { bot.blink = 0.13; bot.blinkT = 2 + Math.random() * 6; if (Math.random() < 0.12) bot.blinkT = 0.25; }
  bot.blink = Math.max(0, bot.blink - dt);
  if (bot.idle > 4 && bot.hum <= 0 && Math.random() < dt / 5) bot.hum = 1.2;
  if (ml && bot.mouthWasIdle) bot.hum = Math.max(bot.hum, 0.35);
  bot.mouthWasIdle = !ml;
  bot.hum = Math.max(0, bot.hum - dt);
  const mt = bot.hum > 0 ? 0.7 * Math.pow(Math.sin(Math.PI * Math.min(bot.hum / 0.6, 1) * 2), 2) : 0;
  bot.mouth += (mt - bot.mouth) * (1 - Math.exp(-dt / 0.06));
  stepBubbles(dt, hs, wtr);
}
// bubbles: shed behind the body while it moves under water, rising and wobbling, gone at the surface [own model]
function stepBubbles(dt, hs, wtr) {
  const under = bot.y + 0.1 < wtr;
  bot.bubT -= dt;
  if (under && (hs > 0.2 || Math.abs(bot.yeV) > 0.2) && bot.bubT <= 0) {
    bot.bubT = 0.09 / Math.min(1.5, Math.max(0.5, hs));
    const f = [Math.sin(bot.yaw), -Math.cos(bot.yaw)];
    bubbles.push({ p: [bot.x - f[0] * 0.24 + (Math.random() - 0.5) * 0.12, bot.y - 0.1 + Math.random() * 0.25, bot.z - f[1] * 0.24 + (Math.random() - 0.5) * 0.12], r: 0.006 + Math.random() * 0.014, age: 0, ph: Math.random() * 6.28 });
    if (bubbles.length > 24) bubbles.shift();
  }
  for (let i = bubbles.length - 1; i >= 0; i--) {
    const b = bubbles[i]; b.age += dt;
    const rise = 0.18 + 12 * b.r;   // (larger bubbles rise faster, about 0.25-0.4 m/s)
    b.p[1] += rise * dt; b.p[0] += Math.sin(b.age * 9 + b.ph) * 0.05 * dt; b.p[2] += Math.cos(b.age * 7 + b.ph) * 0.05 * dt;
    b.r *= 1 + 0.01 * dt;
    if (b.p[1] > waterH(b.p[0], b.p[2]) - b.r || b.age > 12) bubbles.splice(i, 1);
  }
  // the wake: points dropped along the path while it moves at the surface; each spreads as a ring and fades
  for (const w of wake) w.age += dt;
  while (wake.length && wake[0].age > 5) wake.shift();
  bot.wakeT -= dt;
  const atSurf = bot.wet && !bot.fly && bot.dive < 0.35;
  if (atSurf && hs > 0.2 && bot.wakeT <= 0) { bot.wakeT = 0.3; wake.push({ x: bot.x, z: bot.z, age: 0, s: Math.min(1, hs / 1.2) }); if (wake.length > 8) wake.shift(); }
}
function robotPose(t, dt = 0) {
  // no bob of its own (user, 3 Nov): on land it holds its hover height; in the sea the swell moves it (stepRobot)
  const P = [bot.x, bot.y, bot.z];
  const cy = Math.cos(bot.yaw), sy = Math.sin(bot.yaw);
  let f = [sy, 0, -cy], r = [cy, 0, sy], u = [0, 1, 0];
  // pitch forward by lean[0] about r, roll by lean[1] about f
  const rot = (v, ax, a) => { const c = Math.cos(a), s = Math.sin(a), d = V3.dot(ax, v), cr = V3.cross(ax, v); return V3.add(V3.add(V3.mul(v, c), V3.mul(cr, s)), V3.mul(ax, d * (1 - c))); };
  u = rot(u, r, -bot.lean[0]); f = rot(f, r, -bot.lean[0]);
  u = rot(u, f, bot.lean[1]); r = rot(r, f, bot.lean[1]);
  // body axes: X right, Y up, Z forward (the face looks along +Z)
  const head = V3.add(P, V3.mul(u, HEAD_UP));
  // the head lags the body a little, then settles. (v107 check: the lag was a fixed 60 Hz step applied twice a frame
  // in world space, so at 20 m/s in flight the head trailed the body by about 0.9 m. Now it steps once a frame by dt,
  // from draw(), and is held within 6 cm of its seat.)
  if (!bot.headLagP) bot.headLagP = head;
  if (dt > 0) bot.headLagP = V3.add(bot.headLagP, V3.mul(V3.sub(head, bot.headLagP), 1 - Math.exp(-dt / 0.12)));
  { const off = V3.sub(bot.headLagP, head), l = V3.len(off); if (l > 0.06) bot.headLagP = V3.add(head, V3.mul(off, 0.06 / l)); }
  const hy = bot.yaw + bot.headYaw, hf = [Math.sin(hy), 0, -Math.cos(hy)], hr = [Math.cos(hy), 0, Math.sin(hy)];
  const hu = V3.norm(V3.add([0, 1, 0], V3.mul(V3.sub(u, [0, 1, 0]), 0.6)));
  const hf2 = V3.norm(V3.sub(hf, V3.mul(hu, V3.dot(hf, hu)))), hr2 = V3.cross(hu, hf2);
  return { P, X: r, Y: u, Z: f, H: bot.headLagP, HX: V3.mul(hr2, -1), HY: hu, HZ: hf2 };
}
// sphere cast from the pivot toward the wanted camera position: stop short of terrain, the pier and the water
function clearAt(p) { return p[1] - groundH(p[0], p[2]) > 0.2 && pierDist(pier, p[0], p[1], p[2]) > 0.2; }   // (not the water: the camera follows the robot through the surface)
function castCam(from, to) {
  const d = V3.sub(to, from), L = V3.len(d); if (L < 1e-4) return to;
  const n = Math.ceil(L / 0.1); let last = from;
  for (let i = 1; i <= n; i++) { const p = V3.add(from, V3.mul(d, i / n)); if (!clearAt(p)) return last; last = p; }
  return to;
}
function updateCamera(pose, dt) {
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch), cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
  let f = [sy * cp, sp, -cy * cp], r = [cy, 0, sy];
  let pos;
  if (cam.free) { pos = cam.free.eye; f = V3.norm(V3.sub(cam.free.at, cam.free.eye)); r = V3.norm(V3.cross(f, [0, 1, 0])); }
  else if (cam.first) { pos = V3.add(pose.H, V3.mul(pose.HZ, 0.16)); }
  else {
    const pivot = V3.add(pose.H, [0, 0.05, 0]);
    cam.flyK += ((bot.fly ? 1 : 0) - cam.flyK) * (1 - Math.exp(-dt / 0.8));   // (further back in flight)
    const want = V3.add(V3.add(pivot, V3.mul(f, -cam.dist * (1 + 1.2 * cam.flyK))), V3.mul(r, 0.4));
    const hit = castCam(V3.add(pivot, V3.mul(r, 0.4 * 0.2)), want);
    cam.smooth = cam.smooth ? V3.add(cam.smooth, V3.mul(V3.sub(hit, cam.smooth), 1 - Math.exp(-dt / 0.1))) : hit;
    // never let the lag pull the camera into the ground
    const g = groundH(cam.smooth[0], cam.smooth[2]) + 0.2;
    if (cam.smooth[1] < g) cam.smooth[1] = g;
    pos = cam.smooth;
  }
  const u = V3.cross(r, f);
  cam.pos = pos; cam.fwd = f; cam.right = r; cam.up = u;
}

// ------------------------------------------------------------------ test views (?shot=ID)
const B = pier.B;
const at = (a, c, up) => { const p = pw(a, c); return [p[0], groundH(p[0], p[1]) + up, p[1]]; };
const yawTo = (from, to) => Math.atan2(to[0] - from[0], -(to[1] - from[1]));
const SHOTS = {
  'WK-01': { desc: 'pier from the beach', bot: pw(15, 60), look: pw(130, 0), pitch: 0.03, dist: 3.3 },
  'WK-02': { desc: 'under the pier', bot: pw(28, 0.6), look: pw(200, 0), pitch: 0.02, dist: 3.2 },
  // (WK-03, 06, 07 new for v108: the swash on wet sand, dry sand at arm's length, the tide band on a pile)
  'WK-03': { desc: 'swash and wet sand', bot: pw(19, 46), look: pw(52, 95), pitch: -0.2, dist: 3.0 },
  'WK-06': { desc: 'dry sand close up', bot: pw(9.2, 71.4), free: () => { const e = pw(7.4, 70), a = pw(9.6, 70); return { eye: [e[0], groundH(e[0], e[1]) + 1.15, e[1]], at: [a[0], groundH(a[0], a[1]), a[1]] }; }, botYaw: yawTo(pw(9.2, 71.4), pw(4, 66)) },
  'WK-07': { desc: 'tide band on a pile', bot: pw(27.5, 4.6), free: () => { const e = pw(25.6, 5.4), a = pw(31.1, 2.0); return { eye: [e[0], groundH(e[0], e[1]) + 1.35, e[1]], at: [a[0], 1.6, a[1]] }; }, botYaw: yawTo(pw(27.5, 4.6), pw(31.1, 2.0)) },
  'WK-04': { desc: 'shore from the deck', bot: pw(160, 0.5), look: pw(30, 280), pitch: -0.16, dist: 3.3, deck: true },
  'WK-05': { desc: 'the surf', bot: pw(44, 70), look: pw(400, 40), pitch: -0.04, dist: 3.0 },
  'WK-08': { desc: 'the cliffs', bot: [5757, 2968], look: [5800, 2830], pitch: 0.2, dist: 3.4 },
  'WK-09': { desc: 'robot near the cliffs', bot: [5763, 2925], free: () => { const e = [5758.6, 2926.2], g = Math.max(groundH(e[0], e[1]), waterH(e[0], e[1])); return { eye: [e[0], g + 1.5, e[1]], at: [5765, groundH(5763, 2925) + 2.6, 2924.5] }; }, botYaw: yawTo([5763, 2925], [5758.6, 2926.2]) },
  // (v124) the city: the user's Street View (Apr 2024, from the beach south of the pier, heading 27.7 deg, 6 deg up), a 43 m
  // aerial over the Shores, the corridor south to Kellogg Park, the Cove from above Ellen Browning Scripps Park
  'CITY-01': { desc: 'street view match, beach south of the pier looking NNE', bot: [5578, 3611], free: () => { const e = [5575.15, 3607.06], h = 27.71 * Math.PI / 180, g = groundH(e[0], e[1]) + 2.2; return { eye: [e[0], g, e[1]], at: [e[0] + Math.sin(h) * 200, g + 200 * Math.tan(6 * Math.PI / 180), e[1] - Math.cos(h) * 200] }; }, botYaw: 0 },
  'CITY-02': { desc: '43 m aerial over the Shores and Kellogg Park', bot: [5330, 4290], free: () => ({ eye: [5300, 43, 4280], at: [5520, 5, 4330] }), botYaw: 0 },
  'CITY-03': { desc: 'the corridor south from the pier to Kellogg Park', bot: [5470, 3810], free: () => ({ eye: [5480, 20, 3800], at: [5330, 3, 4450] }), botYaw: 0 },
  'CITY-04': { desc: 'the Cove and Ellen Browning Scripps Park from above', bot: [4040, 4910], free: () => ({ eye: [4050, 30, 4900], at: [3800, 5, 5150] }), botYaw: 0 },
  'CITY-05': { desc: 'street level in the Shores, Kellogg Park lawn toward the houses', bot: [5450, 4290], free: () => { const e = [5440, 4295], g = groundH(e[0], e[1]) + 1.7; return { eye: [e[0], g, e[1]], at: [5560, g + 4, 4270] }; }, botYaw: 0 },
  'DV-01': { desc: 'at the surface beside the pier', bot: pw(200, 12), look: pw(320, 3), pitch: -0.12, dist: 3.3, mode: 'swim' },
  'DV-02': { desc: 'under water, the piles', bot: pw(296, 9), look: pw(306, 0), pitch: 0.04, dist: 3.0, mode: 'swim', dive: 3.0 },
  'DV-03': { desc: 'under water, looking up at the surface', bot: pw(318, 18), look: pw(420, 12), pitch: 0.72, dist: 3.0, mode: 'swim', dive: 4.0 },
  'FL-01': { desc: 'flying at 80 m over the pier', bot: pw(120, 0), look: pw(330, 0), pitch: -0.32, dist: 3.3, mode: 'fly', alt: 80 },
  'FL-02': { desc: 'at 250 m looking down the coast', bot: pw(160, -60), look: pw(-150, 1500), pitch: -0.2, dist: 3.3, mode: 'fly', alt: 250 },
  'FL-03': { desc: '(v129) at 1400 m over the marine layer, looking down the coast', bot: pw(160, -60), look: pw(-150, 3000), pitch: -0.3, dist: 3.3, mode: 'fly', alt: 1400 },
  'AV-01': { desc: 'robot close-up on white', clean: 1 },
  'AV-02': { desc: 'robot close-up on black', clean: 2 },
};
// (v109) barrels: a 1.9 m swell at a 0.3 m tide by the pier, the surf window pinned there (south side, a 177-207 m);
// post() frames the barrel the fixed warm-up made (sim from the swell at t = 8 s, run to t = 20 s), so both are repeatable
const brSave = {}, brInfo = { last: null };
function brPre() { brSave.H = [swells[0].H, swells[1].H]; brSave.tide = [state.tide, state.tideAuto]; swells[0].H = +(Q.get('brH') ?? 1.9); swells[1].H = 0.15; state.tide = +(Q.get('brTide') ?? 0.3); state.tideAuto = false; surf.pin = pw(+(Q.get('brA') ?? 186), +(Q.get('brC') ?? -100)); }   // (v123: c -100 m, where the lidar bed under the break is steepest within 400 m of the pier (slope 0.115 over 2.4 m, the median is 0.036): the parametric section barrels where the bed makes it, and at the old spot (c 20 m, xi 0.33-0.61) it only spills)
function brDone() { [swells[0].H, swells[1].H] = brSave.H; [state.tide, state.tideAuto] = brSave.tide; surf.pin = null; }
// (v118) the barrel is the baked breaker profile swept along the crest: the shots read the crest state back and frame
// the part of it at the wanted phase; the cavity (the baker's air pocket per frame) places the eye inside the tube
async function brFind() {
  const L = await surf.readBrk(); brInfo.list = L.length;
  if (!L.length) { brInfo.last = null; return null; }
  const by = new Map(); for (const r of L) { const o = by.get(r.i); if (!o || r.w > o.w) by.set(r.i, r); }
  for (const r of by.values()) { r.g = surf.secOf(r); r.cav = r.g.cav > 0.4 && r.g.tau > 0.5 && r.g.post < 0.4 ? [r.g.cu, r.g.cv, r.g.a, r.g.bu] : null; }   // (v123: the parametric section's cavity)
  return { L, by };
}
async function brAdvance(sec) {   // run the sim on in fixed 60 Hz frames (the series and the search for a phase)
  state.freeze = false; window.__fixDt = 1 / 60;
  const n = Math.max(1, Math.round(sec * 60));
  for (let k = 0; k < n; k++) { draw(); if (k % 10 === 9) await device.queue.onSubmittedWorkDone(); }
  delete window.__fixDt; state.freeze = true; await device.queue.onSubmittedWorkDone();
}
// the column best matching pick(r) (higher is better), searching up to maxSec of sim ahead in 0.1 s steps
async function brPick(pick, maxSec = 4, min = 0) {
  for (let t = 0; t <= maxSec; t += 0.1) {
    const f = await brFind();
    if (f) { let best = null, bs = 0; for (const r of f.by.values()) { const v = pick(r, f.by); if (v > bs) { bs = v; best = r; } } if (best && bs > min) { brInfo.last = { ...best, xz: best.xz, waited: +t.toFixed(1) }; return { best, by: f.by }; } }
    await brAdvance(0.1);
  }
  return null;
}
const brSide = (r, by) => { const a = by.get(r.i + 20), b = by.get(r.i - 20); return a && b ? (a.tau < b.tau ? 1 : -1) : a ? 1 : -1; };   // +1: the unbroken shoulder lies toward +i
const brAt = (r, x, y) => { const p = surf.fromLocal((r.i + 0.5) * surf.DX, r.zc + (x - r.xcr) * r.Hs); return [p[0], r.yt + y * r.Hs, p[1]]; };   // a baked-frame point in the world
SHOTS['BR-01'] = { desc: 'inside a barrel looking out', bot: pw(150, 22), mode: 'swim', free: () => ({ eye: [START.x, 3, START.z], at: [START.x + 1, 3, START.z] }), pre: brPre, done: brDone,
  post: async () => {
    // the column with the widest cavity (from the lip's throw to just after touchdown), the eye in it, looking along the
    // tube toward the shoulder, where it is still open
    const f = await brPick((r) => (r.cav && r.w > 0.8 && r.tau < r.g.td * 0.97 ? r.cav[2] * r.Hs * (r.g.tau > 0.75 ? 1 : 0.02) : 0), 10, 0.04); if (!f) return;   // (late in the throw: the lip overhead)
    const r = f.best, sg = brSide(r, f.by), c = r.cav;
    const r2 = f.by.get(r.i + sg * Math.round(4 / surf.DX)) || r;
    const e = surf.secAt(r, r.g, c[0] - 0.15 * c[2], c[1] - 0.25 * c[3]), at = surf.secAt(r2, r2.g || r.g, c[0], c[1] - 0.15 * c[3]);
    cam.free = { eye: e, at, dry: true }; brInfo.eye = cam.free; brInfo.mode = { sg, tau: r.tau, Hs: r.Hs, be: r.g.be, cav: r.g.cav };
  } };
// (5 Nov, PB-0204) the pier head from the north, as in the user's screenshot (trees and sheds in the sea), and from the deck
SHOTS['PH-01'] = { desc: 'pier head from the north, 14 m up', bot: [5440, 3170], mode: 'fly', alt: 14, free: () => ({ eye: [5445, 14, 3165], at: [5415, 6, 3232] }) };
SHOTS['PH-02'] = { desc: 'on the deck near the head, looking out along the pier', bot: [5420, 3236], deck: 1, free: () => ({ eye: [5470, 12.2, 3253], at: [5395, 11, 3227] }) };
// (5 Nov, pier head build) PH-03: on the sand 120 m off the pier's north side, eye 1.7 m up, looking at the head. The a is
// the last sand point (ground 1.2 m above the still level) walking seaward along c = -120
const ph3A = () => { let a = 0; for (let s = 0; s < 260; s += 2) { const p = pw(s, -120); if (groundH(p[0], p[1]) > W.msl + 1.2) a = s; else if (s > a + 10) break; } return a; };
SHOTS['PH-03'] = { desc: 'from the sand 120 m north of the pier, eye 1.7 m, at the head', get bot() { return pw(ph3A() - 3, -122); }, free: () => { const e = pw(ph3A(), -120), h = pw(312, 3); return { eye: [e[0], groundH(e[0], e[1]) + 1.7, e[1]], at: [h[0], 13, h[1]] }; }, botYaw: 0 };
SHOTS['BR-02'] = { desc: 'a barrel seen from the beach side', bot: pw(150, 22), mode: 'swim', free: () => ({ eye: [START.x, 3, START.z], at: [START.x + 1, 3, START.z] }), pre: brPre, done: brDone,
  post: async () => {
    // the tube just before touchdown, from shoreward and off to the broken side, so the peel runs away from the eye
    // toward the shoulder
    const f = await brPick((r) => (r.w > 0.8 && r.g.tau > 0.7 && r.g.post < 0.3 ? (r.g.be > 0.3 ? 3 : 0) + r.Hs + 2 * r.g.be - Math.abs(r.g.tau - 0.95) : 0), 10, 3.5) || await brPick((r) => (r.w > 0.8 && r.g.tau > 0.7 && r.g.post < 0.3 ? 1 + r.Hs + r.g.be : 0), 4); if (!f) return;
    const r = f.best, sg = brSide(r, f.by), lx = (r.i + 0.5) * surf.DX;
    const e = surf.fromLocal(lx - sg * 9, r.zc + 11), a = surf.fromLocal(lx + sg * 3, r.zc + 0.2 * r.Hs);
    cam.free = { eye: [e[0], Math.max(groundH(e[0], e[1]), W_STATE.lev) + 2.0, e[1]], at: [a[0], r.yt + 0.45 * r.Hs, a[1]] }; brInfo.eye = cam.free; brInfo.mode = { sg, tau: r.tau, Hs: r.Hs, be: r.g.be };
  } };
SHOTS['BR-03'] = { desc: 'a breaker in six steps from one camera', bot: pw(150, 22), mode: 'swim', free: () => ({ eye: [START.x, 3, START.z], at: [START.x + 1, 3, START.z] }), pre: brPre, done: brDone, series: 6, step: 0.4,
  post: async () => {
    // a column with a steep unbroken face now; the camera stays put while it pitches, closes, lands and becomes a bore
    const f = await brPick((r) => (r.w > 0.8 && r.tau > -1.6 && r.tau < -0.4 ? 2 - Math.abs(r.tau + 1) : 0)); if (!f) return;
    const r = f.best, sg = brSide(r, f.by), lx = (r.i + 0.5) * surf.DX;
    const e = surf.fromLocal(lx - sg * 9, r.zc + 19), a = surf.fromLocal(lx, r.zc + 4);
    cam.free = { eye: [e[0], Math.max(groundH(e[0], e[1]), W_STATE.lev) + 1.4, e[1]], at: [a[0], r.yt + 0.4 * r.Hs, a[1]] }; brInfo.eye = cam.free; brInfo.mode = { sg, tau: r.tau, Hs: r.Hs, i: r.i, be: r.g.be };
  } };
// (v123) foam flowing in the swash: a camera at standing height on the beach just above the still waterline, looking
// down the slope into the swash; six frames 0.5 s apart with the sim run on between them (the foam moves with the water)
const shoreA = (c) => { for (let a = 10; a < 200; a += 0.25) { const p = pw(a, c); if (groundH(p[0], p[1]) < W_STATE.lev) return a; } return 60; };
SHOTS['FM-01'] = { desc: 'foam flowing in the swash', bot: pw(40, 64), mode: 'walk', series: 6, step: 0.5,
  free: () => { const a0 = shoreA(60), e = pw(a0 - 7, 58), t = pw(a0 + 3, 61); return { eye: [e[0], groundH(e[0], e[1]) + 1.6, e[1]], at: [t[0], W_STATE.lev + 0.1, t[1]] }; },
  botYaw: 0 };
// (clouds, 5 Nov) cloud views: the beach south of the pier, eye 1.7 m, looking WSW (az 247.5) over the sea at +12 and +70 deg
const clCam = (deg) => { const e = pw(10, 40), g = groundH(e[0], e[1]) + 1.7, az = 247.5 * Math.PI / 180, p = deg * Math.PI / 180, d = 200; return { eye: [e[0], g, e[1]], at: [e[0] + Math.sin(az) * Math.cos(p) * d, g + Math.sin(p) * d, e[1] - Math.cos(az) * Math.cos(p) * d] }; };
SHOTS['CL-01'] = { desc: '(clouds, 5 Nov) beach at the pier, WSW over the sea, +12 deg', bot: pw(2, 46), free: () => clCam(12), botYaw: 0 };
SHOTS['CL-02'] = { desc: '(clouds, 5 Nov) same place, WSW, looking up at +70 deg', bot: pw(2, 46), free: () => clCam(70), botYaw: 0 };
// (water, 5 Nov) sea views for the water diagnosis: seaward is the pier's +a axis; deg is the pitch (negative: down)
const seaDir = () => { const a = pw(0, 0), b = pw(1, 0); const l = Math.hypot(b[0] - a[0], b[1] - a[1]); return [(b[0] - a[0]) / l, (b[1] - a[1]) / l]; };
const seaCam = (e, y, deg, d = 200) => { const s = seaDir(), p = deg * Math.PI / 180; return { eye: [e[0], y, e[1]], at: [e[0] + s[0] * Math.cos(p) * d, y + Math.sin(p) * d, e[1] + s[1] * Math.cos(p) * d] }; };
const seaShallow = (c, dz) => { for (let a = 10; a < 260; a += 0.25) { const p = pw(a, c); if (groundH(p[0], p[1]) < W_STATE.lev - dz) return a; } return 60; };
SHOTS['SEA-01'] = { desc: '(water, 5 Nov) on the sand by the pier, 5 m above the still waterline, eye 1.7 m, out to sea, -5 deg', get bot() { return pw(seaShallow(28, -0.3) - 8, 26); }, free: () => { const e = pw(seaShallow(28, -0.3) - 5, 28); return seaCam(e, groundH(e[0], e[1]) + 1.7, -5); }, botYaw: 0 };
SHOTS['SEA-02'] = { desc: '(water, 5 Nov) flying 60 m over the sea, looking down 45 deg', bot: pw(380, 120), mode: 'fly', alt: 60, free: () => seaCam(pw(400, 120), W.msl + 60, -45, 80) };
SHOTS['SEA-03'] = { desc: '(water, 5 Nov) flying 250 m up, toward the horizon', bot: pw(300, 150), mode: 'fly', alt: 250, free: () => seaCam(pw(320, 150), W.msl + 250, -4, 3000) };
SHOTS['SEA-04'] = { desc: '(water, 5 Nov) the robot in shallow water (0.35 m), looking down at its feet', get bot() { return pw(seaShallow(34, 0.35), 34); }, mode: 'walk',
  free: () => { const a = seaShallow(34, 0.35), f = pw(a, 34), e = pw(a - 2.4, 35.2); return { eye: [e[0], W_STATE.lev + 2.1, e[1]], at: [f[0], W_STATE.lev, f[1]] }; }, botYaw: 0 };
// (rain, 5 Nov) rain on the ground. RN-01: eye 1.6 m on the wet sand 24 m above the live waterline (0.6 m above the still level, past most swash), 5.6 m off the pier's
// north edge (c = -3.43), looking 30 deg down at the sand toward the piles (at a 58 deg vertical fov the view's top is 1 deg
// below level, so the deck 8 m overhead cannot be in frame at this pitch; the piles and the deck's shadow are).
// RN-02: on the deck at a = 150 m, eye 1.6 m, looking seaward along it 8 deg down
const rnCam = () => { const a0 = shoreA(-9) - 24, e = pw(a0, -9), t = pw(a0 + 1.5, -3.4); const g = groundH(e[0], e[1]) + 1.6, dx = t[0] - e[0], dz = t[1] - e[1], l = Math.hypot(dx, dz), d = 1.6 / Math.tan(30 * Math.PI / 180); return { eye: [e[0], g, e[1]], at: [e[0] + dx / l * d, g - 1.6, e[1] + dz / l * d] }; };
SHOTS['RN-01'] = { desc: '(rain, 5 Nov) wet sand by the pier, eye 1.6 m, 30 deg down toward the piles', get bot() { return pw(shoreA(-9) - 28, -11); }, mode: 'walk', free: rnCam, botYaw: 0 };
SHOTS['RN-02'] = { desc: '(rain, 5 Nov) on the deck at a 150 m, eye 1.6 m, seaward along it, 8 deg down', bot: pw(146, 1.5), deck: 1, free: () => { const e = pw(150, 0), t = pw(250, 0), y = pier.deckTop(150) + 1.6; return { eye: [e[0], y, e[1]], at: [t[0], y - 100 * Math.tan(8 * Math.PI / 180), t[1]] }; }, botYaw: 0 };
let clean = 0;
function placeShot(id) {
  const s = SHOTS[id]; if (!s) return false;
  clean = s.clean || 0; cam.free = null; cam.first = false;
  if (s.clean) {
    bot.x = START.x; bot.z = START.z; bot.y = 40; bot.vy = 0; bot.yaw = 0.35; bot.mouth = s.clean === 2 ? 0.7 : 0; bot.hum = 0; bot.lean = [0, 0]; bot.arm = [0, 0]; bot.headYaw = 0; bot.look = 0; bot.blink = 0; bot.headLagP = null;
    const P = [bot.x, bot.y, bot.z];
    cam.free = { eye: [P[0] + 0.75, P[1] + 0.32, P[2] - 1.35], at: [P[0], P[1] + 0.2, P[2]] };
    return true;
  }
  bot.x = s.bot[0]; bot.z = s.bot[1]; bot.vx = bot.vz = 0; bot.hover = 0.8; bot.wl = null; bot.sOld = null; bot.headLagP = null; bot.lean = [0, 0]; bot.arm = [0, 0]; bot.look = 0; bot.headYaw = 0; bot.mouth = 0; bot.hum = 0;
  const g = s.deck ? pier.deckTop(pier.local(bot.x, bot.z)[0]) : groundH(bot.x, bot.z);
  bot.y = g + 0.8 + BODY_H; bot.vy = 0; bot.yeV = 0; bot.sOld = g; bot.gs = null; bot.tPrev = undefined;
  bot.fly = s.mode === 'fly'; bot.wet = s.mode === 'swim'; bot.dive = s.dive || 0; bot.flyY = W.msl + (s.alt || 0); bot.flyV = 0;
  if (bot.fly) bot.y = bot.flyY;
  bubbles.length = 0; wake.length = 0; cam.flyK = bot.fly ? 1 : 0;
  // settle the height spring before the picture (10 s at 60 Hz, keys up)
  { const kk = { ...keys }; for (const k in keys) keys[k] = 0; for (let i = 0; i < 600; i++) { bot.vx = bot.vz = 0; stepRobot(1 / 60, 0); } Object.assign(keys, kk); }
  if (s.free) { cam.free = s.free(); bot.yaw = s.botYaw ?? 0; return true; }
  cam.yaw = yawTo(s.bot, s.look); cam.pitch = s.pitch; cam.dist = s.dist; cam.smooth = null; bot.yaw = cam.yaw;
  return true;
}

// ------------------------------------------------------------------ frame
let last = performance.now(), frame = 0, tileReady = false;
let rafT = null, simLast = null, vsyncS = 1 / 60;   // (5 Nov) frame pacing
const hooks = { birds: null, before: null };   // birds: pelicans and gulls only, not built yet (M1 note); hook takes (enc, dt)
// (v122) focus: the robot (third person), or the first thing on the view's centre line (first person, free cameras, or
// ?dof=centre): the ground or the sea along the ray, the pier's deck, the robot; eased over about 0.15 s, in log distance
const lens = { S: 3.25 };
function centreRange() {
  const o = cam.pos, f = cam.fwd;
  let t = 0.3;
  for (let i = 0; i < 400 && t < 4000; i++) {
    const x = o[0] + f[0] * t, y = o[1] + f[1] * t, z = o[2] + f[2] * t;
    if (y < Math.max(groundH(x, z), waterH(x, z))) return t;
    const [a, c] = pier.local(x, z), sp = pier.deckSpan(a);
    if (sp && c >= sp[0] && c <= sp[1]) { const top = pier.deckTop(a); if (y < top + 1.1 && y > top - 1.6) return t; }
    if (bot.shown && Math.hypot(x - bot.x, y - bot.y, z - bot.z) < 0.6) return t;
    t += Math.max(0.05, t * 0.02);
  }
  return 4000;
}
function focusTick(dt) {
  let S;
  const toBot = [bot.x - cam.pos[0], bot.y - cam.pos[1], bot.z - cam.pos[2]];
  const zb = toBot[0] * cam.fwd[0] + toBot[1] * cam.fwd[1] + toBot[2] * cam.fwd[2];
  if (settings.dof === 'robot' && !cam.first && !cam.free && bot.shown && zb > 0.3) S = zb;
  else S = centreRange();
  S = Math.min(Math.max(S, 0.3), 5000);
  lens.S = dt <= 0 || !isFinite(lens.S) ? S : Math.exp(Math.log(lens.S) + (Math.log(S) - Math.log(lens.S)) * (1 - Math.exp(-dt / 0.15)));
}
// (v129) the camera's velocity (map m/s), eased; teleports (over 30 m/s) reset it
const wxUp = new Float32Array(32), cvS = { p: null, v: [0, 0, 0] };
function camVel(dt) {
  const p = cam.pos; if (!cvS.p || dt <= 0) { cvS.p = [...p]; return cvS.v; }
  const v = [0, 1, 2].map((i) => (p[i] - cvS.p[i]) / dt); cvS.p = [...p];
  if (Math.hypot(...v) > 30) { cvS.v = [0, 0, 0]; return cvS.v; }
  const k = 1 - Math.exp(-dt / 0.3); cvS.v = cvS.v.map((x, i) => x + (v[i] - x) * k); return cvS.v;
}
let flashAE = 0;
function writeUniforms(dt) {
  const sky = skyState(state.time, state.doy, state.sunPower, state.day);   // v122: NOAA sun, the slider is La Jolla clock time
  const el = Math.asin(sky.sunTrue[1]) * 180 / Math.PI;
  // (v126) the weather: its clock, the rain on the ground, the forced state's clouds; then the eye against the low deck:
  // from in or above it the sky map leaves the deck out (the composite draws it as a volume) and the sun is dimmed
  // only by the share of the deck still above the eye
  if (wx.shoreX === undefined && pier) wx.shoreX = pier.world(0, 0)[0];
  const F = wx.tick(dt, state.time, smooth(-2, 8, el));
  wx.applyAtm(atm);
  // (v127) the storm: the cell from the frame, flashes from the weather's train, the channel's light and screen segments;
  // a distant cell leaves the sky its base state's own
  const thS = Math.tan(settings.fov * Math.PI / 360);
  storm.tick(dt, { pos: cam.pos, right: cam.right, up: cam.up, fwd: cam.fwd, th: thS, aspect: canvas.width / canvas.height, W: canvas.width, H: canvas.height }, F);
  if (wx.ownClouds()) storm.adjustAtm(atm, F);
  wx.u[14] = storm.skyFlash; if (wx.audio) wx.audio.flash = storm.light;
  const lowC = atm.low.cover, baseM = atm.low.base * 1000, topM = atm.low.top * 1000;
  const inDeck = lowC > 0 ? smooth(baseM - 15, baseM + 15, cam.pos[1]) : 0, aboveK = lowC > 0 ? Math.min(Math.max((topM - cam.pos[1]) / Math.max(topM - baseM, 30), 0), 1) : 1;
  atm.low.cover = lowC * aboveK;
  // (v131) a forced closed deck (cover past 0.85, optical depth past 4) has no gaps for the sun: cloudVeil's mean over the
  // gaps (1 - cover) and its 0.03 floor left a weak direct sun everywhere, so the robot and the pier kept sharp offset
  // shadows under marine overcast and in a downpour. Under such a deck the sun goes to 0 (the light is the sky map's)
  const closedK = wx.ownClouds() && inDeck < 0.5 ? smooth(0.85, 0.97, lowC * aboveK) * smooth(4, 8, atm.low.tau) : 0;
  const veil = cloudVeil(atm, el) * (1 - closedK) + 1e-4;
  atm.low.cover = 0; const veilUp = cloudVeil(atm, el); atm.low.cover = lowC;
  const sunNow = sky.sunUp ? sunTransmit(atm, el).map((v) => v * state.sunPower * veil) : [0.75, 0.8, 0.92].map((v) => v * sky.power * (0.3 + 0.7 * moonLit(state.doy)) * veil);
  const Lm = toMap(sky.L); sm.Lm = Lm;
  const ml = moonLit(state.doy);
  if (inDeck > 0.5) atm.low.cover = 0;
  // (v126) the v94 sky lights its low deck's base by the sun through it and the clear sky's blue (made for sunset.js's
  // decks, optical depth 6-18); past about 9 its base turns to that blue and reads as open sky. A forced state's thick
  // deck goes to the sky at 9 (the sun's veil, the composite's volume and the frame keep the real depth)
  const tauL = atm.low.tau; if (wx.ownClouds()) atm.low.tau = Math.min(tauL, 9);
  device.queue.writeBuffer(atmBuf, 0, atmPack(atm, sky.sunTrue, ml, state.cloudOff, state.simTime, state.sunPower));
  atm.low.cover = lowC; atm.low.tau = tauL;
  { const sA = sky.sunUp ? sunTransmit(atm, el).map((v) => v * state.sunPower * veilUp) : sunNow;
    // (v128) w: 1 in or above the deck; under a forced deck past the sky's depth 9, minus its share (the composite's volume draws its base)
    // (a closed stratiform deck only: a cumulus field keeps the sky's own clouds)
    const kThick = wx.ownClouds() && lowC > 0 ? smooth(9, 13, atm.low.tau) * smooth(0.7, 0.95, lowC) * (1 - Math.min(Math.max(wx.cur.low.conv || 0, 0), 1)) : 0;
    wx.kThick = inDeck > 0.5 ? 0 : kThick;
    wx.u.set([lowC, baseM, topM, atm.low.tau], 16); wx.u.set([...sA, inDeck > 0.5 ? 1 : -kThick], 28);
    // (v129) the rain drifts with the air relative to the camera: the eye's own motion (smoothed over about 0.3 s) is
    // taken from the wind for the streaks' slant (walking into rain slants it toward you); the runoff keeps the true wind
    const cv = camVel(dt); wxUp.set(wx.u); wxUp[12] = wx.u[12] - cv[0]; wxUp[13] = wx.u[13] - cv[2];
    device.queue.writeBuffer(WUbuf, 0, wxUp); }
  const lev = state.tideAuto ? tideAt(state.day, state.time) : state.tide;
  state.tideNow = lev;
  W_STATE.lev = lev; W_STATE.t = state.simTime;
  W_STATE.sw = swells.map((s) => ({ H: s.H, w: 2 * Math.PI / s.T }));
  const runup = 0.16 + 0.45 * swells[0].H;
  const pose = robotPose(state.simTime);
  // under water the camera meters for the dimmer light: a gain that follows the eye's depth, blended over the crossing
  const zc = cam.free && cam.free.dry ? -1 : waterH(cam.pos[0], cam.pos[2]) - cam.pos[1];   // (v109: dry = the eye is in a barrel's tube, in air below the swell's surface)
  cam.underK += ((zc > 0 ? 1 : 0) - cam.underK) * (1 - Math.exp(-dt / 0.35));
  // (v113) the path: well clear of the surface either way (margin for the surf window's crests and troughs, which the
  // CPU's waterH does not have, and for the lens), else the pipeline with both
  const mg = 0.6 + 1.6 * swells[0].H;
  uwPath = window.__uw ?? (Q.get('uw') ? +Q.get('uw') : ((cam.free && cam.free.dry) ? 1 : zc < -mg ? 0 : zc > mg ? 2 : 1));
  const uGain = 1 + cam.underK * (11.3 * Math.exp(0.07 * Math.min(Math.max(zc, 0), 25)) - 1);   // (v123: x4 to x11.3, +1.5 stops: the open-water views read 1.5 stops under the dive references)
  // (v129) a flash: the meter cannot follow 50-200 ms of light, but the camera's highlight protection (a phone's
  // per-frame HDR tone and ISO cut) does within a frame or two; about 1.3 stops off at a near flash (storm.light 0.55), so the rain veil it
  // lights reads bright grey, not paper white [estimate of the ISP's response]
  flashAE += ((storm.light || 0) - flashAE) * (1 - Math.exp(-Math.max(dt, 0) / ((storm.light || 0) > flashAE ? 0.03 : 0.15)));
  const expo = clean ? 4.0 : state.exposure * ae.gain * uGain / (1 + 2.5 * Math.max(flashAE, 0));
  const th = Math.tan(settings.fov * Math.PI / 360);
  const res = [sceneTex.width, sceneTex.height];
  // (v108) the LEDs are a fixed emitter, not tied to the meter: peak radiance about 2.5x a sunlit white shell at noon
  // (scene units scale with sunPower), so the face reads in daylight; at night the exposure rises and they glow
  ae.sunE = sky.sunUp ? sunNow : [0, 0, 0];
  const ledGain = clean ? 1.0 : 3.7 * state.sunPower / 3.2;
  const wind = wx.ownClouds() ? wx.windNow : state.dayP ? state.dayP.wind : 2.5;   // (v126: a forced state's wind and gusts)
  const vals = [
    ...cam.pos, state.simTime, ...cam.right, th, ...cam.up, res[0] / res[1], ...cam.fwd, 2 * th / res[1],
    ...sky.sunTrue, Math.asin(sky.sunTrue[1]), ...sky.moon, ml, ...sunNow, state.sunPower,
    +(window.__dbgA ?? (Q.get('land') === 'flat' ? 2 : 0)), +(window.__dbgB ?? (Q.get('land') === 'lite' ? 1 : 0)), +(window.__dbgW ?? 0), +(Q.get('dbgsky') ?? 0), atm.aod, atm.zi, atm.alpha, 0,   // (v110: fog.xy = land detail switches: ?land=lite drops strata/joints/talus/ripples, ?land=flat the B-spline too)
    ...Lm, sky.night,
    lev, W.msl, swells[0].H, 2 * Math.PI / swells[0].T,
    swells[1].H, 2 * Math.PI / swells[1].T, runup, Math.min(1.6, 0.4 + wind * 0.25),
    res[0], res[1], expo, frame,
    ...pose.P, (bot.shown && !(cam.first && !cam.free)) ? 1 : 0, ...pose.X, 0, ...pose.Y, 0, ...pose.Z, 0,
    ...pose.H, bot.led, ...pose.HX, 0, ...pose.HY, 0, ...pose.HZ, 0,
    bot.arm[0], bot.arm[1], Math.min(1, bot.blink / 0.065) * (bot.blink > 0 ? 1 : 0), bot.mood,
    0, 0, bot.mouth, ledGain,
    clean, settings.quality, bot.x, bot.z,
    0.93, 0.37, wind, hTop,
    jit[0], jit[1], 0.05, cam.underK,
  ];
  ru.fill(0); ru.set(vals);
  bubbles.slice(-NBUB).forEach((b, i) => ru.set([b.p[0], b.p[1], b.p[2], b.r], 104 + i * 4));
  wake.slice(-NWAKE).forEach((w, i) => ru.set([w.x, w.z, w.age, w.s], 104 + NBUB * 4 + i * 4));
  // (v128) under a forced deck past the sky map's depth 9 the sky light is what the deck diffuses down: neutral (a
  // touch cool), not the clamped deck's clear-sky blue; its luminance is kept (by the composite's share, wx.kThick)
  const gk = wx.kThick || 0, grey = (v) => { const Y = 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]; return [v[0] + (Y * 0.97 - v[0]) * gk, v[1] + (Y - v[1]) * gk, v[2] + (Y * 1.05 - v[2]) * gk, v[3]]; };
  ru.set([...grey(ae.sh[0]).slice(0, 3), gk, ...grey(ae.sh[1]), ...grey(ae.sh[2]), ...ae.sh[3]], 104 + NBUB * 4 + NWAKE * 4);   // the sky light (RU.sh, main.js ambSetup)
  ru.set([wx.u[8], wx.u[9], wx.u[10], wx.rainNow || 0], 104 + NBUB * 4 + NWAKE * 4 + 12);   // (v126) RU.sh[3]: the weather on the ground, the rain now
  ru.set(storm.lt, 104 + NBUB * 4 + NWAKE * 4 + 16);   // (v127) RU.lt: the lightning's light
  ru.set([RO_BOX.X0, RO_BOX.Z0, RO_BOX.NX * RO_BOX.DX, RO_BOX.NZ * RO_BOX.DX, runoff.show && !clean ? 1 : 0, runoff.wetFloor, wx.rt || 0, 0], 104 + NBUB * 4 + NWAKE * 4 + 32);   // (v127) RU.cw: the cliff runoff
  wx.lev = lev;
  device.queue.writeBuffer(RUbuf, 0, ru);
  let o = 0;
  for (const lv of levels) { cu.set([lv.tx, lv.tz, lv.res, lv.k], o); o += 4; }
  for (const lv of levels) for (let s = 0; s < SLOTS * SLOTS; s++) cu[o++] = lv.slot[s].id >= 0 ? lv.slot[s].fade * lv.slot[s].fade * (3 - 2 * lv.slot[s].fade) : 0;
  cu.set([M1.X0, M1.Z0, M1.nx, M1.nz], o);
  device.queue.writeBuffer(CUbuf, 0, cu);
  // TAA: this frame's camera and jitter, and the last frame's
  tu.set([...cam.pos, 0, ...cam.right, th, ...cam.up, res[0] / res[1], ...cam.fwd, 0, ...prevCam.pos, 0, ...prevCam.right, 0, ...prevCam.up, 0, ...prevCam.fwd, 0,
    res[0], res[1], taaReset > 0 ? 1 : 0, settings.sharpen, jit[0], jit[1], expo, settings.taafix ? 1 : 0]);   // (PB-0188)
  device.queue.writeBuffer(TUbuf, 0, tu);
  // (v127) the storm's block: the cell, the glow, the segments, the last frame's camera for the volume's history
  storm.fillSU(su, { fwd: prevCam.fwd, right: prevCam.right, up: prevCam.up, th, aspect: canvas.width / canvas.height, reset: cbReset > 0 }, frame, cbSize); if (window.__cbOff) su[13] = 0;
  device.queue.writeBuffer(SUbuf, 0, su);
  // (v122) the lens: focal length from the field (24 mm-tall full-frame equivalent), aperture f / N, focus on the robot or
  // at the centre of the view (focusTick), radius cap 1.2% of the frame height
  const fL = 0.012 / th, A = fL / Math.max(settings.fnum, 0.7);
  du.set([res[0], res[1], th, res[0] / res[1], lens.S, A, fL, res[1] / 0.024, Math.max(2, 0.012 * res[1]), frame % 64, settings.dof !== 'off' ? 1 : 0, settings.mblur,
    // (v129) the air's small-angle scatter (post_wgsl.js rAir): the fog's / rain veil's droplet extinction beyond clear air
    // (/m), the clear air's own (Rayleigh at 550 nm plus the boundary layer's aerosol and smoke over the mixing height),
    // the fog's top (m); none in the clean room
    clean ? 0 : wx.u[4] * (wx.cur?.fogType || !(wx.rainNow > 0.05) ? 1 : 0.4), clean ? 0 : 1.35e-5 + (atm.aod + (atm.smokeAod || 0)) / Math.max(atm.zi * 1000, 200), wx.u[5] || 300, clean ? 0 : 1]);
  device.queue.writeBuffer(DUbuf, 0, du);
  pu.set([settings.bloom ? 0.03 : 0, settings.bloom ? 0.02 : 0, 0.01, 0, 0, 0, 0, 0]);
  device.queue.writeBuffer(PUbuf, 0, pu);
  return { sky, expo, lev };
}
const halton = (i, b) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };
let jit = [0, 0];
const prevCam = { pos: [0, 0, 0], right: [1, 0, 0], up: [0, 1, 0], fwd: [0, 0, -1] };
// one frame; the composite pass's res is the canvas size
function draw() {
  // (5 Nov, user: "why is it jittering and shaking still") the sim step comes from the display's frame times (the rAF
  // timestamp), snapped to whole refresh intervals, not from performance.now() at submission: that varied 10-67 ms
  // per frame under load, so the camera moved 1.2-1.6 m/s frame to frame while walking at a steady 1.4 m/s.
  const now = performance.now(); last = now; frame++;
  const tsd = rafT ?? now; const raw = simLast === null ? vsyncS : (tsd - simLast) / 1000; simLast = tsd;
  if (raw > 0.003 && raw < vsyncS * 1.3) vsyncS += (raw - vsyncS) * 0.05;
  const dt = window.__fixDt || Math.min(Math.max(1, Math.round(raw / vsyncS)) * vsyncS, 0.1);   // (v115: __fixDt = a fixed sim step for the offline video capture)
  sizeTargets();
  if (!state.freeze) { state.simTime += dt; const v = 0.001 * dt; state.cloudOff[0] -= v * atm.windX; state.cloudOff[1] += v; }
  if (hooks.before) hooks.before(dt);
  if (!clean) stepRobot(dt, state.simTime);
  const pose = robotPose(state.simTime, clean ? 0 : dt);
  updateCamera(pose, dt);
  stream(cam.pos, dt);
  if (city) { if (frame % 8 === 0) city.update(cam.pos); if (city.st.ver !== cityVer) { cityVer = city.st.ver; stats.uploaded++; } }   // (v124) the city's tiles round the walker; a new tile rebuilds the sun shadow map
  jit = settings.taa ? [halton(frame % 8 + 1, 2) - 0.5, halton(frame % 8 + 1, 3) - 0.5] : [0, 0];
  if (!settings.taa) taaReset = 2;
  focusTick(clean || state.freeze ? 0 : dt);
  const U = writeUniforms(dt);
  // the composite pass reads the canvas size from res.xy: write a copy with it
  const enc = device.createCommandEncoder();
  surf.update(enc, surfEnv());
  if (!clean) runoff.tick(enc, state.freeze ? 0 : dt * wx.speed, wx.cur, wx.rainNow || 0, U.lev, [wx.u[12], wx.u[13]]);   // (v127) the cliff runoff
  if (spray) spray.step(enc, state.freeze ? 0 : dt, state.simTime);
  if (birds) birds.step(enc, state.freeze ? 0 : dt, state.simTime, cam.pos, qs ? { querySet: qs, beginningOfPassWriteIndex: 14, endOfPassWriteIndex: 15 } : undefined);
  const cp = enc.beginComputePass(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
  const disp = (p, g, x, y) => { cp.setPipeline(p); cp.setBindGroup(0, g); cp.dispatchWorkgroups(x, y, 1); };
  if (!tileReady) { disp(pTile, GA.tile, wgs(1024, 8), wgs(1024, 8)); GA.tileMips.forEach((g, i) => disp(pMip, g, wgs(512 >> i, 8), wgs(512 >> i, 8))); tileReady = true; }
  if (atm.dirty) { for (let i = 0; i < 2; i++) disp(pTrans, GA.trans[i], wgs(256, 8), wgs(64, 8)); disp(pSix, GA.sun, wgs(256, 8), wgs(64, 8)); for (let i = 0; i < 2; i++) disp(pMS, GA.ms[i], wgs(64, 8), wgs(64, 8)); atm.dirty = false; }
  for (let i = 0; i < 2; i++) disp(pView, GA.view[i], wgs(256, 8), wgs(128, 8));
  disp(pSix, GA.sky, wgs(256, 8), wgs(128, 8));
  disp(pMap, GA.map, 32, 16);
  { const j = smStep(); if (j) { disp(pSM, smBG[j.layer], wgs(SMN, 8), wgs(SM_ROWS, 8)); j.row += SM_ROWS;
    if (j.row >= SMN) { Object.assign(j.C, { front: j.layer, ox: j.ox, oz: j.oz, L: j.L, up: j.up, top: j.top }); sm.job = null; sm.builds++; } }
    smUniform(); }
  for (let i = 1; i <= 5; i++) disp(pMip, GA.skyMips[i - 1], wgs(512 >> i, 8), wgs(256 >> i, 8));
  cp.end();
  if (pCity && uwPath !== 2) { const cpp = enc.beginRenderPass({ colorAttachments: [{ view: cityTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, -1] }], ...(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 12, endOfPassWriteIndex: 13 } } : {}) }); cpp.setPipeline(pCity); cpp.setBindGroup(0, cityBG); cpp.draw(3); cpp.end(); }
  else if (pCity) { const cpp = enc.beginRenderPass({ colorAttachments: [{ view: cityTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, -1] }] }); cpp.end(); }   // (under water: no city)
  const rp = enc.beginRenderPass({ colorAttachments: [{ view: sceneTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 60000] }], ...(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } } : {}) });
  const pi = pScenesAll[uwPath] ? uwPath : 1; rp.setPipeline(pScenesAll[pi]); rp.setBindGroup(0, sceneBGs[pi]); rp.draw(3); rp.end();
  if (birds && !clean && uwPath !== 2) birds.draw(enc, sceneTex, qs ? { querySet: qs, beginningOfPassWriteIndex: 16, endOfPassWriteIndex: 17 } : undefined);
  if (spray && !clean) spray.draw(enc, sceneTex);
  // (v122) depth of field (and motion blur) on the jittered scene, before TAA
  const dofOn = (settings.dof !== 'off' || settings.mblur > 0) && !clean;
  if (dofOn) {
    const t1 = enc.beginRenderPass({ colorAttachments: [{ view: dofTile.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }], ...(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 8 } } : {}) });
    t1.setPipeline(pDofTile); t1.setBindGroup(0, dofTileBG); t1.draw(3); t1.end();
    const t2 = enc.beginRenderPass({ colorAttachments: [{ view: dofTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 60000] }], ...(qs ? { timestampWrites: { querySet: qs, endOfPassWriteIndex: 9 } } : {}) });
    t2.setPipeline(pDof); t2.setBindGroup(0, dofBG); t2.draw(3); t2.end();
  }
  if (settings.taa) {
    const w = 1 - taaPing;
    const tp = enc.beginRenderPass({ colorAttachments: [{ view: hist[w].createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 60000] }, { view: taaOut.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 60000] }], ...(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 6, endOfPassWriteIndex: 7 } } : {}) });
    tp.setPipeline(pTaa); tp.setBindGroup(0, (dofOn ? taaBGd : taaBG)[taaPing]); tp.draw(3); tp.end();
    taaPing = w; if (taaReset > 0) taaReset--;
  }
  // (v122) the bloom chain from the frame the composite will read
  if (settings.bloom) {
    for (let k = 0; k < BLOOM_N; k++) {
      const tw = qs && (k === 0 || k === BLOOM_N - 1) ? { timestampWrites: { querySet: qs, ...(k === 0 ? { beginningOfPassWriteIndex: 10 } : {}), ...(k === BLOOM_N - 1 ? { endOfPassWriteIndex: 11 } : {}) } } : {};
      const bp = enc.beginRenderPass({ colorAttachments: [{ view: bloomViews[k], loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }], ...tw });
      bp.setPipeline(pBloom); bp.setBindGroup(0, k === 0 ? bloomBG[0][settings.taa ? 2 : dofOn ? 1 : 0] : bloomBG[k]); bp.draw(3); bp.end();
    }
  }
  prevCam.pos = [...cam.pos]; prevCam.right = [...cam.right]; prevCam.up = [...cam.up]; prevCam.fwd = [...cam.fwd];
  if (hooks.birds) hooks.birds(enc, dt);
  device.queue.submit([enc.finish()]);
  surf.readTs();
  // composite: res.xy = canvas size
  ru[48] = canvas.width; ru[49] = canvas.height;
  device.queue.writeBuffer(RUbuf, 48 * 4, ru.subarray(48, 52));
  const enc2 = device.createCommandEncoder();
  // (v127) the storm cell's volume, at a third of the canvas, before the composite that lays it over the scene
  const cbOn = storm.on && pStorm && cbBG && !clean && uwPath !== 2 && !window.__cbOff;
  if (cbOn) {
    const w = 1 - cbPing;
    const sp = enc2.beginRenderPass({ colorAttachments: [{ view: cbHist[w].createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }, { view: cbGlow.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }], ...(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 18, endOfPassWriteIndex: 19 } } : {}) });
    sp.setPipeline(pStorm); sp.setBindGroup(0, cbBG[settings.taa ? 2 : dofOn ? 1 : 0][w]); sp.draw(3); sp.end();
    cbPing = w; if (cbReset > 0) cbReset--;
  } else cbReset = 2;
  const rp2 = enc2.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }], ...(qs ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 4, endOfPassWriteIndex: 5 } } : {}) });
  rp2.setPipeline(pComp); rp2.setBindGroup(0, (settings.taa ? compBGtaa : dofOn ? compBGd : compBG)[cbPing]); rp2.draw(3); rp2.end();
  const readQ = qs && !qBusy;
  if (readQ) { enc2.resolveQuerySet(qs, 0, 20, qb, 0); enc2.copyBufferToBuffer(qb, 0, qr, 0, 160); }
  device.queue.submit([enc2.finish()]);
  if (readQ) {
    qBusy = true;
    qr.mapAsync(GPUMapMode.READ).then(() => { const q = new BigUint64Array(qr.getMappedRange()); gpu.sky = Number(q[1] - q[0]) / 1e6; gpu.scene = Number(q[3] - q[2]) / 1e6; gpu.post = Number(q[5] - q[4]) / 1e6; gpu.taa = settings.taa && q[7] > q[6] ? Number(q[7] - q[6]) / 1e6 : 0; gpu.dof = q[9] > q[8] ? Number(q[9] - q[8]) / 1e6 : 0; gpu.bloom = settings.bloom && q[11] > q[10] ? Number(q[11] - q[10]) / 1e6 : 0; gpu.city = q[13] > q[12] ? Number(q[13] - q[12]) / 1e6 : 0; gpu.birds = (q[15] > q[14] ? Number(q[15] - q[14]) / 1e6 : 0) + (q[17] > q[16] ? Number(q[17] - q[16]) / 1e6 : 0); gpu.storm = cbOn && q[19] > q[18] ? Number(q[19] - q[18]) / 1e6 : 0; gpu.total = gpu.storm + gpu.sky + gpu.scene + gpu.taa + gpu.post + gpu.dof + gpu.bloom + gpu.city + gpu.birds; qr.unmap(); qBusy = false; }).catch(() => { qBusy = false; });
  }
  meterTick([-cam.fwd[2], cam.fwd[1], cam.fwd[0]], dt, U.sky.sunTrue);
  if (frame % 10 === 0) {
    const g = groundH(bot.x, bot.z);
    $('hud').textContent = `${canTime ? `GPU ${gpu.total.toFixed(2)} ms (sky ${gpu.sky.toFixed(2)}, scene ${gpu.scene.toFixed(2)}, post ${gpu.post.toFixed(2)})` : `frame ${(dt * 1000).toFixed(1)} ms (no GPU timestamps)`}  ${sceneTex.width}x${sceneTex.height}\n`
      + `${bot.mode.toUpperCase()}  x ${bot.x.toFixed(1)}  z ${bot.z.toFixed(1)}  ground ${g.toFixed(2)} m  water ${U.lev.toFixed(2)} m NAVD88  above ground ${(bot.y - BODY_H - g).toFixed(2)} m${bot.wet ? `  depth ${Math.max(0, waterH(bot.x, bot.z) - bot.y).toFixed(1)} m` : ''}${bot.fly ? `  altitude ${(bot.y - W.msl).toFixed(0)} m` : ''}  ${cam.first ? 'first person' : 'third person'}  TAA ${settings.taa ? 'on' : 'off'}`;
    $('modeV').textContent = { walk: 'Walk (hovering 0.8 m)', swim: 'Swim (at the surface)', dive: 'Dive (under water)', fly: 'Fly' }[bot.mode];
  }
}
// (v109) what the surf window needs each frame: the still level, the swells, the clock, where to centre (ahead of the
// eye along the view, so the detail sits where the player looks), and the robot for its wake
function surfEnv() {
  const f = cam.fwd, fl = Math.hypot(f[0], f[2]) || 1, ahead = 0.32 * surf.NX * surf.DX * Math.min(1, fl / 0.5);
  return { lev: W_STATE.lev, msl: W.msl, sw: [swells[0].H, 2 * Math.PI / swells[0].T, swells[1].H, 2 * Math.PI / swells[1].T], T: swells[0].T,
    frameDt: 0, time: state.simTime, centre: [cam.pos[0] + f[0] / fl * ahead, cam.pos[2] + f[2] / fl * ahead],
    bot: { inWater: bot.wet || (bot.y - BODY_H < waterH(bot.x, bot.z) + 0.3), x: bot.x, z: bot.z, vx: bot.vx, vz: bot.vz } };
}
let running = true;
// (v124) hidden tab or 3 minutes without input: the loop stops (and the sound suspends) until the next input
superseded();
const pz = autoPause({ ms: +(Q.get('idle') ?? 180) * 1000, onPause: () => window.__walkAudio?.pause?.(true), onResume: () => { last = performance.now(); simLast = null; window.__walkAudio?.pause?.(false); } });
pzRef = pz;
// (v133, crash fix) at most two frames queued on the GPU: a rAF tick with two frames still in flight draws nothing, so
// a slow stretch (a driver hiccup, the first frames after load) never piles up a queue of frames on the GPU
let inflight = 0, drawn = 0;
// (v133) the frame-time governor: GPU time (timestamps) over 13 ms for 1.5 s steps the render scale down an eighth
// (to half of the chosen quality at most); under 8 ms for 6 s steps it back up. ?gov=0 turns it off; shots run at 1.
function govern(dtMs) {
  if (gov.off || clean || state.freeze || window.__fixDt) return;
  const g = canTime ? gpu.total : dtMs;
  gov.hi = g > 13 ? gov.hi + dtMs : 0; gov.lo = g < 8 ? gov.lo + dtMs : 0;
  if (gov.hi > 1500 && gov.k > 0.5) { gov.k = Math.max(0.5, gov.k - 0.125); gov.hi = gov.lo = 0; gov.steps++; }
  else if (gov.lo > 6000 && gov.k < 1) { gov.k = Math.min(1, gov.k + 0.125); gov.hi = gov.lo = 0; gov.steps++; }
}
function loop(ts) {
  if (dead) return;
  rafT = typeof ts === 'number' ? ts : null;
  if (running && inflight < (drawn < 12 ? 1 : 2)) {   // (the first frames bake the cloud tile, the sky tables and the shadow map: one at a time)
    const t0 = last; draw(); drawn++; inflight++;
    device.queue.onSubmittedWorkDone().then(() => { inflight--; }, () => { inflight--; });
    govern(Math.min(last - t0, 100));
    if (drawn === 2 && (RESUME || window.__walkRecovering)) { window.__walkRecovering = false; recShow(null); console.warn('walk: graphics recovered (instance ' + GEN + ')'); }
  }
  pz.raf(loop);
}

// ------------------------------------------------------------------ panel
$('time').oninput = () => { state.time = +$('time').value; $('timeV').textContent = hm(state.time); ae.snap = 2; };
$('date').onchange = () => { setDate($('date').value); $('timeV').textContent = hm(state.time); ae.snap = 3; };
// (v126) the weather picker (D11): every base state under the calendar and clear; an overlay or event on top; the
// transition in minutes of weather time and that clock's speed-up. A change after load blends; ?wx= at load is instant.
superseded();
if (!$('wx').querySelector('optgroup')) { const sel = $('wx'), og = document.createElement('optgroup'); og.label = 'force a state';   // (v133: once per page, not per instance)
  for (const [id, name] of PICK) { const o = document.createElement('option'); o.value = id; o.textContent = name; og.appendChild(o); } sel.appendChild(og);
  const so = $('wxo'); for (const [id, name] of [['', 'none'], ...PICK_OVER]) { const o = document.createElement('option'); o.value = id; o.textContent = name; so.appendChild(o); } }
state.wxo = Q.get('wxo') || ''; $('wxo').value = state.wxo;
const wxUI = () => { $('wxTV').textContent = wx.transMin.toFixed(0) + ' min'; $('wxSV').textContent = '×' + wx.speed.toFixed(0); const F = wx.cur; $('wxInfo').textContent = F ? `${wx.mode === 'date' ? 'calendar: ' : ''}${F.base}${F.overlays.length ? ' + ' + F.overlays.join(', ') : ''} · rain ${(wx.rainNow || 0).toFixed(1)} mm/h · vis ${((wx.visNow ?? F.vis) / 1000).toFixed(1)} km · wind ${(wx.windNow || 0).toFixed(1)} m/s` : ''; };
wx.transMin = +(Q.get('wxT') ?? 10); wx.speed = +(Q.get('wxS') ?? 1); $('wxT').value = wx.transMin; $('wxS').value = Math.log10(wx.speed);
$('wxT').oninput = () => { wx.transMin = +$('wxT').value; wxUI(); };
$('wxS').oninput = () => { wx.speed = Math.round(Math.pow(10, +$('wxS').value)); wxUI(); };
const wxPick = () => { state.wx = $('wx').value; state.wxo = $('wxo').value; state.wxT = 1;
  if (state.wx === 'date' || state.wx === 'clear' || state.wx === 'sunsetsky') { setDate($('date').value); } else { wx.force(state.wx, state.wxo ? [state.wxo] : []); }
  ae.snap = 3; wxUI(); };
$('wx').value = state.wx; $('wx').onchange = wxPick; $('wxo').onchange = wxPick;
every(wxUI, 1000);
$('quality').onchange = () => { settings.quality = +$('quality').value; };
// (v122) the lens: focus, f-number, focal length (sets the field: 24 mm-tall full-frame equivalent), bloom, motion blur
const fovOfMM = (mm) => 2 * Math.atan(12 / mm) * 180 / Math.PI, mmOfFov = (fv) => 12 / Math.tan(fv * Math.PI / 360);
const lensUI = () => { $('fnumV').textContent = 'f/' + settings.fnum.toFixed(1); $('focalV').textContent = mmOfFov(settings.fov).toFixed(0) + ' mm'; };
$('dof').value = settings.dof; $('dof').onchange = () => { settings.dof = $('dof').value; };
$('fnum').value = Math.log2(settings.fnum) * 2; $('fnum').oninput = () => { settings.fnum = Math.round(Math.pow(2, +$('fnum').value / 2) * 10) / 10; lensUI(); };
$('focal').value = Math.log(mmOfFov(settings.fov)); $('focal').oninput = () => { settings.fov = fovOfMM(Math.exp(+$('focal').value)); lensUI(); };
$('bloom').value = settings.bloom ? '1' : '0'; $('bloom').onchange = () => { settings.bloom = $('bloom').value === '1'; };
$('mblur').value = String(settings.mblur); $('mblur').onchange = () => { settings.mblur = +$('mblur').value; };
lensUI();
$('taa').value = settings.taa ? '1' : '0'; $('taa').onchange = () => { settings.taa = $('taa').value === '1'; taaReset = 2; };
$('tideAuto').onchange = () => { state.tideAuto = $('tideAuto').checked; };
$('tide').oninput = () => { state.tide = +$('tide').value; state.tideAuto = false; $('tideAuto').checked = false; $('tideV').textContent = state.tide.toFixed(2) + ' m'; };
const hm = (h) => `${String(Math.floor(h)).padStart(2, '0')}:${String(Math.floor((h % 1) * 60)).padStart(2, '0')} ${pacificOffset(state.day) === -7 ? 'PDT' : 'PST'}`;
$('timeV').textContent = hm(state.time); $('time').value = state.time; $('quality').value = String(settings.quality);
setDate(Q.get('date') ?? (Q.get('utc') ? null : '2026-08-15'));   // (5 Nov) summer baseline date unless ?date= or ?utc=
// ?utc=2026-02-24T17:30Z sets the date and the clock from a UTC moment (photo and survey matching)
if (Q.get('utc')) { const t = Date.parse(Q.get('utc')); if (!isNaN(t)) { const off = pacificOffset(Math.floor(t / 864e5)), loc = t + off * 36e5, d = new Date(loc);
  setDate(d.toISOString().slice(0, 10)); state.time = (loc % 864e5) / 36e5; $('time').value = state.time; } }
$('timeV').textContent = hm(state.time);
// (v133) after a device loss: back where the user was (the weather jumps to its target state, no blend)
if (RESUME) {
  const R = RESUME;
  Object.assign(settings, R.settings);
  state.wx = R.state.wx; state.wxo = R.state.wxo || ''; state.wxT = 0; $('wx').value = state.wx; $('wxo').value = state.wxo;
  setDate(R.date);
  Object.assign(state, R.state);
  wx.transMin = R.wx.transMin; wx.speed = R.wx.speed;
  Object.assign(bot, R.bot); Object.assign(cam, R.cam); cam.smooth = null;
  for (const k in R.keys) keys[k] = R.keys[k];
  ae.gain = R.ae.gain; ae.target = R.ae.target; ae.snap = 2;
  for (const lv of levels) want(lv, cam.pos);
  $('time').value = state.time; $('timeV').textContent = hm(state.time); $('quality').value = String(settings.quality);
  $('taa').value = settings.taa ? '1' : '0'; $('dof').value = settings.dof; $('bloom').value = settings.bloom ? '1' : '0'; $('mblur').value = String(settings.mblur);
  $('tideAuto').checked = state.tideAuto; lensUI(); wxUI();
}

// the coarse levels and the near tiles before the first frame
await new Promise((res) => { const tick = () => { if (pending.filter((p) => p.lv.L >= 3).length >= levels[3].k ** 2 + levels[4].k ** 2 || stats.fetched > 60) res(); else setTimeout(tick, 30); }; tick(); });
for (const p of pending.splice(0)) { if (p.s.wanted === p.id) { upload(p.lv, p.i, p.j, p.v); p.s.id = p.id; p.s.fade = 1; } }
$('status').textContent = `shaders ${(compileMs / 1000).toFixed(1)} s`;

// ------------------------------------------------------------------ tests: timing paced on the GPU, screenshots
async function settle(maxMs = 20000) {
  const t0 = performance.now();
  while (performance.now() - t0 < maxMs) { draw(); await device.queue.onSubmittedWorkDone(); if (settled() && smDone()) break; }
  for (let i = 0; i < 12; i++) { draw(); await device.queue.onSubmittedWorkDone(); }
}
async function measure(n = 40) {
  const rows = [];
  for (let i = 0; i < n; i++) { draw(); await device.queue.onSubmittedWorkDone(); await new Promise((r) => setTimeout(r, 0)); if (i > 4) rows.push({ ...gpu }); }
  const med = (k) => { const v = rows.map((r) => r[k]).sort((a, b) => a - b); return v[Math.floor(v.length / 2)] || 0; };
  return { total: med('total'), sky: med('sky'), scene: med('scene'), city: med('city'), birds: med('birds'), taa: med('taa'), post: med('post') };
}
async function shot(id, save = true, name = id) {
  await altReady; gov.k = 1;
  running = false; state.freeze = true;
  placeShot(id); taaReset = 2;
  state.simTime = 20.0;
  // (v109) the surf window from the swell 12 s back, so every shot sees the same evolved surf (BR shots set their own
  // swell, tide and window first, then frame the barrel the warm-up made)
  const s0 = SHOTS[id];
  if (s0.pre) s0.pre();
  draw(); await device.queue.onSubmittedWorkDone();
  await surf.warm(surfEnv(), s0.warm ?? 12);
  if (s0.post) await s0.post();
  if (spray) await spray.prime(1.2);   // (v123: the spray a still frame would see, from the frozen crest)
  await settle();
  const m = await measure(30);
  draw();
  const url = canvas.toDataURL('image/png');
  const put = async (u, n) => { if (save) { const b = Uint8Array.from(atob(u.split(',')[1]), (c) => c.charCodeAt(0)); await fetch(`/save?name=${n}.png`, { method: 'POST', body: b }); } };
  if (s0.series) {   // (v118) a time series from the same camera: the sim run on between the pictures
    await put(url, `${name}_0`);
    for (let k = 1; k < s0.series; k++) { await brAdvance(s0.step); taaReset = 2; for (let q = 0; q < 16; q++) { draw(); await device.queue.onSubmittedWorkDone(); } draw(); await put(canvas.toDataURL('image/png'), `${name}_${k}`); }
  }
  running = true; state.freeze = false;
  if (s0.done) s0.done();
  if (!s0.series) await put(url, name);
  return { id, ...m, w: canvas.width, h: canvas.height, sw: sceneTex.width, sh: sceneTex.height, bot: [bot.x, bot.y, bot.z].map((v) => +v.toFixed(2)), mode: bot.mode, cam: cam.pos.map((v) => +v.toFixed(2)), taaOn: settings.taa };
}
async function shotAll() { const out = []; for (const id of Object.keys(SHOTS)) out.push(await shot(id)); return out; }
// the sun the scene is lit by, for tools/sun_test.py: grid azimuth from the light vector the shadows use, apparent elevation
const sunTable = (rows) => rows.map((r) => { const s = skyState(r.local_h, r.doy, 1, r.day), L = toMap(s.L);
  return { az: (Math.atan2(L[0], -L[2]) * 180 / Math.PI + 360) % 360, el: Math.asin(L[1]) * 180 / Math.PI, skyEl: Math.asin(s.sunTrue[1]) * 180 / Math.PI }; });
superseded();
// where the user was, for the rebuild after a device loss
snapRef = () => ({ bot: JSON.parse(JSON.stringify(bot)), cam: JSON.parse(JSON.stringify({ yaw: cam.yaw, pitch: cam.pitch, dist: cam.dist, first: cam.first, free: cam.free, flyK: cam.flyK, underK: cam.underK, pos: cam.pos })),
  state: JSON.parse(JSON.stringify(state)), settings: { ...settings }, date: $('date').value, wx: { transMin: wx.transMin, speed: wx.speed }, ae: { gain: ae.gain, target: ae.target }, keys: { ...keys } });
window.__walk = { gen: GEN, gov, recover: (why = 'forced') => recover(why), lens, centreRange, sunTable, sunPosition, utcMsOf, sunTimeAtEl, sm, SMC, smDone, get uwPath() { return uwPath; }, altReady, surf, surfEnv, brInfo, brFind, ae, cam, bot, state, settings, SHOTS, shot, shotAll, placeShot, gpu, errs, pier, M1, groundH, waterH, keys, stats, get phase() { return phaseCPU; }, get smp() { return smp; }, bed4, pending, settled, swells, get frame() { return frame; }, stepRobot, measure, bubbles, wake, setFly, BODY_H, draw: () => draw(), compileMs, canTime, setRunning: (v) => { running = v; }, pz, city, birds, spray, wx, atm, storm, runoff, get cbOn() { return storm.on && !!pStorm; } };
window.__walkReady = true;
if (Q.get('shot')) placeShot(Q.get('shot'));
requestAnimationFrame(loop);
if (RESUME) recShow('rebuilt, drawing the first frame');
