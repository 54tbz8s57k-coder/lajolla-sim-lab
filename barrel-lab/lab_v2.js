// Barrel Lab v2 (parametric): UI, sea of waves, cameras, WebGPU passes (particles spawn + sim, scene, particles, tone map).
import { loadParams } from './param.js';
import { makeSea, activeWaves, waveRows, sampleS, secGeom, stateAt, BATHY, CLS, NC, ZL } from './v2_geom.js';
import { SCENE_P, PSPAWN_CS, PSIM_CS, PRENDER, COMPOSITE, FOAM_CS, MAXW } from './v2_wgsl.js';
import { sunWorld, dayLength, isDST, clockFromSolar, fmtClock, sunColour, skyAmbient, sunDim } from './sun.js';
import { SKY_WGSL } from './shaders.js';
import { autoPause } from './idle.js';   // no frames when hidden or idle 3 min

const G = 9.81;
const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const fm = (v, d = 1) => v.toFixed(d);

// ------------------------------------------------------------------ state
const KEY = 'barrel-lab-v2';
const PQ = [0, 131072, 524288, 1048576, 2097152];
const FQ = [0, 16384, 65536, 131072];
const phone = Math.min(screen.width, screen.height) < 600;
const DEF = {
  H: 2.2, T: 14, N: 30, angle: 10, bathy: 'bar', wind: 0.35, seed: 7, nuance: 1, stage: 0.3, speed: 0.5,
  scale: phone ? 0.5 : 0.75, pq: phone ? 1 : 2, dayf: 0.72, date: '', azoff: 0, cloud: 0.15, haze: 0.25, ev: 0,
  foam: 1, spray: 1, life: 20, bsize: 1, fq: phone ? 1 : 2, lip: 0, hue: 0.25, clarity: 1, transl: 1, chop: 0.35, tide: 0.84,
};
const st = { ...DEF };
try { const s = JSON.parse(localStorage.getItem(KEY) || '{}'); for (const k in DEF) if (k in s && typeof s[k] === typeof DEF[k]) st[k] = s[k]; } catch (e) { /* storage blocked: defaults */ }
let saveT = 0;
function save() { clearTimeout(saveT); saveT = setTimeout(() => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) { /* ignore */ } }, 300); }
if (!st.date) { const d = new Date(); st.date = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`; }

// ------------------------------------------------------------------ UI
const panel = $('panel');
const ui = {};
let seaDirty = true, skyDirty = true, playing = true, partDirty = true;
let P = null, sea = null, t = 0, scrub = false, camReset = true, nCur = 0;
function group(title, extra) {
  const g = document.createElement('section'); g.className = 'group';
  g.innerHTML = `<h3>${title}${extra ? `<span>${extra}</span>` : ''}</h3><div class="gbody"></div>`;
  panel.appendChild(g); return g.querySelector('.gbody');
}
function slider(parent, o) {
  const row = document.createElement('div'); row.className = 'row';
  const id = 'in-' + o.id;
  row.innerHTML = `<div class="lab"><label for="${id}">${o.label}</label><span class="val" id="v-${o.id}"></span></div>
    <input type="range" id="${id}" min="${o.min}" max="${o.max}" step="${o.step}">`;
  parent.appendChild(row);
  const inp = row.querySelector('input');
  inp.value = st[o.id];
  if (o.ticks || o.bands) {
    const t = document.createElement('div'); t.className = 'ticks';
    const pct = (v) => ((v - o.min) / (o.max - o.min) * 100).toFixed(2) + '%';
    (o.bands || []).forEach(([a, b, lab]) => { t.innerHTML += `<div class="band" style="left:${pct(a)};width:calc(${pct(b)} - ${pct(a)})" title="${lab}"></div>`; });
    (o.ticks || []).forEach(([v, lab]) => { const tr = v <= o.min ? 'transform:none' : v >= o.max ? 'transform:translateX(-100%)' : ''; t.innerHTML += `<i style="left:${pct(v)}"></i><span style="left:${pct(v)};${tr}">${lab}</span>`; });
    row.appendChild(t);
  }
  if (o.note) { const n = document.createElement('div'); n.className = 'note'; n.innerHTML = o.note; row.appendChild(n); }
  const upd = () => { $('v-' + o.id).textContent = o.fmt(st[o.id]); };
  inp.addEventListener('input', () => { st[o.id] = +inp.value; upd(); save(); o.on && o.on(); });
  ui[o.id] = { inp, upd, o };
  upd();
  return row;
}
function readout(parent, cells) {
  const d = document.createElement('dl'); d.className = 'readout';
  d.innerHTML = cells.map(([k, lab]) => `<div><dt>${lab}</dt><dd id="r-${k}">-</dd></div>`).join('');
  parent.appendChild(d);
}
const setR = (k, v, hot) => { const e = $('r-' + k); if (e) { e.textContent = v; e.classList.toggle('hot', !!hot); } };
const reSea = () => { seaDirty = true; };

// Sea
const gW = group('Sea', 'sets, bathymetry, wind');
slider(gW, { id: 'H', label: 'Set wave face height (Hs)', min: 0.6, max: 6, step: 0.1, fmt: (v) => `${fm(v)} m  ${fm(v * 3.281)} ft`,
  bands: [[0.6, 1.5, 'La Jolla Shores, typical'], [3, 6, "Black's, big days"]], ticks: [[0.6, '0.6'], [1.5, '1.5'], [3, '3'], [6, '6 m']],
  note: 'Waves come in sets of 3&ndash;8 with lulls between; each wave&rsquo;s height is drawn around this value.', on: reSea });
slider(gW, { id: 'T', label: 'Swell period', min: 8, max: 20, step: 0.5, fmt: (v) => `${fm(v)} s`, on: reSea });
slider(gW, { id: 'N', label: 'Beach slope', min: 20, max: 100, step: 1, fmt: (v) => `1:${v}  (${fm(Math.atan(1 / v) * 180 / Math.PI, 2)}°)`, ticks: [[30, '1:30'], [45, '1:45']], on: reSea });
slider(gW, { id: 'angle', label: 'Swell angle to the shore', min: -30, max: 30, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${v}°`, note: 'The peel angle now comes out of the swell angle and the bed under each point of the crest (readout below).', on: reSea });
{
  const row = document.createElement('div'); row.className = 'inline';
  row.innerHTML = `<label for="in-bathy">Bathymetry</label><select id="in-bathy">${Object.entries(BATHY).map(([k, v]) => `<option value="${k}">${v}</option>`).join('')}</select>`;
  gW.appendChild(row);
  const s = row.querySelector('select'); s.value = st.bathy;
  s.addEventListener('change', () => { st.bathy = s.value; save(); seaDirty = true; camReset = true; });
}
slider(gW, { id: 'wind', label: 'Wind', min: -1, max: 1, step: 0.05, fmt: (v) => (Math.abs(v) < 0.05 ? 'calm' : v > 0 ? `offshore ${fm(v * 8, 0)} m/s` : `onshore ${fm(-v * 8, 0)} m/s`),
  ticks: [[-1, 'onshore'], [0, 'calm'], [1, 'offshore']], note: 'Offshore holds the lip up (later, more hollow, spray blown back off the crest); onshore crumbles it.', on: reSea });
{
  const row = document.createElement('div'); row.className = 'inline';
  row.innerHTML = `<label for="in-seed">Seed</label><input id="in-seed" type="number" min="0" max="99999" step="1" style="width:84px"><button id="nextbtn">Next wave</button>`;
  gW.appendChild(row);
  const s = row.querySelector('input'); s.value = st.seed;
  s.addEventListener('change', () => { st.seed = clamp(Math.round(+s.value || 0), 0, 99999); s.value = st.seed; save(); seaDirty = true; });
  row.querySelector('#nextbtn').addEventListener('click', () => nextWave());
}
slider(gW, { id: 'nuance', label: 'Wave-to-wave nuance', min: 0, max: 2, step: 0.05, fmt: (v) => `${fm(v, 2)}x`, on: reSea });
readout(gW, [['wave', 'This wave'], ['hw', 'Height at the camera'], ['cls', 'Section at the camera'], ['beta', 'Barrel strength &beta; / S0'], ['peel', 'Peel angle / speed'], ['secs', 'Along the crest']]);
{
  const row = document.createElement('div'); row.className = 'inline';
  row.innerHTML = `<div class="play"><button id="playbtn" aria-pressed="true">Pause</button><span class="stagename" id="stagename">-</span></div>`;
  gW.appendChild(row);
}
slider(gW, { id: 'stage', label: 'Stage of this wave at the camera', min: 0, max: 1, step: 0.001, fmt: () => stageText(), on: () => { scrub = true; } });
slider(gW, { id: 'speed', label: 'Playback speed', min: 0.05, max: 2, step: 0.05, fmt: (v) => `${fm(v, 2)}x real time` });

// Camera
const gC = group('Camera', 'drag, wheel, pinch');
const PRESETS = [['channel', 'Channel (3/4 view)'], ['wide', 'Whole crest'], ['tube', 'Inside the tube'], ['beach', 'From the beach'], ['behind', 'Behind the wave'], ['above', 'From above'], ['under', 'Underwater looking up']];
{
  const b = document.createElement('div'); b.className = 'btns';
  b.innerHTML = PRESETS.map(([k, lab]) => `<button data-p="${k}" aria-pressed="false">${lab}</button>`).join('');
  gC.appendChild(b);
  b.addEventListener('click', (e) => { const k = e.target.closest('button')?.dataset.p; if (k) setPreset(k); });
}
const camNote = document.createElement('div'); camNote.className = 'note'; gC.appendChild(camNote);
slider(gC, { id: 'scale', label: 'Render scale', min: 0.35, max: 1, step: 0.05, fmt: (v) => `${fm(v, 2)}x` });

// Light
const gL = group('Light', 'La Jolla 32.85°N 117.26°W');
{
  const row = document.createElement('div'); row.className = 'inline';
  row.innerHTML = `<label for="in-date">Date</label><input type="date" id="in-date">`;
  gL.appendChild(row);
  const di = row.querySelector('input'); di.value = st.date;
  di.addEventListener('change', () => { if (di.value) { st.date = di.value; save(); skyDirty = true; ui.dayf.upd(); } });
}
slider(gL, { id: 'dayf', label: 'Time of day', min: 0, max: 1, step: 0.001, fmt: () => timeText(), ticks: [[0, 'sunrise'], [0.5, 'noon'], [1, 'sunset']], on: () => { skyDirty = true; } });
slider(gL, { id: 'azoff', label: 'Sun azimuth offset', min: -90, max: 90, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${v}°`, on: () => { skyDirty = true; } });
slider(gL, { id: 'cloud', label: 'Cloud cover', min: 0, max: 1, step: 0.01, fmt: (v) => `${Math.round(v * 8)} oktas`, on: () => { skyDirty = true; } });
slider(gL, { id: 'haze', label: 'Haze (aerosol)', min: 0, max: 1, step: 0.01, fmt: (v) => `AOD ${fm(0.04 + v * 0.5, 2)}`, on: () => { skyDirty = true; } });
slider(gL, { id: 'ev', label: 'Exposure', min: -3, max: 3, step: 0.1, fmt: (v) => `${v > 0 ? '+' : ''}${fm(v)} EV` });

// Water, foam, particles
const gF = group('Water, foam and spray');
slider(gF, { id: 'foam', label: 'Foam amount', min: 0, max: 2, step: 0.05, fmt: (v) => `${fm(v, 2)}x` });
slider(gF, { id: 'life', label: 'Foam decay (lifetime)', min: 3, max: 60, step: 1, fmt: (v) => `${v} s`, note: 'How long the foam lasts once it is made: fresh foam is dense and white, then opens into lace with dark holes and drifting threads.' });
slider(gF, { id: 'bsize', label: 'Bubble size', min: 0.5, max: 2, step: 0.05, fmt: (v) => `${fm(v * 11, 0)} cm cells` });
slider(gF, { id: 'fq', label: 'Foam particles (GPU)', min: 0, max: 3, step: 1, fmt: (v) => (v ? `${FQ[v] / 1024 | 0}k` : 'off'), note: 'Foam blobs riding the surface from the lip landing, the collapse and the bore, and the bubble plume under it.', on: () => { partDirty = true; } });
slider(gF, { id: 'spray', label: 'Spray and mist', min: 0, max: 2, step: 0.05, fmt: (v) => `${fm(v, 2)}x` });
slider(gF, { id: 'pq', label: 'Spray particles (GPU)', min: 0, max: 4, step: 1, fmt: (v) => (v ? `${PQ[v] / 1024 | 0}k` : 'off'), note: 'Droplets off the lip, the touchdown plume, spit out of the closing tube and wind spray, simulated with WebGPU compute.', on: () => { partDirty = true; } });
slider(gF, { id: 'lip', label: 'Lip thickness bias', min: -2, max: 8, step: 0.1, fmt: (v) => `${v > 0 ? '+' : ''}${fm(v)} cm`, on: reSea });
slider(gF, { id: 'hue', label: 'Water colour', min: 0, max: 1, step: 0.01, fmt: (v) => (v < 0.33 ? 'green' : v < 0.66 ? 'green-blue' : 'blue') + ` ${fm(v, 2)}` });
slider(gF, { id: 'clarity', label: 'Clarity', min: 0.3, max: 3, step: 0.05, fmt: (v) => `${fm(1 / (0.09 / v + 0.035 / v), 1)} m e-fold (green)` });
slider(gF, { id: 'transl', label: 'Sun through the lip', min: 0, max: 2.5, step: 0.05, fmt: (v) => `${fm(v, 2)}x` });
slider(gF, { id: 'chop', label: 'Surface roughness / chop', min: 0, max: 1, step: 0.01, fmt: (v) => `${fm(v, 2)}` });

// Tide
const gT = group('Tide', 'NOAA 9410230 datums');
slider(gT, { id: 'tide', label: 'Tide level', min: -0.6, max: 2.4, step: 0.01, fmt: (v) => `${v >= 0 ? '+' : ''}${fm(v, 2)} m MLLW  (${fm(v * 3.281)} ft)`,
  ticks: [[0, 'MLLW'], [0.84, 'MSL'], [1.62, 'MHHW'], [2.2, 'king*']], note: 'MLLW 0, MSL +0.84 m, MHHW +1.62 m. Red/white stakes stand every 25 m across the beach, banded every 0.5 m above MLLW.', on: reSea });
{
  const f = document.createElement('div'); f.className = 'foot';
  f.innerHTML = `<p>Parametric mode: a closed-form section (body, cavity carved from it, lip ring, whitewater mound) swept along each crest with its state splined in z. Weak breakers are timed and sized from the fitted BEM model (barrel_params.json); strong barrels from an analytic overturning jet sized to La Jolla video measurements. Each crest point gets its own bed, height, onset and barrel strength, so the same wave barrels, closes out, spills and shoulders.</p>`;
  panel.appendChild(f);
}
$('playbtn').addEventListener('click', () => setPlaying(!playing));
function setPlaying(v) { playing = v; $('playbtn').textContent = v ? 'Pause' : 'Play'; $('playbtn').setAttribute('aria-pressed', v); }

// ------------------------------------------------------------------ sea and time
function buildSea() {
  const keepT = sea ? t : null;
  sea = makeSea(P, { H: st.H, T: st.T, N: st.N, tide: st.tide, wind: st.wind, angle: st.angle, bathy: st.bathy, seed: st.seed, nuance: st.nuance, lipBias: st.lip / 100 });
  if (keepT === null) { t = tbF(firstBig()) - 3.2 * sea.focus.Ts - 0.5; }
  { const si = $('in-seed'); if (si && +si.value !== st.seed) si.value = st.seed; }
  // the foam grid covers the surf zone: from outside the outermost break line to the shore, the whole crest
  { let xm = 1e9; for (let i = 0; i < NC; i++) xm = Math.min(xm, sea.ref.xb[i]);
    grid.x0 = xm - 35 - 8 * st.H; const x1 = sea.shoreX + 8; grid.dx = (x1 - grid.x0) / FGX; grid.z0 = -ZL; grid.dz = 2 * ZL / FGZ; }
  gridT = null;
  seaDirty = false; partDirty = true;   // new sea: the old spray goes
}
// the biggest wave of the first set: the page opens on a set wave, not a lull
function firstBig() {
  // prefer the first set wave that barrels at the camera section, so the page opens on a tube, not a shoulder
  const i = sea.focus.i;
  for (let m = 1; m < 60; m++) { const W = sea.wave(m); if (sea.seq.role[m].startsWith('set') && W.cls[i] === 0 && W.beta[i] >= 0.8) return m; }
  let n = 1; while (n < 40 && !sea.seq.role[n].startsWith('set')) n++; let b = n; while (n < 60 && sea.seq.role[n].startsWith('set')) { if (sea.seq.f[n] > sea.seq.f[b]) b = n; n++; } return b; }
const tbF = (n) => sea.wave(n).tb[sea.focus.i];
function curWave() {
  // the wave at the camera: the one whose break there is nearest (biased to show each wave's whole break and collapse)
  const n0 = Math.round((t - tbF(0)) / st.T); let b = n0, bd = 1e9;
  for (let n = n0 - 2; n <= n0 + 2; n++) { const d = Math.abs(t - tbF(n) - 0.15 * st.T); if (d < bd) { bd = d; b = n; } }
  return b;
}
window.__firstBig = () => firstBig();
function nextWave() { const n = curWave() + 1; t = tbF(n) - 3.2 * Math.sqrt(sea.wave(n).H[sea.focus.i] / G); }
function stageName(S, g) {
  if (S.tl < -1.0) return S.amp < 0.7 ? 'swell' : 'peaking';
  if (S.tl < 0) return 'steepening';
  if (g.cav < 0.05 && S.tl < S.td) return 'spilling';
  if (S.tl < 0.5 * S.td) return 'throw';
  if (S.tl < S.td) return 'tube';
  if (S.tl < S.td + 0.4 * S.tc) return 'touchdown';
  if (S.tl < S.td + S.tc + 2) return 'collapse';
  return S.amp > 0.05 ? 'whitewater bore' : 'swash';
}
function stageText() { if (!sea) return '-'; const W = sea.wave(nCur); return `t = ${fm(t - W.tb[sea.focus.i], 2)} s from the break at the camera`; }
function doy() { const d = new Date(st.date + 'T12:00:00'); const s = new Date(d.getFullYear(), 0, 1); return Math.round((d - s) / 864e5) + 1; }
function timeText() {
  const [r, s] = dayLength(doy()); const h = r - 0.2 + (s - r + 0.4) * st.dayf;
  const dst = isDST(new Date(st.date + 'T12:00:00'));
  return `${fmtClock(clockFromSolar(h, doy(), dst))} ${dst ? 'PDT' : 'PST'}  (solar ${fmtClock(h)})`;
}

// ------------------------------------------------------------------ camera
const cam = { preset: 'channel', mode: 'orbit', anchor: 'world', tgt: [0, 0, 0], yaw: 0, pitch: 0, dist: 10, eye: [0, 0, 0], fov: 50, ride: null };
const dirOf = (y, p) => [Math.cos(p) * Math.cos(y), Math.sin(p), Math.cos(p) * Math.sin(y)];
function aimAt(v) { const l = Math.hypot(...v); cam.yaw = Math.atan2(v[2], v[0]); cam.pitch = Math.asin(v[1] / l); }
function focusPt() { const f = sea.focus; return [f.xb + sea.c * 0.75 * f.td * f.Ts, 0, f.z]; }
function anchor() {
  if (cam.anchor === 'world') return cam.wpt;
  // ride: with the wave at the camera, at the focus section
  const W = sea.wave(nCur), st0 = stateAt(sea, W, sea.focus.i, t);
  return [st0.X, 0, sea.focus.z];
}
function setPreset(k) {
  const H = st.H, f = sea.focus, pd = f.pdir;
  cam.preset = k;
  document.querySelectorAll('[data-p]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.p === k));
  const fp = focusPt();
  if (k === 'channel') { Object.assign(cam, { mode: 'orbit', anchor: 'world', wpt: fp, tgt: [0, 0.45 * H, 0], dist: 5 * H + 8, fov: 50 }); aimAt([0.3, 0.2, 0.9 * pd]); }
  if (k === 'wide') { Object.assign(cam, { mode: 'orbit', anchor: 'world', wpt: [f.xb, 0, 0], tgt: [0, 0.5 * H, 0], dist: 95 + 10 * H, fov: 50 }); aimAt([0.75, 0.42, 0.35 * pd]); }
  if (k === 'behind') { Object.assign(cam, { mode: 'orbit', anchor: 'world', wpt: fp, tgt: [0, 0.5 * H, 0], dist: 8 * H + 8, fov: 50 }); aimAt([-1, 0.2, 0.3 * pd]); }
  if (k === 'above') { Object.assign(cam, { mode: 'orbit', anchor: 'world', wpt: [f.xb, 0, f.z * 0.5], tgt: [0, 0, 0], dist: 14 * H + 60, fov: 50 }); aimAt([0.3, 1.0, 0.25]); }
  if (k === 'beach') {
    const xe = sea.shoreX + 2.4 * st.N * 0.5 + 6, ye = 2.4 - st.tide + 1.7;
    Object.assign(cam, { mode: 'look', anchor: 'world', wpt: [0, 0, 0], eye: [xe, ye, f.z + 30], fov: 30 });
    aimAt([fp[0] - xe, 0.4 * H - ye, f.z - (f.z + 30)]);
  }
  if (k === 'tube') {
    // in the wave's frame at the focus section, inside the cavity as it is just before touchdown
    const W = sea.wave(nCur); const S = sampleS(sea, W, f.i, W.tb[f.i] + 0.85 * W.td[f.i] * Math.sqrt(W.H[f.i] / G));
    const g = secGeom({ ...S, tl: 0.85 * S.td });
    const Hh = W.H[f.i];
    Object.assign(cam, { mode: 'look', anchor: 'ride', eye: [(g.cu - 0.25 * g.a) * Hh, (g.cv - 0.15 * g.bu) * Hh, -pd * 0.6 * Hh], fov: 88 });
    aimAt([0.18, 0.02, pd]);
  }
  if (k === 'under') {
    Object.assign(cam, { mode: 'look', anchor: 'world', wpt: [0, 0, 0], eye: [fp[0] + 0.5 * H, Math.min(-0.5, -0.4 * sea.focus.H), f.z - 2 * pd], fov: 88 });
    aimAt([-0.6 * H, 1.2 * H, 0.8 * pd]);
  }
  camNote.textContent = ({ tube: 'Rides with the wave at the camera section, inside the cavity.', beach: 'Fixed on the sand: the sets roll in past the stakes.', wide: 'One crest from end to end: barrel on the bar, closeout, spill over the channel, shoulder.' })[k] || 'Fixed over the best barrel section of this bathymetry; the waves roll through it.';
}
function camera() {
  const o = anchor();
  let eye, fwd;
  if (cam.mode === 'orbit') { const d = dirOf(cam.yaw, cam.pitch); eye = [0, 1, 2].map((i) => o[i] + cam.tgt[i] + d[i] * cam.dist); fwd = d.map((v) => -v); }
  else { eye = [0, 1, 2].map((i) => o[i] + cam.eye[i]); fwd = dirOf(cam.yaw, cam.pitch); }
  let right = [-fwd[2], 0, fwd[0]]; const rl = Math.hypot(...right) || 1; right = right.map((v) => v / rl);
  const up = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]];
  return { eye, fwd, right, up };
}
const cv = $('cv');
const pts = new Map(); let pinch0 = 0;
cv.addEventListener('pointerdown', (e) => { try { cv.setPointerCapture(e.pointerId); } catch (err) { /* synthetic */ } pts.set(e.pointerId, [e.clientX, e.clientY]); if (pts.size === 2) { const [a, b] = [...pts.values()]; pinch0 = Math.hypot(a[0] - b[0], a[1] - b[1]); } });
cv.addEventListener('pointermove', (e) => {
  if (!pts.has(e.pointerId)) return;
  const p = pts.get(e.pointerId), dx = e.clientX - p[0], dy = e.clientY - p[1];
  pts.set(e.pointerId, [e.clientX, e.clientY]);
  if (pts.size === 2) { const [a, b] = [...pts.values()]; const d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch0 > 0) zoom(Math.log(pinch0 / d) * 800); pinch0 = d; return; }
  const k = cam.mode === 'orbit' ? 0.006 : 0.0035 * cam.fov / 60;
  if (cam.mode === 'orbit') { cam.yaw += dx * k; cam.pitch = clamp(cam.pitch + dy * k, -0.35, 1.52); }
  else { cam.yaw += dx * k; cam.pitch = clamp(cam.pitch - dy * k, -1.4, 1.4); }
});
const upE = (e) => { pts.delete(e.pointerId); pinch0 = 0; };
cv.addEventListener('pointerup', upE); cv.addEventListener('pointercancel', upE);
cv.addEventListener('wheel', (e) => { e.preventDefault(); zoom(e.deltaY); }, { passive: false });
function zoom(d) {
  if (cam.mode === 'orbit') cam.dist = clamp(cam.dist * Math.exp(d * 0.0012), 1.5, 900);
  else cam.fov = clamp(cam.fov * Math.exp(d * 0.0008), 12, 115);
}

// ------------------------------------------------------------------ WebGPU
let device, ctx, fmt, scenePipe, skyPipe, compPipe, spawnPipe, simPipe, partPipe, foamPipe;
let ubuf, skyBuf, cubuf, wvBuf, whBuf, emBuf, paBuf = null, skyTex, hdrTex, depTex, sampW;
let bindScene, bindSky, bindComp, bindSpawn, bindSim, bindPart, NP = 0, NF = 0;
// foam grid: two rgba32float textures (ping-pong), one scene bind group per texture
const FGX = phone ? 512 : 1024, FGZ = phone ? 256 : 512;
let fgTex = [], bindFoam = [], bindScenes = [], fgCur = 0, gridT = null, gridSeed = 0, nCurW = 0, nPrevW = 0;
const grid = { x0: 0, z0: -90, dx: 0.1, dz: 0.35 };
let tq = null, tqRes, tqRead, tqBusy = false, gpuMs = 0;
const U = new Float32Array(128);
const MAXE = 2048;
const EMD = new Float32Array(MAXE * 16);
// wave rows: slots 0..MAXW-1 the waves now, MAXW..2 MAXW-1 the same waves one grid step ago
const WVD = new Float32Array(2 * MAXW * NC * 12), WHD = new Float32Array(2 * MAXW * 8);
function fail(msg) { $('loading').hidden = true; $('nogpu').hidden = false; $('nogpuwhy').textContent = msg; }
async function initGPU() {
  if (!navigator.gpu) { fail('navigator.gpu is not available in this browser.'); return false; }
  const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null);
  if (!ad) { fail('No WebGPU adapter was found (the GPU may be blocklisted or WebGPU turned off).'); return false; }
  const feats = ad.features.has('timestamp-query') ? ['timestamp-query'] : [];
  const lim = { maxStorageBufferBindingSize: Math.min(ad.limits.maxStorageBufferBindingSize, 1 << 27), maxBufferSize: Math.min(ad.limits.maxBufferSize, 1 << 27) };
  device = await ad.requestDevice({ requiredFeatures: feats, requiredLimits: lim }).catch((e) => { fail('requestDevice failed: ' + e.message); return null; });
  if (!device) return false;
  device.lost.then((i) => { if (i.reason !== 'destroyed') fail('The GPU device was lost: ' + i.message); });
  device.addEventListener('uncapturederror', (e) => { console.error('WebGPU error:', e.error.message); });
  ctx = cv.getContext('webgpu'); fmt = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format: fmt, alphaMode: 'opaque' });
  const mk = async (code, label) => {
    const m = device.createShaderModule({ code, label });
    const info = await m.getCompilationInfo();
    const errs = info.messages.filter((x) => x.type === 'error');
    if (errs.length) { const tx = errs.map((x) => `${label}:${x.lineNum}:${x.linePos} ${x.message}`).join('\n'); console.error(tx); throw new Error(tx); }
    return m;
  };
  const [sm, km, cm, spm, sim, pm, fcm] = await Promise.all([mk(SCENE_P, 'scene'), mk(SKY_WGSL, 'sky'), mk(COMPOSITE, 'composite'), mk(PSPAWN_CS, 'spawn'), mk(PSIM_CS, 'psim'), mk(PRENDER, 'prender'), mk(FOAM_CS, 'foam')]);
  foamPipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: fcm, entryPoint: 'main' } });
  scenePipe = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: sm, entryPoint: 'vs' }, fragment: { module: sm, entryPoint: 'fs', targets: [{ format: 'rgba16float' }, { format: 'rgba16float' }] }, primitive: { topology: 'triangle-list' } });
  skyPipe = device.createRenderPipeline({ layout: 'auto', vertex: { module: km, entryPoint: 'vs' }, fragment: { module: km, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] }, primitive: { topology: 'triangle-list' } });
  compPipe = device.createRenderPipeline({ layout: 'auto', vertex: { module: cm, entryPoint: 'vs' }, fragment: { module: cm, entryPoint: 'fs', targets: [{ format: fmt }] }, primitive: { topology: 'triangle-list' } });
  spawnPipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: spm, entryPoint: 'main' } });
  simPipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: sim, entryPoint: 'main' } });
  const add = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' };
  partPipe = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module: pm, entryPoint: 'vs' }, fragment: { module: pm, entryPoint: 'fs', targets: [{ format: 'rgba16float', blend: { color: add, alpha: add } }] }, primitive: { topology: 'triangle-list' } });
  ubuf = device.createBuffer({ size: U.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  skyBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  cubuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  wvBuf = device.createBuffer({ size: WVD.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  whBuf = device.createBuffer({ size: WHD.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  emBuf = device.createBuffer({ size: EMD.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  skyTex = device.createTexture({ size: [512, 256], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
  sampW = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'clamp-to-edge' });
  for (let k = 0; k < 2; k++) fgTex.push(device.createTexture({ size: [FGX, FGZ], format: 'rgba32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING }));
  for (let k = 0; k < 2; k++) {
    bindScenes.push(device.createBindGroup({ layout: scenePipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: ubuf } }, { binding: 1, resource: { buffer: wvBuf } }, { binding: 2, resource: { buffer: whBuf } },
      { binding: 3, resource: skyTex.createView() }, { binding: 4, resource: sampW }, { binding: 5, resource: fgTex[k].createView() }] }));
    bindFoam.push(device.createBindGroup({ layout: foamPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: ubuf } }, { binding: 1, resource: { buffer: wvBuf } }, { binding: 2, resource: { buffer: whBuf } },
      { binding: 3, resource: fgTex[k].createView() }, { binding: 4, resource: fgTex[1 - k].createView() }] }));
  }
  bindSky = device.createBindGroup({ layout: skyPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: skyBuf } }] });
  if (device.features.has('timestamp-query')) {
    tq = device.createQuerySet({ type: 'timestamp', count: 2 });
    tqRes = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    tqRead = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }
  return true;
}
function makeParticles() {
  NP = PQ[st.pq] || 0; NF = FQ[st.fq] || 0;
  if (paBuf) { paBuf.destroy(); paBuf = null; }
  if (NP + NF) {
    paBuf = device.createBuffer({ size: (NP + NF) * 32, usage: GPUBufferUsage.STORAGE });
    bindSpawn = device.createBindGroup({ layout: spawnPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: ubuf } }, { binding: 1, resource: { buffer: paBuf } }, { binding: 2, resource: { buffer: emBuf } }] });
    bindSim = device.createBindGroup({ layout: simPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: ubuf } }, { binding: 1, resource: { buffer: paBuf } }, { binding: 2, resource: { buffer: wvBuf } }, { binding: 3, resource: { buffer: whBuf } }] });
  }
  bindPart = null; partDirty = false; ring = 0; ringF = 0;
}
let tw = 0, th = 0;
function sizeTargets(w, h) {
  if (w === tw && h === th) return;
  tw = w; th = h;
  if (hdrTex) { hdrTex.destroy(); depTex.destroy(); }
  hdrTex = device.createTexture({ size: [w, h], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
  depTex = device.createTexture({ size: [w, h], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
  bindComp = device.createBindGroup({ layout: compPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: cubuf } }, { binding: 1, resource: hdrTex.createView() }] });
  bindPart = null;
}
let sunL = [0, 1, 0], sunC = [1, 1, 1], amb = [0.1, 0.1, 0.1], expo = 1;
function updateSky() {
  const [r, s] = dayLength(doy()); const h = r - 0.2 + (s - r + 0.4) * st.dayf;
  sunL = sunWorld(h, doy(), st.azoff);
  const c0 = sunColour(sunL, st.haze);
  amb = skyAmbient(sunL, st.haze, st.cloud, c0);
  const dim = sunDim(st.cloud); sunC = c0.map((v) => v * dim);
  const seed = [0.37 + doy() * 0.131 % 7, 0.71 + doy() * 0.057 % 5];
  device.queue.writeBuffer(skyBuf, 0, new Float32Array([...sunL, 0, st.haze, st.cloud, seed[0], seed[1], ...c0, 0, ...amb, 0]));
  const enc = device.createCommandEncoder();
  const p = enc.beginRenderPass({ colorAttachments: [{ view: skyTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
  p.setPipeline(skyPipe); p.setBindGroup(0, bindSky); p.draw(3); p.end();
  device.queue.submit([enc.finish()]);
  const lum = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  expo = 0.85 / Math.max(lum(sunC) * Math.max(sunL[1], 0.08) + lum(amb) * 1.2, 0.16);
  skyDirty = false;
}

// ------------------------------------------------------------------ emitters (CPU, from the section geometry)
let ring = 0, ringF = 0, spawnAcc = 0;
// feathers: the spray off a lip or a crest comes off in separate plumes along the crest, changing second to second
const hsh = (n) => { const x = Math.sin(n * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };
const vn1 = (x) => { const i = Math.floor(x), f = x - i, u = f * f * (3 - 2 * f); return hsh(i) * (1 - u) + hsh(i + 1) * u; };
const feather = (z, n) => clamp((vn1(z / 2.2 + n * 13.1) * 0.6 + vn1(z / 0.9 + t * 1.1 + n * 5.3 + 50) * 0.4 - 0.42) * 4, 0, 1) * 1.5;
function buildEmitters(waves, dt) {
  let ne = 0, total = 0;
  if (!(NP + NF) || dt <= 0) return { ne, total, nS: 0 };
  const q = (NP / 524288) * st.spray, qf = (NF / 65536) * Math.min(st.foam, 1.5), wv = st.wind * 8, lf = st.life / 20;
  const FE = [];
  const push = (p0, p1, v, spread, kind, size, life, jit, rate) => {
    if (kind >= 4) { if (NF) FE.push([p0, p1, v, spread, kind, size, life, jit, rate]); return; }
    if (ne >= MAXE || !NP) return;
    const cnt = Math.floor(rate * q * dt + Math.random());
    if (cnt <= 0) return;
    const o = ne * 16;
    EMD.set([p0[0], p0[1], p0[2], total, p1[0], p1[1], p1[2], cnt, v[0], v[1], v[2], spread, kind, size, life, jit], o);
    total += cnt; ne++;
  };
  const stride = 3;
  for (const W of waves) {
    for (let i = 0; i + stride < NC; i += stride) {
      const S = sampleS(sea, W, i, t), S1 = sampleS(sea, W, i + stride, t);
      if (S.amp < 0.05 || S.tl < -2.5) continue;
      const g = secGeom(S), g1 = secGeom(S1), H = S.H, cb = sea.c, dz = Math.abs(S1.z - S.z), sq = Math.sqrt(G * H);
      const wp = (gg, SS, uv) => [SS.X + uv[0] * SS.H, uv[1] * SS.H, SS.z];
      const fe = feather(S.z, W.n);
      // spray off the throwing lip (droplets and a little mist), in feathers
      if (g.cav > 0.2 && g.tau > 0.15 && g.post < 0.05) {
        const r = 2600 * H * dz * S.be * (0.3 + fe);
        push(wp(g, S, g.tip), wp(g1, S1, g1.tip), [cb * 1.05, -0.6 * sq * g.tau, 0], 0.22, 0, 0.6, 1.4, 0.06 * H, r);
        push(wp(g, S, g.tip), wp(g1, S1, g1.tip), [cb * 0.9 - wv * 0.3, 0.3 * sq, 0], 0.4, 1, 0.5, 2.5, 0.1 * H, r * 0.04);
      }
      // the touchdown plume and splash-up: a burst, taller and wider than before
      const land = S.tl > S.td - 0.1 && S.tl < S.td + 0.7 * S.tc && S.be > 0.25;
      if (land) {
        const r = 12000 * H * dz * S.be;
        push(wp(g, S, g.imp), wp(g1, S1, g1.imp), [cb * 0.55, 1.6 * sq, 0], 0.55, 0, 0.7, 1.8, 0.18 * H, r);
        push(wp(g, S, g.imp), wp(g1, S1, g1.imp), [cb * 0.4 - wv * 0.2, 0.9 * sq, 0], 0.6, 1, 0.8, 3.5, 0.25 * H, r * 0.035);
      }
      // spray thrown up over the collapsing whitewater, then off the rolling bore
      if (g.post > 0.05 && g.bore < 0.5 && g.mh > 0.3 * g.A && S.be > 0.25) {
        push(wp(g, S, [g.mu - 0.1 * g.mw, 0.72 * g.mh]), wp(g1, S1, [g1.mu - 0.1 * g1.mw, 0.72 * g1.mh]), [cb * 0.75, 0.9 * sq, 0], 0.55, 0, 0.6, 1.6, 0.25 * H, 2400 * H * dz * S.be * (1 - g.bore));
      }
      if (g.bore > 0.02 && g.mh > 0.12 * g.A) {
        const r = 1500 * H * dz * (1 - g.bore) * (g.mh / Math.max(g.A, 0.05));
        push(wp(g, S, [g.mu + 0.3 * g.mw, 0.8 * g.mh]), wp(g1, S1, [g1.mu + 0.3 * g1.mw, 0.8 * g1.mh]), [cb * 0.95, 0.5 * sq, 0], 0.6, 0, 0.45, 1.0, 0.15 * H, r);
        push(wp(g, S, [g.mu + 0.1 * g.mw, 0.9 * g.mh]), wp(g1, S1, [g1.mu + 0.1 * g1.mw, 0.9 * g1.mh]), [cb * 0.8 - wv * 0.3, 0.5, 0], 0.5, 1, 0.8, 2.5, 0.2 * H, r * 0.015);
      }
      // spit: the closing tube blows spray out along the crest, toward the open end
      if (g.post > 0.2 && g.post < 0.9 && S.be > 0.45) {
        const pdir = W.pdir[i];
        push(wp(g, S, [g.cu, g.cv]), wp(g1, S1, [g1.cu, g1.cv]), [cb * 0.6, 0.15 * sq, pdir * 1.7 * cb], 0.25, 2, 0.6, 1.2, 0.1 * H, 3500 * H * dz * S.be);
      }
      // wind spray off the crest as it pitches (offshore: blown back; onshore: forward), as separate feathers
      if (Math.abs(st.wind) > 0.08 && S.tl > -1.5 && S.tl < S.td && S.amp > 0.7 && fe > 0.01) {
        push(wp(g, S, [g.uc + 0.05, g.A]), wp(g1, S1, [g1.uc + 0.05, g1.A]), [cb * 0.6 - wv * 1.1, 1.2 + Math.abs(wv) * 0.15, 0], 0.35, 3, 0.6, 2.2, 0.05 * H, 550 * H * dz * Math.abs(st.wind) * fe);
      }
      // mist rising off the whitewater
      if (g.mh > 0.3 * g.A && g.bore < 0.7) {
        push(wp(g, S, [g.mu - 0.2 * g.mw, g.mh * 0.9]), wp(g1, S1, [g1.mu - 0.2 * g1.mw, g1.mh * 0.9]), [cb * 0.7 - wv * 0.2, 0.6, 0], 0.5, 1, 0.9, 3.0, 0.3 * H, 120 * H * dz);
      }
      // foam blobs where the lip lands and along the roller toe; bubbles driven under the impact and the roller
      if (land) {
        push(wp(g, S, g.imp), wp(g1, S1, g1.imp), [0, 0, 0], 0.7, 4, 0.8, 6 * lf, 0.2 * H, 260 * H * dz * S.be);
        push(wp(g, S, [g.imp[0], -0.45]), wp(g1, S1, [g1.imp[0], -0.45]), [0, 0, 0], 0.3, 5, 0.7, 3, 0.35 * H, 500 * H * dz * S.be);
      }
      if (g.mh > 0.15 * g.A) {
        const k = g.mh / Math.max(g.A, 0.05);
        push(wp(g, S, [g.mu + 0.8 * g.mw, 0.02]), wp(g1, S1, [g1.mu + 0.8 * g1.mw, 0.02]), [0, 0, 0], 0.5, 4, 0.6, 7 * lf, 0.25 * H, 120 * H * dz * k);
        push(wp(g, S, [g.mu, -0.3]), wp(g1, S1, [g1.mu, -0.3]), [0, 0, 0], 0.3, 5, 0.6, 2.5, 0.3 * H, 200 * H * dz * k * (1 - g.bore));
      }
    }
  }
  const cap = Math.floor(NP / 90);
  if (total > cap) { const k = cap / total; let acc = 0; for (let e = 0; e < ne; e++) { const c = Math.floor(EMD[e * 16 + 7] * k); EMD[e * 16 + 3] = acc; EMD[e * 16 + 7] = c; acc += c; } total = acc; }
  const nS = total;
  // the foam ring: its own emitters after the spray's, capped so a blob lives out its life before its slot is reused
  let tf = 0; const f0 = ne;
  for (const [p0, p1, v, spread, kind, size, life, jit, rate] of FE) {
    if (ne >= MAXE) break;
    const cnt = Math.floor(rate * qf * dt + Math.random());
    if (cnt <= 0) continue;
    EMD.set([p0[0], p0[1], p0[2], total + tf, p1[0], p1[1], p1[2], cnt, v[0], v[1], v[2], spread, kind, size, life, jit], ne * 16);
    tf += cnt; ne++;
  }
  const capF = Math.max(1, Math.floor(NF / 500));
  if (tf > capF) { const k = capF / tf; let acc = 0; for (let e = f0; e < ne; e++) { const c = Math.floor(EMD[e * 16 + 7] * k); EMD[e * 16 + 3] = total + acc; EMD[e * 16 + 7] = c; acc += c; } tf = acc; }
  return { ne, total: total + tf, nS, nF: tf };
}

// ------------------------------------------------------------------ frame
let last = performance.now(), frames = 0, fpsT = last, fps = 0, frameNo = 0, simT = 0, lastWaves = [];
function hud(waves) {
  const f = sea.focus, W = sea.wave(nCur), S = sampleS(sea, W, f.i, t), g = secGeom(S);
  const name = stageName(S, g);
  $('stagename').textContent = name;
  const cls = CLS[W.cls[f.i]];
  // the crest sections of this wave, |z| < 80 m
  const runs = []; let prev = -1, z0 = 0;
  for (let i = 0; i < NC; i++) { if (Math.abs(W.z[i]) > 80) continue; const c = W.cls[i]; if (c !== prev) { if (prev >= 0) runs.push([prev, z0, W.z[i]]); prev = c; z0 = W.z[i]; } }
  if (prev >= 0) runs.push([prev, z0, 80]);
  const big = runs.filter((r) => r[2] - r[1] > 6).map((r) => `${CLS[r[0]]} ${fm(r[2] - r[1], 0)} m`).join(', ');
  const vp = sea.c / Math.max(Math.tan(W.alpha[f.i] * Math.PI / 180), 0.05);
  setR('wave', `#${nCur} (${W.role})`);
  setR('hw', `${fm(W.H[f.i], 2)} m  (${fm(W.fn, 2)} Hs)`);
  setR('cls', cls, cls === 'barrel');
  setR('beta', `${fm(W.beta[f.i], 2)} / ${fm(W.S0[f.i], 3)}`);
  setR('peel', `${fm(W.alpha[f.i], 0)}° / ${vp > 60 ? '>60' : fm(vp, 1)} m/s`);
  setR('secs', big || '-');
  $('hud').innerHTML = `<span class="chip">stage <em>${name}</em></span><span class="chip">wave #${nCur} ${W.role} &middot; ${fm(W.H[f.i], 1)} m</span><span class="chip">${cls} &beta; ${fm(W.beta[f.i], 2)}</span><span class="chip">${waves.length} waves in</span>`;
}
// rows of the waves in flight at wave time tw into slots 0..; the previous rows move to the second half first
function advanceRows(tw) {
  WVD.copyWithin(MAXW * NC * 12, 0, MAXW * NC * 12); WHD.copyWithin(MAXW * 8, 0, MAXW * 8); nPrevW = nCurW;
  const waves = activeWaves(sea, tw);
  WHD.fill(0, 0, MAXW * 8);
  waves.forEach((W, k) => {
    waveRows(sea, W, tw, WVD, k * NC);
    let xmin = 1e9, xmax = -1e9, hmax = 0;
    for (let i = 0; i < NC; i++) { const X = WVD[(k * NC + i) * 12]; xmin = Math.min(xmin, X); xmax = Math.max(xmax, X); hmax = Math.max(hmax, W.H[i]); }
    WHD.set([-ZL, 2 * ZL / (NC - 1), xmin - 7.5 * hmax, xmax + 6.5 * hmax, 1, hmax, W.n, 0], k * 8);
  });
  nCurW = waves.length;
  return waves;
}
// the sea constants every shader reads (the wave count, the bed, the foam grid and its step)
function seaU(reset, gdt) {
  U.set([st.H, sea.c, sea.s, sea.shoreX], 32);
  U.set([nCurW, ZL, st.tide, st.lip / 100], 36);
  U[56] = sea.focus.xb; U[58] = sea.B.n;
  U.set(sea.B.f.flat ? sea.B.f.flat() : sea.B.f, 68);
  U.set([grid.x0, grid.z0, grid.dx, grid.dz], 116);
  U.set([FGX, FGZ, st.life, st.bsize], 120);
  U.set([reset ? 1 : 0, nPrevW, gdt, gridSeed], 124);
}
function foamPass(enc, reset, gdt) {
  const cp = enc.beginComputePass();
  cp.setPipeline(foamPipe); cp.setBindGroup(0, bindFoam[fgCur]); cp.dispatchWorkgroups(Math.ceil(FGX / 8), Math.ceil(FGZ / 8)); cp.end();
  fgCur = 1 - fgCur;
}
// bring the foam grid to wave time tt from scratch: start dur seconds before, step at 0.1 s
function warmGrid(tt, dur) {
  let tw = tt - dur, first = true;
  gridSeed = (gridSeed + 1.37) % 97;
  while (true) {
    const d = first ? 0 : Math.min(0.1, tt - tw); tw += d;
    advanceRows(tw); if (first) advanceRows(tw);
    U.fill(0); seaU(first, d);
    device.queue.writeBuffer(ubuf, 0, U); device.queue.writeBuffer(wvBuf, 0, WVD); device.queue.writeBuffer(whBuf, 0, WHD);
    const enc = device.createCommandEncoder(); foamPass(enc, first, d); device.queue.submit([enc.finish()]);
    first = false;
    if (tw >= tt - 1e-6) break;
  }
  gridT = tt;
}
function render(now, dtOver) {
  const dt = dtOver !== undefined ? dtOver : Math.min(0.1, (now - last) / 1000); last = now; simT += dt;
  if (seaDirty) { const first = !sea; buildSea(); if (first || camReset) { setPreset(cam.preset); camReset = false; } else setPreset(cam.preset); }
  if (skyDirty) updateSky();
  if (partDirty) makeParticles();
  const sdt = playing && !scrub ? dt * st.speed : 0;
  const scrub0 = scrub;
  if (scrub) { const W = sea.wave(nCur); t = W.tb[sea.focus.i] + (st.stage - 0.35) * st.T; scrub = false; }
  t += sdt;
  const nNew = curWave();
  if (nNew !== nCur) { nCur = nNew; if (cam.anchor === 'ride') setPreset(cam.preset); }
  if (playing || sdt) { const W = sea.wave(nCur); st.stage = clamp((t - W.tb[sea.focus.i]) / st.T + 0.35, 0, 1); ui.stage.inp.value = st.stage; ui.stage.upd(); }
  // waves
  // the foam grid follows wave time: one step per frame, or a warm start after a jump (seek, scrub, new sea)
  let gstep = 0, waves;
  if (gridT === null || Math.abs(t - sdt - gridT) > 1e-4) { warmGrid(t, scrub0 ? 6 : 14); waves = activeWaves(sea, t); }
  else { waves = advanceRows(t); if (sdt > 0) { gstep = sdt; gridT = t; } }
  lastWaves = waves;
  device.queue.writeBuffer(wvBuf, 0, WVD);
  device.queue.writeBuffer(whBuf, 0, WHD);
  const em = buildEmitters(waves, sdt);
  if (em.ne) device.queue.writeBuffer(emBuf, 0, EMD, 0, em.ne * 16);
  // size
  const r = $('stage').getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(64, Math.round(r.width * dpr * st.scale)), h = Math.max(64, Math.round(r.height * dpr * st.scale));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  sizeTargets(w, h);
  if (!bindPart && NP + NF) bindPart = device.createBindGroup({ layout: partPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: ubuf } }, { binding: 1, resource: { buffer: paBuf } }, { binding: 2, resource: depTex.createView() }, { binding: 3, resource: { buffer: wvBuf } }, { binding: 4, resource: { buffer: whBuf } }] });
  const c = camera();
  const thf = Math.tan(cam.fov * Math.PI / 360);
  U.fill(0);
  U.set([w, h, simT, frameNo++], 0);
  U.set([...c.eye, thf], 4); U.set([...c.fwd, w / h], 8); U.set([...c.right, window.__secX || 0], 12); U.set([...c.up, window.__secSpan || 10], 16);
  U.set([...sunL, 4000], 20); U.set([...sunC, 0], 24); U.set([...amb, 0], 28);
  seaU(false, gstep);
  U.set([st.foam, st.spray, st.transl, st.chop], 40);
  U.set([st.clarity, st.hue, expo * Math.pow(2, st.ev), st.haze], 44);
  U.set([st.cloud, sea.focus.z + 34, st.wind, window.__dbg || 0], 48);
  U.set([NF, ringF, sdt, NP], 52);
  U.set([sea.focus.xb, em.nS || 0, sea.B.n, 1], 56);
  U.set([em.ne, em.total, ring, frameNo], 60);
  U.set([-st.wind * 8, 0, 0, 0], 64);
  device.queue.writeBuffer(ubuf, 0, U);
  device.queue.writeBuffer(cubuf, 0, new Float32Array([expo * Math.pow(2, st.ev), frameNo % 97, 0, 0]));
  const enc = device.createCommandEncoder();
  const timed = tq && !tqBusy && frameNo % 15 === 0;
  {
    const cp = enc.beginComputePass(timed ? { timestampWrites: { querySet: tq, beginningOfPassWriteIndex: 0 } } : {});
    if (gstep > 0) { cp.setPipeline(foamPipe); cp.setBindGroup(0, bindFoam[fgCur]); cp.dispatchWorkgroups(Math.ceil(FGX / 8), Math.ceil(FGZ / 8)); fgCur = 1 - fgCur; }
    if (NP + NF) {
      if (em.total > 0) { cp.setPipeline(spawnPipe); cp.setBindGroup(0, bindSpawn); cp.dispatchWorkgroups(Math.ceil(em.total / 64)); }
      cp.setPipeline(simPipe); cp.setBindGroup(0, bindSim); cp.dispatchWorkgroups(Math.ceil((NP + NF) / 256));
    }
    cp.end();
  }
  ring = (ring + (em.nS || 0)) % Math.max(NP, 1); ringF = (ringF + (em.nF || 0)) % Math.max(NF, 1);
  const sd = { colorAttachments: [{ view: hdrTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }, { view: depTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [1e4, 0, 0, 0] }] };
  const p = enc.beginRenderPass(sd);
  p.setPipeline(scenePipe); p.setBindGroup(0, bindScenes[fgCur]); p.draw(3); p.end();
  if (NP + NF && bindPart) {
    const pp = enc.beginRenderPass({ colorAttachments: [{ view: hdrTex.createView(), loadOp: 'load', storeOp: 'store' }] });
    pp.setPipeline(partPipe); pp.setBindGroup(0, bindPart); pp.draw(6, NP + NF); pp.end();
  }
  const cd = { colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] };
  if (timed) cd.timestampWrites = { querySet: tq, endOfPassWriteIndex: 1 };
  const q = enc.beginRenderPass(cd);
  q.setPipeline(compPipe); q.setBindGroup(0, bindComp); q.draw(3); q.end();
  if (timed) { enc.resolveQuerySet(tq, 0, 2, tqRes, 0); enc.copyBufferToBuffer(tqRes, 0, tqRead, 0, 16); }
  device.queue.submit([enc.finish()]);
  if (timed) {
    tqBusy = true;
    tqRead.mapAsync(GPUMapMode.READ).then(() => { const tt = new BigInt64Array(tqRead.getMappedRange()); const ms = Number(tt[1] - tt[0]) / 1e6; tqRead.unmap(); if (ms > 0 && ms < 1000) gpuMs = gpuMs ? gpuMs * 0.7 + ms * 0.3 : ms; tqBusy = false; }).catch(() => { tqBusy = false; });
  }
  frames++;
  if (now - fpsT > 500) { fps = frames * 1000 / (now - fpsT); frames = 0; fpsT = now; $('stat').textContent = `${fm(fps, 0)} fps${gpuMs ? `  GPU ${fm(gpuMs, 1)} ms` : ''}  ${w}x${h}  ${NP ? (NP / 1024 | 0) + 'k spray' : 'no spray'}${NF ? ' + ' + (NF / 1024 | 0) + 'k foam' : ''}`; hud(waves); }
}
const pz = autoPause({ onResume: () => { last = performance.now(); } });
function frame(now) { if (!window.__hold) render(now); pz.raf(frame); }

(async () => {
  try {
    $('loadmsg').textContent = 'starting WebGPU';
    if (!(await initGPU())) return;
    $('loadmsg').textContent = 'fitted barrel model';
    P = await loadParams('barrel_params.json');
    buildSea(); updateSky(); makeParticles();
    setPreset('channel'); camReset = false;
    ui.dayf.upd(); ui.stage.upd();
    $('loading').hidden = true;
    window.__lab = {
      st, cam, setPreset, ui, get sea() { return sea; }, get t() { return t; }, set t(v) { t = v; }, get fps() { return fps; }, get gpuMs() { return gpuMs; },
      get nCur() { return nCur; }, get waves() { return lastWaves; }, nextWave, setPlaying, rebuild: () => { seaDirty = true; },
      step: (ms) => render(last + (ms || 33), (ms || 33) / 1000), tbF,
    };
    // test hook: freeze on wave n (default: the first big set wave) at local time tl (sqrt(H/g)) of crest sample i
    window.__view = (o = {}) => {
      setPlaying(false); if (o.clear) makeParticles(); const f = sea.focus, n = o.n ?? firstBig(), W = sea.wave(n), i = o.i ?? f.i, Ts = Math.sqrt(W.H[i] / G);
      t = W.tb[i] + (o.tl ?? 0.8 * W.td[i]) * Ts; nCur = curWave();
      if (o.preset) setPreset(o.preset);
      if (o.sec) { window.__dbg = 100 + W.z[i]; window.__secX = W.x0[i] + sea.c * (t - W.tn); window.__secSpan = o.sec * W.H[i]; } else window.__dbg = 0;
      if (o.side) { Object.assign(cam, { mode: 'orbit', anchor: 'world', wpt: [W.x0[i] + sea.c * (t - W.tn), 0, W.z[i]], tgt: [0, 0.4 * W.H[i], 0], dist: o.side * W.H[i], yaw: Math.PI / 2 * (o.sgn || 1), pitch: 0.02, fov: 40 }); }
      for (let k = 0; k < 4; k++) render(last + 1, 0.0005);
      return { n, H: W.H[i], z: W.z[i], beta: W.beta[i], cls: CLS[W.cls[i]], td: W.td[i], role: W.role };
    };
    requestAnimationFrame(frame);
  } catch (e) {
    console.error(e);
    fail('Start-up failed: ' + (e && e.message ? e.message : e));
    $('nogpu').querySelector('h2').textContent = 'The lab could not start';
  }
})();
