// Barrel Lab: UI, camera, WebGPU setup and the per-frame uniforms.
import { loadAtlas, profileWeights, blend, S0ofXi, frameAt, sdfAt, sigAt, NF } from './atlas.js';
import { sunWorld, dayLength, isDST, clockFromSolar, fmtClock, sunColour, skyAmbient, sunDim } from './sun.js';
import { SKY_WGSL, SCENE_WGSL } from './shaders.js';
import { autoPause } from './idle.js';   // no frames when hidden or idle 3 min

const G = 9.81, TAU = Math.PI * 2;
const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

// ------------------------------------------------------------------ state and storage
const KEY = 'barrel-lab-v1';
const DEF = {
  H: 1.8, T: 16, N: 30, alpha: 40, stage: 0.39, speed: 0.25,
  scale: 0.75, dayf: 0.72, date: '', azoff: 0, cloud: 0.15, haze: 0.25, ev: 0,
  foam: 1, spray: 1, lip: 1.5, hue: 0.25, clarity: 1, transl: 1, chop: 0.35, tide: 0.84,
};
const st = { ...DEF };
let A = null, B = null, D = null, wKey = '';
try { const s = JSON.parse(localStorage.getItem(KEY) || '{}'); for (const k in DEF) if (k in s && typeof s[k] === typeof DEF[k]) st[k] = s[k]; } catch (e) { /* storage blocked: defaults */ }
let saveT = 0;
function save() { clearTimeout(saveT); saveT = setTimeout(() => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) { /* ignore */ } }, 300); }
if (!st.date) { const d = new Date(); st.date = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`; }

// ------------------------------------------------------------------ UI
const panel = $('panel');
const ui = {};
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
  inp.addEventListener('input', () => { st[o.id] = +inp.value; upd(); save(); o.on && o.on(); dirty = true; });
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

let dirty = true, skyDirty = true, waveDirty = true, playing = true;
const fm = (v, d = 1) => v.toFixed(d);

// Wave
const gW = group('Wave', 'Froude-scaled atlas');
slider(gW, { id: 'H', label: 'Breaking face height', min: 0.6, max: 6, step: 0.1, fmt: (v) => `${fm(v)} m  ${fm(v * 3.281)} ft`,
  bands: [[0.6, 1.5, 'La Jolla Shores, typical'], [3, 6, "Black's, big days"]], ticks: [[0.6, '0.6'], [1.5, '1.5'], [3, '3'], [6, '6 m']],
  note: 'Band marks: La Jolla Shores typical 0.6&ndash;1.5 m; Black&rsquo;s Beach big days 3&ndash;6 m.', on: () => { waveDirty = true; } });
slider(gW, { id: 'T', label: 'Swell period', min: 8, max: 20, step: 0.5, fmt: (v) => `${fm(v)} s`, on: () => { waveDirty = true; } });
slider(gW, { id: 'N', label: 'Beach slope', min: 20, max: 100, step: 1, fmt: (v) => `1:${v}  (${fm(Math.atan(1 / v) * 180 / Math.PI, 2)}°)`,
  ticks: [[30, '1:30'], [45, '1:45']], note: 'M1 lidar seaward of the shore: about 1:30&ndash;1:45.', on: () => { waveDirty = true; } });
readout(gW, [['xi', 'Iribarren &xi;<sub>b</sub>'], ['type', 'Breaker type'], ['prof', 'Profile blend'], ['hb', 'Breaking depth h<sub>b</sub>'], ['cb', 'Crest speed c<sub>b</sub>'], ['ts', 'Time unit &radic;(H/g)']]);
slider(gW, { id: 'alpha', label: 'Peel angle', min: 20, max: 75, step: 1, fmt: (v) => `${v}°`, note: 'Angle between the crest and the line of breaking (Hutt et al. 2001). Small = fast, closing out.' });
readout(gW, [['vp', 'Peel speed'], ['vs', 'Surfer speed needed']]);
{
  const row = document.createElement('div'); row.className = 'inline';
  row.innerHTML = `<div class="play"><button id="playbtn" aria-pressed="true">Pause</button><span class="stagename" id="stagename">-</span></div>`;
  gW.appendChild(row);
}
slider(gW, { id: 'stage', label: 'Stage at the camera section', min: 0, max: 1, step: 0.001, fmt: () => stageText(), ticks: [] });
slider(gW, { id: 'speed', label: 'Playback speed', min: 0.05, max: 2, step: 0.05, fmt: (v) => `${fm(v, 2)}x real time` });

// Camera
const gC = group('Camera', 'drag, wheel, pinch');
const PRESETS = [['channel', 'Channel (3/4 view)'], ['tube', 'Inside the tube'], ['beach', 'From the beach'], ['behind', 'Behind the wave'], ['above', 'From above'], ['surfer', "Surfer's eye on the face"], ['under', 'Underwater looking up']];
{
  const b = document.createElement('div'); b.className = 'btns';
  b.innerHTML = PRESETS.map(([k, lab]) => `<button data-p="${k}" aria-pressed="false">${lab}</button>`).join('');
  gC.appendChild(b);
  b.addEventListener('click', (e) => { const k = e.target.closest('button')?.dataset.p; if (k) setPreset(k); });
}
const camNote = document.createElement('div'); camNote.className = 'note'; gC.appendChild(camNote);
slider(gC, { id: 'scale', label: 'Render scale', min: 0.35, max: 1, step: 0.05, fmt: (v) => `${fm(v, 2)}x`, note: 'Lower it if the frame rate drops; 0.75 targets 60 fps at 1080p on an RTX 3090.' });

// Light
const gL = group('Light', 'La Jolla 32.85°N 117.26°W');
{
  const row = document.createElement('div'); row.className = 'inline';
  row.innerHTML = `<label for="in-date">Date</label><input type="date" id="in-date">`;
  gL.appendChild(row);
  const di = row.querySelector('input'); di.value = st.date;
  di.addEventListener('change', () => { if (di.value) { st.date = di.value; save(); skyDirty = dirty = true; ui.dayf.upd(); } });
}
slider(gL, { id: 'dayf', label: 'Time of day', min: 0, max: 1, step: 0.001, fmt: () => timeText(), ticks: [[0, 'sunrise'], [0.5, 'noon'], [1, 'sunset']], on: () => { skyDirty = true; } });
slider(gL, { id: 'azoff', label: 'Sun azimuth offset', min: -90, max: 90, step: 1, fmt: (v) => `${v > 0 ? '+' : ''}${v}°`, note: 'Turns the sun about the vertical; the coast stays put (the sea is to the west).', on: () => { skyDirty = true; } });
slider(gL, { id: 'cloud', label: 'Cloud cover', min: 0, max: 1, step: 0.01, fmt: (v) => `${Math.round(v * 8)} oktas`, on: () => { skyDirty = true; } });
slider(gL, { id: 'haze', label: 'Haze (aerosol)', min: 0, max: 1, step: 0.01, fmt: (v) => `AOD ${fm(0.04 + v * 0.5, 2)}`, on: () => { skyDirty = true; } });
slider(gL, { id: 'ev', label: 'Exposure', min: -3, max: 3, step: 0.1, fmt: (v) => `${v > 0 ? '+' : ''}${fm(v)} EV` });

// Water and foam
const gF = group('Water and foam');
slider(gF, { id: 'foam', label: 'Foam amount', min: 0, max: 2, step: 0.05, fmt: (v) => `${fm(v, 2)}x` });
slider(gF, { id: 'spray', label: 'Spray and mist', min: 0, max: 2, step: 0.05, fmt: (v) => `${fm(v, 2)}x` });
slider(gF, { id: 'lip', label: 'Lip thickness bias', min: -2, max: 8, step: 0.1, fmt: (v) => `${v > 0 ? '+' : ''}${fm(v)} cm`, note: 'Grows the water surface outward; the baked lip is thinner than one atlas cell.' });
slider(gF, { id: 'hue', label: 'Water colour', min: 0, max: 1, step: 0.01, fmt: (v) => (v < 0.33 ? 'green' : v < 0.66 ? 'green-blue' : 'blue') + ` ${fm(v, 2)}` });
slider(gF, { id: 'clarity', label: 'Clarity', min: 0.3, max: 3, step: 0.05, fmt: (v) => `${fm(1 / (0.09 / v + 0.035 / v), 1)} m e-fold (green)` });
slider(gF, { id: 'transl', label: 'Sun through the lip', min: 0, max: 2.5, step: 0.05, fmt: (v) => `${fm(v, 2)}x` });
slider(gF, { id: 'chop', label: 'Surface roughness / chop', min: 0, max: 1, step: 0.01, fmt: (v) => `${fm(v, 2)}` });

// Tide
const gT = group('Tide', 'NOAA 9410230 datums');
slider(gT, { id: 'tide', label: 'Tide level', min: -0.6, max: 2.4, step: 0.01, fmt: (v) => `${v >= 0 ? '+' : ''}${fm(v, 2)} m MLLW  (${fm(v * 3.281)} ft)`,
  ticks: [[0, 'MLLW'], [0.84, 'MSL'], [1.62, 'MHHW'], [2.2, 'king*']], note: 'MLLW 0, MSL +0.84 m, MHHW +1.62 m. *King tide about +2.2 m is an estimate. Red/white stakes stand every 25 m across the beach, banded every 0.5 m above MLLW.', on: () => { waveDirty = true; } });
readout(gT, [['brk', 'Break from MLLW shoreline'], ['shift', 'Shift from MLLW position']]);
{
  const f = document.createElement('div'); f.className = 'foot';
  f.innerHTML = `<p>Wave shape: six 2D fully nonlinear potential-flow (BEM) runs from steepening to jet touchdown, then a kinematic model of splash-up, tube collapse and bore. Swept along a curved crest with an imposed peel. Spilling cases use the weakest plunger the BEM can run.</p>`;
  panel.appendChild(f);
}
$('playbtn').addEventListener('click', () => { playing = !playing; $('playbtn').textContent = playing ? 'Pause' : 'Play'; $('playbtn').setAttribute('aria-pressed', playing); });

// ------------------------------------------------------------------ derived wave

function doy() { const d = new Date(st.date + 'T12:00:00'); const s = new Date(d.getFullYear(), 0, 1); return Math.round((d - s) / 864e5) + 1; }
function derive() {
  const H = st.H, T = st.T, slope = 1 / st.N;
  const L0 = G * T * T / TAU, xi = slope / Math.sqrt(H / L0);
  const S0 = S0ofXi(xi), w = profileWeights(A.profiles, S0);
  const key = Array.from(w).map((x) => x.toFixed(3)).join(',');
  if (key !== wKey) { B = blend(A.profiles, w); wKey = key; uploadAtlas(); }
  const cbm = B.cb * Math.sqrt(G * H), Ts = Math.sqrt(H / G), hb = H / B.HbHb;
  const shoreX = st.tide / slope, xb0 = shoreX - hb / slope;
  const Lsw = T * Math.sqrt(G * (hb + 0.3 * H));
  const type = xi < 0.4 ? 'spilling' : xi < 2 ? 'plunging' : 'surging';
  const fiTouch = frameAt(B, B.tTouch);
  // the tube's mouth: the cavity a little after touchdown
  let mouth = [0.1, 0.5, 0.2, 0.1];
  for (let f = 29; f < NF; f++) { const s = B.sig.subarray(f * 16, f * 16 + 16); if (s[13]) { mouth = [s[8], s[9], s[10], s[11]]; break; } }
  D = { H, T, slope, xi, S0, w, cbm, Ts, hb, shoreX, xb0, Lsw, type, fiTouch, mouth };
  const prof = Array.from(w).map((x, i) => [x, i]).filter((a) => a[0] > 0.005).sort((a, b) => b[0] - a[0]).map(([x, i]) => `P${i} ${Math.round(x * 100)}%`).join(' ');
  setR('xi', fm(xi, 3)); setR('type', type + (type === 'spilling' ? ' (weakest plunger)' : ''), type !== 'spilling'); setR('prof', prof);
  setR('hb', `${fm(hb, 2)} m`); setR('cb', `${fm(cbm, 2)} m/s`); setR('ts', `${fm(Ts, 3)} s`);
  setR('brk', `${fm(Math.abs(xb0), 0)} m ${xb0 < 0 ? 'seaward' : 'shoreward'}`);
  setR('shift', `${fm(st.tide / slope, 0)} m ${st.tide >= 0 ? 'shoreward' : 'seaward'}`);
  waveDirty = false;
}
const peel = () => { const a = st.alpha * Math.PI / 180; return { vp: D.cbm / Math.tan(a), vs: D.cbm / Math.sin(a) }; };
const taRange = () => [B.t0 - 1, B.t1 + 1.5];
const taNow = () => { const [a, b] = taRange(); return a + (b - a) * st.stage; };
function stageName(ta) {
  const tT = B.tTouch;
  if (ta < -0.15) return 'steepening';
  if (ta < 0.55 * tT) return 'throw';
  if (ta < tT - 0.08) return 'tube';
  if (ta < tT + 0.4) return 'touchdown';
  if (ta < tT + 4.5) return 'collapse';
  return 'bore';
}
function stageText() { if (!B) return '-'; const ta = taNow(); return `t = ${fm(ta * D.Ts, 2)} s  (${fm(ta, 2)} √(H/g))`; }
function timeText() {
  const [r, s] = dayLength(doy()); const h = r - 0.2 + (s - r + 0.4) * st.dayf;
  const dst = isDST(new Date(st.date + 'T12:00:00'));
  return `${fmtClock(clockFromSolar(h, doy(), dst))} ${dst ? 'PDT' : 'PST'}  (solar ${fmtClock(h)})`;
}
function stageTicks() {
  const row = ui.stage.inp.parentElement; let t = row.querySelector('.ticks');
  if (!t) { t = document.createElement('div'); t.className = 'ticks'; row.appendChild(t); }
  const [a, b] = taRange(), tT = B.tTouch;
  const marks = [[-0.15, 'lip'], [tT, 'touch'], [tT + 2.2, 'collapse'], [tT + 4.5, 'bore']];
  t.innerHTML = `<i style="left:0"></i><span style="left:0;transform:none">steep</span>` + marks.map(([v, l]) => { const p = ((v - a) / (b - a) * 100).toFixed(1); return `<i style="left:${p}%"></i><span style="left:${p}%">${l}</span>`; }).join('');
}

// ------------------------------------------------------------------ camera
const cam = { preset: 'channel', mode: 'orbit', anchor: 'wave', tgt: [0, 0, 0], yaw: 0, pitch: 0, dist: 10, eye: [0, 0, 0], fov: 50, rideTa: 0 };
const dirOf = (y, p) => [Math.cos(p) * Math.cos(y), Math.sin(p), Math.cos(p) * Math.sin(y)];
function aimAt(v) { const l = Math.hypot(...v); cam.yaw = Math.atan2(v[2], v[0]); cam.pitch = Math.asin(v[1] / l); }
function X0now() { return D.xb0 + D.cbm * taNow() * D.Ts; }
function anchor() {
  if (cam.anchor === 'world') return [0, -st.tide, 0];
  if (cam.anchor === 'ride') { const z = peel().vp * (taNow() * D.Ts - cam.rideTa * D.Ts); return [X0now() - z * z / (2 * 90), 0, z]; }
  return [X0now(), 0, 0];
}
function setPreset(k) {
  const H = D.H;
  cam.preset = k; cam.H0 = H;
  document.querySelectorAll('[data-p]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.p === k));
  if (k === 'channel') { Object.assign(cam, { mode: 'orbit', anchor: 'wave', tgt: [0, 0.5 * H, -4], dist: 5 * H + 5, fov: 50 }); aimAt([0.45, 0.16, 0.88]); }
  if (k === 'behind') { Object.assign(cam, { mode: 'orbit', anchor: 'wave', tgt: [0.2 * H, 0.5 * H, 0], dist: 8 * H + 8, fov: 50 }); aimAt([-1, 0.17, 0.3]); }
  if (k === 'above') { Object.assign(cam, { mode: 'orbit', anchor: 'wave', tgt: [-0.5 * H, 0, -4], dist: 12 * H + 30, fov: 50 }); aimAt([-0.25, 1.0, 0.4]); }
  if (k === 'beach') {
    const xe = 2.4 * st.N + 6, ye = 2.4 + 1.7;   // on dry sand above the king-tide line, MLLW datum
    Object.assign(cam, { mode: 'look', anchor: 'world', eye: [xe, ye, 26], fov: 28 });
    aimAt([X0now() + 0.3 * H - xe, 0.4 * H + st.tide - ye, -26]);
  }
  if (k === 'tube') {
    // just before touchdown: the most open point of air under the thrown lip (water above it and behind it)
    cam.rideTa = B.tTouch - 0.22;
    const fi = frameAt(B, cam.rideTa);
    let best = [0.2, 0.5], bv = -1;
    for (let v = 0.05; v < 1.2; v += 0.02) for (let u = -0.4; u < 1.0; u += 0.02) {
      const d = sdfAt(B, u, v, fi); if (d <= bv) continue;
      let above = false; for (let w = v + 0.03; w < 1.45; w += 0.03) if (sdfAt(B, u, w, fi) < 0) { above = true; break; }
      if (!above) continue;
      let behind = false; for (let w = u - 0.03; w > -1.0; w -= 0.03) if (sdfAt(B, w, v, fi) < 0) { behind = true; break; }
      if (behind) { bv = d; best = [u, v]; }
    }
    Object.assign(cam, { mode: 'look', anchor: 'ride', eye: [best[0] * H, best[1] * H, 0], fov: 92 });
    aimAt([0.1, 0.03, 1]);
  }
  if (k === 'surfer') {
    cam.rideTa = 0.45 * B.tTouch;
    const fi = frameAt(B, cam.rideTa), y = 0.38 * H + 0.5, v = y / H;
    let uf = 0.3; for (let u = 1.45; u > -1.5; u -= 0.01) if (sdfAt(B, u, Math.min(v, 1.4), fi) < 0) { uf = u; break; }
    Object.assign(cam, { mode: 'look', anchor: 'ride', eye: [(uf + 0.25) * H, y, 0], fov: 80 });
    aimAt([-0.35, -0.1, 1]);
  }
  if (k === 'under') {
    const X0 = X0now(); let ex = 0.4 * H, ey = -0.4;
    for (const c of [0.4, -0.5, -1.5, -3, -5]) { const xb = D.slope * (X0 + c * H - D.shoreX); if (xb < -0.5) { ex = c * H; ey = Math.max(xb * 0.55, xb + 0.25); break; } }
    Object.assign(cam, { mode: 'look', anchor: 'wave', eye: [ex, ey, -1.5], fov: 88 });
    aimAt([0.25 * H - ex, 0.8 * H - ey, 0.6]);
  }
  camNote.textContent = ({ tube: 'Rides with the peel: the camera keeps pace with the tube along the crest.', surfer: 'Rides with the peel, on the open face ahead of the curl.', beach: 'Fixed on the sand above the king-tide line: change the tide and watch the break move against the stakes.' })[k] || 'Follows the crest shoreward at the camera section (z = 0).';
  dirty = true;
}
function camera() {
  const o = anchor();
  let eye, fwd;
  if (cam.mode === 'orbit') { const d = dirOf(cam.yaw, cam.pitch); eye = [0, 1, 2].map((i) => o[i] + cam.tgt[i] + d[i] * cam.dist); fwd = d.map((v) => -v); }
  else { eye = [0, 1, 2].map((i) => o[i] + cam.eye[i]); fwd = dirOf(cam.yaw, cam.pitch); }
  let right = [fwd[1] * 0 - fwd[2] * 1, fwd[2] * 0 - fwd[0] * 0, fwd[0] * 1 - fwd[1] * 0];
  right = [-fwd[2], 0, fwd[0]]; const rl = Math.hypot(...right) || 1; right = right.map((v) => v / rl);
  const up = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]];
  return { eye, fwd, right, up };
}
// pointer: drag to orbit/look, wheel and pinch to zoom
const cv = $('cv');
const pts = new Map(); let pinch0 = 0;
cv.addEventListener('pointerdown', (e) => { try { cv.setPointerCapture(e.pointerId); } catch (err) { /* synthetic pointer */ } pts.set(e.pointerId, [e.clientX, e.clientY]); if (pts.size === 2) { const [a, b] = [...pts.values()]; pinch0 = Math.hypot(a[0] - b[0], a[1] - b[1]); } });
cv.addEventListener('pointermove', (e) => {
  if (!pts.has(e.pointerId)) return;
  const p = pts.get(e.pointerId), dx = e.clientX - p[0], dy = e.clientY - p[1];
  pts.set(e.pointerId, [e.clientX, e.clientY]);
  if (pts.size === 2) { const [a, b] = [...pts.values()]; const d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch0 > 0) zoom(Math.log(pinch0 / d) * 800); pinch0 = d; return; }
  const k = cam.mode === 'orbit' ? 0.006 : 0.0035 * cam.fov / 60;
  if (cam.mode === 'orbit') { cam.yaw += dx * k; cam.pitch = clamp(cam.pitch + dy * k, -0.35, 1.52); }
  else { cam.yaw += dx * k; cam.pitch = clamp(cam.pitch - dy * k, -1.4, 1.4); }
  dirty = true;
});
const up = (e) => { pts.delete(e.pointerId); pinch0 = 0; };
cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
cv.addEventListener('wheel', (e) => { e.preventDefault(); zoom(e.deltaY); }, { passive: false });
function zoom(d) {
  if (cam.mode === 'orbit') cam.dist = clamp(cam.dist * Math.exp(d * 0.0012), 1.5, 900);
  else cam.fov = clamp(cam.fov * Math.exp(d * 0.0008), 12, 115);
  dirty = true;
}

// ------------------------------------------------------------------ WebGPU
let tq = null, tqRes, tqRead, tqBusy = false, gpuMs = 0;
let device, ctx, fmt, scenePipe, skyPipe, ubuf, sigBuf, skyBuf, atlasTex, skyTex, bindScene, bindSky;
const U = new Float32Array(192);
function fail(msg) {
  $('loading').hidden = true; $('nogpu').hidden = false; $('nogpuwhy').textContent = msg;
}
async function initGPU() {
  if (!navigator.gpu) { fail('navigator.gpu is not available in this browser.'); return false; }
  const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null);
  if (!ad) { fail('No WebGPU adapter was found (the GPU may be blocklisted or WebGPU turned off).'); return false; }
  const feats = ad.features.has('timestamp-query') ? ['timestamp-query'] : [];
  device = await ad.requestDevice({ requiredFeatures: feats }).catch((e) => { fail('requestDevice failed: ' + e.message); return null; });
  if (!device) return false;
  device.lost.then((i) => { if (i.reason !== 'destroyed') fail('The GPU device was lost: ' + i.message); });
  device.addEventListener('uncapturederror', (e) => { console.error('WebGPU error:', e.error.message); });
  ctx = cv.getContext('webgpu'); fmt = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format: fmt, alphaMode: 'opaque' });
  device.pushErrorScope('validation');
  const mk = async (code, label) => {
    const m = device.createShaderModule({ code, label });
    const info = await m.getCompilationInfo();
    const errs = info.messages.filter((x) => x.type === 'error');
    if (errs.length) { const t = errs.map((x) => `${label}:${x.lineNum}:${x.linePos} ${x.message}`).join('\n'); console.error(t); throw new Error(t); }
    return m;
  };
  const sm = await mk(SCENE_WGSL, 'scene'), km = await mk(SKY_WGSL, 'sky');
  scenePipe = device.createRenderPipeline({ layout: 'auto', vertex: { module: sm, entryPoint: 'vs' }, fragment: { module: sm, entryPoint: 'fs', targets: [{ format: fmt }] }, primitive: { topology: 'triangle-list' } });
  skyPipe = device.createRenderPipeline({ layout: 'auto', vertex: { module: km, entryPoint: 'vs' }, fragment: { module: km, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] }, primitive: { topology: 'triangle-list' } });
  ubuf = device.createBuffer({ size: U.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  skyBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  sigBuf = device.createBuffer({ size: NF * 16 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  atlasTex = device.createTexture({ size: [128, 64, NF], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  skyTex = device.createTexture({ size: [512, 256], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
  const samp = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });
  const sampW = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'clamp-to-edge' });
  bindScene = device.createBindGroup({ layout: scenePipe.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: ubuf } }, { binding: 1, resource: atlasTex.createView({ dimension: '2d-array' }) },
    { binding: 2, resource: samp }, { binding: 3, resource: { buffer: sigBuf } }, { binding: 4, resource: skyTex.createView() }, { binding: 5, resource: sampW }] });
  bindSky = device.createBindGroup({ layout: skyPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: skyBuf } }] });
  if (device.features.has('timestamp-query')) {
    tq = device.createQuerySet({ type: 'timestamp', count: 2 });
    tqRes = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    tqRead = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }
  const err = await device.popErrorScope();
  if (err) throw new Error(err.message);
  return true;
}
function uploadAtlas() {
  if (!device || !B) return;
  device.queue.writeTexture({ texture: atlasTex }, B.half, { bytesPerRow: 128 * 8, rowsPerImage: 64 }, [128, 64, NF]);
  device.queue.writeBuffer(sigBuf, 0, B.sig);
  stageTicks();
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
  // (a floor on the key: at sunset the sky near the sun stays bright while the light on the ground falls away)
  expo = 0.85 / Math.max(lum(sunC) * Math.max(sunL[1], 0.08) + lum(amb) * 1.2, 0.16);
  skyDirty = false;
}

// ------------------------------------------------------------------ frame
let last = performance.now(), frames = 0, fpsT = last, fps = 0, frameNo = 0, simT = 0;
function hud() {
  const ta = taNow(), name = stageName(ta);
  $('stagename').textContent = name;
  $('hud').innerHTML = `<span class="chip">stage <em>${name}</em></span><span class="chip">H ${fm(D.H)} m  T ${fm(D.T)} s  1:${st.N}</span><span class="chip">&xi;<sub>b</sub> ${fm(D.xi, 2)} ${D.type}</span><span class="chip">tide ${st.tide >= 0 ? '+' : ''}${fm(st.tide, 2)} m</span>`;
}
function render(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now; simT += dt;
  if (waveDirty) {
    derive();
    // keep the camera on the wave when its size changes: first-person eyes are re-placed, orbits scale with H
    if (cam.H0 && cam.H0 !== D.H) {
      if (cam.mode === 'look' && cam.anchor !== 'world') { const y = cam.yaw, p = cam.pitch, f = cam.fov; setPreset(cam.preset); cam.yaw = y; cam.pitch = p; cam.fov = f; }
      else if (cam.mode === 'orbit') { const k = D.H / cam.H0; cam.tgt = cam.tgt.map((v) => v * k); cam.dist *= k; }
      cam.H0 = D.H;
    }
  }
  if (skyDirty) updateSky();
  if (playing) {
    const [a, b] = taRange(); let ta = taNow() + dt * st.speed / D.Ts;
    if (ta > b) ta = a;
    st.stage = (ta - a) / (b - a); ui.stage.inp.value = st.stage; ui.stage.upd();
  }
  const pv = peel(); setR('vp', `${fm(pv.vp, 1)} m/s`); setR('vs', `${fm(pv.vs, 1)} m/s  (${fm(pv.vs * 3.6, 0)} km/h)`);
  // size
  const r = $('stage').getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(64, Math.round(r.width * dpr * st.scale)), h = Math.max(64, Math.round(r.height * dpr * st.scale));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  const c = camera();
  const th = Math.tan(cam.fov * Math.PI / 360);
  const X0 = X0now();
  U.set([w, h, simT, frameNo++], 0);
  U.set([...c.eye, th], 4); U.set([...c.fwd, w / h], 8); U.set([...c.right, 0], 12); U.set([...c.up, 0], 16);
  U.set([...sunL, 4000], 20); U.set([...sunC, 0], 24); U.set([...amb, 0], 28);
  U.set([D.H, D.cbm, taNow() * D.Ts, pv.vp], 32);
  U.set([X0, 90, D.slope, D.shoreX], 36);
  U.set([0.35, D.Lsw, 0.5 * D.H, B.t0], 40);
  U.set([B.t1, B.tTouch, st.lip / 100, st.tide], 44);
  U.set([st.foam, st.spray, st.transl, st.chop], 48);
  U.set([st.clarity, st.hue, expo * Math.pow(2, st.ev), st.haze], 52);
  U.set([st.cloud, -14, 1.2, window.__dbg || 0], 56);
  U.set(D.mouth, 60);
  U.set(B.tab, 64);
  device.queue.writeBuffer(ubuf, 0, U);
  const enc = device.createCommandEncoder();
  const timed = tq && !tqBusy && frameNo % 15 === 0;
  const pd = { colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] };
  if (timed) pd.timestampWrites = { querySet: tq, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
  const p = enc.beginRenderPass(pd);
  p.setPipeline(scenePipe); p.setBindGroup(0, bindScene); p.draw(3); p.end();
  if (timed) { enc.resolveQuerySet(tq, 0, 2, tqRes, 0); enc.copyBufferToBuffer(tqRes, 0, tqRead, 0, 16); }
  device.queue.submit([enc.finish()]);
  if (timed) {
    tqBusy = true;
    tqRead.mapAsync(GPUMapMode.READ).then(() => { const t = new BigInt64Array(tqRead.getMappedRange()); const ms = Number(t[1] - t[0]) / 1e6; tqRead.unmap(); if (ms > 0 && ms < 1000) gpuMs = gpuMs ? gpuMs * 0.7 + ms * 0.3 : ms; tqBusy = false; }).catch(() => { tqBusy = false; });
  }
  frames++;
  if (now - fpsT > 500) { fps = frames * 1000 / (now - fpsT); frames = 0; fpsT = now; $('stat').textContent = `${fm(fps, 0)} fps${gpuMs ? `  GPU ${fm(gpuMs, 1)} ms` : ''}  ${w}x${h}  scale ${fm(st.scale, 2)}`; hud(); }
}
const pz = autoPause({ onResume: () => { last = performance.now(); } });
function frame(now) { render(now); pz.raf(frame); }

// ------------------------------------------------------------------ start
(async () => {
  try {
    if (!(await initGPU())) return;
    A = await loadAtlas((m) => { $('loadmsg').textContent = m; });
    derive(); updateSky();
    setPreset('channel');
    ui.dayf.upd(); ui.stage.upd();
    $('loading').hidden = true;
    window.__lab = { st, cam, setPreset, ui, get D() { return D; }, get B() { return B; }, get fps() { return fps; }, step: (ms) => render(last + (ms || 33)), get gpuMs() { return gpuMs; }, setPlaying: (v) => { playing = v; $('playbtn').textContent = v ? 'Pause' : 'Play'; } };
    requestAnimationFrame(frame);
  } catch (e) {
    console.error(e);
    fail('Start-up failed: ' + (e && e.message ? e.message : e));
    $('nogpu').querySelector('h2').textContent = 'The lab could not start';
  }
})();
