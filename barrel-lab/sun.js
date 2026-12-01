// Barrel Lab: sun position and the CPU half of the sky.
// The sun position is copied from walk/atmos.js skyState (itself from main.js): local solar time h, declination from the
// day of the year, La Jolla's latitude. That function returns a diorama direction (north, up, east); the lab's world is
// x east (shoreward at La Jolla, the sea is to the west), y up, z south, so (n, u, e) -> (e, u, -n).
// The atmosphere constants below are the same as the sky LUT shader (shaders.js skyWGSL) so the sun colour, the sky
// ambient and the sky picture agree.
export const LAT = 32.85, LON = -117.26;
const D2R = Math.PI / 180;

export function sunWorld(h, doy, azOffDeg) {
  const lat = LAT * D2R, dec = 23.44 * D2R * Math.sin(2 * Math.PI * (284 + doy) / 365);
  const Ha = (h - 12) * 15 * D2R;
  const sy = Math.sin(lat) * Math.sin(dec) + Math.cos(lat) * Math.cos(dec) * Math.cos(Ha);
  const east = -Math.cos(dec) * Math.sin(Ha), north = Math.cos(lat) * Math.sin(dec) - Math.sin(lat) * Math.cos(dec) * Math.cos(Ha);
  let x = east, z = -north;
  const a = azOffDeg * D2R, c = Math.cos(a), s = Math.sin(a);
  const xr = c * x - s * z, zr = s * x + c * z;
  const l = Math.hypot(xr, sy, zr);
  return [xr / l, sy / l, zr / l];
}
// sunrise / sunset in local solar hours (sun centre at -0.83 deg)
export function dayLength(doy) {
  const lat = LAT * D2R, dec = 23.44 * D2R * Math.sin(2 * Math.PI * (284 + doy) / 365);
  const c = (Math.sin(-0.83 * D2R) - Math.sin(lat) * Math.sin(dec)) / (Math.cos(lat) * Math.cos(dec));
  const H0 = Math.acos(Math.max(-1, Math.min(1, c))) / D2R / 15;
  return [12 - H0, 12 + H0];
}
// equation of time (minutes), Spencer's fit
export function eqTime(doy) {
  const g = 2 * Math.PI / 365 * (doy - 1);
  return 229.18 * (0.000075 + 0.001868 * Math.cos(g) - 0.032077 * Math.sin(g) - 0.014615 * Math.cos(2 * g) - 0.040849 * Math.sin(2 * g));
}
// US daylight saving: second Sunday in March to first Sunday in November
export function isDST(date) {
  const y = date.getFullYear();
  const nth = (m, n) => { const d = new Date(y, m, 1); const off = (7 - d.getDay()) % 7; return new Date(y, m, 1 + off + 7 * (n - 1)); };
  const a = nth(2, 2), b = nth(10, 1);
  return date >= a && date < b;
}
export function clockFromSolar(h, doy, dst) {
  // solar time = standard clock + (LON - (-120))/15 h + EoT
  const std = h - (LON + 120) / 15 - eqTime(doy) / 60;
  return std + (dst ? 1 : 0);
}
export function fmtClock(hh) {
  hh = ((hh % 24) + 24) % 24;
  const H = Math.floor(hh), M = Math.floor((hh - H) * 60 + 0.5) % 60;
  return String(H + (Math.floor((hh - H) * 60 + 0.5) >= 60 ? 1 : 0)).padStart(2, '0') + ':' + String(M).padStart(2, '0');
}

// ---- atmosphere (single scattering; the WGSL sky LUT uses the same numbers)
const RE = 6360e3, RA = 6420e3;
const BR = [5.802e-6, 13.558e-6, 33.1e-6], BOZ = [0.65e-6, 1.881e-6, 0.085e-6];
const mieB = (haze) => 3.0e-6 * (1 + 9 * haze);
const MIE_H = 1200;
function sphere(o, d, R) {
  const b = o[0] * d[0] + o[1] * d[1] + o[2] * d[2], c = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] - R * R;
  const h = b * b - c; if (h < 0) return -1;
  return -b + Math.sqrt(h);
}
function hitsEarth(o, d) {
  const b = o[0] * d[0] + o[1] * d[1] + o[2] * d[2], c = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] - RE * RE;
  const h = b * b - c; return h > 0 && -b - Math.sqrt(h) > 0;
}
function odepth(o, d, n) {
  const T = sphere(o, d, RA); let r = 0, m = 0, z = 0; const ds = T / n;
  for (let i = 0; i < n; i++) {
    const t = (i + 0.5) * ds, p = [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
    const h = Math.hypot(p[0], p[1], p[2]) - RE;
    r += Math.exp(-h / 8000) * ds; m += Math.exp(-h / MIE_H) * ds; z += Math.max(0, 1 - Math.abs(h - 25000) / 15000) * ds;
  }
  return [r, m, z];
}
function trans(od, haze) {
  const bm = mieB(haze) * 1.11;
  return [0, 1, 2].map((c) => Math.exp(-(BR[c] * od[0] + bm * od[1] + BOZ[c] * od[2])));
}
// sunlight at the sea surface, as E/pi for E = pi above the atmosphere (so a white Lambert surface facing the sun has
// radiance equal to this)
export function sunColour(L, haze) {
  const o = [0, RE + 20, 0];
  const el = Math.asin(L[1]) / D2R;
  if (el < -1.2) return [0, 0, 0];
  const d = el < 0.3 ? (() => { const e = 0.3 * D2R; const hz = Math.hypot(L[0], L[2]) || 1; return [L[0] / hz * Math.cos(e), Math.sin(e), L[2] / hz * Math.cos(e)]; })() : L;
  const t = trans(odepth(o, d, 48), haze);
  const vis = Math.min(1, Math.max(0, (el + 1.2) / 1.5));
  return t.map((v) => v * vis);
}
const phR = (mu) => 3 / (16 * Math.PI) * (1 + mu * mu);
function phM(mu, g) { const g2 = g * g; return 3 / (8 * Math.PI) * (1 - g2) * (1 + mu * mu) / ((2 + g2) * Math.pow(1 + g2 - 2 * g * mu, 1.5)); }
export function skyRad(d, L, haze) {
  const o = [0, RE + 20, 0];
  let T = sphere(o, d, RA); const N = 20, ds = T / N;
  const bm = mieB(haze); const mu = d[0] * L[0] + d[1] * L[1] + d[2] * L[2];
  const pr = phR(mu), pm = phM(mu, 0.76);
  const out = [0, 0, 0], tv = [0, 0, 0];
  for (let i = 0; i < N; i++) {
    const t = (i + 0.5) * ds, p = [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
    const h = Math.hypot(p[0], p[1], p[2]) - RE;
    const dr = Math.exp(-h / 8000), dm = Math.exp(-h / MIE_H), dz = Math.max(0, 1 - Math.abs(h - 25000) / 15000);
    let ts = [0, 0, 0];
    if (!hitsEarth(p, L)) ts = trans(odepth(p, L, 8), haze);
    for (let c = 0; c < 3; c++) {
      const ext = BR[c] * dr + bm * 1.11 * dm + BOZ[c] * dz;
      out[c] += Math.exp(-tv[c]) * (BR[c] * dr * pr + bm * dm * pm) * ts[c] * ds * Math.PI;
      tv[c] += ext * ds;
    }
  }
  return out;
}
// sky light on a horizontal surface, as an average radiance (Lambert: albedo * amb); clear sky, then the cloud deck
export function skyAmbient(L, haze, cloud, sunC) {
  const acc = [0, 0, 0]; let w = 0;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 8; j++) {
    const el = (i + 0.5) / 3 * Math.PI / 2, az = j / 8 * 2 * Math.PI;
    const d = [Math.cos(el) * Math.sin(az), Math.sin(el), Math.cos(el) * Math.cos(az)];
    const r = skyRad(d, L, haze); const k = Math.sin(el) * Math.cos(el);
    for (let c = 0; c < 3; c++) acc[c] += r[c] * k; w += k;
  }
  const clear = acc.map((v) => v / w);
  // overcast: the deck turns direct sun into diffuse light, a little bluish-grey
  const lum = (sunC[0] * 0.3 + sunC[1] * 0.55 + sunC[2] * 0.15) * Math.max(L[1], 0.03);
  const grey = [0.92, 0.97, 1.05].map((v) => v * lum * 0.55);
  const k = Math.min(1, cloud * 1.15);
  return clear.map((v, c) => v * (1 - 0.5 * k) + grey[c] * k);
}
export const sunDim = (cloud) => 1 - 0.88 * Math.pow(Math.min(1, cloud), 1.6);
