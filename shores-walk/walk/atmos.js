// CPU side of the v94 computed sky for the walk page.
// Copied from main.js (atmosphere block about lines 446-548, skyState about 1833-1856, setSunsetDay about 1018-1030);
// the only changes: state is passed in instead of read from main.js globals, and nothing here touches the diorama.
// Frames: the sky kernels work in the diorama frame (+x north, +z east, y up). The walk scene is the map frame
// (X east, Z south, Y up). toMap() converts a diorama direction to the map frame.
export const SKY_GAIN = 2.6;
export const BANDS = [[0.44, 0.49, 0.53], [0.57, 0.60, 0.68]];
export const BRAY = [[33.1e-3 * 0.89, 21.521e-3 * 0.89, 15.723e-3 * 0.89], [11.753e-3 * 0.89, 9.573e-3 * 0.89, 5.802e-3 * 0.89]];
export const BOZ = [[0.085e-3, 0.485e-3, 1.481e-3], [2.511e-3, 2.697e-3, 0.650e-3]];
const SIX = [[0.06722, -0.17109, -0.25053, 0.25919, 0.93878, 0.15643], [-0.08333, 0.16385, 0.53579, 0.36683, 0.03029, -0.01344], [0.79843, 0.31922, -0.03829, -0.0519, -0.02556, -0.0019]];
export const smooth = (a, b, x) => { const t = Math.min(Math.max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t); };
const lerpN = (a, b, t) => a + (b - a) * t;
export const toMap = (d) => [d[2], d[1], -d[0]];      // diorama (north, up, east) -> map (east, up, south)

export function makeAtm() {
  return { windX: 0.4, dirty: true, aod: 0.1, alpha: 1.0, g: 0.72, ssa: 0.97, zi: 0.6, Hf: 1.5, share: 0.5, saod: 0, smokeAod: 0, smokeZ: 3, smokeTh: 1, smokeSsa: 0.92,
    ozone: 1, albedo: 0.1, city: 1,
    low: { cover: -1, base: 1.1, top: 1.8, tau: 14 }, mid: { cover: 0, h: 4.5, tau: 3, sheet: 0 }, high: { cover: 0, h: 9.5, tau: 0.5, angle: 0.5 }, gapKm: 0, seed: [0.13, 0.47, 0.71, 0.29] };
}
// main.js setSunsetDay: the day's weather from sunset.js into the atmosphere and the cloud layers
export function applyDay(atm, p) {
  Object.assign(atm, { aod: p.aod, alpha: p.alpha, saod: p.saod, smokeAod: p.smoke, smokeZ: p.smokeZ, smokeTh: 1.6, zi: Math.max(p.inv, 0.25), seed: p.seed, gapKm: p.gap, windX: p.windX, dirty: true });
  atm.low.cover = p.low; atm.low.base = p.base; atm.low.top = p.base + Math.max(p.inv * 0.55, 0.18); atm.low.tau = p.lowTau;
  Object.assign(atm.mid, { cover: p.mid, h: p.midH, tau: p.midTau, sheet: p.midSheet });
  Object.assign(atm.high, { cover: p.high, h: p.highH, tau: p.highTau, angle: p.highAngle });
}
// v122 (4 Nov): the sun from NOAA's solar position algorithm (the NOAA Solar Calculator, after Meeus; about 0.01 deg).
// Before v122 h was taken as local solar time with a one-term declination: no time zone or daylight time, no
// longitude offset, no equation of time, no grid convergence -- up to 53 deg of azimuth and 12 deg of elevation off
// against the clock on the slider (tools/sun_test.py). Now h is the clock in La Jolla (PST, or PDT from the second
// Sunday of March to the first Sunday of November) on the given day (days since 1970-01-01 UTC).
// Directions are in the map's UTM 11N grid axes: true north lies 0.1395 deg clockwise of grid north at the pier.
export const LJ = { lat: 32.8669, lon: -117.2571, conv: 0.13953 };
const D2R = Math.PI / 180;
const sundayOnOrAfter = (y, m, d) => { const t = Date.UTC(y, m, d); return d + (7 - new Date(t).getUTCDay()) % 7; };
export function pacificOffset(day) {          // hours to add to UTC for the clock in La Jolla on this day
  const dt = new Date(day * 864e5), y = dt.getUTCFullYear(), t = dt.getTime();
  const on = Date.UTC(y, 2, sundayOnOrAfter(y, 2, 8)), off = Date.UTC(y, 10, sundayOnOrAfter(y, 10, 1));
  return t >= on && t < off ? -7 : -8;
}
export const utcMsOf = (day, h) => day * 864e5 + (h - pacificOffset(day)) * 36e5;
export function refraction(el) {              // NOAA's refraction in deg for a geometric elevation in deg
  if (el > 85) return 0;
  const te = Math.tan(el * D2R);
  if (el > 5) return (58.1 / te - 0.07 / te ** 3 + 0.000086 / te ** 5) / 3600;
  if (el > -0.575) return (1735 + el * (-518.2 + el * (103.4 + el * (-12.79 + el * 0.711)))) / 3600;
  return -20.772 / te / 3600;
}
export function sunPosition(ms, lat = LJ.lat, lon = LJ.lon) {
  const T = (ms / 864e5 + 2440587.5 - 2451545) / 36525;
  const L0 = ((280.46646 + T * (36000.76983 + T * 0.0003032)) % 360 + 360) % 360;
  const M = 357.52911 + T * (35999.05029 - 0.0001537 * T), e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T);
  const C = Math.sin(M * D2R) * (1.914602 - T * (0.004817 + 0.000014 * T)) + Math.sin(2 * M * D2R) * (0.019993 - 0.000101 * T) + Math.sin(3 * M * D2R) * 0.000289;
  const om = (125.04 - 1934.136 * T) * D2R, lam = (L0 + C - 0.00569 - 0.00478 * Math.sin(om)) * D2R;
  const eps = (23 + (26 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60) / 60 + 0.00256 * Math.cos(om)) * D2R;
  const dec = Math.asin(Math.sin(eps) * Math.sin(lam)), y = Math.tan(eps / 2) ** 2, l = L0 * D2R, m = M * D2R;
  const eot = 4 / D2R * (y * Math.sin(2 * l) - 2 * e * Math.sin(m) + 4 * e * y * Math.sin(m) * Math.cos(2 * l) - 0.5 * y * y * Math.sin(4 * l) - 1.25 * e * e * Math.sin(2 * m));
  const mins = ((ms % 864e5) + 864e5) % 864e5 / 6e4, tst = ((mins + eot + 4 * lon) % 1440 + 1440) % 1440, ha = (tst / 4 - 180) * D2R;
  const la = lat * D2R, sy = Math.sin(la) * Math.sin(dec) + Math.cos(la) * Math.cos(dec) * Math.cos(ha);
  const el = Math.asin(Math.min(Math.max(sy, -1), 1)) / D2R;
  // azimuth from north, clockwise, straight from the local east/north components (the same angle as NOAA's acos form)
  const east = -Math.cos(dec) * Math.sin(ha), north = Math.cos(la) * Math.sin(dec) - Math.sin(la) * Math.cos(dec) * Math.cos(ha);
  const azTrue = (Math.atan2(east, north) / D2R + 360) % 360, az = (azTrue + LJ.conv) % 360, elApp = el + refraction(el);
  const dir = (E) => [Math.cos(E * D2R) * Math.cos(az * D2R), Math.sin(E * D2R), Math.cos(E * D2R) * Math.sin(az * D2R)];   // diorama frame (north, up, east)
  return { az, azTrue, el, elApp, dec: dec / D2R, eot, geo: dir(el), app: dir(elApp) };
}
// the afternoon clock time on this day at which the sun's centre stands at el degrees (geometric), for the sky tests
export function sunTimeAtEl(el, day) {
  let noon = 12, best = -99;
  for (let h = 10; h <= 15; h += 0.02) { const e = sunPosition(utcMsOf(day, h)).el; if (e > best) { best = e; noon = h; } }
  let lo = noon, hi = 22;
  for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; if (sunPosition(utcMsOf(day, m)).el > el) lo = m; else hi = m; }
  return lo;
}
// main.js skyState, with the sun from sunPosition when the day is given (h = La Jolla clock time). sunTrue is the
// geometric direction (the sky kernels and the disc add refraction themselves); L, the light the scene is lit and
// shadowed by, is the apparent (refracted) direction. Without a day it is the old solar-time model (diorama parity).
export function skyState(h, doy, sunPower, day) {
  let sun, sunApp;
  if (day !== undefined) { const p = sunPosition(utcMsOf(day, h)); sun = p.geo; sunApp = p.app; }
  else {
    const lat = 32.85 * Math.PI / 180, dec = 23.44 * Math.PI / 180 * Math.sin(2 * Math.PI * (284 + doy) / 365);
    const Ha = (h - 12) * 15 * Math.PI / 180;
    const sy0 = Math.sin(lat) * Math.sin(dec) + Math.cos(lat) * Math.cos(dec) * Math.cos(Ha);
    sun = [Math.cos(lat) * Math.sin(dec) - Math.sin(lat) * Math.cos(dec) * Math.cos(Ha), sy0, -Math.cos(dec) * Math.sin(Ha)]; sunApp = sun;
  }
  const sy = sun[1];
  const a = (h - 6) / 12 * Math.PI, az = ((h - 6) / 12 * 180) * Math.PI / 180;
  const my = -Math.sin(a) * Math.sin(55 * Math.PI / 180);
  const mel = Math.asin(my), maz = az + Math.PI * 0.85;
  const moon = [Math.cos(mel) * Math.sin(maz), my, Math.cos(mel) * Math.cos(maz)];
  const sunP = sunPower * smooth(-0.2, -0.04, sy);
  const moonP = sunPower * 0.0125 * smooth(-0.2, -0.3, sy);
  const night = smooth(-0.02, -0.2, sy);
  return { ...(sunP >= moonP ? { L: sunApp, power: sunP } : { L: moon, power: moonP }), night, sunTrue: sun, sunApp, moon, sunUp: sunP >= moonP };
}
export const moonLit = (doy) => { const age = ((doy + 11) % 29.53) / 29.53; return 0.5 - 0.5 * Math.cos(age * 2 * Math.PI); };
// main.js sunTransmit: sunlight at the sea surface per unit above the atmosphere, six bands, straight ray
export function sunTransmit(atm, elDeg) {
  const R0 = 6360, RT = 6480, s = Math.sin((elDeg + refraction(elDeg)) * Math.PI / 180), r = R0 + 0.005;
  const dsc = r * r * (s * s - 1) + RT * RT, d = -r * s + Math.sqrt(Math.max(dsc, 0));
  const n = 64, vis = smooth(-0.92, -0.45, elDeg);
  if (vis <= 0) return [0, 0, 0];
  const t = [];
  for (let b = 0; b < 2; b++) for (let c = 0; c < 3; c++) {
    const l = BANDS[b][c]; let tau = 0;
    for (let i = 0; i < n; i++) {
      const x = (i + 0.5) / n, tt = x * x * d, dt = (2 * x / n) * d, h = Math.max(Math.sqrt(r * r + tt * tt + 2 * r * tt * s) - R0, 0);
      const prof = atm.share * (1 - smooth(atm.zi * 0.8, atm.zi * 1.2, h)) / atm.zi + (1 - atm.share) * Math.exp(-h / atm.Hf) / atm.Hf;
      const sd = (h - 20) / 3.5, kd = (h - atm.smokeZ) / Math.max(atm.smokeTh, 0.1);
      tau += dt * (BRAY[b][c] * Math.exp(-h / 8) + atm.aod * Math.pow(l / 0.5, -atm.alpha) * prof + atm.saod * Math.pow(l / 0.55, -1.2) * Math.exp(-sd * sd) / 6.2
        + atm.smokeAod * Math.pow(l / 0.55, -1.6) * Math.exp(-kd * kd) / (Math.max(atm.smokeTh, 0.1) * 1.772) + BOZ[b][c] * atm.ozone * Math.max(1 - Math.abs(h - 25) / 15, 0));
    }
    t.push(Math.exp(-tau));
  }
  return SIX.map((row) => Math.max(0, row.reduce((a, v, i) => a + v * t[i], 0)) * vis);
}
const PATAT = { V: [11.84, 1.518, -0.057], B: [11.84, 1.411, -0.041], R: [11.40, 1.567, -0.064] };
export function twilightRGB(dep, sunPower) {
  if (dep < 5) return [0, 0, 0];
  const z = Math.min(dep + 90, 105) - 95;
  const m = (c) => c[0] + c[1] * z + c[2] * z * z;
  const L = (mag) => 1.08e5 * Math.pow(10, -0.4 * mag) * 1.36;
  const g = L(m(PATAT.V)), b = L(m(PATAT.B) - 0.3), r = L(m(PATAT.R) + 0.35);
  const k = Math.PI * sunPower * SKY_GAIN / 133775 * smooth(5, 8, dep);
  return [r * k * 0.8, g * k, b * k * 1.25];
}
export function cloudVeil(atm, el) {
  const s = Math.max(Math.sin((el + refraction(el)) * Math.PI / 180), 0.06), lay = (cov, tau) => 1 - cov * (1 - Math.exp(-tau / s));
  const low = atm.low.cover >= 0 ? atm.low.cover : 0;
  let tL = lay(low, atm.low.tau);
  if (atm.gapKm > 0) { const under = atm.low.base / Math.max(atm.gapKm, 1) * 57.3; tL = lerpN(tL, 1, smooth(under * 1.3, under * 0.7, el)); }
  return Math.max(0.03, tL * lay(atm.mid.cover, atm.mid.tau) * lay(atm.high.cover, atm.high.tau));
}
// main.js atmWrite, returning the 48 floats instead of writing a global buffer
export function atmPack(atm, sunTrue, moonL, cloudOff, simTime, sunPower) {
  const el0 = Math.asin(sunTrue[1]) / D2R, el = (el0 + refraction(el0)) * D2R, hz = Math.hypot(sunTrue[0], sunTrue[2]) || 1, ce = Math.cos(el);
  const dep = -Math.asin(sunTrue[1]) * 180 / Math.PI;
  const tw = twilightRGB(dep, sunPower);
  const lowC = atm.low.cover >= 0 ? atm.low.cover : 0;
  return new Float32Array([sunTrue[0] / hz * ce, Math.sin(el), sunTrue[2] / hz * ce, Math.PI * sunPower * SKY_GAIN,
    atm.aod, atm.alpha, atm.g, atm.ssa, atm.zi, atm.Hf, atm.share, atm.saod,
    atm.smokeAod, atm.smokeZ, atm.smokeTh, atm.smokeSsa,
    atm.ozone, atm.albedo, atm.city * smooth(6, 12, dep), 1,
    lowC, atm.low.base, atm.low.top, atm.low.tau,
    atm.mid.cover, atm.mid.h, atm.mid.tau, atm.mid.sheet,
    atm.high.cover, atm.high.h, atm.high.tau, atm.high.angle,
    cloudOff[0] * 3.6, cloudOff[1] * 3.6, atm.gapKm, simTime,
    tw[0], tw[1], tw[2], dep,
    ...atm.seed,
    moonL * smooth(4, 12, dep), smooth(11, 18, dep) * (1 - 0.8 * moonL), smooth(5, 13, dep) * (1 - 0.45 * moonL), 1]);
}
export const bandData = (i) => new Float32Array([...BANDS[i], 0, ...BRAY[i], 0, ...BOZ[i], 0, 0, 0, 0, 0]);
