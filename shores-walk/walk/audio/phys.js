// Walk audio physics (copied and trimmed from demo/audio_bench/src/physics.js): ISO 9613-1 air absorption,
// Mackenzie sound speed, Francois-Garrison absorption, Pekeris cut-off, Bolin and Abom surf level.
export const cAir = (T) => 331.3 * Math.sqrt(1 + T / 273.15);
// ISO 9613-1 pure-tone absorption, dB per metre
export function isoAlpha(f, T_C, RH, pkPa = 101.325) {
  const T = T_C + 273.15, T0 = 293.15, T01 = 273.16, pr = pkPa / 101.325;
  const Csat = -6.8346 * Math.pow(T01 / T, 1.261) + 4.6151, h = RH * Math.pow(10, Csat) / pr;
  const frO = pr * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h));
  const frN = pr * Math.pow(T / T0, -0.5) * (9 + 280 * h * Math.exp(-4.170 * (Math.pow(T / T0, -1 / 3) - 1)));
  return 8.686 * f * f * (1.84e-11 / pr * Math.sqrt(T / T0) + Math.pow(T / T0, -2.5) * (
    0.01275 * Math.exp(-2239.1 / T) / (frO + f * f / frO) + 0.1068 * Math.exp(-3352 / T) / (frN + f * f / frN)));
}
// the frequency at which a path of r metres has lost 3 dB to absorption (the one-pole pair is set from it)
const FGRID = Array.from({ length: 48 }, (_, i) => 200 * Math.pow(2, i / 6));   // 200 Hz - 51 kHz
let AT = null;
export function airTable(T, RH) { AT = { T, RH, a: FGRID.map((f) => isoAlpha(f, T, RH)) }; }
export function airCut(r) {
  if (!AT) airTable(18, 75);
  for (let i = 0; i < FGRID.length; i++) if (AT.a[i] * r > 3) {
    if (!i) return FGRID[0];
    const a0 = AT.a[i - 1] * r, a1 = AT.a[i] * r, u = (3 - a0) / (a1 - a0);
    return FGRID[i - 1] * Math.pow(FGRID[i] / FGRID[i - 1], u);
  }
  return 22000;
}
export const mackenzie = (T, S, D) => 1448.96 + 4.591 * T - 5.304e-2 * T * T + 2.374e-4 * T * T * T + 1.340 * (S - 35) + 1.630e-2 * D
  + 1.675e-7 * D * D - 1.025e-2 * T * (S - 35) - 7.139e-13 * T * D * D * D;
// Francois-Garrison (1982), dB/km, f in kHz
export function fgAlpha(fk, T, S, D, pH = 8) {
  const c = 1412 + 3.21 * T + 1.19 * S + 0.0167 * D;
  const A1 = 8.86 / c * Math.pow(10, 0.78 * pH - 5), f1 = 2.8 * Math.sqrt(S / 35) * Math.pow(10, 4 - 1245 / (T + 273));
  const A2 = 21.44 * S / c * (1 + 0.025 * T), P2 = 1 - 1.37e-4 * D + 6.2e-9 * D * D;
  const f2 = 8.17 * Math.pow(10, 8 - 1990 / (T + 273)) / (1 + 0.0018 * (S - 35));
  const P3 = 1 - 3.83e-5 * D + 4.9e-10 * D * D;
  const A3 = T <= 20 ? 4.937e-4 - 2.59e-5 * T + 9.11e-7 * T * T - 1.5e-8 * T * T * T : 3.964e-4 - 1.146e-5 * T + 1.45e-7 * T * T - 6.5e-10 * T * T * T;
  const f2k = fk * fk;
  return A1 * f1 * f2k / (f1 * f1 + f2k) + A2 * P2 * f2 * f2k / (f2 * f2 + f2k) + A3 * P3 * f2k;
}
// Pekeris waveguide over a fast fluid bed: mode 1 cut-off f0 = c_w / (4 h sqrt(1 - (c_w / c_b)^2)); sand bed c_b / c_w = 1.1
export const SAND = { cRatio: 1.1, rhoRatio: 1.9 };
export const pekerisCutoff = (cw, h) => cw / (4 * Math.max(h, 0.3) * Math.sqrt(1 - 1 / (SAND.cRatio * SAND.cRatio)));
// evanescent decay (Np/m) below cut-off: k_i = (2 pi f / c) sqrt((fc / f)^2 - 1)
export const evanK = (f, fc, cw) => (f >= fc ? 0 : 2 * Math.PI * f / cw * Math.sqrt((fc / f) * (fc / f) - 1));
// Bolin and Abom (2010): airborne surf level near a long beach, about 60 dB at Hs 0.4 m to 78 dB at Hs 2 m (at about 30 m);
// log-linear between, extended with care outside (clamped to 45-84 dB)
export const bolinL30 = (H) => Math.min(84, Math.max(45, 60 + 18 * Math.log10(Math.max(H, 0.05) / 0.4) / Math.log10(5)));
// a straight incoherent line segment from x1 to x2 (along-line coordinates relative to the foot of the perpendicular),
// perpendicular distance d: intensity relative to an infinite line at 30 m = 120 / (4 pi d) * (atan(x2/d) - atan(x1/d))
export const segI = (x1, x2, d) => { d = Math.max(d, 0.5); return 120 / (4 * Math.PI * d) * (Math.atan(x2 / d) - Math.atan(x1 / d)); };
export const db2p = (L) => Math.pow(10, L / 10);
export const clamp = (x, a, b) => Math.min(Math.max(x, a), b);
export const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
