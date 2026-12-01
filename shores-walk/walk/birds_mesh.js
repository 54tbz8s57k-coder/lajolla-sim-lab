// (v125) Bird meshes for walk/birds.js: a brown pelican (2.1 m span, long bill and pouch, slotted primaries) and a gull
// (1.4 m span, western gull proportions; the other gulls are scaled from it). Bird frame: +x right wing, +y up, +z forward,
// metres, origin at the body's centre. 8 floats per vertex: position, part + chord fraction / 2, normal, span fraction.
// Parts: 0 body, 1 wing, 2 head, 3 bill, 4 pouch, 5 tail, 6 legs and feet. Built once on the CPU, drawn instanced.
// Dimensions: pelican mass 2.65 kg, span 2.10 m, wing area 0.45 m2 (Pennycuick 1983 via Stokes & Lucas 2021); length
// about 1.25 m with the bill [field guides, estimate]. Gull span 1.4 m [field guides, estimate].
const norm = (v) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function Builder() {
  const out = [];
  const vert = (p, n, part, w, s) => out.push(p[0], p[1], p[2], part + Math.min(Math.max(w, 0), 0.999) * 0.5, n[0], n[1], n[2], s);
  // a grid P[i][j] (i wraps if wrapI), with an outward hint per vertex; normals by central differences
  function grid(P, wrapI, part, hint, attr) {
    const ni = P.length, nj = P[0].length, N = [];
    for (let i = 0; i < ni; i++) {
      N.push([]);
      for (let j = 0; j < nj; j++) {
        const ip = wrapI ? (i + 1) % ni : Math.min(i + 1, ni - 1), im = wrapI ? (i - 1 + ni) % ni : Math.max(i - 1, 0);
        const jp = Math.min(j + 1, nj - 1), jm = Math.max(j - 1, 0);
        let n = norm(cross(sub(P[ip][j], P[im][j]), sub(P[i][jp], P[i][jm])));
        const h = hint(i, j, P[i][j]); if (dot(n, h) < 0) n = [-n[0], -n[1], -n[2]];
        if (!isFinite(n[0]) || (n[0] === 0 && n[1] === 0 && n[2] === 0)) n = norm(h);
        N[i].push(n);
      }
    }
    const V = (i, j) => { const [w, s] = attr(i, j, P[i][j]); vert(P[i][j], N[i][j], part, w, s); };
    const iMax = wrapI ? ni : ni - 1;
    for (let i = 0; i < iMax; i++) for (let j = 0; j < nj - 1; j++) {
      const i2 = (i + 1) % ni;
      V(i, j); V(i2, j); V(i2, j + 1); V(i, j); V(i2, j + 1); V(i, j + 1);
    }
  }
  // a loft along z through elliptical sections {z, y, rx, ry, x}; xf maps the local point (for legs), ends capped
  function loft(secs, nr, part, sOf = () => 0, xf = null) {
    const P = [];
    for (let k = 0; k < nr; k++) {
      const a = (k / nr) * 2 * Math.PI, ca = Math.cos(a), sa = Math.sin(a); P.push([]);
      for (const s of secs) { const p = [(s.x || 0) + s.rx * ca, s.y + s.ry * sa, s.z]; P[k].push(xf ? xf(p) : p); }
    }
    const hint = (i, j) => { const a = (i / nr) * 2 * Math.PI, s = secs[j]; const h = [Math.cos(a) / s.rx, Math.sin(a) / s.ry, j === 0 ? -0.3 : j === secs.length - 1 ? 0.3 : 0]; return xf ? sub(xf(h), xf([0, 0, 0])) : h; };
    grid(P, true, part, hint, (i, j) => [0, sOf(secs[j])]);
    // caps
    for (const [j, sg] of [[0, -1], [secs.length - 1, 1]]) {
      const s = secs[j]; if (s.rx < 1e-4) continue;
      let c = [s.x || 0, s.y, s.z + sg * 0.25 * Math.min(s.rx, s.ry)]; if (xf) c = xf(c);
      let n = [0, 0, sg]; if (xf) n = norm(sub(xf(n), xf([0, 0, 0])));
      for (let k = 0; k < nr; k++) { const a = P[k][j], b = P[(k + 1) % nr][j]; vert(c, n, part, 0, sOf(s)); vert(a, n, part, 0, sOf(s)); vert(b, n, part, 0, sOf(s)); }
    }
  }
  // a wing: stations {u, zle, c, t, y} from the shoulder (x0) out, both surfaces; side +1 right, -1 left
  function wing(st, x0, side, umax, camber, xform = null) {
    const W = [0, 0.04, 0.12, 0.25, 0.42, 0.62, 0.82, 1.0];
    const th = (w) => 1.5 * Math.sqrt(w) * (1 - w) * (1 - 0.3 * w);
    for (const top of [1, -1]) {
      const P = [];
      for (let i = 0; i < W.length; i++) {
        const w = W[i]; P.push([]);
        for (const s of st) {
          const y = s.y + camber * s.c * 4 * w * (1 - w) + top * 0.5 * s.t * th(w);
          let p = [side * (x0 + s.u), y, s.zle - w * s.c];
          if (xform) p = xform(p);
          P[i].push(p);
        }
      }
      grid(P, false, 1, () => [0, top, 0], (i, j) => [W[i], Math.min(st[j].u / umax, 1)]);
    }
  }
  return { out, vert, grid, loft, wing };
}

function pelican(B) {
  // body: rump to the retracted neck's base (in flight the neck folds back and the head rests on the shoulders)
  B.loft([
    { z: -0.44, y: 0.02, rx: 0.025, ry: 0.02 }, { z: -0.38, y: 0.015, rx: 0.07, ry: 0.055 }, { z: -0.26, y: 0.0, rx: 0.135, ry: 0.115 },
    { z: -0.08, y: 0.0, rx: 0.17, ry: 0.15 }, { z: 0.08, y: 0.0, rx: 0.17, ry: 0.155 }, { z: 0.2, y: 0.02, rx: 0.145, ry: 0.14 },
    { z: 0.28, y: 0.05, rx: 0.11, ry: 0.11 }, { z: 0.33, y: 0.09, rx: 0.085, ry: 0.085 }, { z: 0.36, y: 0.115, rx: 0.07, ry: 0.07 },
  ], 18, 0, (s) => s.z);
  B.loft([
    { z: 0.31, y: 0.13, rx: 0.055, ry: 0.06 }, { z: 0.35, y: 0.145, rx: 0.07, ry: 0.075 }, { z: 0.41, y: 0.145, rx: 0.066, ry: 0.07 },
    { z: 0.46, y: 0.135, rx: 0.047, ry: 0.05 }, { z: 0.49, y: 0.128, rx: 0.028, ry: 0.032 },
  ], 14, 2, (s) => s.z);
  // the bill: long, flat, a little down from the head, hooked at the tip
  const bill = []; for (let k = 0; k <= 7; k++) { const t = k / 7, z = 0.47 + 0.34 * t; bill.push({ z, y: 0.125 - 0.05 * t - (t > 0.93 ? 0.012 : 0), rx: 0.028 - 0.012 * t, ry: 0.017 - 0.006 * t }); }
  bill[7].rx = 0.012; bill[7].ry = 0.008;
  B.loft(bill, 10, 3, (s) => s.z);
  // the pouch: slung under the bill's base half
  const po = []; for (let k = 0; k <= 6; k++) { const t = k / 6, z = 0.46 + 0.27 * t, d = 0.045 * Math.sin(Math.PI * Math.min(t * 1.1, 1)) + 0.006; po.push({ z, y: 0.125 - 0.05 * t * (0.34 / 0.27) * 0.8 - 0.017 - d * 0.5, rx: 0.022 - 0.006 * t, ry: d * 0.5 + 0.004 }); }
  B.loft(po, 10, 4, (s) => s.z);
  // tail: short, square
  B.loft([{ z: -0.38, y: 0.025, rx: 0.06, ry: 0.016 }, { z: -0.48, y: 0.02, rx: 0.095, ry: 0.012 }, { z: -0.58, y: 0.015, rx: 0.11, ry: 0.008 }], 12, 5, () => 0);
  // wings: arm and hand to the wrist at about 0.42 of the half span, then five slotted primaries ("fingers")
  const umax = 0.93, x0 = 0.11;
  const st = [
    { u: 0.0, zle: 0.1, c: 0.4, t: 0.055, y: 0.05 }, { u: 0.1, zle: 0.11, c: 0.4, t: 0.05, y: 0.05 }, { u: 0.2, zle: 0.115, c: 0.39, t: 0.044, y: 0.05 },
    { u: 0.3, zle: 0.12, c: 0.38, t: 0.038, y: 0.05 }, { u: 0.4, zle: 0.12, c: 0.36, t: 0.032, y: 0.05 }, { u: 0.5, zle: 0.1, c: 0.33, t: 0.026, y: 0.048 },
    { u: 0.6, zle: 0.075, c: 0.29, t: 0.02, y: 0.046 }, { u: 0.7, zle: 0.045, c: 0.25, t: 0.016, y: 0.044 }, { u: 0.77, zle: 0.02, c: 0.22, t: 0.014, y: 0.043 },
  ];
  for (const side of [1, -1]) {
    B.wing(st, x0, side, umax, 0.05);
    // fingers: fan from slightly forward to swept back, the outer ones longest
    for (let f = 0; f < 5; f++) {
      const u0 = 0.77, zr = 0.02 - 0.22 * (f + 0.5) / 5, beta = 0.12 - 0.13 * f, len = 0.2 - 0.02 * Math.abs(f - 1.5), wd = 0.044;
      const fs = [0, 0.33, 0.66, 1].map((q) => ({ u: q * len, zle: wd * 0.5, c: wd * (1 - 0.55 * q), t: 0.008 * (1 - 0.5 * q), y: 0.043 - 0.01 * q }));
      // (fan by rotating each feather's span axis about y)
      const xr = (p) => { const lx = Math.abs(p[0]) - x0, lz = p[2]; const ca = Math.cos(beta), sa = Math.sin(beta);
        return [side * (x0 + u0 + lx * ca), p[1], zr + lx * sa + lz * ca]; };
      B.wing(fs, x0, side, umax + 0.2, 0.0, (p) => { const q = xr(p); return q; });
    }
  }
  // the span fraction of finger vertices: from their position (set after, below)
  // legs and webbed feet (shown standing): body centre 0.30 m over the ground [estimate]
  for (const sx of [1, -1]) {
    B.loft([{ z: 0, y: 0, rx: 0.02, ry: 0.02 }, { z: 0.12, y: 0, rx: 0.014, ry: 0.014 }, { z: 0.22, y: 0, rx: 0.012, ry: 0.012 }], 6, 6, () => 0,
      (p) => [sx * 0.07 + p[0], -0.08 - p[2], 0.02 + p[1]]);
    B.loft([{ z: -0.02, y: 0, rx: 0.02, ry: 0.006 }, { z: 0.05, y: 0, rx: 0.045, ry: 0.004 }, { z: 0.1, y: 0, rx: 0.03, ry: 0.003 }], 6, 6, () => 0,
      (p) => [sx * 0.07 + p[0], -0.3 + p[1], 0.02 + p[2]]);
  }
}

function gull(B) {
  B.loft([
    { z: -0.2, y: 0.02, rx: 0.018, ry: 0.014 }, { z: -0.15, y: 0.015, rx: 0.045, ry: 0.038 }, { z: -0.06, y: 0.0, rx: 0.075, ry: 0.07 },
    { z: 0.04, y: 0.0, rx: 0.085, ry: 0.082 }, { z: 0.12, y: 0.012, rx: 0.075, ry: 0.073 }, { z: 0.18, y: 0.035, rx: 0.055, ry: 0.055 },
    { z: 0.215, y: 0.055, rx: 0.044, ry: 0.044 },
  ], 16, 0, (s) => s.z);
  B.loft([
    { z: 0.195, y: 0.07, rx: 0.04, ry: 0.043 }, { z: 0.235, y: 0.08, rx: 0.05, ry: 0.052 }, { z: 0.275, y: 0.078, rx: 0.045, ry: 0.046 },
    { z: 0.305, y: 0.072, rx: 0.028, ry: 0.03 }, { z: 0.318, y: 0.07, rx: 0.014, ry: 0.017 },
  ], 12, 2, (s) => s.z);
  B.loft([{ z: 0.31, y: 0.068, rx: 0.011, ry: 0.014 }, { z: 0.34, y: 0.066, rx: 0.008, ry: 0.012 }, { z: 0.365, y: 0.063, rx: 0.006, ry: 0.009 }, { z: 0.378, y: 0.06, rx: 0.003, ry: 0.004 }], 8, 3, (s) => s.z);
  B.loft([{ z: -0.17, y: 0.022, rx: 0.04, ry: 0.01 }, { z: -0.23, y: 0.02, rx: 0.055, ry: 0.008 }, { z: -0.29, y: 0.018, rx: 0.06, ry: 0.005 }], 10, 5, () => 0);
  const umax = 0.64, x0 = 0.06;
  const st = [
    { u: 0.0, zle: 0.055, c: 0.19, t: 0.03, y: 0.035 }, { u: 0.08, zle: 0.065, c: 0.19, t: 0.027, y: 0.036 }, { u: 0.17, zle: 0.072, c: 0.185, t: 0.024, y: 0.036 },
    { u: 0.26, zle: 0.075, c: 0.175, t: 0.02, y: 0.036 }, { u: 0.34, zle: 0.06, c: 0.158, t: 0.016, y: 0.035 }, { u: 0.42, zle: 0.035, c: 0.135, t: 0.013, y: 0.034 },
    { u: 0.5, zle: 0.0, c: 0.105, t: 0.01, y: 0.033 }, { u: 0.57, zle: -0.04, c: 0.07, t: 0.007, y: 0.032 }, { u: 0.62, zle: -0.075, c: 0.035, t: 0.004, y: 0.031 },
    { u: 0.64, zle: -0.095, c: 0.01, t: 0.002, y: 0.031 },
  ];
  for (const side of [1, -1]) B.wing(st, x0, side, umax, 0.07);
  // legs: body centre 0.16 m over the ground [estimate]
  for (const sx of [1, -1]) {
    B.loft([{ z: 0, y: 0, rx: 0.009, ry: 0.009 }, { z: 0.06, y: 0, rx: 0.006, ry: 0.006 }, { z: 0.115, y: 0, rx: 0.005, ry: 0.005 }], 6, 6, () => 0,
      (p) => [sx * 0.03 + p[0], -0.045 - p[2], 0.01 + p[1]]);
    B.loft([{ z: -0.012, y: 0, rx: 0.01, ry: 0.003 }, { z: 0.025, y: 0, rx: 0.022, ry: 0.0025 }, { z: 0.05, y: 0, rx: 0.016, ry: 0.002 }], 6, 6, () => 0,
      (p) => [sx * 0.03 + p[0], -0.16 + p[1], 0.01 + p[2]]);
  }
}

export function buildBirdMeshes() {
  const P = Builder(); pelican(P);
  // finger span fraction from x (the wing() call gave them their own scale)
  for (let o = 0; o < P.out.length; o += 8) if (Math.floor(P.out[o + 3]) === 1) P.out[o + 7] = Math.min(Math.max((Math.abs(P.out[o]) - 0.11) / 0.93, 0), 1);
  const G = Builder(); gull(G);
  const nP = P.out.length / 8, nG = G.out.length / 8;
  const all = new Float32Array(P.out.length + G.out.length); all.set(P.out, 0); all.set(G.out, P.out.length);
  return { data: all, nP, nG, firstG: nP };
}
