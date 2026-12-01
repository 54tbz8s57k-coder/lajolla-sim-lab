// Scene geometry (world metres: ground y = 0, domain centred on x = z = 0) and particle seeding.

function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function hash3(x, y, z) {
  let h = Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263) + Math.imul(z | 0, 2147483647);
  h = Math.imul(h ^ (h >>> 13), 1274126177); h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}
function vnoise(x, y, z) {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
  const fx = x - xi, fy = y - yi, fz = z - zi;
  const s = (t) => t * t * (3 - 2 * t);
  const u = s(fx), v = s(fy), w = s(fz);
  const L = (a, b, t) => a + (b - a) * t;
  const c = (i, j, k) => hash3(xi + i, yi + j, zi + k);
  return L(L(L(c(0, 0, 0), c(1, 0, 0), u), L(c(0, 1, 0), c(1, 1, 0), u), v),
           L(L(c(0, 0, 1), c(1, 0, 1), u), L(c(0, 1, 1), c(1, 1, 1), u), v), w);
}

// ---------------------------------------------------------------- shapes
const frustum = (x, y, z, cx, cz, y0, y1, r0, r1) => {
  if (y < y0 || y > y1) return false;
  const r = r0 + (r1 - r0) * (y - y0) / (y1 - y0);
  return (x - cx) ** 2 + (z - cz) ** 2 <= r * r;
};
const merlonRing = (x, y, z, cx, cz, y0, y1, rIn, rOut, count) => {
  if (y < y0 || y > y1) return false;
  const dx = x - cx, dz = z - cz, rr = Math.hypot(dx, dz);
  if (rr > rOut || rr < rIn) return false;
  const a = (Math.atan2(dz, dx) / (2 * Math.PI) + 1) * count;
  return (a % 1) < 0.5;
};

function inCastle(x, y, z) {
  // base platform (sloped square)
  if (y >= 0 && y <= 0.05) {
    const hs = 0.195 - 0.35 * y;
    if (Math.abs(x) <= hs && Math.abs(z) <= hs) return true;
  }
  // corner towers (bucket frustums) with merlons
  for (const sx of [-1, 1]) for (const sz of [-1, 1]) {
    const cx = 0.13 * sx, cz = 0.13 * sz;
    if (frustum(x, y, z, cx, cz, 0.05, 0.17, 0.047, 0.040)) return true;
    if (merlonRing(x, y, z, cx, cz, 0.17, 0.195, 0.022, 0.040, 4)) return true;
  }
  // keep
  if (frustum(x, y, z, 0, 0, 0.05, 0.22, 0.080, 0.068)) return true;
  if (merlonRing(x, y, z, 0, 0, 0.22, 0.247, 0.042, 0.068, 6)) return true;
  // curtain walls with crenels, gate in the +z wall
  const wallY = 0.125;
  for (const [ax, along] of [['x', 0.13], ['x', -0.13], ['z', 0.13], ['z', -0.13]]) {
    const u = ax === 'x' ? x : z;       // coordinate along the wall
    const v = ax === 'x' ? z : x;       // across
    if (Math.abs(v - along) > 0.016 || Math.abs(u) > 0.13 || y < 0.05) continue;
    if (ax === 'x' && along > 0) {      // gate
      if (Math.abs(u) < 0.026 && (y < 0.095 || u * u + (y - 0.095) ** 2 < 0.026 ** 2)) continue;
    }
    if (y <= wallY) return true;
    if (y <= wallY + 0.016 && ((u / 0.034 + 100) % 1) < 0.5) return true;
  }
  return false;
}

// loose-sand patch: flat top of height H, edges tapering to zero over 10 cm (about 25 deg), wobbly outline
function bedHeight(x, z, hx, hz, H) {
  const wob = 0.025 * (vnoise(x * 9 + 1.7, 0.5, z * 9 + 4.2) - 0.5);
  const ex = hx - Math.abs(x) + wob, ez = hz - Math.abs(z) + wob;
  const e = Math.min(ex, ez);
  if (e <= 0) return 0;
  const s = Math.min(1, e / 0.10);
  return H * s * s * (3 - 2 * s);
}

export const COLUMN ={ r0: 0.12, H0: 0.12 };
export const FUNNEL = { neckY: 0.20, neckR: 0.03, tubeLen: 0.03, tanA: Math.tan(35 * Math.PI / 180), topY: 0.42, fillTop: 0.40, plugT: 0.4 };
// angle-of-repose lab (proof/TOLERANCES.md Test 1): D = 4 cm orifice 0.20 m up, over a 7 cm pedestal 0.12 m up
export const REPOSE_FUNNEL = { neckY: 0.23, neckR: 0.02, tubeLen: 0.03, tanA: Math.tan(35 * Math.PI / 180), topY: 0.42, fillTop: 0.32, plugT: 0.3 };
export const PLATE = { r: 0.07, top: 0.12 };
// Test 1b (TOLERANCES addendum): larger plate so the pile is 10+ cells high; D = 6 cm orifice
export const REPOSE2_FUNNEL = { neckY: 0.28, neckR: 0.03, tubeLen: 0.03, tanA: Math.tan(35 * Math.PI / 180), topY: 0.45, fillTop: 0.43, plugT: 0.3 };
export const PLATE2 = { r: 0.12, top: 0.12 };

function inFunnelFill(x, y, z, dx, F) {
  const h = y - F.neckY;
  if (y > F.fillTop || h < -F.tubeLen + 1.6 * dx) return false;
  const R = F.neckR + Math.max(h, 0) * F.tanA;
  const r = Math.hypot(x, z);
  return r < R - 1.6 * dx;
}

export const SCENES = {
  castle: {
    label: 'Sandcastle (wet, then dry it)', wet: true, dries: true,
    bbox: [-0.2, 0, -0.2, 0.2, 0.25, 0.2], inside: (x, y, z) => inCastle(x, y, z),
    cam: { yaw: 0.55, pitch: 0.34, dist: 0.95, ty: 0.08 },
  },
  column: {
    label: 'Granular column collapse (lab test)', wet: false,
    bbox: [-COLUMN.r0, 0, -COLUMN.r0, COLUMN.r0, COLUMN.H0, COLUMN.r0],
    inside: (x, y, z) => x * x + z * z <= COLUMN.r0 * COLUMN.r0,
    cam: { yaw: 0.5, pitch: 0.42, dist: 1.05, ty: 0.03 },
  },
  pour: {
    label: 'Hourglass pour (funnel)', wet: false,
    bbox: [-0.18, FUNNEL.neckY - FUNNEL.tubeLen, -0.18, 0.18, FUNNEL.fillTop, 0.18],
    inside: (x, y, z, dx) => inFunnelFill(x, y, z, dx, FUNNEL), funnel: FUNNEL,
    cam: { yaw: 0.6, pitch: 0.22, dist: 1.25, ty: 0.17 },
  },
  repose: {
    label: 'Angle of repose (pour onto a plate)', wet: false, funnel: REPOSE_FUNNEL, plate: PLATE,
    bbox: [-0.1, REPOSE_FUNNEL.neckY - REPOSE_FUNNEL.tubeLen, -0.1, 0.1, REPOSE_FUNNEL.fillTop, 0.1],
    inside: (x, y, z, dx) => inFunnelFill(x, y, z, dx, REPOSE_FUNNEL),
    cam: { yaw: 0.6, pitch: 0.18, dist: 0.9, ty: 0.14 },
  },
  repose2: {
    label: 'Angle of repose, large plate (proof Test 1b)', wet: false, funnel: REPOSE2_FUNNEL, plate: PLATE2,
    bbox: [-0.16, REPOSE2_FUNNEL.neckY - REPOSE2_FUNNEL.tubeLen, -0.16, 0.16, REPOSE2_FUNNEL.fillTop, 0.16],
    inside: (x, y, z, dx) => inFunnelFill(x, y, z, dx, REPOSE2_FUNNEL),
    cam: { yaw: 0.6, pitch: 0.18, dist: 1.1, ty: 0.16 },
  },
  // Beds are sunken boxes flush with the beach: the grid treats the beach around the box as solid
  // (sim_wgsl rimSolid) and the renderer draws the beach plane at the bed's surface height.
  drag: {
    label: 'Hand raking through sand', wet: false, bed: { hx: 0.27, hz: 0.27, H: 0.04 },
    bbox: [-0.27, 0, -0.27, 0.27, 0.04, 0.27], inside: () => true,
    cam: { yaw: 0.45, pitch: 0.62, dist: 0.95, ty: 0.03 },
  },
  foot: {
    label: 'Footprints', wet: false, bed: { hx: 0.21, hz: 0.33, H: 0.05 },
    bbox: [-0.21, 0, -0.33, 0.21, 0.05, 0.33], inside: () => true,
    cam: { yaw: 0.9, pitch: 0.55, dist: 1.0, ty: 0.04 },
  },
};

// Lab column (proof Test 2-4): radius R0, height H0, dry or wet. Registered as SCENES.labcol.
export function makeColumnScene(R0, H0, wet) {
  SCENES.labcol = {
    label: `Lab column a=${(H0 / R0).toFixed(2)}`, wet, R0, H0,
    bbox: [-R0, 0, -R0, R0, H0, R0], inside: (x, y, z) => x * x + z * z <= R0 * R0,
    cam: { yaw: 0.5, pitch: 0.42, dist: 0.6 + 2.5 * R0 + H0, ty: 0.03 },
  };
  return SCENES.labcol;
}

// Slab (proof diagnostic: floor friction): box hx x h x hz at height y0, initial velocity v0 = [vx, vy, vz]
export function makeSlabScene(hx, h, hz, v0, y0 = 0, plate = null) {
  SCENES.slab = {
    label: 'Slab slide (friction check)', wet: false, v0, plate,
    bbox: [-hx, y0, -hz, hx, y0 + h, hz], inside: () => true,
    cam: { yaw: 0.5, pitch: 0.42, dist: 1.0, ty: 0.03 },
  };
  return SCENES.slab;
}

// Seed particles: 2 per dx per axis (8 per cell), jittered. Returns typed arrays in SIM coordinates.
// Depth below the free surface of every voxel (spacing s) inside the scene shape: two-pass chamfer
// distance transform from the outside voxels at y >= 0 (the ground below does not dry the sand).
function depthField(sc, s) {
  const [x0, y0, z0, x1, y1, z1] = sc.bbox;
  const nx = Math.ceil((x1 - x0) / s) + 4, ny = Math.ceil((y1 - y0) / s) + 3, nz = Math.ceil((z1 - z0) / s) + 4;
  const ox = x0 - 2 * s, oy = y0 - s, oz = z0 - 2 * s;
  const D = new Float32Array(nx * ny * nz);
  const id = (i, j, k) => (i * ny + j) * nz + k;
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++) {
    const x = ox + (i + 0.5) * s, y = oy + (j + 0.5) * s, z = oz + (k + 0.5) * s;
    D[id(i, j, k)] = (y < 0 || sc.inside(x, y, z, 2 * s)) ? 1e9 : 0;
  }
  const a = 1, b = Math.SQRT2, c = Math.sqrt(3);
  const pass = (dir) => {
    const r = (n) => (dir > 0 ? [...Array(n).keys()] : [...Array(n).keys()].reverse());
    for (const i of r(nx)) for (const j of r(ny)) for (const k of r(nz)) {
      let d = D[id(i, j, k)]; if (d === 0) continue;
      for (let di = -1; di <= 1; di++) for (let dj = -1; dj <= 1; dj++) for (let dk = -1; dk <= 1; dk++) {
        // only the half-neighbourhood already visited in this sweep direction
        const o = (di * 9 + dj * 3 + dk) * dir; if (o >= 0) continue;
        const ii = i + di, jj = j + dj, kk = k + dk;
        if (ii < 0 || jj < 0 || kk < 0 || ii >= nx || jj >= ny || kk >= nz) continue;
        const w = [a, b, c][Math.abs(di) + Math.abs(dj) + Math.abs(dk) - 1];
        const v = D[id(ii, jj, kk)] + w; if (v < d) d = v;
      }
      D[id(i, j, k)] = d;
    }
  };
  pass(1); pass(-1);
  return (x, y, z) => {
    const i = Math.floor((x - ox) / s), j = Math.floor((y - oy) / s), k = Math.floor((z - oz) / s);
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return 0;
    return Math.min(D[id(i, j, k)], 1e3) * s;
  };
}

export function buildParticles(sceneKey, dx, floorY, wet, shuffle = false) {
  const sc = SCENES[sceneKey];
  const s = dx / 2;
  const depthAt = sc.dries ? depthField(sc, s) : null;
  const r = rng(1234567);
  const [x0, y0, z0, x1, y1, z1] = sc.bbox;
  const pts = [];
  for (let x = x0 + s * 0.5; x < x1; x += s) {
    for (let y = y0 + s * 0.5; y < y1; y += s) {
      for (let z = z0 + s * 0.5; z < z1; z += s) {
        const jx = x + (r() - 0.5) * 0.9 * s, jy = y + (r() - 0.5) * 0.9 * s, jz = z + (r() - 0.5) * 0.9 * s;
        if (sc.inside(jx, jy, jz, dx)) pts.push(jx, jy, jz);
      }
    }
  }
  const N = pts.length / 3;
  if (shuffle) {   // random particle order: fewer same-address atomics within a warp in P2G
    for (let i = N - 1; i > 0; i--) {
      const j = Math.floor(r() * (i + 1));
      for (let a = 0; a < 3; a++) { const t = pts[3 * i + a]; pts[3 * i + a] = pts[3 * j + a]; pts[3 * j + a] = t; }
    }
  }
  const pos = new Float32Array(N * 4), vel = new Float32Array(N * 4), F = new Float32Array(N * 12);
  for (let i = 0; i < N; i++) {
    const x = pts[3 * i], y = pts[3 * i + 1], z = pts[3 * i + 2];
    pos[4 * i] = x + 0.5; pos[4 * i + 1] = y + floorY; pos[4 * i + 2] = z + 0.5; pos[4 * i + 3] = r();
    vel[4 * i + 3] = wet ? 1 : 0;
    if (sc.v0) { vel[4 * i] = sc.v0[0]; vel[4 * i + 1] = sc.v0[1]; vel[4 * i + 2] = sc.v0[2]; }
    const mult = 0.6 + 0.8 * vnoise(x * 25 + 3.1, y * 25 + 7.7, z * 25 + 1.3);
    F[12 * i + 3] = mult;   // the F buffer holds D = F - I (zero at rest), see G2P
    if (depthAt) {        // drying depth: true depth below the surface, made patchy at 3 cm and 1 cm
      const n1 = vnoise(x * 30 + 11.3, y * 30 + 2.9, z * 30 + 5.1), n2 = vnoise(x * 95 + 1.1, y * 95 + 8.3, z * 95 + 3.7);
      F[12 * i + 7] = depthAt(x, y, z) * (0.55 + 0.9 * n1) + 0.006 * (n2 - 0.5);
    }
  }
  return { N, pos, vel, F };
}
