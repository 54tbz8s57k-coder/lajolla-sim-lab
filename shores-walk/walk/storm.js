// (v127, M4 storm) The thunderstorm for the walk: one cumulonimbus cell (winter coastal or summer monsoon type, weather_states.md
// "Thunderstorm physics"), its lightning and its thunder. CPU side: where the cell is and what it looks like (the volume pass
// in storm_wgsl.js draws it), the lightning channel (a dielectric-breakdown tree for near cloud-to-ground strokes, a random
// walk for far and in-cloud ones), the stroke timing of each flash (stepped leader, return strokes, continuing current),
// the light the channel throws (a line light for the scene, a glow inside the cloud), the channel as screen segments for
// the composite (direct and mirrored in the sea), and the thunder each stroke makes, from the same channel geometry.
// Map frame: x east, z south, y up (m NAVD88). Real seconds for stroke timing (the strokes keep their timing at any weather speed-up).
import { cAir, isoAlpha } from './audio/phys.js';
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
function rng(seed) { let s = (seed >>> 0) || 0x9e3779b9; return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; }; }
function hash(...k) { let h = 0x811c9dc5; for (const v of k) { const s = String(v); for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); } } return h >>> 0; }
const V = { add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], mul: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], len: (a) => Math.hypot(a[0], a[1], a[2]) };
export const NSEG = 256;   // screen segments per list (direct, mirrored)
// light: the return stroke's frame-averaged line intensity J0 (scene units per steradian per metre) set so a 4 km channel
// 1 km away lights a level white surface to about 1.0 scene unit (a third of the noon sun at sunPower 3.2) [estimate:
// a close strike lights a dusk beach like daylight for a frame]. The channel's own pixel radiance follows from the same J.
const J0 = 450;
const COL = [0.84, 0.89, 1.0];   // the hot channel, blue-white (about 30,000 K peak, seen through air) [estimate]

// ---------------------------------------------------------------- channel generation
// dielectric breakdown (Niemeyer, Pietronero and Wiesmann 1984) on a vertical NX x NY grid, the potential by
// superposition of the channel cells' point-charge terms (1 - R1 / r), the fast form used for graphics, plus the ground
// plane's pull; growth probability ~ Phi^eta over the cells next to the channel. Returns cells with parents.
function dbm(rand, NX = 48, NY = 64, eta = 2.4) {
  const N = NX * NY, phi = new Float32Array(N), inC = new Uint8Array(N), isCand = new Uint8Array(N), par = new Int32Array(N).fill(-1), cells = [], cand = [];
  const add = (c, p) => {
    inC[c] = 1; par[c] = p; cells.push(c);
    const cx = c % NX, cy = (c / NX) | 0;
    for (let i = 0; i < N; i++) { const dx = (i % NX) - cx, dy = ((i / NX) | 0) - cy, r = Math.sqrt(dx * dx + dy * dy); if (r > 0) phi[i] += 1 - 0.5 / r; }
    for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
      const x = cx + ox, y = cy + oy; if (x < 0 || y < 0 || x >= NX || y >= NY) continue;
      const n = y * NX + x; if (!inC[n] && !isCand[n]) { isCand[n] = 1; cand.push(n); }
    }
  };
  add((NX >> 1), -1);
  let hit = -1;
  for (let it = 0; it < N && hit < 0; it++) {
    let mn = 1e9, mx = -1e9;
    for (const c of cand) { if (inC[c]) continue; mn = Math.min(mn, phi[c]); mx = Math.max(mx, phi[c]); }
    let tot = 0; const w = new Float32Array(cand.length);
    for (let k = 0; k < cand.length; k++) { const c = cand[k]; if (inC[c]) continue; const y = (c / NX) | 0;
      const P = 0.55 * (phi[c] - mn) / Math.max(mx - mn, 1e-6) + 0.45 * Math.pow(y / (NY - 1), 2);   // (the ground's pull: the field grows as the tip nears it)
      w[k] = Math.pow(P, eta); tot += w[k]; }
    let x = rand() * tot, pick = -1;
    for (let k = 0; k < cand.length; k++) { x -= w[k]; if (x <= 0 && w[k] > 0) { pick = k; break; } }
    if (pick < 0) break;
    const c = cand[pick], cx = c % NX, cy = (c / NX) | 0;
    let p = -1, best = 1e9;   // its parent: the channel cell next to it nearest the root's column (ties random)
    for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) { const xx = cx + ox, yy = cy + oy; if (xx < 0 || yy < 0 || xx >= NX || yy >= NY) continue; const n = yy * NX + xx; if (inC[n]) { const s = Math.abs(ox) + Math.abs(oy) + rand() * 0.5; if (s < best) { best = s; p = n; } } }
    add(c, p);
    if (cy >= NY - 2) hit = c;   // within striking distance of the ground: the final jump
  }
  return { NX, NY, par, cells, hit };
}
// a random walk down (Reed and Wyvill 1994: segments turning by about 16 degrees, unverified), with side branches
function walkChannel(rand, n = 40) {
  const pts = [[0, 0]]; let a = 0, x = 0, y = 0; const br = [];
  for (let i = 0; i < n; i++) {
    a = clamp(a + (rand() - 0.5) * 0.56, -0.9, 0.9); x += Math.sin(a) / n; y += Math.cos(a) / n; pts.push([x, y]);
    if (rand() < 0.12 && i < n - 4) { let b = a + (rand() < 0.5 ? -1 : 1) * (0.5 + rand() * 0.6), bx = x, by = y; const q = [[bx, by]]; const m = 3 + Math.floor(rand() * 8); for (let k = 0; k < m; k++) { b += (rand() - 0.5) * 0.5; bx += Math.sin(b) / n; by += Math.cos(b) / n; q.push([bx, by]); } br.push(q); }
  }
  return { main: pts, branches: br };
}
// (v129) the breakdown tree lives on a square lattice: its paths step sideways and down in right angles. Resampled
// every n-th cell (ends kept) with a jitter of a third of a cell, the runs of sideways steps become slanted tortuous
// segments (real channels turn by 16 deg on average between segments tens of metres long); then the subdivisions add the
// fine kinks
function relax(P, rand, n, j) {
  if (P.length <= 2) return P;
  const o = [P[0]];
  for (let i = n; i < P.length - 1; i += n) { const p = P[i]; o.push([p[0] + (rand() - 0.5) * j, p[1] + (rand() - 0.5) * j * 0.5, p[2] + (rand() - 0.5) * j]); }
  o.push(P[P.length - 1]);
  return o;
}
// midpoint subdivision with a random sideways offset (fractal detail near the camera)
function subdivide(P, rand, k = 0.22) {
  const o = [P[0]];
  for (let i = 1; i < P.length; i++) {
    const a = P[i - 1], b = P[i], m = V.mul(V.add(a, b), 0.5), l = V.len(V.sub(b, a));
    o.push(V.add(m, [(rand() - 0.5) * k * l, (rand() - 0.5) * k * l * 0.5, (rand() - 0.5) * k * l])); o.push(b);
  }
  return o;
}

export function makeStorm({ wx, pier, groundH, Q, msl = 0.77 }) {
  const P0 = pier.world(0, 0), P1 = pier.world(330, 0);
  const S = { on: 0, cell: null, flash: null, flashes: 0, segN: 0, mirN: 0, seg: new Float32Array(NSEG * 8), mir: new Float32Array(NSEG * 8),
    lt: new Float32Array(16), glow: [0, 0, 0, 0], skyFlash: 0, thunderQ: [], events: [], lastWxFlash: -1, near: 1, nearSky: 1, light: 0,
    override: { km: Q.get('cbKm') !== null ? +Q.get('cbKm') : null, az: Q.get('cbAz') !== null ? +Q.get('cbAz') : null } };
  // ---- the cell from the weather frame (F.cb): position by a seed per day, over the sea for winter cells, inland for
  // summer ones unless placed (?cbKm=, ?cbAz= degrees from north, or S.place)
  S.place = (km, az) => { S.override.km = km; S.override.az = az; };
  function cellOf(F, day, t) {
    const cb = F.cb; if (!cb || cb.on < 0.01) return null;
    const r = rng(hash(day, 'cb', F.base));
    const summer = cb.summer > 0.5;
    const az = S.override.az ?? (summer ? 40 + 80 * r() : 245 + 55 * r());
    const km = S.override.km ?? Math.max(1, (F.nearKm || 10) * (summer ? 1.0 : 1.2));
    const ar = az * Math.PI / 180, d = [Math.sin(ar), -Math.cos(ar)];
    // drifts slowly along the coast with the steering wind (2 m/s, estimate), so the tower turns in the view
    const drift = 2 * t, dd = [-d[1], d[0]];
    const x = P0[0] + d[0] * km * 1000 + dd[0] * drift * 0, z = P0[1] + d[1] * km * 1000 + dd[1] * drift * 0;
    const base = cb.base, top = Math.max(cb.top, base + 3000);
    const Rt = summer ? 3200 : clamp(0.35 * (top - base), 1500, 3500);   // tower radius: 2-8 km wide (weather_states.md)
    // anvil: summer wide (20-100 km long) drifting NW on the SE flow aloft; winter small, its ice drifting E
    const aDir = summer ? [-0.7, -0.7] : [1, 0], aLen = summer ? 16000 : 3000;
    const Ra = summer ? 14000 : Rt * 1.5;
    const rain = Math.max(F.rain || 0, 10);
    return { x, z, base, top, Rt, Ra, ax: aDir[0] * aLen, az: aDir[1] * aLen, rainR: summer ? 1500 : 0.6 * Rt, rain,
      beta: 3.912 / Math.max(10.7e3 * Math.pow(rain, -0.63), 200),   // rain extinction from the derived visibility (schema: Vis_km ~ 10.7 R^-0.63)
      virga: summer ? 0.55 : 0.0, summer: summer ? 1 : 0, cover: cb.cover, ts: cb.ts, km, azDeg: az, d };
  }
  // ---- flashes
  // stroke timing (Rakov and Uman 2003, rounded; weather_states.md): negative CG 3-5 strokes 40-60 ms apart, first the
  // brightest; continuing current in some; positive CG one stroke, long continuing current, from the anvil; in-cloud a few
  // glows over 0.2-0.5 s. P: peak relative to a first return stroke.
  function timing(kind, r) {
    const st = [];
    if (kind === 'ic') { const n = 3 + Math.floor(r() * 4); let t = 0; for (let i = 0; i < n; i++) { st.push({ t, P: 0.25 + 0.4 * r(), tau: 0.03 + 0.03 * r(), main: 1, br: 0 }); t += 0.04 + 0.1 * r(); } return { st, cc: [] }; }
    if (kind === 'pcg') return { st: [{ t: 0, P: 1.6, tau: 0.012, main: 1, br: 1 }], cc: [{ t0: 0.004, t1: 0.004 + 0.15 + 0.2 * r(), P: 0.12 }] };
    const n = clamp(1 + Math.round(-Math.log(1 - r() * 0.95) * 2.6), 1, 10); let t = 0; const cc = [];
    for (let i = 0; i < n; i++) {
      st.push({ t, P: i ? 0.35 + 0.35 * r() : 1, tau: 0.012, main: 1, br: i ? 0 : 1 });
      if (i && r() < 0.3) { const d = 0.08 + 0.15 * r(); cc.push({ t0: t + 0.003, t1: t + d, P: 0.05 }); t += d; }
      t += Math.exp(Math.log(0.055) + 0.45 * (r() * 2 - 1) * 1.2);   // gaps: lognormal about a 55 ms median
    }
    return { st, cc };
  }
  // the light of a flash over the frame [ta, tb] (s from its first stroke): the stroke's energy (P x 16 ms at its peak
  // level) decaying with tau (the eye's and the camera's persistence, 1-3 frames); continuing current as a box; the stepped
  // leader (20-35 ms before, faint)
  function lightOver(fl, ta, tb) {
    const dt = Math.max(tb - ta, 1e-4); let m = 0, b = 0;
    for (const s of fl.tm.st) {
      if (s.t > tb) continue;
      const a0 = Math.max(ta, s.t) - s.t, b0 = tb - s.t, e = s.P * 0.016 * (Math.exp(-a0 / s.tau) - Math.exp(-b0 / s.tau)) / dt;
      m += e * s.main; b += e * s.br;
    }
    for (const c of fl.tm.cc) { const o = Math.max(0, Math.min(tb, c.t1) - Math.max(ta, c.t0)); m += c.P * o / dt; }
    const ld = Math.max(0, Math.min(tb, 0) - Math.max(ta, -0.03)) / dt * 0.004;   // the leader
    return { m: m + ld, b, leader: clamp((tb + 0.03) / 0.03, 0, 1) };
  }
  // the channel for a flash: polylines in the map frame (main and branches with brightness), the strike point
  function channelFor(kind, cell, r, at) {
    const out = { main: [], branches: [] };
    if (kind === 'ic') {
      // in the negative charge region (about 4-7 km in summer, lower in winter; standard tripole, estimate), mostly level
      const zc = cell.summer ? lerp(5500, 7000, r()) : lerp(Math.min(cell.base + 1500, cell.top - 800), Math.min(cell.base + 3000, cell.top - 500), r());
      const a = r() * 6.283, ox = Math.cos(a) * cell.Rt * 0.5 * r(), oz = Math.sin(a) * cell.Rt * 0.5 * r();
      const w = walkChannel(r, 24), dir = r() * 6.283, L = 3000 + 4000 * r();
      out.main = w.main.map(([u, v]) => [cell.x + ox + (Math.cos(dir) * v + Math.sin(dir) * u * 0.4) * L, zc + u * 600, cell.z + oz + (Math.sin(dir) * v - Math.cos(dir) * u * 0.4) * L]);
      out.glowAt = [cell.x + ox, zc, cell.z + oz]; out.ground = null;
      return out;
    }
    // the strike point: under the cell's rain shaft (or given); tall objects within about 60-100 m win (electrogeometric
    // model, estimate): the pier deck's light poles, else the highest of a few candidates (the bluff edge)
    let gx, gz;
    if (at) { gx = at[0]; gz = at[1]; }
    else { const a = r() * 6.283, rr = cell.rainR * 1.3 * Math.sqrt(r()); gx = cell.x + Math.cos(a) * rr; gz = cell.z + Math.sin(a) * rr;
      if (kind === 'pcg') { gx = cell.x + cell.ax * 0.6 + (r() - 0.5) * cell.Ra * 0.6; gz = cell.z + cell.az * 0.6 + (r() - 0.5) * cell.Ra * 0.6; } }
    let gy = Math.max(groundH(gx, gz), msl);
    { const [pa, pc] = pier.local(gx, gz); if (pa > -20 && pa < pier.len + 20 && Math.abs(pc) < 90) { const a = clamp(pa, 0, pier.len); const p = pier.world(a, 0); gx = p[0]; gz = p[1]; gy = pier.deckTop(a) + 6; out.pier = 1; }
      else { let best = gy; for (let k = 0; k < 6; k++) { const a = r() * 6.283, rr = 60 * Math.sqrt(r()), x = gx + Math.cos(a) * rr, z = gz + Math.sin(a) * rr, h = Math.max(groundH(x, z), msl); if (h > best + 8) { best = h; gx = x; gz = z; gy = h; } } } }
    const top = kind === 'pcg' ? cell.top - 1200 : Math.min(cell.base + (cell.summer ? 2500 : 1600), cell.top - 500);   // where the channel leaves the charge region
    const sx = kind === 'pcg' ? gx + (r() - 0.5) * 3000 : gx + (r() - 0.5) * 1200, sz = kind === 'pcg' ? gz + (r() - 0.5) * 3000 : gz + (r() - 0.5) * 1200;
    const H = top - gy, az = r() * 6.283, hx = [Math.cos(az), Math.sin(az)], px = [-hx[1], hx[0]];
    const toW = (u, v, off) => [lerp(sx, gx, v) + hx[0] * u + px[0] * off, top - v * H, lerp(sz, gz, v) + hx[1] * u + px[1] * off];
    const near = Math.hypot(gx - (S.eye?.[0] ?? gx), gz - (S.eye?.[2] ?? gz)) < 16000;
    if (near) {
      const D = dbm(r), cs = H / (D.NY - 1), nz = (i) => Math.sin(i * 0.37 + az * 3) * 0.6 + Math.sin(i * 0.11 + az) * 1.2;
      const end = D.hit >= 0 ? D.hit : D.cells[D.cells.length - 1], xe = (end % D.NX) - (D.NX >> 1);
      // (the tree shifted in proportion to height so its ground end lands on the strike point)
      const cellP = (c) => { const x = c % D.NX, y = (c / D.NX) | 0, v = y / (D.NY - 1); return toW((x - (D.NX >> 1) - xe * v) * cs, v, nz(y + x * 0.7) * cs * 2.5 * (1 - v)); };
      const path = []; for (let c = end; c >= 0; c = D.par[c]) path.push(c);
      path.reverse();
      const onMain = new Set(path);
      let m = path.map(cellP); m[m.length - 1] = [gx, gy, gz];
      out.main = subdivide(subdivide(relax(m, r, 3, cs * 0.7), r, 0.35), r, 0.3);
      // branches: from each leaf back to the main channel (or a branch already drawn); kept if 4 cells or longer,
      // brightness by length [estimate: the leader's branches carry a share of the first return stroke's current]
      const child = new Uint8Array(D.NX * D.NY); for (const c of D.cells) if (D.par[c] >= 0) child[D.par[c]] = 1;
      const seen = new Set(onMain), brs = [];
      for (const c of D.cells) { if (child[c] || seen.has(c)) continue; const b = []; let q = c; while (q >= 0 && !seen.has(q)) { b.push(q); seen.add(q); q = D.par[q]; } if (q >= 0) b.push(q); if (b.length >= 4) brs.push(b.reverse()); }
      brs.sort((a, b) => b.length - a.length);
      const maxL = brs.length ? brs[0].length : 1;
      out.branches = brs.slice(0, 22).map((b) => ({ pts: subdivide(relax(b.map(cellP), r, 2, cs * 0.6), r, 0.35), k: 0.12 + 0.4 * b.length / maxL }));
    } else {
      const w = walkChannel(r, 36);
      out.main = w.main.map(([u, v]) => toW(u * H * 0.5, v, 0)); out.main[out.main.length - 1] = [gx, gy, gz];
      out.branches = w.branches.map((b) => ({ pts: b.map(([u, v]) => toW(u * H * 0.5, clamp(v, 0, 1), 0)), k: 0.25 }));
    }
    out.ground = [gx, gy, gz]; out.glowAt = [sx, cell.base + 300, sz]; out.top = top;
    return out;
  }
  // ---- a new flash (from the weather's Poisson train, or forced: S.strike({ kind, at: [x, z], seed }))
  S.strike = (o = {}) => {
    const F = wx.cur; if (!S.cell && F) S.cell = cellOf(F, wx.day ?? 0, wx.t);
    const cell = S.cell; if (!cell) return null;
    const seed = o.seed ?? hash(wx.day ?? 0, 'fl', S.flashes, Math.floor(wx.t));
    const r = rng(seed); S.flashes++;
    const cg = F ? F.cg ?? 0.4 : 0.4;
    let kind = o.kind || (r() < cg ? 'cg' : 'ic');
    if (kind === 'cg' && !o.kind && r() < (cell.summer ? 0.1 : 0.2)) kind = 'pcg';   // +CG share (state cards, estimate)
    const ch = channelFor(kind, cell, r, o.at);
    const tm = timing(kind, r);
    const fl = { kind, ch, tm, t0: (wx.rt ?? 0) + 0.03, seed, id: S.flashes };
    // per-segment world points for the light and the composite: main then branches, brightness k
    const segs = [];
    if (kind !== 'ic') {
      // (the parts deep in the cloud, more than 700 m over its base, are never seen: left out of the budget)
      const vis = (p, q) => Math.min(p[1], q[1]) < cell.base + 700;
      for (let i = 1; i < ch.main.length; i++) if (vis(ch.main[i - 1], ch.main[i])) segs.push([ch.main[i - 1], ch.main[i], 1]);
      for (const b of ch.branches) for (let i = 1; i < b.pts.length; i++) if (vis(b.pts[i - 1], b.pts[i])) segs.push([b.pts[i - 1], b.pts[i], -b.k * (1 - 0.75 * i / b.pts.length)]);   // (v129: each branch fades toward its tip, its current dwindling)   // (negative: lit by the first stroke only)
    }
    fl.segs = segs.slice(0, NSEG);
    fl.len = segs.reduce((a, s) => a + V.len(V.sub(s[1], s[0])) * (s[2] > 0 ? 1 : 0), 0);
    S.flash = fl;
    S.thunderQ.push({ id: fl.id, kind, t0: fl.t0, wall: performance.now() + 30, main: ch.main, branches: ch.branches, glowAt: ch.glowAt, st: tm.st.map((s) => ({ t: s.t, P: s.P, br: s.br })) });
    if (S.thunderQ.length > 16) S.thunderQ.shift();
    S.events.push({ id: fl.id, kind, rt: fl.t0, ground: ch.ground, glowAt: ch.glowAt, n: tm.st.length });
    return fl;
  };
  // ---- one frame: the cell, the light of the current flash, the screen segments; cam: { pos, right, up, fwd, th, aspect, W, H }
  S.tick = (dt, cam, F) => {
    S.eye = cam.pos;
    const c = F ? cellOf(F, wx.day ?? 0, wx.t) : null;
    S.cell = c; S.on = c ? 1 : 0;
    // under the cell (in its shaft, under its base) the sky's own deck and the weather's rain veil stand for it: the
    // volume is drawn from outside only (the march from inside was the costly case, and its rain doubled the veil's)
    if (c) { const d = Math.hypot(cam.pos[0] - c.x, cam.pos[2] - c.z); S.under = smooth(c.Rt + 1500, c.Rt * 0.8, d) * (cam.pos[1] < c.base ? 1 : 0); if (S.under > 0.5) S.on = 0; }
    // how much of the storm is here: under the shaft (rain, visibility) and under the cloud (the sky's deck)
    if (c) { const d = Math.hypot(cam.pos[0] - c.x, cam.pos[2] - c.z); S.near = c.ts > 0.5 ? smooth(c.rainR + 3000, c.rainR, d) : 1; S.nearSky = c.ts > 0.5 ? smooth(c.Rt + 7000, c.Rt, d) : 1; }
    else { S.near = 1; S.nearSky = 1; }
    wx.tsNear = S.near; wx.tsNearSky = S.nearSky;
    // a new flash from the weather's train
    if (c && wx.flashT >= 0 && wx.flashT !== S.lastWxFlash) { S.lastWxFlash = wx.flashT; S.strike(); }
    const fl = S.flash, rt = wx.rt ?? 0;
    let Lm = 0, Lb = 0, lead = 1;
    if (fl) {
      const ta = rt - dt - fl.t0, tb = rt - fl.t0;
      if (tb > 2.5) S.flash = null;
      else { const l = lightOver(fl, ta, tb); Lm = l.m; Lb = l.b; lead = l.leader; }
    }
    S.light = Lm;
    // the scene's light: the main channel below the cloud base as a line light, the cloud-base glow as a diffuse source
    const lt = S.lt; lt.fill(0);
    S.glow = [0, 0, 0, 0]; S.segN = 0; S.mirN = 0; S.skyFlash = 0;
    if (fl && (Lm > 1e-4 || Lb > 1e-4)) {
      const ch = fl.ch;
      if (fl.kind !== 'ic') {
        const g = ch.ground, base = c ? c.base : 1000, m = ch.main;
        // the chord from where the channel leaves the cloud base to the ground
        let k = 0; for (let i = 0; i < m.length; i++) if (m[i][1] > base) k = i;
        const A = m[Math.min(k + 1, m.length - 1)], bri = Lm + 0.3 * Lb;
        lt.set([A[0], Math.min(A[1], base), A[2], J0 * bri, g[0], g[1], g[2], 0, ch.glowAt[0], ch.glowAt[1], ch.glowAt[2], 1500, ...COL, 0]);
        // the cloud above lit from the channel inside it: a diffuse source at the base, through the cloud [estimate 0.15]
        lt[7] = J0 * bri * 0.15 * 1500;
        S.glow = [...ch.glowAt, (Lm + Lb) * 1.0];
      } else {
        const p = ch.glowAt;
        lt.set([p[0], p[1], p[2], 0, p[0], p[1], p[2], J0 * Lm * 0.06 * 3000, p[0], p[1] - 600, p[2], 2500, ...COL, 0]);
        S.glow = [...p, Lm * 2.0];
      }
      // the sky's own deck lit from under it (the composite's old flash term), only with the cell overhead
      S.skyFlash = 0;   // (the deck's glow is the composite's deckGlow now, from the channel itself)
      project(fl, cam, Lm, Lb, lead, c);
    }
    return S;
  };
  // the channel as screen segments (canvas pixels): p0, p1; distance 0, 1, J (frame-averaged, with the in-cloud fade),
  // core width (m); the mirror image in the still sea (y -> 2 lev - y) for the water pixels
  const lev = () => wx.lev ?? msl;
  function project(fl, cam, Lm, Lb, lead, c) {
    const proj = (p) => {
      const d = V.sub(p, cam.pos), z = V.dot(d, cam.fwd);
      return [V.dot(d, cam.right) / (z * cam.th * cam.aspect), V.dot(d, cam.up) / (z * cam.th), z, V.len(d)];
    };
    const toPx = (q) => [(q[0] * 0.5 + 0.5) * cam.W, (0.5 - q[1] * 0.5) * cam.H];
    const base = c ? c.base : 1000, top = fl.ch.top ?? base + 1500;
    const put = (arr, n, a, b, J) => {
      let qa = proj(a), qb = proj(b);
      if (qa[2] < 1 && qb[2] < 1) return n;
      if (qa[2] < 1 || qb[2] < 1) { const t = (1 - qa[2]) / (qb[2] - qa[2]), m = V.add(a, V.mul(V.sub(b, a), t)); if (qa[2] < 1) qa = proj(m); else qb = proj(m); }
      const pa = toPx(qa), pb = toPx(qb);
      const lo = -200; if ((pa[0] < lo && pb[0] < lo) || (pa[0] > cam.W - lo && pb[0] > cam.W - lo) || (pa[1] < lo && pb[1] < lo) || (pa[1] > cam.H - lo && pb[1] > cam.H - lo)) return n;
      arr.set([pa[0], pa[1], pb[0], pb[1], qa[3], qb[3], J, 0.25], n * 8);
      return n + 1;
    };
    const ly = lev();
    let n = 0, nm = 0;
    const nS = fl.segs.length, show = Math.floor(nS * lead);
    for (let i = 0; i < nS; i++) {
      const [a, b, k] = fl.segs[i];
      if (k > 0 && i > show) continue;
      const L = k > 0 ? Lm : Lb * -k;
      if (L <= 1e-5) continue;
      // inside the cloud the channel is hidden: its light only diffuses (the glow pass); fade over 150 m above the base
      const ym = 0.5 * (a[1] + b[1]), fade = Math.exp(-Math.max(ym - base, 0) / 150);
      if (fade < 0.01) continue;
      const J = J0 * L * fade;
      if (n < NSEG) n = put(S.seg, n, a, b, J);
      if (nm < NSEG && a[1] > ly && b[1] > ly) nm = put(S.mir, nm, [a[0], 2 * ly - a[1], a[2]], [b[0], 2 * ly - b[1], b[2]], J);
    }
    S.segN = n; S.mirN = nm;
  }
  // ---- the uniform block for the volume pass and the composite (storm_wgsl.js SU): 16 vec4 + 2 x NSEG x 2 vec4
  S.SU_FLOATS = 16 * 4 + NSEG * 16;
  S.fillSU = (u, prev, frame, res) => {
    const c = S.cell;
    u.fill(0, 0, 64);
    if (c) {
      u.set([c.x, c.z, c.base, c.top, c.Rt, c.Ra, c.ax, c.az, c.rainR, c.beta, c.virga, c.summer, wx.t ?? 0, S.on, c.summer ? 0 : 1, (hash(wx.day ?? 0, 'cbs') % 1000) / 1000], 0);
    }
    u.set([...S.glow], 16); u.set([...COL, S.segN], 20); u.set([S.mirN, frame, res[0], res[1]], 24);
    u.set([...prev.fwd, 0, ...prev.right, prev.th, ...prev.up, prev.aspect], 28);
    u.set([prev.reset ? 1 : 0, 0, 0, 0], 40);
    u.set(S.seg.subarray(0, NSEG * 8), 64); u.set(S.mir.subarray(0, NSEG * 8), 64 + NSEG * 8);
    return u;
  };
  // the sky's deck and the rain here, from how near the cell is (weather.js reads tsNear / tsNearSky)
  S.adjustAtm = (atm, F) => {
    if (!F || !F.pre || !(F.cb && F.cb.ts > 0.5)) return;
    const k = S.nearSky, k2 = k * k;
    atm.low.cover = lerp(F.pre.low, atm.low.cover, k); atm.mid.cover = lerp(F.pre.mid, atm.mid.cover, k2); atm.high.cover = lerp(F.pre.high, atm.high.cover, k2);
    atm.low.tau = lerp(F.pre.lowTau || 6, atm.low.tau, k);
  };
  return S;
}

// ---------------------------------------------------------------- thunder (weather_states.md "Thunder")
// Every channel piece (about 20 m) sends an N-wave at the stroke time; it reaches the listener after r / c (c = 331.3 +
// 0.606 T). A piece seen broadside arrives at once (the clap), one seen end-on is spread over l cos / c (the rumble;
// Ribner and Roy 1982 tortuous channel model). The pulse lengthens with distance (estimate) and air absorption (ISO 9613-1)
// takes the highs: a close stroke cracks, a far one rumbles. Upward refraction limits hearing to about 12-25 km. Echoes
// off the bluffs north of the pier and Mount Soledad as delayed, filtered copies. Levels: the peak at the nearest piece
// about 128 dB SPL at 100 m falling by spherical spreading [estimate]. Returns { buf: Float32Array, delay s (first arrival
// after the stroke), peakDb }.
export function thunderSynth(ev, L, sr = 48000, T = 15, RH = 80, ref = 92) {
  const c = 331.3 + 0.606 * T, r0 = rng(hash(ev.id, 'th'));
  const pieces = [];
  const addLine = (P, k) => { for (let i = 1; i < P.length; i++) { const a = P[i - 1], b = P[i], l = V.len(V.sub(b, a)), n = Math.max(1, Math.ceil(l / 25)); for (let j = 0; j < n; j++) { const p0 = V.add(a, V.mul(V.sub(b, a), j / n)), p1 = V.add(a, V.mul(V.sub(b, a), (j + 1) / n)); pieces.push({ m: V.mul(V.add(p0, p1), 0.5), u: V.mul(V.sub(p1, p0), 1 / Math.max(l / n, 1e-3)), l: l / n, k }); } } };
  if (ev.kind === 'ic') { addLine(ev.main, 0.5); }
  else { addLine(ev.main, 1); for (const b of ev.branches || []) addLine(b.pts, -b.k); }
  if (!pieces.length) return null;
  let rmin = 1e9, rmax = 0;
  for (const p of pieces) { const d = V.sub(p.m, L); p.r = V.len(d); p.e = V.mul(d, 1 / p.r); rmin = Math.min(rmin, p.r); rmax = Math.max(rmax, p.r); }
  if (rmin > 25000) return null;
  // the stroke train: main pieces sound at every stroke, branches at the first (their energy P)
  const st = ev.st && ev.st.length ? ev.st : [{ t: 0, P: 1, br: 1 }];
  const tail = 1.5, dur = (rmax - rmin) / c + st[st.length - 1].t + tail + 20000 / c * 0;   // (+ the echoes, below)
  const echoBluff = 0.9, echoSol = 0;
  // echoes: off the bluff (the face north of the pier, x about 5790 m) and Mount Soledad [position estimate]
  const bluff = [5790, 30, Math.min(Math.max(L[2], 2650), 3150)], sol = [6100, 250, 5600];
  const cen = pieces.reduce((a, p) => V.add(a, V.mul(p.m, 1 / pieces.length)), [0, 0, 0]);
  const extra = (B) => Math.max(0, V.len(V.sub(cen, B)) + V.len(V.sub(B, L)) - V.len(V.sub(cen, L)));
  const eB = extra(bluff) / c, eS = extra(sol) / c;
  const N = Math.ceil((dur + Math.max(eB, eS) + 0.5) * sr), out = new Float32Array(N);
  const pulse = new Float32Array(Math.ceil(sr * 1.2));
  const fcOf = (r) => { let lo = 30, hi = 20000; for (let i = 0; i < 18; i++) { const f = Math.sqrt(lo * hi); if (isoAlpha(f, T, RH) * r > 3) hi = f; else lo = f; } return Math.sqrt(lo * hi); };
  const addPulse = (p, P, t0) => {
    const tau = 0.0018 * Math.pow(1 + p.r / 700, 0.5) * (0.8 + 0.4 * r0());   // the N-wave's half length [estimate: 50-100 Hz at a few km]
    const spread = p.l * Math.abs(V.dot(p.u, p.e)) / c;
    const A = Math.abs(P) * (p.l / 25) / p.r * tau / (tau + spread) * smooth(25000, 12000, p.r);
    if (A < 1e-9) return;
    const nP = Math.min(pulse.length, Math.ceil((2 * tau + spread + 0.03) * sr)), nT = Math.max(1, Math.round(2 * tau * sr)), nB = Math.max(1, Math.round(spread * sr));
    pulse.fill(0, 0, nP);
    // N-wave, then the end-on spread (a box over l cos / c), then the air (two one-pole low-passes at the 3 dB frequency)
    for (let i = 0; i < nT && i < nP; i++) pulse[i] = 1 - 2 * i / nT;
    if (nB > 1) { let acc = 0; const tmp = pulse.slice(0, nP); for (let i = 0; i < nP; i++) { acc += tmp[i] - (i >= nB ? tmp[i - nB] : 0); pulse[i] = acc / nB * Math.min(1, nT / nB + 0.3); } }
    const fc = fcOf(p.r), k = 1 - Math.exp(-2 * Math.PI * fc / sr); let y1 = 0, y2 = 0;
    const i0 = Math.floor((t0 + (p.r - rmin) / c) * sr);
    for (let i = 0; i < nP && i0 + i < N; i++) { y1 += k * (pulse[i] - y1); y2 += k * (y1 - y2); out[i0 + i] += A * y2; }
    // the crack of a close channel: the tortuous piece's sharp edges, a short bright burst [estimate]
    if (p.r < 2500) { const nc = Math.round(0.0025 * sr), a = A * 0.6 * Math.exp(-p.r / 900); let z1 = 0;
      for (let i = 0; i < nc && i0 + i < N; i++) { const w = (r0() * 2 - 1) * Math.exp(-i / (nc * 0.3)); z1 += (1 - Math.exp(-2 * Math.PI * Math.min(fc, 8000) / sr)) * (w - z1); out[i0 + i] += a * (w - z1); } }
  };
  for (const s of st) for (const p of pieces) { if (p.k < 0 && !s.br) continue; addPulse(p, s.P * (p.k < 0 ? -p.k : p.k), s.t); }
  // echoes (delayed, filtered copies of the direct sound)
  const echo = (delay, g, fc) => { const d = Math.round(delay * sr), k = 1 - Math.exp(-2 * Math.PI * fc / sr); let y = 0; for (let i = N - 1 - d; i >= 0; i--) { } const src = out.slice(); for (let i = 0; i + d < N; i++) { y += k * (src[i] - y); out[i + d] += g * y; } };
  if (L[0] > 5600 && L[2] < 3400 && eB > 0.05) echo(eB, 0.25 * echoBluff, 1500);
  if (eS > 0.05) echo(eS, 0.08, 400);
  // level: the nearest piece's peak 128 dB SPL at 100 m minus spreading [estimate], digital 1.0 = ref dB SPL
  let pk = 0; for (let i = 0; i < N; i++) pk = Math.max(pk, Math.abs(out[i]));
  const peakDb = 128 - 20 * Math.log10(Math.max(rmin, 100) / 100);
  const g = Math.pow(10, (peakDb - ref) / 20) / Math.max(pk, 1e-12);
  for (let i = 0; i < N; i++) out[i] *= g;
  return { buf: out, delay: rmin / c, peakDb, rmin, rmax, at: cen };
}
