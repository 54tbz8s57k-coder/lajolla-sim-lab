// Scripps Pier for the walk page: an SDF built from world/realmap/pier/pier_params.json (level A numbers, each with its
// tolerance and source label there), and collision from pier_levelA_m1_capsules.bin. Frame and layout follow
// world/realmap/pier/pier_gen.py: origin at the base, +x (a) seaward along the axis, +y (c) toward the south side.
// The deck top follows the lidar knots; here a two-piece linear fit, within 3 cm of every knot.
// (5 Nov 2026, pier head build) what stands on the head and deck: pier_params.json "head_parts" (each with its source
// label): pump house, end sheds, the 3 t bridge crane, masts, booms, ladder, stair, boats, trough, gate, rails by side.
export async function loadPier(root) {
  const p = await (await fetch(root + 'world/realmap/pier/pier_params.json', { cache: 'no-store' })).json();
  const cap = new DataView(await (await fetch(root + 'world/realmap/pier/pier_levelA_m1_capsules.bin', { cache: 'no-store' })).arrayBuffer());
  const v = (k) => p[k].value;
  const B = v('base_XZ'), E = v('end_XZ'), L = Math.hypot(E[0] - B[0], E[1] - B[1]);
  const U = [(E[0] - B[0]) / L, (E[1] - B[1]) / L], V = [U[1], -U[0]];
  const caps = [];
  for (let o = 0; o + 32 <= cap.byteLength; o += 32) caps.push({ X: cap.getFloat32(o, true), Z: cap.getFloat32(o + 4, true), foot: cap.getFloat32(o + 8, true), top: cap.getFloat32(o + 12, true), r: cap.getFloat32(o + 16, true), flags: cap.getUint32(o + 28, true) });
  const hp = {}; for (const [k, o] of Object.entries(p.head_parts || {})) if (o && o.value !== undefined) hp[k] = o.value;
  const P = {
    B, U, V, len: v('length'), narrow: v('narrow_y'), head: v('head_y'), headX: v('head_start_x'),
    spacing: v('bent_spacing'), first: v('first_bent_x'), bents: v('regular_bents'), pileHalf: v('pile_centres') / 2,
    pileR: v('pile_across_flats') / 2, capLen: v('cap_length'), capDepth: v('cap_depth'), capW: v('cap_width_x'),
    struct: v('deck_structure_depth'), rails: v('rail_heights'), railS: v('rail_section'), rows: v('head_rows'), boxes: v('boxes'), caps, hp,
  };
  P.deckTop = (a) => 9.193 + 0.002863 * Math.min(Math.max(a, 0), 285) + 0.00348 * Math.min(Math.max(a - 285, 0), 22.43);
  P.local = (X, Z) => { const dx = X - B[0], dz = Z - B[1]; return [dx * U[0] + dz * U[1], dx * V[0] + dz * V[1]]; };
  P.world = (a, c) => [B[0] + a * U[0] + c * V[0], B[1] + a * U[1] + c * V[1]];
  // deck footprint at (a, c): [c0, c1] or null
  P.deckSpan = (a) => (a < 0 || a > P.len ? null : a < P.headX ? P.narrow : P.head);
  P.solids = solidsFor(P);
  addObstacles(P);
  P.wgsl = wgslFor(P);
  return P;
}
const f = (x) => (Number.isInteger(x) ? x.toFixed(1) : String(+x.toFixed(5)));
const v3 = (a, h, c) => `vec3f(${f(a)}, ${f(h)}, ${f(c)})`;

// ---- the head parts as CPU solids in the pier frame (a, h above the deck, c): boxes and capsules, for pierDist
function solidsFor(P) {
  const H = P.hp, S = [];
  if (!H.pump_house) return S;
  const box = (a0, a1, h0, h1, c0, c1) => S.push({ k: 0, lo: [a0, h0, c0], hi: [a1, h1, c1] });
  const seg = (p0, p1, r) => S.push({ k: 1, p0, p1, r });
  const ph = H.pump_house; box(ph.a[0], ph.a[1], 0, ph.h, ph.c[0], ph.c[1]);
  for (const s of [H.shed_north, H.shed_south]) box(s.a[0], s.a[1], 0, s.h, s.c[0], s.c[1]);
  const cg = H.ladder_cage; box(cg.a[0], cg.a[1], 0, cg.h, cg.c[0], cg.c[1]);
  const st = H.strainer; box(st.a[0], st.a[1], 0, st.h, st.c[0], st.c[1]);
  const rw = H.runways, lg = H.runway_legs, br = H.bridge;
  for (const ai of rw.a) {
    box(ai - rw.width / 2, ai + rw.width / 2, rw.top - rw.depth, rw.top, rw.c[0], rw.c[1]);
    for (const lc of lg.c) for (const s of [-1, 1]) seg([ai, rw.top - rw.depth, lc], [ai + s * lg.splay, 0, lc], lg.r);
  }
  box(rw.a[0] - 0.15, rw.a[1] + 0.15, rw.top, br.top, br.c[0], br.c[1]);
  const gm = H.guyed_mast; seg([gm.a, ph.h, gm.c], [gm.a, gm.top, gm.c], gm.r + 0.05);
  for (const [a, c, t] of H.lattice_towers) seg([a, ph.h, c], [a, t, c], 0.3);
  const sm = H.shed_mast; seg([sm.a, 0, sm.c], [sm.a, sm.top, sm.c], sm.r);
  const ep = H.end_pole; seg([ep.a, 0, ep.c], [ep.a, ep.top, ep.c], ep.r + 0.05);
  const dv = H.davit; seg([dv.a, 0, dv.c[0]], [dv.a, dv.top, dv.c[0]], 0.1);
  const hl = H.head_lamp; seg([hl.a, 0, hl.c], [hl.a, hl.top, hl.c], 0.08);
  for (const [a0, a1, cc] of H.boats) box(a0, a1, 0, 1.5, cc - 1.0, cc + 1.0);
  const tr = H.trough; box(tr.a[0], tr.a[1], -0.05, tr.h, P.narrow[1] - tr.c_from_south_edge[1], P.narrow[1] - tr.c_from_south_edge[0]);
  const g = H.root_gate, N0 = P.narrow[0], N1 = P.narrow[1];
  box(g.a[0] - 0.05, g.a[0] + 0.05, 0, g.panel_h, N0, -g.centre_c); box(g.a[0] - 0.05, g.a[0] + 0.05, 0, g.panel_h, g.centre_c, N1);
  box(g.a[0] - 0.05, g.a[0] + 0.05, g.panel_h, g.top, N0, N1);
  return S;
}
// the robot's collision (walk.js collidePiles) reads pier.caps as vertical cylinders: the head's walls as chains of
// cylinders along their outlines, legs and poles as one each. flags 0x100 marks these (not piles).
function addObstacles(P) {
  const H = P.hp; if (!H.pump_house) return;
  const add = (a, c, r, h) => { const w = P.world(a, c), t = P.deckTop(a); P.caps.push({ X: w[0], Z: w[1], foot: t, top: t + h, r, flags: 0x100 }); };
  const outline = (a0, a1, c0, c1, h) => {
    const r = 0.22, sp = 0.36, A0 = a0 + r, A1 = a1 - r, C0 = c0 + r, C1 = c1 - r;
    const na = Math.max(1, Math.ceil((A1 - A0) / sp)), nc = Math.max(1, Math.ceil((C1 - C0) / sp));
    for (let i = 0; i <= na; i++) { const a = A0 + (A1 - A0) * i / na; add(a, C0, r, h); add(a, C1, r, h); }
    for (let j = 1; j < nc; j++) { const c = C0 + (C1 - C0) * j / nc; add(A0, c, r, h); add(A1, c, r, h); }
  };
  const ph = H.pump_house; outline(ph.a[0], ph.a[1], ph.c[0], ph.c[1], ph.h);
  for (const s of [H.shed_north, H.shed_south]) outline(s.a[0], s.a[1], s.c[0], s.c[1], s.h);
  const cg = H.ladder_cage; outline(cg.a[0], cg.a[1], cg.c[0], cg.c[1], cg.h);
  const st = H.strainer; outline(st.a[0], st.a[1], st.c[0], st.c[1], st.h);
  for (const [a0, a1, cc] of H.boats) outline(a0, a1, cc - 1.0, cc + 1.0, 1.5);
  const rw = H.runways, lg = H.runway_legs;
  for (const ai of rw.a) for (const lc of lg.c) for (const s of [-1, 1]) add(ai + s * lg.splay * 0.8, lc, lg.r + 0.04, 1.2);   // the legs at body height
  add(H.shed_mast.a, H.shed_mast.c, H.shed_mast.r, H.shed_mast.top); add(H.end_pole.a, H.end_pole.c, 0.08, H.end_pole.top);
  add(H.davit.a, H.davit.c[0], 0.1, H.davit.top); add(H.head_lamp.a, H.head_lamp.c, 0.08, H.head_lamp.top);
  const g = H.root_gate, N0 = P.narrow[0], N1 = P.narrow[1];
  for (let c = N0 + 0.15; c < -g.centre_c; c += 0.35) add(g.a[0], c, 0.15, g.top);
  for (let c = N1 - 0.15; c > g.centre_c; c -= 0.35) add(g.a[0], c, 0.15, g.top);
  for (const [a, c, t] of H.poles) add(a, c, 0.1, t);
}

function wgslFor(P) {
  // head piles as a constant list (a, c)
  const hp = []; for (const [a, ys] of P.rows) for (const y of ys) hp.push(`vec2f(${f(a)}, ${f(y)})`);
  const H = P.hp;
  return /* wgsl */`
// ---- Scripps Pier SDF (walk/pier.js from pier_params.json)
const PB = vec2f(${f(P.B[0])}, ${f(P.B[1])}); const PU = vec2f(${f(P.U[0])}, ${f(P.U[1])}); const PV = vec2f(${f(P.V[0])}, ${f(P.V[1])});
const P_LEN: f32 = ${f(P.len)}; const P_HEADX: f32 = ${f(P.headX)};
const P_N0: f32 = ${f(P.narrow[0])}; const P_N1: f32 = ${f(P.narrow[1])}; const P_H0: f32 = ${f(P.head[0])}; const P_H1: f32 = ${f(P.head[1])};
const P_SP: f32 = ${f(P.spacing)}; const P_FIRST: f32 = ${f(P.first)}; const P_NB: f32 = ${f(P.bents - 1)};
const P_PH: f32 = ${f(P.pileHalf)}; const P_PR: f32 = ${f(P.pileR)}; const P_CAPL: f32 = ${f(P.capLen)}; const P_CAPD: f32 = ${f(P.capDepth)}; const P_CAPW: f32 = ${f(P.capW)};
const P_ST: f32 = ${f(P.struct)}; const P_RS: f32 = ${f(P.railS)};
var<private> P_HP: array<vec2f, ${hp.length}> = array<vec2f, ${hp.length}>(${hp.join(', ')});
var<private> P_HROWS: array<f32, ${P.rows.length}> = array<f32, ${P.rows.length}>(${P.rows.map((r) => f(r[0])).join(', ')});
fn deckTop(a: f32) -> f32 { return 9.193 + 0.002863 * clamp(a, 0.0, 285.0) + 0.00348 * clamp(a - 285.0, 0.0, 22.43); }
fn sdBox3(p: vec3f, b: vec3f) -> f32 { let q = abs(p) - b; return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0); }
fn sdBox2(p: vec2f, b: vec2f) -> f32 { let q = abs(p) - b; return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0); }
${headWGSL(P, H)}
// distance and part: x dist, y part (1 deck, 2 cap, 3 pile, 4 galvanised rail/conduit; 5+ the head parts, see pierMat)
fn pierSD(pw: vec3f) -> vec2f {
  let d0 = pw.xz - PB;
  let a = dot(d0, PU); let c = dot(d0, PV); let y = pw.y;
  let top = deckTop(a);
  var best = vec2f(1e5, 0.0);
  // deck slab: narrow strip, then the head
  let yl = y - (top - P_ST * 0.5);
  let dN = sdBox3(vec3f(a - P_HEADX * 0.5, yl, c - 0.5 * (P_N0 + P_N1)), vec3f(P_HEADX * 0.5, P_ST * 0.5, 0.5 * (P_N1 - P_N0)));
  let dH = sdBox3(vec3f(a - 0.5 * (P_HEADX + P_LEN), yl, c - 0.5 * (P_H0 + P_H1)), vec3f(0.5 * (P_LEN - P_HEADX), P_ST * 0.5, 0.5 * (P_H1 - P_H0)));
  best = vec2f(min(dN, dH), 1.0);
  // regular bents by domain repetition: a cap beam under the deck and two piles
  let bi = clamp(round((a - P_FIRST) / P_SP), 0.0, P_NB);
  let ab = a - (P_FIRST + bi * P_SP);
  let topB = deckTop(P_FIRST + bi * P_SP) - P_ST;
  var dCap = sdBox3(vec3f(ab, y - (topB - P_CAPD * 0.5), c), vec3f(P_CAPW * 0.5, P_CAPD * 0.5, P_CAPL * 0.5));
  // (5 Nov) the cap ends are corbels: the underside slopes up from |c| ${f(H.cap_corbel.inner_c)} to ${f(H.cap_corbel.end_h)} m under the cap top [P]
  { let s = vec2f(P_CAPL * 0.5 - ${f(H.cap_corbel.inner_c)}, P_CAPD - ${f(H.cap_corbel.end_h)}); let nn = normalize(vec2f(s.y, -s.x));
    dCap = max(dCap, dot(vec2f(abs(c) - ${f(H.cap_corbel.inner_c)}, y - (topB - P_CAPD)), nn)); }
  if (dCap < best.x) { best = vec2f(dCap, 2.0); }
  // (v108) stringers: four precast beams under the strip's slab, spanning bent to bent (0.35 x 0.5 m) [estimate]
  {
    let cs = (P_N1 - P_N0) / 4.0;
    let ci = clamp(floor((c - P_N0) / cs), 0.0, 3.0);
    let cc = c - (P_N0 + (ci + 0.5) * cs);
    let dS = sdBox3(vec3f(a - P_HEADX * 0.5, y - (top - P_ST - 0.25), cc), vec3f(P_HEADX * 0.5, 0.25, 0.175));
    if (dS < best.x) { best = vec2f(dS, 2.0); }
  }
  let cp = vec2f(ab, abs(c) - P_PH);
  let dPile = max(length(cp) - P_PR, y - (topB - P_CAPD));
  if (dPile < best.x) { best = vec2f(dPile, 3.0); }
  // the head: rows of piles under a wide cap each
  if (a > P_HEADX - 8.0) {
    for (var i = 0; i < ${hp.length}; i++) {
      let q = vec2f(a, c) - P_HP[i];
      let dp = max(length(q) - P_PR, y - (deckTop(P_HP[i].x) - P_ST - P_CAPD));
      if (dp < best.x) { best = vec2f(dp, 3.0); }
    }
    for (var r = 0; r < ${P.rows.length}; r++) {
      let ra = P_HROWS[r]; let tB = deckTop(ra) - P_ST;
      let dc = sdBox3(vec3f(a - ra, y - (tB - P_CAPD * 0.5), c - 4.25), vec3f(P_CAPW * 0.5, P_CAPD * 0.5, 7.25));
      if (dc < best.x) { best = vec2f(dc, 2.0); }
    }
  }
  let hr = y - top;
  let q = vec3f(a, hr, c);
  // (5 Nov) rails, conduits and the trough, close to the deck only
  if (hr > -0.75 && hr < 1.3) { best = pierRails(q, best); }
  // (5 Nov) the root gate and the tall poles along the strip
  if (a < 22.0 && a > -1.0) { best = pierRoot(q, best); }
  if (abs(a - ${f(H.poles[2][0])}) < 1.0) { best = pU(best, pPole(q, ${f(H.poles[2][0])}, ${f(H.poles[2][1])}, ${f(H.poles[2][2])}, ${f(H.poles[2][3])}), 8.0); }
  // (5 Nov) the head parts, inside their bound: they cost nothing unless the bound is nearer than what was found
  if (a > 279.5) {
    let dHB = sdAB(q, vec3f(280.0, -10.6, -8.6), vec3f(338.6, 17.2, 16.2));
    if (dHB < best.x && pw.y > 1e6) { best = pierHead(q, best); }   // DIAG: head code kept, never run
  }
  return best;
}
`;
}

// ---- WGSL for the head and deck parts (5 Nov 2026). q = (a, h above the deck, c) in the pier frame
function headWGSL(P, H) {
  const ph = H.pump_house, pr = H.pump_house_rail, po = H.pump_house_porch, pd = H.pump_house_doors, pw = H.pump_house_window;
  const sn = H.shed_north, ss = H.shed_south, rw = H.runways, lg = H.runway_legs, br = H.bridge, gm = H.guyed_mast;
  const cg = H.ladder_cage, cl = H.chain_ladder, ns = H.north_stair, hl = H.head_lamp, st = H.strainer, tr = H.trough;
  const rn = H.rail_north_strip, rs = H.rail_south_strip, rh = H.rail_head, nc = H.north_conduits, g = H.root_gate;
  const phc = [(ph.a[0] + ph.a[1]) / 2, (ph.c[0] + ph.c[1]) / 2], phh = [(ph.a[1] - ph.a[0]) / 2, (ph.c[1] - ph.c[0]) / 2];
  const ov = ph.overhang, rsl = ph.roof_slab;
  const N0 = P.narrow[0], N1 = P.narrow[1];
  const shed = (s, south) => `
    { var d = sdAB(q, ${v3(s.a[0], 0, s.c[0])}, ${v3(s.a[1], s.h - 0.1, s.c[1])});
      d = min(d, sdAB(q, ${v3(s.a[0] - s.overhang, s.h - 0.1, s.c[0] - s.overhang)}, ${v3(s.a[1] + s.overhang, s.h, s.c[1] + s.overhang)}));
      d = max(d, -sdAB(q, ${v3(s.a[0] - 0.1, 0.02, s.door_c[0])}, ${v3(s.a[0] + 0.04, s.door_h, s.door_c[1])}));
      best = pU(best, d, 6.0);${south ? `
      best = pU(best, sdAB(q, ${v3(s.a[0] - s.ac_depth, s.ac_h[0], s.ac_c[0])}, ${v3(s.a[0] + 0.05, s.ac_h[1], s.ac_c[1])}) - 0.02, 14.0);` : ''} }`;
  const lat = H.lattice_towers.map(([a, c, t]) => `
      if (length(q.xz - vec2f(${f(a)}, ${f(c)})) - 0.45 < best.x) { best = pU(best, sdLattice(q - ${v3(a, ph.h, c)}, ${f(t - ph.h)}), 8.0); }`).join('');
  const poles = H.roof_poles.map(([a, c, t]) => `
      best = pU(best, min(sdSeg(q, ${v3(a, ph.h, c)}, ${v3(a, t, c)}, 0.035), sdSeg(q, ${v3(a, t - 0.35, c - 0.6)}, ${v3(a, t - 0.35, c + 0.6)}, 0.02)), 8.0);`).join('');
  const guys = [[ph.a[0] + 0.3, ph.c[0] + 0.3], [ph.a[1] - 0.3, ph.c[0] + 0.3], [ph.a[0] + 0.3, ph.c[1] - 0.3], [ph.a[1] - 0.3, ph.c[1] - 0.3]]
    .map(([a, c]) => `sdSeg(q, ${v3(gm.a, gm.guy_top, gm.c)}, ${v3(a, ph.h, c)}, 0.012)`);
  const booms = H.booms.map(([ra, rc, h0, h1, ta, tc, th]) => {
    const ma = (ra + ta) / 2, mc = (rc + tc) / 2;
    return `
    if (sdAB(q, ${v3(Math.min(ra, ta) - 0.3, -0.2, Math.min(rc, tc) - 0.3)}, ${v3(Math.max(ra, ta) + 0.3, Math.max(h1, th) + 0.3, Math.max(rc, tc) + 0.3)}) < best.x) {
      var d = min(sdSeg(q, ${v3(ra, h0, rc)}, ${v3(ta, th, tc)}, 0.045), sdSeg(q, ${v3(ra, h1, rc)}, ${v3(ta, th, tc)}, 0.04));
      d = min(d, sdSeg(q, ${v3(ma, (h0 + th) / 2, mc)}, ${v3(ma, (h1 + th) / 2, mc)}, 0.03));
      d = min(d, sdSeg(q, ${v3(ra, h0, rc)}, ${v3(ra, h1, rc)}, 0.05));
      d = min(d, sdSeg(q, ${v3(ta - 0.4, th, tc)}, ${v3(ta + 0.4, th, tc)}, 0.03));
      best = pU(best, d, 8.0);
    }`;
  }).join('');
  const boats = H.boats.map(([a0, a1, cc]) => `
    if (sdAB(q, ${v3(a0, 0, cc - 1.1)}, ${v3(a1, 1.6, cc + 1.1)}) < best.x) { best = sdBoat(q, ${f(a0)}, ${f(a1)}, ${f(cc)}, best); }`).join('');
  const stairTop = 0.0, stairMid = -ns.drop, stairBot = -2 * ns.drop;
  return /* wgsl */`
// ---- (5 Nov 2026) head and deck parts, from pier_params.json head_parts (labels there). q = (a, h above deck, c)
fn sdAB(q: vec3f, lo: vec3f, hi: vec3f) -> f32 { return sdBox3(q - 0.5 * (lo + hi), 0.5 * (hi - lo)); }
fn sdSeg(p: vec3f, a: vec3f, b: vec3f, r: f32) -> f32 { let pa = p - a; let ba = b - a; let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0); return length(pa - ba * h) - r; }
fn pU(b: vec2f, d: f32, id: f32) -> vec2f { if (d < b.x) { return vec2f(d, id); } return b; }
fn sdCylY(q: vec3f, c: vec2f, r: f32, h0: f32, h1: f32) -> f32 {
  let d = vec2f(length(q.xz - c) - r, abs(q.y - 0.5 * (h0 + h1)) - 0.5 * (h1 - h0));
  return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
}
fn pPole(q: vec3f, a: f32, c: f32, t: f32, r: f32) -> f32 {
  return min(sdCylY(q, vec2f(a, c), r, -0.3, t), sdAB(q, vec3f(a - 0.15, t - 0.9, c - 0.12), vec3f(a + 0.15, t - 0.55, c + 0.12)));
}
// timber rails: three bars (section 0.09 x 0.14) and steel posts every sp, at postC from the edge, from postLo up
fn railTimber(al: f32, cl: f32, hr: f32, b: vec3f, sp: f32, postC: f32, postLo: f32) -> vec2f {
  let bc = cl - 0.05;
  let db = min(sdBox2(vec2f(bc, hr - b.x), vec2f(0.045, 0.07)), min(sdBox2(vec2f(bc, hr - b.y), vec2f(0.045, 0.07)), sdBox2(vec2f(bc, hr - b.z), vec2f(0.045, 0.07))));
  let ap = al - sp * round(al / sp);
  let dp = sdBox3(vec3f(ap, hr - 0.5 * (postLo + b.x), cl - postC), vec3f(0.04, 0.5 * (b.x - postLo), 0.04));
  if (db < dp) { return vec2f(db, 9.0); }
  return vec2f(dp, 7.0);
}
// the 2026 north rail: posts bowed outward every ${f(rn.post_spacing)} m, a dark top rail, ${rn.cables} cables
fn railCable(al: f32, cl: f32, hr: f32) -> vec2f {
  let T = ${f(rn.top)}; let bow = ${f(rn.bow)};
  let cp = 0.06 - bow * sin(3.14159 * clamp(hr / T, 0.0, 1.0));
  let ap = al - ${f(rn.post_spacing)} * round(al / ${f(rn.post_spacing)});
  let dPost = sdBox3(vec3f(ap, hr - 0.5 * T, cl - cp), vec3f(0.02, 0.5 * T, 0.04)) * 0.85;
  let dTop = length(vec2f(hr - T, cl - 0.06)) - 0.04;
  let st = T / ${f(rn.cables + 1)};
  let hk = clamp(round(hr / st), 1.0, ${f(rn.cables)}) * st;
  let dCab = length(vec2f(hr - hk, cl - (0.1 - bow * sin(3.14159 * hk / T)))) - 0.007;
  var r = vec2f(dPost, 4.0);
  if (dTop < r.x) { r = vec2f(dTop, 10.0); }
  if (dCab < r.x) { r = vec2f(dCab, 4.0); }
  return r;
}
fn pierRails(q: vec3f, bIn: vec2f) -> vec2f {
  var best = bIn; let a = q.x; let hr = q.y; let c = q.z;
  if (a < P_HEADX + 0.2) {
    if (c < 0.0) { let r = railCable(a, c - P_N0, hr); best = pU(best, max(r.x, max(-a, a - P_HEADX)), r.y); }
    else { let r = railTimber(a, P_N1 - c, hr, vec3f(${rs.bars.map(f).join(', ')}), ${f(rs.post_spacing)}, -0.06, -${f(rs.post_drop)}); best = pU(best, max(r.x, max(-a, a - P_HEADX)), r.y); }
    // the seawater trough along the south edge (its inner curb is painted white: pierMat)
    best = pU(best, sdAB(q, ${v3(tr.a[0], -0.05, N1 - tr.c_from_south_edge[1])}, ${v3(tr.a[1], tr.h, N1 - tr.c_from_south_edge[0])}), 11.0);
  }
  if (a > P_HEADX - 0.5) {
    // the head's timber rail on the nearest edge; breaks at the hoist bays, the stair head and the ladder well
    let eN = c - P_H0; let eS = P_H1 - c; let eE = P_LEN - a; let eW = select(1e5, a - P_HEADX, c > P_N1 - 0.2);
    var al = a; var cl = eN; var lo = P_HEADX; var hi = P_LEN; var side = 0;
    if (eS < cl) { cl = eS; side = 1; }
    if (eE < cl) { cl = eE; al = c; lo = P_H0; hi = P_H1; side = 2; }
    if (eW < cl) { cl = eW; al = c; lo = P_N1; hi = P_H1; side = 2; }
    let r = railTimber(al, cl, hr, vec3f(${rh.bars.map(f).join(', ')}), ${f(rh.post_spacing)}, 0.05, 0.0);
    var dm = max(lo - al, al - hi);
    if (side < 2) {
      dm = max(dm, -max(${f(rh.gaps_a[0][0])} - a, a - ${f(rh.gaps_a[0][1])}));
      dm = max(dm, -max(${f(rh.gaps_a[1][0])} - a, a - ${f(rh.gaps_a[1][1])}));
      if (side == 0) { dm = max(dm, -max(${f(cg.a[0] - 0.1)} - a, a - ${f(cg.a[1] + 0.1)})); dm = max(dm, -max(${f(ns.a[0] - 0.3)} - a, a - ${f(ns.a[0] + 1.0)})); }
    }
    best = pU(best, max(r.x, dm), r.y);
  }
  // two galvanised conduits on the north fascia
  if (c < 0.0 && hr < 0.0) {
    let e = select(P_N0, P_H0, a > P_HEADX) - ${f(nc.out)};
    let dcd = min(length(vec2f(hr - (${f(nc.h[0])}), c - e)), length(vec2f(hr - (${f(nc.h[1])}), c - e))) - ${f(nc.r)};
    best = pU(best, max(dcd, max(-a, a - P_LEN)), 4.0);
  }
  return best;
}
// the root gate (shown open in the middle) and the poles at the root
fn pierRoot(q: vec3f, bIn: vec2f) -> vec2f {
  var best = bIn; let a = q.x; let hr = q.y; let c = q.z;
  ${H.poles.slice(0, 2).map(([pa, pc, t, r]) => `best = pU(best, pPole(q, ${f(pa)}, ${f(pc)}, ${f(t)}, ${f(r)}), 8.0);`).join('\n  ')}
  if (a > ${f(g.a[0] - 0.6)} && a < ${f(g.a[1] + 0.6)}) {
    let A0 = ${f(g.a[0])}; let A1 = ${f(g.a[1])}; let T = ${f(g.top)}; let PHH = ${f(g.panel_h)}; let CC = ${f(g.centre_c)};
    // square tube frame: posts at the edges and either side of the opening, top beams, side rails
    let pc0 = min(abs(c - (P_N0 + 0.06)), abs(c - (P_N1 - 0.06)));
    let pc1 = abs(abs(c) - CC);
    let pcs = min(pc0, pc1);
    var d = sdBox3(vec3f(a - A0, hr - 0.5 * T, pcs), vec3f(0.06, 0.5 * T, 0.06));
    d = min(d, sdBox3(vec3f(a - A1, hr - 0.5 * T, pc0), vec3f(0.06, 0.5 * T, 0.06)));
    d = min(d, sdBox3(vec3f(a - 0.5 * (A0 + A1), hr - (T - 0.06), pc0), vec3f(0.5 * (A1 - A0), 0.06, 0.06)));
    d = min(d, sdBox3(vec3f(a - A1, hr - (T - 0.06), c - 0.5 * (P_N0 + P_N1)), vec3f(0.06, 0.06, 0.5 * (P_N1 - P_N0))));
    best = pU(best, d, 8.0);
    // the sign panel over the opening, the frame's top
    best = pU(best, sdAB(q, vec3f(A0 - 0.04, PHH, P_N0 + 0.1), vec3f(A0 + 0.04, T - 0.02, P_N1 - 0.1)), 16.0);
    // chain-link: the fixed panels, the side panels, the open leaves, and the curved guards past the rails
    var m = sdAB(q, vec3f(A0 - 0.015, 0.05, P_N0), vec3f(A0 + 0.015, PHH, -CC));
    m = min(m, sdAB(q, vec3f(A0 - 0.015, 0.05, CC), vec3f(A0 + 0.015, PHH, P_N1)));
    m = min(m, sdBox3(vec3f(a - 0.5 * (A0 + A1), hr - 0.5 * PHH, pc0), vec3f(0.5 * (A1 - A0), 0.5 * PHH - 0.05, 0.015)));
    m = min(m, sdBox3(vec3f(a - (A0 + 0.5 * CC), hr - 0.5 * PHH, pc1), vec3f(0.5 * CC, 0.5 * PHH - 0.05, 0.015)));
    let cg2 = abs(c) - P_N1;
    let dg = max(length(vec2f(cg2, hr - 1.5)) - ${f(g.guard_r)}, -cg2);
    m = min(m, max(dg, abs(a - A0) - 0.015));
    best = pU(best, m, 17.0);
  }
  return best;
}
// a triangular lattice tower (face 0.4): three chords and a strut ring every 0.6 m (no diagonals)
fn sdLattice(q: vec3f, H: f32) -> f32 {
  let s = 0.2; let p2 = q.xz;
  let x = min(length(p2 - vec2f(-s, -0.11547)), min(length(p2 - vec2f(s, -0.11547)), length(p2 - vec2f(0.0, 0.23094)))) - 0.025;
  let dd = vec2f(x, abs(q.y - 0.5 * H) - 0.5 * H);
  let dCh = min(max(dd.x, dd.y), 0.0) + length(max(dd, vec2f(0.0)));
  // the triangle outline (iq's equilateral triangle) for the struts
  var t = vec2f(abs(p2.x) - s, p2.y + s / 1.7320508);
  if (t.x + 1.7320508 * t.y > 0.0) { t = vec2f(t.x - 1.7320508 * t.y, -1.7320508 * t.x - t.y) * 0.5; }
  t.x -= clamp(t.x, -2.0 * s, 0.0);
  let tri = length(t);
  let hm = q.y - 0.6 * round(q.y / 0.6);
  let dS = max(length(vec2f(tri, hm)) - 0.015, abs(q.y - 0.5 * H) - 0.5 * H);
  return min(dCh, dS);
}
// a boat on a trailer: hull (white, the cover blue above 1.08 m: pierMat), trailer and wheels
fn sdBoat(q: vec3f, a0: f32, a1: f32, cc: f32, bIn: vec2f) -> vec2f {
  var best = bIn;
  let L = 0.5 * (a1 - a0); let x = q.x - 0.5 * (a0 + a1); let h = q.y; let z = q.z - cc;
  let t = clamp((h - 0.5) / 0.6, 0.0, 1.0);
  let bow = clamp((L - x) / 1.8, 0.3, 1.0);
  let hw = (0.5 + 0.45 * t) * mix(0.4, 1.0, bow);
  let dh = sdBox3(vec3f(x, h - 0.8, z), vec3f(L, 0.3, hw)) * 0.7;
  let dcv = sdBox3(vec3f(x + 0.4, h - 1.22, z), vec3f(L - 1.2, 0.16, 0.75)) - 0.1;
  best = pU(best, min(dh, dcv), 18.0);
  let dtr = min(sdBox3(vec3f(x, h - 0.38, z), vec3f(L * 0.85, 0.08, 0.45)), sdBox3(vec3f(x + 0.3, h - 0.28, abs(z) - 0.75), vec3f(0.3, 0.28, 0.1)) - 0.02);
  best = pU(best, dtr, 21.0);
  return best;
}
fn pierHead(q: vec3f, bIn: vec2f) -> vec2f {
  var best = bIn; let a = q.x; let hr = q.y; let c = q.z;
  // -- buildings: the pump house, its porch and roof rail, the end sheds, the ladder cage, the strainer
  if (sdAB(q, vec3f(285.9, -0.1, -3.8), vec3f(331.0, 4.2, 10.2)) < best.x) {
    { var d = sdAB(q, ${v3(ph.a[0], 0, ph.c[0])}, ${v3(ph.a[1], ph.h - rsl, ph.c[1])});
      d = min(d, sdAB(q, ${v3(ph.a[0] - ov, ph.h - rsl, ph.c[0] - ov)}, ${v3(ph.a[1] + ov, ph.h, ph.c[1] + ov)}));
      var cut = min(sdAB(q, ${v3(ph.a[0] - 0.1, 0.02, pd.east_c[0][0])}, ${v3(ph.a[0] + 0.04, pd.h, pd.east_c[0][1])}), sdAB(q, ${v3(ph.a[0] - 0.1, 0.02, pd.east_c[1][0])}, ${v3(ph.a[0] + 0.04, pd.h, pd.east_c[1][1])}));
      cut = min(cut, sdAB(q, ${v3(pw.a[0], pw.h[0], ph.c[0] - 0.1)}, ${v3(pw.a[1], pw.h[1], ph.c[0] + 0.05)}));
      d = max(d, -cut);
      best = pU(best, d, 5.0); }
    // the porch canopy on two posts
    best = pU(best, min(sdAB(q, ${v3(po.a[0], po.h - 0.12, po.c[0])}, ${v3(po.a[1], po.h, po.c[1])}), min(sdCylY(q, vec2f(${f(po.a[0] + 0.1)}, ${f(po.c[0] + 0.1)}), 0.05, 0.0, ${f(po.h)}), sdCylY(q, vec2f(${f(po.a[0] + 0.1)}, ${f(po.c[1] - 0.1)}), 0.05, 0.0, ${f(po.h)}))), 7.0);
    // the roof rail: weathered grey timber, three boards on posts round the roof edge
    if (hr > ${f(ph.h - 0.1)}) {
      let rp = vec2f(a - ${f(phc[0])}, c - ${f(phc[1])});
      let e = abs(sdBox2(rp, vec2f(${f(phh[0] - 0.05)}, ${f(phh[1] - 0.05)})));
      var db = min(sdBox2(vec2f(e, hr - ${f(pr.bars[0])}), vec2f(0.03, 0.06)), min(sdBox2(vec2f(e, hr - ${f(pr.bars[1])}), vec2f(0.025, 0.06)), sdBox2(vec2f(e, hr - ${f(pr.bars[2])}), vec2f(0.025, 0.06))));
      let along = select(rp.y, rp.x, abs(abs(rp.y) - ${f(phh[1])}) < abs(abs(rp.x) - ${f(phh[0])}));
      let ap = along - ${f(pr.post_spacing)} * round(along / ${f(pr.post_spacing)});
      db = min(db, sdBox3(vec3f(ap, hr - ${f((ph.h + pr.bars[0]) / 2)}, e), vec3f(0.05, ${f((pr.bars[0] - ph.h) / 2)}, 0.05)));
      best = pU(best, db, 20.0);
    }
${shed(sn, false)}
${shed(ss, true)}
    // the ladder well cage at the NW corner (frosted panels in a galvanised frame)
    best = pU(best, sdAB(q, ${v3(cg.a[0], 0, cg.c[0])}, ${v3(cg.a[1], cg.h, cg.c[1])}), 15.0);
    // the seawater strainer (stainless, a blue lid)
    best = pU(best, sdAB(q, ${v3(st.a[0] + 0.25, 0.25, st.c[0] + 0.25)}, ${v3(st.a[1] - 0.25, st.h - 0.25, st.c[1] - 0.25)}) - 0.25, 19.0);
  }
  // -- the 3 t bridge crane: two runway beams across the head on A-frame legs, the bridge, the trolley and hook
  if (sdAB(q, ${v3(rw.a[0] - lg.splay - 0.3, -0.1, rw.c[0] - 0.2)}, ${v3(rw.a[1] + lg.splay + 0.3, br.top + 0.1, rw.c[1] + 0.2)}) < best.x) {
    let ai = select(${f(rw.a[0])}, ${f(rw.a[1])}, a > ${f((rw.a[0] + rw.a[1]) / 2)});
    let xb = a - ai; let hb = hr - ${f(rw.top - rw.depth / 2)};
    let d2 = max(sdBox2(vec2f(xb, hb), vec2f(${f(rw.width / 2)}, ${f(rw.depth / 2)})), -sdBox2(vec2f(abs(xb) - ${f(rw.width / 2)}, hb), vec2f(${f(rw.width / 2 - 0.03)}, ${f(rw.depth / 2 - 0.05)})));
    best = pU(best, max(d2, abs(c - ${f((rw.c[0] + rw.c[1]) / 2)}) - ${f((rw.c[1] - rw.c[0]) / 2)}), 7.0);
    let cs = select(${f(rw.c[0] + 0.08)}, ${f(rw.c[1] - 0.08)}, c > 3.5);
    best = pU(best, sdAB(q, vec3f(ai - 0.06, ${f(rw.top)}, cs - 0.06), vec3f(ai + 0.06, ${f(rw.top + 0.55)}, cs + 0.06)), 7.0);
    let lc = select(${f(lg.c[0])}, ${f(lg.c[1])}, c > 3.6);
    let lt = vec3f(ai, ${f(rw.top - rw.depth)}, lc);
    best = pU(best, min(sdSeg(q, lt, vec3f(ai - ${f(lg.splay)}, 0.0, lc), ${f(lg.r)}), min(sdSeg(q, lt, vec3f(ai + ${f(lg.splay)}, 0.0, lc), ${f(lg.r)}), sdSeg(q, vec3f(ai - 0.55, 2.7, lc), vec3f(ai + 0.55, 2.7, lc), 0.05))), 7.0);
    if (hr > 3.5) {
      var db = min(sdAB(q, ${v3(rw.a[0] - 0.15, rw.top, br.c[0])}, ${v3(rw.a[1] + 0.15, br.top, br.c[0] + 0.3)}), sdAB(q, ${v3(rw.a[0] - 0.15, rw.top, br.c[1] - 0.3)}, ${v3(rw.a[1] + 0.15, br.top, br.c[1])}));
      db = min(db, min(sdAB(q, ${v3(rw.a[0] - 0.2, rw.top, br.c[0] - 0.1)}, ${v3(rw.a[0] + 0.2, rw.top + 0.45, br.c[1] + 0.1)}), sdAB(q, ${v3(rw.a[1] - 0.2, rw.top, br.c[0] - 0.1)}, ${v3(rw.a[1] + 0.2, rw.top + 0.45, br.c[1] + 0.1)})));
      let tm = ${f((rw.a[0] + rw.a[1]) / 2)}; let tc = ${f((br.c[0] + br.c[1]) / 2)};
      db = min(db, sdAB(q, vec3f(tm - ${f(br.trolley[0] / 2)}, ${f(rw.top - br.trolley[2])}, tc - ${f(br.trolley[1] / 2)}), vec3f(tm + ${f(br.trolley[0] / 2)}, ${f(rw.top)}, tc + ${f(br.trolley[1] / 2)})));
      db = min(db, sdSeg(q, vec3f(tm, ${f(rw.top - br.trolley[2])}, tc), vec3f(tm, 4.3, tc), 0.015));
      best = pU(best, db, 7.0);
      best = pU(best, sdAB(q, vec3f(tm - 0.15, 3.85, tc - 0.12), vec3f(tm + 0.15, 4.3, tc + 0.12)), 12.0);
    }
  }
  // -- the masts on the pump house roof: the guyed mast, two lattice towers, met poles
  if (sdAB(q, vec3f(${f(ph.a[0])}, ${f(ph.h - 0.1)}, ${f(ph.c[0] - 0.5)}), vec3f(${f(ph.a[1])}, ${f(gm.top + 0.3)}, ${f(ph.c[1])})) < best.x) {
    best = pU(best, sdCylY(q, vec2f(${f(gm.a)}, ${f(gm.c)}), ${f(gm.r)}, ${f(ph.h)}, ${f(gm.top)}), 8.0);
    best = pU(best, length(q - ${v3(gm.a, gm.top + 0.1, gm.c)}) - 0.12, 13.0);
    best = pU(best, min(min(${guys[0]}, ${guys[1]}), min(${guys[2]}, ${guys[3]})), 8.0);${lat}${poles}
  }
  // -- tall things at the end: the white mast by the south shed, the end pole with twin red lights, the davit, the lamp
  best = pU(best, sdCylY(q, vec2f(${f(H.shed_mast.a)}, ${f(H.shed_mast.c)}), ${f(H.shed_mast.r)}, 0.0, ${f(H.shed_mast.top)}), 14.0);
  best = pU(best, sdCylY(q, vec2f(${f(H.end_pole.a)}, ${f(H.end_pole.c)}), ${f(H.end_pole.r)}, 0.0, ${f(H.end_pole.top)}), 8.0);
  best = pU(best, min(length(q - ${v3(H.end_pole.a, H.end_pole.top - 0.2, H.end_pole.c - 0.25)}), length(q - ${v3(H.end_pole.a, H.end_pole.top - 0.2, H.end_pole.c + 0.25)})) - 0.09, 13.0);
  best = pU(best, min(sdSeg(q, ${v3(H.davit.a, 0, H.davit.c[0])}, ${v3(H.davit.a, H.davit.top, H.davit.c[0])}, 0.09), sdSeg(q, ${v3(H.davit.a, H.davit.top - 0.1, H.davit.c[0])}, ${v3(H.davit.a, H.davit.top - 0.3, H.davit.c[1])}, 0.07)), 7.0);
  if (abs(a - ${f(hl.a)}) < 1.0) {
    var dl = sdSeg(q, ${v3(hl.a, 0, hl.c)}, ${v3(hl.a, hl.top - 0.4, hl.c)}, 0.07);
    dl = min(dl, min(sdSeg(q, ${v3(hl.a, hl.top - 0.4, hl.c)}, ${v3(hl.a, hl.top, hl.c + 0.4)}, 0.05), sdSeg(q, ${v3(hl.a, hl.top, hl.c + 0.4)}, ${v3(hl.a, hl.top - 0.1, hl.c + 1.1)}, 0.05)));
    dl = min(dl, sdAB(q, ${v3(hl.a - 0.18, hl.top - 0.22, hl.c + 0.95)}, ${v3(hl.a + 0.18, hl.top - 0.05, hl.c + 1.5)}));
    best = pU(best, dl, 7.0);
  }
  // -- the outrigger booms (triangular pipe trusses over the water)${booms}
  // -- the chain ladder from the NW well down the north face to the sea
  if (sdAB(q, ${v3(cl.a - 0.4, -10.6, cl.c - 0.1)}, ${v3(cl.a + 0.4, 0.2, cl.c + 0.1)}) < best.x) {
    let hy = q.y + deckTop(a);   // NAVD88
    let hm = hr - ${f(cl.rung)} * round(hr / ${f(cl.rung)});
    var d = sdBox3(vec3f(abs(a - ${f(cl.a)}) - ${f(cl.width / 2)}, 0.0, c - ${f(cl.c)}), vec3f(0.015, 1.0, 0.015));
    d = max(min(d, sdBox3(vec3f(a - ${f(cl.a)}, hm, c - ${f(cl.c)}), vec3f(${f(cl.width / 2)}, 0.015, 0.015))), max(${f(cl.bottom_y)} - hy, hr));
    best = pU(best, d, 8.0);
  }
  // -- the diver stair on the north face: two flights and two landings, galvanised, with handrails
  if (sdAB(q, ${v3(ns.a[0] - 0.2, stairBot - 0.4, ns.c[0] - 0.1)}, ${v3(ns.a[2] + 0.2, 1.2, ns.c[1] + 0.1)}) < best.x) {
    var d = sdFlight(q, vec2f(${f(ns.a[0])}, ${f(stairTop)}), vec2f(${f(ns.a[1])}, ${f(stairMid)}), ${f(ns.c[0])}, ${f(ns.c[1])});
    d = min(d, sdFlight(q, vec2f(${f(ns.a[2])}, ${f(stairMid)}), vec2f(${f(ns.a[0] + 1.6)}, ${f(stairBot)}), ${f(ns.c[0])}, ${f(ns.c[1])}));
    d = min(d, sdAB(q, ${v3(ns.a[1], stairMid - 0.12, ns.c[0])}, ${v3(ns.a[2], stairMid, ns.c[1])}));
    d = min(d, sdAB(q, ${v3(ns.a[0], stairBot - 0.12, ns.c[0])}, ${v3(ns.a[0] + 1.6, stairBot, ns.c[1])}));
    best = pU(best, d, 8.0);
  }
  // -- boats on trailers on the north lane
${boats}
  return best;
}
// a stair flight: a sloped 0.24 m slab with a stepped top, and a handrail 0.9 m up on the outer side
fn sdFlight(q: vec3f, p0: vec2f, p1: vec2f, c0: f32, c1: f32) -> f32 {
  let ba = p1 - p0; let L = length(ba); let u = ba / L;
  let pa = vec2f(q.x, q.y) - p0;
  let s = dot(pa, u); let t = pa.x * u.y - pa.y * u.x;
  let tt = select(t, -t, u.x < 0.0);
  let cm = 0.5 * (c0 + c1); let cw = 0.5 * (c1 - c0);
  let dS = sdBox3(vec3f(s - 0.5 * L, tt, q.z - cm), vec3f(0.5 * L, 0.12, cw));
  let dR = min(sdSeg(q, vec3f(p0.x, p0.y + 0.9, c0), vec3f(p1.x, p1.y + 0.9, c0), 0.025), sdSeg(q, vec3f(p0.x, p0.y + 0.9, c1), vec3f(p1.x, p1.y + 0.9, c1), 0.025));
  return min(dS, dR);
}
// ---- (5 Nov) the head parts' materials (called from shadePier in scene_wgsl.js): albedo (linear), roughness, f0.
// Colours: the 2026 ortho samples (research_notes/Pier head/pier_head_survey.md section 4) for the roofs and deck, and
// visual calls from the photos (pier_head_reference.md, white balance unknown) for walls, doors, steel and timber.
struct PierM { alb: vec3f, rough: f32, f0: f32 };
fn pierMat(part: f32, p: vec3f, n: vec3f, alb0: vec3f, rough0: f32, f00: f32) -> PierM {
  let d0 = p.xz - PB; let a = dot(d0, PU); let c = dot(d0, PV); let hr = p.y - deckTop(a);
  let na = dot(n.xz, PU); let nc = dot(n.xz, PV);
  let id = i32(part + 0.5);
  var m = PierM(alb0, rough0, f00);
  let nz = vnoise2(vec2f(a + c, hr) * 3.0);
  switch id {
    case 1: {
      if (abs(n.y) < 0.5 && hr > -P_ST - 0.05) {
        // the fascia: pale, near-white concrete, brighter than the caps (south fascia median sRGB about 207)
        m.alb = vec3f(0.56, 0.555, 0.53) * (0.9 + 0.2 * vnoise2(vec2f(a * 0.7, hr * 4.0)));
      } else if (n.y > 0.5) {
        // the deck top: light grey broom-finished concrete; the head deck wet in patches from boat washdown
        let g = dot(alb0, vec3f(0.3333));
        m.alb = mix(alb0, vec3f(g, g, g * 0.97), 0.55) * (0.97 + 0.06 * vnoise2(vec2f(a * 40.0, c * 0.6)));
        if (a > P_HEADX) {
          let w = smoothstep(0.52, 0.62, fbm2(vec2f(a, c) * 0.25 + 11.0, 3));
          m.alb *= mix(1.0, 0.55, w); m.rough = mix(m.rough, 0.12, w); m.f0 = mix(m.f0, 0.04, w);
        }
      }
    }
    case 5: {   // the pump house: light blue-grey lap siding, blue doors, a white roof
      if (n.y > 0.5 || hr > 2.85) { m.alb = vec3f(0.70, 0.70, 0.68) * (0.9 + 0.12 * nz); m.rough = 0.8; }
      else {
        let lap = fract(hr / 0.2);
        m.alb = vec3f(0.36, 0.42, 0.47) * (0.94 + 0.1 * nz) * (0.72 + 0.28 * smoothstep(0.0, 0.15, lap));
        m.rough = 0.6; m.f0 = 0.04;
        if (abs(fract(a / 1.9 + 0.3) - 0.5) < 0.012 || abs(fract(c / 2.3) - 0.5) < 0.012) { m.alb = vec3f(0.42, 0.43, 0.43); }   // conduits
        let doorE = na < -0.6 && hr < ${f(pd.h + 0.02)} && ((c > ${f(pd.east_c[0][0])} && c < ${f(pd.east_c[0][1])}) || (c > ${f(pd.east_c[1][0])} && c < ${f(pd.east_c[1][1])}));
        let panS = nc > 0.6 && a > ${f(pd.south_panel_a[0])} && a < ${f(pd.south_panel_a[1])} && hr > ${f(pd.south_panel_h[0])} && hr < ${f(pd.south_panel_h[1])};
        if (doorE || panS) { m.alb = vec3f(0.03, 0.11, 0.30) * (0.9 + 0.2 * nz); m.rough = 0.45; }
        let win = nc < -0.6 && a > ${f(pw.a[0])} && a < ${f(pw.a[1])} && hr > ${f(pw.h[0])} && hr < ${f(pw.h[1])};
        if (win) {
          let fr = abs(fract((a - ${f(pw.a[0])}) / 1.7) - 0.5) > 0.47 || abs(hr - ${f(pw.h[0])}) < 0.04 || abs(hr - ${f(pw.h[1])}) < 0.04;
          m.alb = select(vec3f(0.015, 0.02, 0.025), vec3f(0.7, 0.7, 0.68), fr); m.rough = select(0.05, 0.5, fr);
        }
      }
    }
    case 6: {   // the end sheds: grey painted panels, darker doors with a louvre, light grey roofs (ortho 237-245)
      if (n.y > 0.5) { m.alb = vec3f(0.58, 0.60, 0.61) * (0.92 + 0.1 * nz); m.rough = 0.7; }
      else {
        m.alb = vec3f(0.34, 0.36, 0.36) * (0.93 + 0.1 * nz); m.rough = 0.55; m.f0 = 0.04;
        if (abs(fract((a + c) / 1.22) - 0.5) > 0.485) { m.alb *= 0.7; }   // panel seams
        let door = na < -0.6 && hr < 2.02 && ((c > ${f(sn.door_c[0])} && c < ${f(sn.door_c[1])}) || (c > ${f(ss.door_c[0])} && c < ${f(ss.door_c[1])}));
        if (door) { m.alb = vec3f(0.22, 0.23, 0.23); if (hr > 1.5 && hr < 1.8 && fract(hr * 25.0) < 0.5) { m.alb *= 0.45; } }
      }
    }
    case 7: {   // grey painted steel: the crane, legs, posts, davit; the runway's "3 TON CAPACITY" stencil
      m.alb = vec3f(0.20, 0.21, 0.23) * (0.9 + 0.2 * nz); m.rough = 0.55; m.f0 = 0.05;
      if (abs(na) > 0.7 && hr > 4.95 && hr < 5.2 && abs(c - 2.0) < 1.6) { if (fract(c * 5.0) < 0.6) { m.alb = vec3f(0.75); } }
    }
    case 8: { m.alb = vec3f(0.50, 0.51, 0.50) * (0.88 + 0.2 * nz); m.rough = 0.42; m.f0 = 0.28; }   // galvanised
    case 9: { m.alb = vec3f(0.17, 0.105, 0.06) * (0.8 + 0.4 * vnoise2(vec2f(a * 2.0 + c * 2.0, hr * 30.0))); m.rough = 0.85; m.f0 = 0.03; }   // brown timber
    case 10: { m.alb = vec3f(0.035, 0.03, 0.028); m.rough = 0.4; m.f0 = 0.04; }   // the dark top rail
    case 11: {   // the trough: concrete lids with joints, the inner curb painted white
      if (nc < -0.6) { m.alb = vec3f(0.72, 0.72, 0.70); m.rough = 0.6; }
      else if (abs(fract(a / 1.52) - 0.5) > 0.485) { m.alb = alb0 * 0.5; }
    }
    case 12: { m.alb = vec3f(0.65, 0.45, 0.02); m.rough = 0.5; m.f0 = 0.04; }   // the yellow hook block
    case 13: { m.alb = vec3f(0.7, 0.02, 0.02); m.rough = 0.3; m.f0 = 0.04; }   // red obstruction lights
    case 14: { m.alb = vec3f(0.68, 0.68, 0.66) * (0.92 + 0.1 * nz); m.rough = 0.5; m.f0 = 0.04; }   // white paint
    case 15: {   // the ladder cage: frosted panels in a galvanised grid
      let gd = min(abs(fract(hr / 0.55) - 0.5), abs(fract((a + c) / 0.65) - 0.5));
      m.alb = select(vec3f(0.62, 0.60, 0.50), vec3f(0.50, 0.51, 0.50), gd > 0.45); m.rough = 0.6; m.f0 = 0.04;
    }
    case 16: {   // the gate sign: dark green-grey with white lettering
      m.alb = vec3f(0.05, 0.07, 0.06); m.rough = 0.5;
      if (abs(na) > 0.6 && hr > 3.45 && hr < 3.85 && abs(c) < 2.4 && fract(c * 4.0) < 0.55) { m.alb = vec3f(0.7); }
    }
    case 17: { m.alb = vec3f(0.50, 0.51, 0.50) * 0.42; m.rough = 0.6; m.f0 = 0.1; }   // chain-link, its open area averaged in
    case 18: {   // boats: white hulls, blue covers
      if (hr > 1.08) { m.alb = vec3f(0.02, 0.10, 0.40) * (0.85 + 0.3 * nz); m.rough = 0.6; m.f0 = 0.04; }
      else { m.alb = vec3f(0.70, 0.70, 0.68); m.rough = 0.35; m.f0 = 0.04; }
    }
    case 19: {   // the strainer: stainless with rust streaks, a dark blue lid
      if (hr > ${f(st.h - 0.25)}) { m.alb = vec3f(0.02, 0.05, 0.18); m.rough = 0.4; m.f0 = 0.04; }
      else { m.alb = vec3f(0.45, 0.45, 0.43) * (0.8 + 0.3 * vnoise2(vec2f(a * 8.0, hr * 1.5))); m.rough = 0.35; m.f0 = 0.45; }
    }
    case 20: { m.alb = vec3f(0.30, 0.28, 0.25) * (0.85 + 0.3 * nz); m.rough = 0.85; m.f0 = 0.03; }   // weathered grey timber
    case 21: { m.alb = vec3f(0.08, 0.08, 0.085); m.rough = 0.6; m.f0 = 0.04; }   // trailers and tyres
    default: {}
  }
  return m;
}
`;
}

// CPU distance: deck slab, piles and (5 Nov) the head parts, gate and trough (for the camera; the robot uses caps)
export function pierDist(P, X, Y, Z) {
  const [a, c] = P.local(X, Z), top = P.deckTop(a);
  const span = P.deckSpan(Math.min(Math.max(a, 0), P.len)) || P.narrow;
  const box = (px, py, pz, bx, by, bz) => { const qx = Math.abs(px) - bx, qy = Math.abs(py) - by, qz = Math.abs(pz) - bz; return Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qy, qz), 0); };
  let d = box(a - P.len / 2, Y - (top - P.struct * 0.5), c - 0.5 * (span[0] + span[1]), P.len / 2, P.struct * 0.5, 0.5 * (span[1] - span[0]));
  for (const k of P.caps) {
    const r = Math.hypot(X - k.X, Z - k.Z) - k.r; const dy = Math.max(Y - k.top, k.foot - Y - 50, 0);
    d = Math.min(d, Math.hypot(Math.max(r, 0), dy) + Math.min(Math.max(r, Y - k.top), 0));
  }
  if (P.solids.length && (a > 6 && a < 14 || a > 11 && a < 290 && c > 2 || a > 279) && Y - top < 18) {
    const q = [a, Y - top, c];
    for (const s of P.solids) {
      if (s.k === 0) d = Math.min(d, box(q[0] - 0.5 * (s.lo[0] + s.hi[0]), q[1] - 0.5 * (s.lo[1] + s.hi[1]), q[2] - 0.5 * (s.lo[2] + s.hi[2]), 0.5 * (s.hi[0] - s.lo[0]), 0.5 * (s.hi[1] - s.lo[1]), 0.5 * (s.hi[2] - s.lo[2])));
      else {
        const ba = s.p1.map((x, i) => x - s.p0[i]), pa = q.map((x, i) => x - s.p0[i]);
        const h = Math.min(Math.max((pa[0] * ba[0] + pa[1] * ba[1] + pa[2] * ba[2]) / (ba[0] ** 2 + ba[1] ** 2 + ba[2] ** 2), 0), 1);
        d = Math.min(d, Math.hypot(pa[0] - ba[0] * h, pa[1] - ba[1] * h, pa[2] - ba[2] * h) - s.r);
      }
    }
  }
  return d;
}
