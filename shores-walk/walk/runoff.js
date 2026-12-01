// (v127, M4 storm) Rain running down the sandstone cliffs north of the pier: a 2D water-film sim on the M1 lidar's own
// 0.5 m grid (the diorama's rock film sim, shaders.js ~1127, is the pattern: a film depth that fills, drains and dries,
// read by the rock's material). Steps, after weather_states.md "Rain on the sandstone cliffs":
//  - rain falls on each cell's horizontal area; a wind drives it onto the faces that face the wind (U / vT);
//  - it soaks in at the material's rate (beach sand fast, the sandstone face some, the terrace top seals as the event's
//    rain adds up); the rest runs off;
//  - runoff moves downhill to the 8 neighbours by the water surface's slope to a power (multiple flow directions that
//    gather into the real relief's rills and gullies), at a Manning speed, falling free off the steepest faces (waterfalls);
//  - it carries sediment where the flow's power is high and drops it where the slope eases (the mud fans at the toe);
//  - water reaching the sea feeds a brown plume that drifts south with the longshore current and fades over hours;
//  - the water that soaked into the terrace top drains through a soil store and a perched store (hours, days) and comes
//    out at the layer contacts (the cap's base, a siltstone bed) as seeps that run on after the rain.
// State (rgba16float, 2 x ping-pong): A = water mm, sediment 0..1, face wetness 0..1, mud mm; B = plume 0..1, speed m/s.
// Static: b (r32float, m), S = flow accumulation (log10 cells / 6), seep line 0..1, material / 4, slope / 4.
// All rates and thresholds are estimates (the dataset's own basis for them).
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
export const RO_BOX = { X0: 5560, Z0: 2580, NX: 880, NZ: 1360, DX: 0.5 };   // the bluffs north of the pier and the surf in front (440 x 680 m)
export function makeRunoff({ device, M1, msl }) {
  const { X0, Z0, NX, NZ, DX } = RO_BOX, SU = GPUTextureUsage;
  const i0 = Math.round((X0 - M1.X0) * 2), j0 = Math.round((Z0 - M1.Z0) * 2);
  const tex = (f, u = SU.STORAGE_BINDING | SU.TEXTURE_BINDING) => device.createTexture({ size: [NX, NZ], format: f, usage: u | SU.COPY_DST });
  const bT = tex('r32float', SU.TEXTURE_BINDING), sT = tex('rgba16float', SU.TEXTURE_BINDING);
  const A = [tex('rgba16float'), tex('rgba16float')], B = [tex('rgba16float'), tex('rgba16float')], O = tex('rg32float');
  const UB = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }), u = new Float32Array(16);
  const R = { ready: false, active: 0, show: 0, steps: 0, cum: 0, S1: 0, P: 0, dry: 99, wetFloor: 0, seep: 0, mudAge: 99, views: { A: A[0].createView(), B: B[0].createView(), S: sT.createView() }, box: RO_BOX };
  // ---- the static fields (at the first rain: about 0.5 s on the CPU)
  function prep() {
    const n = NX * NZ, b = new Float32Array(n);
    for (let j = 0; j < NZ; j++) for (let i = 0; i < NX; i++) { const v = M1.hf[(j0 + j) * M1.nx + i0 + i]; b[j * NX + i] = v < -100 ? msl - 5 : v; }
    const sl = new Float32Array(n);
    for (let j = 1; j < NZ - 1; j++) for (let i = 1; i < NX - 1; i++) { const c = j * NX + i; sl[c] = Math.hypot(b[c + 1] - b[c - 1], b[c + NX] - b[c - NX]) / (2 * DX); }
    // D8 flow accumulation over the relief: cells from the highest down, each passing its count to its steepest neighbour
    const idx = new Uint32Array(n); for (let k = 0; k < n; k++) idx[k] = k;
    idx.sort((p, q) => b[q] - b[p]);
    const acc = new Float32Array(n).fill(1);
    for (const c of idx) { const i = c % NX, j = (c / NX) | 0; if (i < 1 || j < 1 || i >= NX - 1 || j >= NZ - 1) continue;
      let best = -1, bs = 0; for (const [di, dj, dd] of [[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1], [1, 1, 1.414], [1, -1, 1.414], [-1, 1, 1.414], [-1, -1, 1.414]]) { const q = c + dj * NX + di, s = (b[c] - b[q]) / dd; if (s > bs) { bs = s; best = q; } }
      if (best >= 0) acc[best] += acc[c]; }
    // per row: the face (from the beach inland to where it eases) and its top; the cap's base about 6 m under the top
    // and a siltstone bed near 45% of the height are the seep lines (contacts, estimate); material: 0 sea, 1 beach sand,
    // 2 sandstone face, 3 terrace top and the land above
    const top = new Float32Array(NZ), toe = new Float32Array(NZ);
    for (let j = 0; j < NZ; j++) { let i = 0; while (i < NX - 2 && !(b[j * NX + i] > msl + 4 && sl[j * NX + i] > 0.9)) i++; toe[j] = i; let k = i, run = 0; while (k < NX - 1 && run < 8) { run = sl[j * NX + k] < 0.3 ? run + 1 : 0; k++; } top[j] = b[j * NX + Math.max(k - 8, 0)]; }
    const topS = top.map((_, j) => { let s = 0, w = 0; for (let d = -20; d <= 20; d++) { const q = clamp(j + d, 0, NZ - 1); s += top[q]; w++; } return s / w; });
    const S = new Uint16Array(n * 4), h16 = (x) => f16(x);
    for (let j = 0; j < NZ; j++) for (let i = 0; i < NX; i++) {
      const c = j * NX + i, h = b[c], s = sl[c], T = topS[j];
      const nz = Math.sin(j * 0.05) * 0.8 + Math.sin(j * 0.013 + 1.3) * 1.2;
      const steep = smooth(0.6, 1.2, s), cap = T - 6 + nz, silt = msl + 0.45 * (T - msl) + nz * 0.6;
      const seep = T > msl + 12 ? steep * Math.max(Math.exp(-(((h - cap) / 0.7) ** 2)), 0.6 * Math.exp(-(((h - silt) / 0.5) ** 2))) : 0;
      const mat = h < msl - 0.3 ? 0 : (s > 0.8 && h > msl + 2) ? 2 : (i > toe[j] && h > msl + 6) ? 3 : 1;
      S[c * 4] = h16(Math.log10(acc[c]) / 6); S[c * 4 + 1] = h16(seep); S[c * 4 + 2] = h16(mat / 4); S[c * 4 + 3] = h16(Math.min(s, 4) / 4);
    }
    device.queue.writeTexture({ texture: bT }, b, { bytesPerRow: NX * 4 }, [NX, NZ]);
    device.queue.writeTexture({ texture: sT }, S, { bytesPerRow: NX * 8 }, [NX, NZ]);
    R.ready = true; R.topMean = topS.reduce((a, x) => a + x, 0) / NZ;
  }
  const F16 = new Float32Array(1), I32 = new Int32Array(F16.buffer);
  function f16(v) { F16[0] = v; const x = I32[0], s = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 112, m = x & 0x7fffff; if (e <= 0) return s; if (e >= 31) return s | 0x7c00; return s | (e << 10) | (m >>> 13); }
  // ---- the GPU steps
  const common = /* wgsl */`
struct RO { dt: f32, rain: f32, windX: f32, windZ: f32, vT: f32, fTop: f32, seep: f32, lev: f32, evap: f32, wetDry: f32, longshore: f32, wetFloor: f32, k0: f32, k1: f32, k2: f32, k3: f32 };
@group(0) @binding(0) var<uniform> U: RO;
@group(0) @binding(1) var bT: texture_2d<f32>;
@group(0) @binding(2) var aT: texture_2d<f32>;
const NX = ${NX}; const NZ = ${NZ}; const DX = ${DX};
const PEXP = 3.0;   // flow split exponent: 1 spreads as sheet flow, high values gather into the steepest path (rills)
fn ld(t: texture_2d<f32>, p: vec2i) -> vec4f { return textureLoad(t, clamp(p, vec2i(0), vec2i(NX - 1, NZ - 1)), 0); }
fn Hs(p: vec2i) -> f32 { return ld(bT, p).r + ld(aT, p).r * 0.001; }
const OFF = array<vec2i, 8>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1), vec2i(1, 1), vec2i(1, -1), vec2i(-1, 1), vec2i(-1, -1));
const DIST = array<f32, 8>(0.5, 0.5, 0.5, 0.5, 0.7071, 0.7071, 0.7071, 0.7071);
// Manning speed (n 0.035) on the surface's steepest slope, capped; free fall past slope 2 (about 63 degrees) [estimate]
fn speed(hmm: f32, smax: f32) -> f32 {
  let hm = max(hmm * 0.001, 1e-6);
  var v = pow(hm, 0.6667) * sqrt(min(smax, 4.0)) / 0.035;
  v = max(v, 3.0 * smoothstep(1.5, 3.0, smax) * smoothstep(0.0, 0.2, hmm));
  return min(v, 6.0);
}
`;
  const outCode = common + /* wgsl */`
@group(0) @binding(3) var oW: texture_storage_2d<rg32float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let p = vec2i(g.xy); if (p.x >= NX || p.y >= NZ) { return; }
  let h = ld(aT, p).r;
  if (h <= 1e-4) { textureStore(oW, p, vec4f(0.0)); return; }
  let H0 = Hs(p);
  var W = 0.0; var smax = 0.0; var dmax = 0.0;
  for (var k = 0; k < 8; k++) { let dH = H0 - Hs(p + OFF[k]); if (dH > 0.0) { let s = dH / DIST[k]; W += pow(s, PEXP); smax = max(smax, s); dmax = max(dmax, dH); } }
  if (W <= 0.0) { textureStore(oW, p, vec4f(0.0)); return; }
  let v = speed(h, smax);
  let O = min(h * min(0.9, v * U.dt / DX), 0.5 * dmax * 1000.0 + 0.01);
  textureStore(oW, p, vec4f(O, W, 0.0, 0.0));
}`;
  const updCode = common + /* wgsl */`
@group(0) @binding(3) var oT: texture_2d<f32>;
@group(0) @binding(4) var sT: texture_2d<f32>;
@group(0) @binding(5) var bbT: texture_2d<f32>;
@group(0) @binding(6) var aW: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var bW: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let p = vec2i(g.xy); if (p.x >= NX || p.y >= NZ) { return; }
  let a = ld(aT, p); let st = ld(sT, p); let bb = ld(bbT, p);
  let b0 = ld(bT, p).r; let H0 = b0 + a.r * 0.001;
  let o = ld(oT, p);
  var hin = 0.0; var sIn = 0.0;
  for (var k = 0; k < 8; k++) {
    let q = p + OFF[k];
    let on = ld(oT, q);
    if (on.x <= 0.0) { continue; }
    let dH = Hs(q) - H0;
    if (dH > 0.0) { let w = pow(dH / DIST[k], PEXP) / max(on.y, 1e-12); hin += on.x * w; sIn += on.x * w * ld(aT, q).g; }
  }
  let mat = i32(st.b * 4.0 + 0.5);
  let slope = st.a * 4.0;
  let dtH = U.dt / 3600.0;
  // the surface's slope here (the face's orientation for the driven rain), from the bed
  let gx = (ld(bT, p + vec2i(1, 0)).r - ld(bT, p - vec2i(1, 0)).r) / (2.0 * DX);
  let gz = (ld(bT, p + vec2i(0, 1)).r - ld(bT, p - vec2i(0, 1)).r) / (2.0 * DX);
  let gl = length(vec2f(gx, gz));
  let wv = vec2f(U.windX, U.windZ); let wl = length(wv);
  // rain on the horizontal area, and driven onto faces turned to the wind (outward normal = -grad)
  var rainIn = U.rain;
  if (gl > 0.3 && wl > 0.1) { rainIn += U.rain * (wl / U.vT) * max(dot(vec2f(gx, gz) / gl, wv / wl), 0.0) * min(gl, 4.0); }
  // soaking in: the material's capacity (mm/h)
  let fcap = select(select(select(120.0, 10.0, mat == 2), U.fTop, mat == 3), 0.0, mat == 0);
  var h = a.r - o.x + hin + (rainIn + U.seep * st.g) * dtH;
  let soak = min(max(h, 0.0), fcap * dtH);
  h = max(h - soak - U.evap * dtH, 0.0);
  // sediment: mass in, out, then toward the flow's carrying capacity (stream power: speed x slope), picked up on the
  // erodible face and top, dropped where the flow slows (the toe: mud)
  let v = speed(max(h, 1e-4), max(slope, 1e-3));
  let mass = a.r * a.g - o.x * a.g + sIn;
  var c = select(0.0, clamp(mass / max(h, 1e-4), 0.0, 1.0), h > 1e-4);
  let ceq = clamp(0.12 * v * min(slope, 3.0) * smoothstep(0.05, 1.0, h), 0.0, 0.7);
  var mud = a.a;
  if (c < ceq && (mat == 2 || mat == 3)) { c += (ceq - c) * min(1.0, U.dt / 20.0); }
  else if (c > ceq) { let dep = (c - ceq) * min(1.0, U.dt / 30.0); c -= dep; if (mat == 1) { mud += dep * h * 0.25; } }
  // the swash and the tide clear the mud below their reach
  if (b0 < U.lev + 1.2) { mud *= exp(-U.dt / 900.0); }
  // the face's wetness: wet under any film or the driven rain, drying over hours (sun and wind), held by the seeps
  var wet = a.b;
  if (h > 0.02 || rainIn > 0.2) { wet = min(1.0, wet + U.dt * (0.002 + rainIn * 0.001 + h * 0.01)); }
  else { wet = wet * exp(-U.dt * U.wetDry); }
  wet = max(wet, st.g * smoothstep(0.0, 0.4, U.seep));
  // the plume: water reaching the sea brings its sediment; it spreads (eddy diffusion about 4 m2/s), drifts south with
  // the longshore current and fades over hours
  var pl = bb.r;
  if (mat == 0) {
    pl += (hin * c + h * c) * 0.004 * 3.0;
    h = 0.0; c = 0.0;
    let lap = ld(bbT, p + vec2i(1, 0)).r + ld(bbT, p - vec2i(1, 0)).r + ld(bbT, p + vec2i(0, 1)).r + ld(bbT, p - vec2i(0, 1)).r - 4.0 * pl;
    let up = ld(bbT, p - vec2i(0, 1)).r;
    pl += min(4.0 * U.dt / (DX * DX), 0.24) * lap - min(U.longshore * U.dt / DX, 0.5) * (pl - up);
    pl *= exp(-U.dt / 21600.0);
  } else { pl = 0.0; }
  textureStore(aW, p, vec4f(h, c, wet, mud));
  textureStore(bW, p, vec4f(clamp(pl, 0.0, 1.0), select(0.0, v, h > 0.05), 0.0, 0.0));
}`;
  let pOut = null, pUpd = null, BG = null;
  async function build() {
    const mk = async (code, label) => { const m = device.createShaderModule({ code, label }); const info = await m.getCompilationInfo(); const e = info.messages.filter((x) => x.type === 'error'); if (e.length) throw new Error(label + ': ' + e.map((x) => `${x.lineNum}:${x.linePos} ${x.message}`).join('\n')); return device.createComputePipelineAsync({ layout: 'auto', compute: { module: m, entryPoint: 'main' }, label }); };
    [pOut, pUpd] = await Promise.all([mk(outCode, 'roOut'), mk(updCode, 'roUpd')]);
    const bg = (p, rs) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: rs.map((r, i) => ({ binding: i, resource: r instanceof GPUBuffer ? { buffer: r } : r })) });
    const v = (t) => t.createView();
    BG = [0, 1].map((s) => ({ out: bg(pOut, [UB, v(bT), v(A[s]), v(O)]), upd: bg(pUpd, [UB, v(bT), v(A[s]), v(O), v(sT), v(B[s]), v(A[1 - s]), v(B[1 - s])]) }));
  }
  R.build = build;
  // a pair of steps (ends in A[0], B[0]: the scene's views stay fixed)
  function pair(enc, dt) {
    const cp = enc.beginComputePass(); const gx = Math.ceil(NX / 8), gz = Math.ceil(NZ / 8);
    for (const s of [0, 1]) { cp.setPipeline(pOut); cp.setBindGroup(0, BG[s].out); cp.dispatchWorkgroups(gx, gz); cp.setPipeline(pUpd); cp.setBindGroup(0, BG[s].upd); cp.dispatchWorkgroups(gx, gz); }
    cp.end(); R.steps += 2;
  }
  // the slow stores (weather hours): the event's rain total (seals the top), the soil store (8 h) feeding the perched
  // water (3 days) that comes out at the contacts; a face's wetness floor for days of light rain the sim did not see
  function stores(dtH, Rn) {
    if (Rn > 0.05) { R.cum += Rn * dtH; R.dry = 0; } else { R.dry += dtH; R.cum *= Math.exp(-dtH / 24); }
    const fTop = 3 + 30 * Math.exp(-R.cum / 10);
    const inTop = Math.min(Rn, fTop);
    R.S1 += (inTop - R.S1 / 8) * dtH; R.P += (R.S1 / 8 - R.P / 72) * dtH;
    R.S1 = Math.max(R.S1, 0); R.P = Math.max(R.P, 0);
    R.seep = R.P / 72 * 6;   // mm/h at a contact cell (the top's catchment over the contact's length, about 6 [estimate])
    R.fTop = fTop;
    R.wetFloor = Math.max(R.wetFloor * Math.exp(-dtH / 6), smooth(0, 3, Rn));
  }
  R.stores = stores;
  // one frame: dtW weather seconds, the frame's weather. Runs while it rains, while water is on the face (a few hours
  // after), and slowly while the seeps run; otherwise nothing (clear days pay one uniform).
  R.tick = (enc, dtW, F, Rn, lev, wind) => {
    stores(dtW / 3600, Rn);
    const wantRun = Rn > 0.05 || R.dry < 3 || R.seep > 0.02;
    R.show = (wantRun || R.dry < 48 || R.wetFloor > 0.02) && R.ready ? 1 : 0;
    if (!wantRun) { R.active = 0; return; }
    if (!R.ready) { prep(); }
    if (!pOut) return;
    R.active = 1;
    const slow = Rn <= 0.05 && R.dry > 3, every = slow ? 8 : 2;   // (a pair of steps every other frame while it rains: real time at half the cost)
    if ((R.frame = (R.frame || 0) + 1) % every) return;
    const dtS = Math.min(dtW * every / 2, 0.5);
    writeU(dtS, F, Rn, lev, wind);
    pair(enc, dtS);
  };
  function writeU(dt, F, Rn, lev, wind) {
    const vT = Math.max(9.65 - 10.3 * Math.exp(-0.6 * Math.max(F?.Dm || 1.5, 0.3)), 2);
    const evap = 0.05 + 0.1 * (1 - clamp((F?.rh ?? 80) / 100, 0, 1));
    u.set([dt, Rn, wind[0], wind[1], vT, R.fTop ?? 30, R.seep, lev, evap, 1 / (4 * 3600), 0.3, R.wetFloor, 0, 0, 0, 0]);
    device.queue.writeBuffer(UB, 0, u);
  }
  // run the sim on for minutes of its own time at once (a forced state seen at once, the test views): 0.5 s steps
  R.spin = async (minutes, F, Rn, lev, wind) => {
    if (!R.ready) prep(); if (!pOut) await build();
    const n = Math.round(minutes * 60 / 1.0);
    for (let k = 0; k < n; k += 40) {
      const enc = device.createCommandEncoder();
      for (let q = 0; q < 40 && k + q < n; q++) { if (q === 0) { stores(1 / 3600 * 40, Rn); writeU(0.5, F, Rn, lev, wind); } pair(enc, 0.5); }
      device.queue.submit([enc.finish()]); await device.queue.onSubmittedWorkDone();
    }
    R.active = 1; R.show = 1;
  };
  R.reset = () => { const z = new Uint16Array(NX * NZ * 4); for (const t of [...A, ...B]) device.queue.writeTexture({ texture: t }, z, { bytesPerRow: NX * 8 }, [NX, NZ]); R.cum = 0; R.S1 = 0; R.P = 0; R.dry = 99; R.wetFloor = 0; };
  R.reset();
  return R;
}
