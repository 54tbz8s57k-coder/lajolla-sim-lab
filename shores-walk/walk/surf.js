// The surf window (v109): a shallow-water surf sim on a grid that follows the player (surf_wgsl.js), driven at its
// edges by the walk's swell, recentred in whole cells. Host side: buffers, the fixed-step clock, recentring, the bed
// from the lidar (groundH), the deterministic warm-up the shot presets use, and a breaker readback for BR-01/02.
import { surfWGSL } from './surf_wgsl.js';

export async function makeSurf({ device, Q, PH, pier, groundH, phTex }) {
  const NX = +(Q.get('surfN') ?? 640), NZ = NX, DX = +(Q.get('surfDX') ?? 0.05), SP = 24;   // (32 m at 5 cm: the 2.5-3 cm grid cost 2x the frame live; ?surfN=1024&surfDX=0.03 for it)
  const DT = DX / 18, MAXSUB = 12, SNAP = 32;   // (substep: CFL 0.43 in 6 m of water; recentre in 32-cell steps)
  const BU = GPUBufferUsage, SU = GPUTextureUsage;
  // (v118) the baked breaker profiles (tools/bake_breaker/pack_gpu.py): two rgba16float 3D textures, 128 x 64 x (6 x 48)
  const atl = (f) => new URL('./tools/bake_breaker/out/' + f, import.meta.url);
  const [AT, binA, binB] = await Promise.all([fetch(atl('breaker_gpu.json')).then((r) => r.json()), fetch(atl('breaker_gpu_a.bin')).then((r) => r.arrayBuffer()), fetch(atl('breaker_gpu_b.bin')).then((r) => r.arrayBuffer())]);
  const NL3 = AT.profiles.length * AT.frames;
  const tex3 = (bin) => { const t = device.createTexture({ size: [AT.w, AT.h, NL3], dimension: '3d', format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }); device.queue.writeTexture({ texture: t }, bin, { bytesPerRow: AT.w * 8, rowsPerImage: AT.h }, [AT.w, AT.h, NL3]); return t; };
  const brA = tex3(binA), brB = tex3(binB);
  const code = surfWGSL({ NX, NZ, DX, PH, SP, AT });
  const mk = async (name) => device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: code[name], label: 'surf ' + name }), entryPoint: 'main' }, label: 'surf ' + name });
  const names = ['force', 'init', 'shiftC1', 'shiftC4', 'shiftU', 'shiftW', 'shiftBrk', 'advect', 'height', 'velocity', 'cellVel', 'foam', 'pack', 'brkScan', 'brkSmooth'];
  const P = Object.fromEntries(await Promise.all(names.map(async (n) => [n, await mk(n)])));
  const buf = (bytes, extra = 0) => device.createBuffer({ size: bytes, usage: BU.STORAGE | BU.COPY_DST | BU.COPY_SRC | extra });
  const NC = NX * NZ, NU = (NX + 1) * NZ, NW = NX * (NZ + 1);
  const h = [buf(NC * 4), buf(NC * 4)], u = [buf(NU * 4), buf(NU * 4)], w = [buf(NW * 4), buf(NW * 4)];
  const foam = [buf(NC * 4), buf(NC * 4)], uv = [buf(NC * 16), buf(NC * 16)];
  const b = buf(NC * 4), wet = buf(NC * 4), emAvg = buf(NC * 4), velC = buf(NC * 8);
  const brkSt = buf(NX * 64), brkOut = buf(NX * 64), tmp = buf(Math.max(NU, NW) * 16);
  const tex = (w2, h2, f) => device.createTexture({ size: [w2, h2], format: f, usage: SU.STORAGE_BINDING | SU.TEXTURE_BINDING | SU.COPY_SRC });
  const pk0 = tex(NX, NZ, 'rgba16float'), pk1 = tex(NX, NZ, 'rgba16float'), brkTex = tex(NX, 8, 'rgba32float');   // (v118: 8 rows: per slot the crest and baked state, then its signals)
  const UB = 256, ubuf = device.createBuffer({ size: UB * (MAXSUB + 1), usage: BU.UNIFORM | BU.COPY_DST });
  const swu = device.createBuffer({ size: 48, usage: BU.UNIFORM | BU.COPY_DST });
  const brkRead = device.createBuffer({ size: NX * 128, usage: BU.MAP_READ | BU.COPY_DST });
  const isBuf = (r) => r instanceof GPUBuffer;
  const U0 = (k = MAXSUB) => ({ buffer: ubuf, offset: k * UB, size: UB });   // slot MAXSUB: the per-frame values
  const bg = (p, res) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: res.map((r, i) => ({ binding: i, resource: r && r.buffer ? r : isBuf(r) ? { buffer: r } : r })) });
  const phV = phTex.createView();
  // bind groups by parity c (the current h/u/w/foam/uv set is c; the substep writes 1 - c)
  const G = [0, 1].map((c) => {
    const o = 1 - c;
    return {
      force: Array.from({ length: MAXSUB }, (_, k) => bg(P.force, [U0(k), phV, h[o], u[o], w[o], b])),
      advect: bg(P.advect, [U0(), u[c], w[c], u[o], w[o]]),
      height: bg(P.height, [U0(), h[c], u[o], w[o], b, h[o], emAvg]),
      velocity: bg(P.velocity, [U0(), h[o], b, u[o], w[o], emAvg]),
      init: bg(P.init, [U0(), phV, h[c], u[c], w[c], b, foam[c], wet, emAvg, uv[c]]),
      cellVel: bg(P.cellVel, [U0(), u[c], w[c], velC]),
      foam: bg(P.foam, [U0(), h[c], b, velC, foam[c], foam[o], uv[c], uv[o], brkTex.createView()]),
      pack: bg(P.pack, [U0(), h[c], b, foam[c], wet, uv[c], pk0.createView(), pk1.createView()]),
      brkScan: bg(P.brkScan, [U0(), h[c], b, w[c], brkSt, brkOut]),
      shift: [[P.shiftC1, h[c]], [P.shiftU, u[c]], [P.shiftW, w[c]], [P.shiftC1, foam[c]], [P.shiftC1, wet], [P.shiftC1, emAvg], [P.shiftC4, uv[c]], [P.shiftBrk, brkSt], [P.shiftBrk, brkOut]].map(([p, src]) => ({ p, src, g: bg(p, [U0(), src, tmp]) })),
    };
  });
  const gSmooth = bg(P.brkSmooth, [U0(), brkOut, brkTex.createView(), b]);
  // the window frame: i along the pier frame's +c (alongshore), j along -a (onshore); origin snapped to SNAP cells
  const A = (() => { const p0 = pier.world(0, 0), p1 = pier.world(0, 1); return [p1[0] - p0[0], p1[1] - p0[1]]; })();
  const N = (() => { const p0 = pier.world(0, 0), p1 = pier.world(-1, 0); return [p1[0] - p0[0], p1[1] - p0[1]]; })();
  const B0 = pier.world(0, 0);
  const S = {
    NX, NZ, DX, DT, on: Q.get('surf') !== '0', cur: 0, clock: -1, oi: null, oj: null, bedCPU: new Float32Array(NC),
    barrel: +(Q.get('barrel') ?? 1), xi: +(Q.get('xi') ?? 0.3), pin: null, stir: [0, 0, 0, 0], gpuMs: 0, steps: 0, recentres: 0, lastShift: [0, 0],
    pk0, pk1, brkTex, swu, dbgOff: 0, AT, brA, brB,
    // (v118) the peel: peaks every 2L m along shore at offset s0, the baked phase the tracker's detection is put at, on
    peel: [+(Q.get('peelL') ?? 12), +(Q.get('peelS') ?? 0), +(Q.get('tdet') ?? 1.5), +(Q.get('peel') ?? 1)],
  };
  const worldOf = (gi, gj) => [B0[0] + A[0] * gi * DX + N[0] * gj * DX, B0[1] + A[1] * gi * DX + N[1] * gj * DX];   // grid index (global) -> world
  const gridOf = (x, z) => { const d = [x - B0[0], z - B0[1]]; return [(d[0] * A[0] + d[1] * A[1]) / DX, (d[0] * N[0] + d[1] * N[1]) / DX]; };
  const uf = new Float32Array(UB / 4);
  function writeU(k, env, time, extra = {}) {
    const o = worldOf(S.oi, S.oj);
    uf.fill(0);
    uf.set([DT, time, env.frameDt, env.lev, o[0], o[1], A[0], A[1], N[0], N[1], env.msl, S.barrel,
      env.sw[0], env.sw[1], env.sw[2], env.sw[3], 0.42, 8.0, 1.2, 1.0, env.T, S.xi, extra.di ?? 0, extra.dj ?? 0,
      ...S.stir, 0.35, extra.all ? 1 : 0, 0.16 + 0.45 * env.sw[0], 0, ...S.peel]);   // (run-up as walk.js writeUniforms)
    device.queue.writeBuffer(ubuf, k * UB, uf);
  }
  function fillBed(di, dj, all) {   // shift the CPU bed by (di, dj) and fill the uncovered cells from the lidar
    const old = S.bedCPU, nb = all ? old : new Float32Array(NC);
    for (let j = 0; j < NZ; j++) for (let i = 0; i < NX; i++) {
      const si = i + di, sj = j + dj;
      if (!all && si >= 0 && sj >= 0 && si < NX && sj < NZ) { nb[j * NX + i] = old[sj * NX + si]; continue; }
      const p = worldOf(S.oi + i + 0.5, S.oj + j + 0.5); nb[j * NX + i] = groundH(p[0], p[1]);
    }
    S.bedCPU = nb; device.queue.writeBuffer(b, 0, nb);
  }
  const wg = (n, g) => Math.ceil(n / g);
  function dispatch(cp, p, g, x, y) { cp.setPipeline(p); cp.setBindGroup(0, g); cp.dispatchWorkgroups(x, y, 1); }
  // place the window: centre in grid units (global), snapped; a full reset or a shift of the state
  function place(ci, cj, env, time, full) {
    const ni = Math.round((ci - NX / 2) / SNAP) * SNAP, nj = Math.round((cj - NZ / 2) / SNAP) * SNAP;
    if (!full && ni === S.oi && nj === S.oj) return false;
    const di = full ? 0 : ni - S.oi, dj = full ? 0 : nj - S.oj;
    if (!full && (Math.abs(di) >= NX || Math.abs(dj) >= NZ)) return place(ci, cj, env, time, true);
    S.oi = ni; S.oj = nj;
    fillBed(di, dj, full);
    writeU(MAXSUB, env, time, { di, dj, all: full });
    const enc = device.createCommandEncoder();
    const g = G[S.cur];
    if (!full) {
      for (const s of g.shift) {
        const cp = enc.beginComputePass();
        if (s.p === P.shiftBrk) dispatch(cp, s.p, s.g, wg(NX, 64), 1); else dispatch(cp, s.p, s.g, wg(NX + 1, 16), wg(NZ + 1, 16));
        cp.end();
        enc.copyBufferToBuffer(tmp, 0, s.src, 0, s.src.size);
      }
    } else { enc.clearBuffer(brkSt); }
    const cp = enc.beginComputePass(); dispatch(cp, P.init, g.init, wg(NX + 1, 16), wg(NZ + 1, 16));
    // the scene's textures in the new frame at once (a frame without substeps would draw last frame's data shifted)
    dispatch(cp, P.pack, g.pack, wg(NX, 16), wg(NZ, 16)); dispatch(cp, P.brkSmooth, gSmooth, wg(NX, 64), 1);
    cp.end();
    device.queue.submit([enc.finish()]);
    S.recentres++; S.lastShift = [di, dj];
    return true;
  }
  // one frame of sim: n substeps and the per-frame passes
  // GPU time of the sim's passes (timestamp queries, when the device has them)
  const canTs = device.features.has('timestamp-query');
  const qs = canTs ? device.createQuerySet({ type: 'timestamp', count: 2 }) : null;
  const qb = canTs ? device.createBuffer({ size: 16, usage: BU.QUERY_RESOLVE | BU.COPY_SRC }) : null;
  const qr = canTs ? device.createBuffer({ size: 16, usage: BU.MAP_READ | BU.COPY_DST }) : null;
  let qBusy = false;
  function frameSteps(enc, n, env, timed = false) {
    const tq = timed && qs && !qBusy;
    for (let k = 0; k < MAXSUB; k++) writeU(k, env, S.clock + (k + 1) * DT);
    writeU(MAXSUB, env, S.clock + n * DT);
    const cp = enc.beginComputePass(tq ? { timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0 } } : {});
    const X = wg(NX + 1, 16), Y = wg(NZ + 1, 16), Xc = wg(NX, 16), Yc = wg(NZ, 16);
    for (let k = 0; k < (S.dbgOff & 4 ? 0 : n); k++) {
      const g = G[S.cur];
      dispatch(cp, P.advect, g.advect, X, Y);
      dispatch(cp, P.height, g.height, Xc, Yc);
      dispatch(cp, P.velocity, g.velocity, X, Y);
      dispatch(cp, P.force, g.force[k], X, Y);
      S.cur = 1 - S.cur;
    }
    const g = G[S.cur];
    dispatch(cp, P.cellVel, g.cellVel, Xc, Yc);
    dispatch(cp, P.foam, g.foam, Xc, Yc);
    cp.end();
    S.cur = 1 - S.cur;   // (foam and uv were written to the other set; h, u, w are copied over so the sets agree)
    enc.copyBufferToBuffer(h[1 - S.cur], 0, h[S.cur], 0, NC * 4);
    enc.copyBufferToBuffer(u[1 - S.cur], 0, u[S.cur], 0, NU * 4);
    enc.copyBufferToBuffer(w[1 - S.cur], 0, w[S.cur], 0, NW * 4);
    const cp2 = enc.beginComputePass(tq ? { timestampWrites: { querySet: qs, endOfPassWriteIndex: 1 } } : {});
    const g2 = G[S.cur];
    if (!(S.dbgOff & 1)) dispatch(cp2, P.pack, g2.pack, Xc, Yc);
    if (!(S.dbgOff & 2)) { dispatch(cp2, P.brkScan, g2.brkScan, NX, 1); dispatch(cp2, P.brkSmooth, gSmooth, wg(NX, 64), 1); }
    cp2.end();
    S.clock += n * DT; S.steps += n;
    if (tq) { enc.resolveQuerySet(qs, 0, 2, qb, 0); enc.copyBufferToBuffer(qb, 0, qr, 0, 16); S.tqPending = n; }
  }
  S.readTs = () => {   // after the frame's submit
    if (!S.tqPending || qBusy) return; const n = S.tqPending; S.tqPending = 0; qBusy = true;
    qr.mapAsync(GPUMapMode.READ).then(() => { const q = new BigUint64Array(qr.getMappedRange()); const ms = Number(q[1] - q[0]) / 1e6; qr.unmap(); qBusy = false; if (ms > 0 && ms < 100) { S.gpuMs = ms; S.gpuMsPerStep = ms / n; } }).catch(() => { qBusy = false; });
  };
  function writeSWU() {
    const o = worldOf(S.oi, S.oj);
    device.queue.writeBuffer(swu, 0, new Float32Array([o[0], o[1], A[0], A[1], N[0], N[1], S.on && S.oi !== null ? 1 : 0, 0, 0, 0, 0, 0]));
  }
  // per frame from walk.js: env = { lev, msl, sw: [HA, wA, HB, wB], T, frameDt, time, centre: [x, z], frozen, bot }
  S.update = (enc, env) => {
    if (!S.on) { writeSWU(); return; }
    const c = S.pin || env.centre;
    const [ci, cj] = gridOf(c[0], c[1]);
    const lag = env.time - S.clock;
    if (S.oi === null || lag < -0.5 || lag > 1.0) {   // first frame, time set back or jumped: start from the swell
      S.clock = env.time;
      place(ci, cj, env, env.time, true);
    } else place(ci, cj, env, S.clock, false);
    // the robot's push: a moving body in the water pushes it ahead (diorama stir), scaled by its speed
    const bt = env.bot;
    if (bt && bt.inWater) {
      const [gi, gj] = gridOf(bt.x, bt.z);
      const vx = bt.vx * A[0] + bt.vz * A[1], vz = bt.vx * N[0] + bt.vz * N[1];
      S.stir = [(gi - S.oi) * DX, (gj - S.oj) * DX, vx * 0.02, vz * 0.02];
    } else S.stir = [0, 0, 0, 0];
    const n = Math.max(0, Math.min(MAXSUB, Math.round((env.time - S.clock) / DT)));
    if (n > 0) { env.frameDt = n * DT; frameSteps(enc, n, env, true); }
    writeSWU();
  };
  // deterministic warm-up for the shot presets: start from the swell at t0 - secs and run to t0 in 60 Hz frames
  S.warm = async (env, secs = 12) => {
    const c = S.pin || env.centre; const [ci, cj] = gridOf(c[0], c[1]);
    S.clock = env.time - secs; place(ci, cj, env, S.clock, true);
    const per = 10, fr = Math.round(secs / (per * DT));
    for (let f = 0; f < fr; f++) { const enc = device.createCommandEncoder(); env.frameDt = per * DT; frameSteps(enc, per, env); device.queue.submit([enc.finish()]); if (f % 30 === 29) await device.queue.onSubmittedWorkDone(); }
    S.clock = env.time; writeSWU();
    await device.queue.onSubmittedWorkDone();
  };
  // the breakers now, per column and slot (v118): the crest (zc onshore, yc, yt), the scale Hs, the baked phase tau (in
  // sqrt(Hs/g)), weight w, case k (fractional place in AT.order), crest x in the baked frame, spray, foam rate, air,
  // Iribarren number, peel speed, age, the peel's delay, the age's gradient along shore
  S.readBrk = async () => {
    while (brkRead.mapState !== 'unmapped') await new Promise((r) => setTimeout(r, 5));   // (one readback at a time)
    const enc = device.createCommandEncoder(); enc.copyTextureToBuffer({ texture: brkTex }, { buffer: brkRead, bytesPerRow: NX * 16, rowsPerImage: 8 }, [NX, 8]); device.queue.submit([enc.finish()]);
    await brkRead.mapAsync(GPUMapMode.READ); const t = new Float32Array(brkRead.getMappedRange().slice(0)); brkRead.unmap();
    S.raw = t;
    const R = (r, i) => t.subarray((r * NX + i) * 4, (r * NX + i) * 4 + 4);
    const out = [];
    for (let i = 0; i < NX; i++) for (let s = 0; s < 2; s++) {
      const a = R(s * 2, i), m = R(s * 2 + 1, i), c = R(4 + s * 2, i), d = R(5 + s * 2, i);
      const r = { i, slot: s, zc: a[0], yt: a[1], Hs: a[2], tau: a[3], w: m[0], k: m[1], xcr: m[2], spray: m[3], foamRate: c[0], air: c[1], xi: c[2], vp: c[3], yc: d[0], age: d[1], delay: d[2], gAge: d[3] };
      if (r.w > 0.01) { r.xz = worldOf(S.oi + i + 0.5, S.oj + r.zc / DX); out.push(r); }
    }
    return out;
  };
  // the baked frame of a profile at phase tau (as brFrame in surf_wgsl.js)
  S.frameOf = (p, t) => { const q = AT.profiles[p]; const f = t < 0 ? 15 * (1 - t / q.t0) : t < q.t_td ? 15 + 14 * t / q.t_td : t < q.t30 ? 29 + (t - q.t_td) / (q.t30 - q.t_td) : 30 + (t - q.t30) / 0.44444; return Math.min(Math.max(f, 0), AT.frames - 1); };
  S.profOf = (k) => AT.order[Math.min(Math.max(Math.round(k), 0), AT.order.length - 1)];
  // (v123) the scene textures read back (tests): pk0 (eta, h, foam, wet) or pk1 (d.x, d.y, age, churn) as floats
  S.readPk = async (k = 0) => {
    const t = k ? pk1 : pk0, bpr = NX * 8, rb = device.createBuffer({ size: bpr * NZ, usage: BU.MAP_READ | BU.COPY_DST });
    const enc = device.createCommandEncoder(); enc.copyTextureToBuffer({ texture: t }, { buffer: rb, bytesPerRow: bpr }, [NX, NZ]); device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ); const u = new Uint16Array(rb.getMappedRange().slice(0)); rb.unmap(); rb.destroy();
    const f = new Float32Array(u.length);
    for (let i = 0; i < u.length; i++) { const x = u[i], e = (x >> 10) & 31, m = x & 1023, sg = x >> 15 ? -1 : 1; f[i] = sg * (e === 0 ? m / 1024 * 2 ** -14 : e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15)); }
    return f;
  };
  // (v123) JS mirror of breaker_wgsl.js plState + plGeom (no lip ripples) for the barrel shots: the parametric section of a
  // crest column from the readback
  S.secOf = (r) => {
    const cl = (x, a, b) => Math.min(b, Math.max(a, x)), ss = (a, b, x) => { const t = cl((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }, mx = (a, b, t) => a + (b - a) * t;
    const N = [-3.839229, -3.131882, -2.785308, -2.635256, -2.379843, -2.17711];
    const tab = (v, u) => { if (u <= N[0]) return v[0]; for (let k = 0; k < 5; k++) if (u < N[k + 1]) return mx(v[k], v[k + 1], (u - N[k]) / (N[k + 1] - N[k])); return v[5]; };
    const S0 = 0.025 * Math.pow(0.30 / 0.025, Math.log(Math.max(r.xi, 0.05) / 0.4) / Math.log(5)), ln = Math.log(S0), lc = cl(ln, N[0], N[5]);
    const H = Math.max(r.Hs, 0.05), tl = r.tau, be = cl((ln - Math.log(0.032)) / (Math.log(0.2) - Math.log(0.032)), 0, 1);
    const td = tab([1.127089, 1.327644, 1.410568, 1.47891, 1.530132, 1.58383], lc) + 0.6 * Math.max(0, ln + 2.17711), tc = 0.75 / Math.sqrt(H / 9.81);
    const lf = mx(mx(0.10, 0.16, ss(2, 5, H)), mx(0.05, 0.08, ss(2, 5, H)), ss(0.18, 0.55, be)), amp = mx(1, cl((r.yc - r.yt) / H, 0.3, 1), ss(td + tc, td + tc + 4, tl));
    const tau = cl(tl / td, 0, 1), pre = ss(-7, 0, tl), post = cl((tl - td) / tc, 0, 1), bore = ss(td + tc, td + tc + 6, tl), strong = ss(0.18, 0.55, be);
    const A = amp * (1 - 0.32 * bore), uc = -(0.22 * strong * ss(0, 1, tau) + 0.12 * post * strong);
    const wf = mx(mx(1.9, mx(0.55, 0.30, be), pre), 0.30, bore);
    const cav = ss(0, 0.12, tl) * ss(0.1, 0.3, be) * (1 - ss(0.75, 1, post));
    const th0 = lf * (1 + 1.2 * post), top = (0.95 * A - th0) * (1 - 0.45 * post), hgt = Math.max(top - 0.03, 0.05);
    const bu = 0.5 * hgt * mx(0.32, 1, be) * mx(0.45, 1, ss(0, 0.8, tau)) * Math.pow(1 - post, 0.8) + 0.004;
    const a = bu * mx(1, 1.18, be), cv = top - bu, cu = uc + 0.08 + 0.85 * a;
    return { H, be, td, tc, tau, post, bore, cav, A, uc, wf, a, bu, cu, cv, uOff: uc + 0.7071 * wf };
  };
  // a section point (lab u, v in Hs) of a readback column in the world
  S.secAt = (r, g, u, v) => { const p = worldOf(S.oi + r.i + 0.5, S.oj + (r.zc + (u - g.uOff) * g.H) / DX); return [p[0], r.yt + (v + 0.05 * g.A) * g.H, p[1]]; };
  S.worldOf = worldOf; S.gridOf = gridOf; S.A = A; S.N = N; S.local = (x, z) => { const [gi, gj] = gridOf(x, z); return [(gi - S.oi) * DX, (gj - S.oj) * DX]; };
  S.fromLocal = (lx, lz) => worldOf(S.oi + lx / DX, S.oj + lz / DX);
  writeSWU();
  return S;
}
