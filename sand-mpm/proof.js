// Public build: the local capture/test server is not available, so its POSTs answer 503 without a request.
const __noServer = () => Promise.resolve(new Response('no capture server in the public build', { status: 503 }));
// Proof tests (see proof/TOLERANCES.md). Run with index.html?test=1&pump=1 and call
// __sand.proof.<test>(...) from the browser pane; each result is returned and POSTed to /result.
// Test mode (?test=1) advances exactly 1/60 s of sim time per frame in equal substeps <= dt_el.

const G = 9.81;

// k-th largest / smallest helpers on a Float64Array copy
function topMedian(vals, k, high) {
  const a = Float64Array.from(vals).sort();
  if (!a.length) return NaN;
  k = Math.max(1, Math.min(a.length, Math.round(k)));
  const i = high ? a.length - 1 - Math.floor(k / 2) : Math.floor(k / 2);
  return a[i];
}
function pct(vals, p) {
  const a = Float64Array.from(vals).sort();
  return a[Math.min(a.length - 1, Math.max(0, Math.floor(p * a.length)))];
}
function linfit(xs, ys) {
  const n = xs.length; if (n < 3) return { slope: NaN, icpt: NaN, r2: NaN };
  const mx = xs.reduce((a, b) => a + b) / n, my = ys.reduce((a, b) => a + b) / n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let i = 0; i < n; i++) { sxy += (xs[i] - mx) * (ys[i] - my); sxx += (xs[i] - mx) ** 2; syy += (ys[i] - my) ** 2; }
  const slope = sxy / sxx;
  return { slope, icpt: my - slope * mx, r2: sxy * sxy / (sxx * syy) };
}

// surface profile: per radial bin of width s, median of the k highest centres (k = one layer) + s/2
function surfaceProfile(rs, ys, s, r0, r1) {
  const nb = Math.ceil((r1 - r0) / s);
  const bins = Array.from({ length: nb }, () => []);
  for (let i = 0; i < rs.length; i++) { const b = Math.floor((rs[i] - r0) / s); if (b >= 0 && b < nb) bins[b].push(ys[i]); }
  const out = [];
  for (let b = 0; b < nb; b++) {
    if (!bins[b].length) continue;
    const rc = r0 + (b + 0.5) * s;
    const k = Math.max(1, 2 * Math.PI * rc * s / (s * s));
    out.push([rc, topMedian(bins[b], k, true) + s / 2, bins[b].length]);
  }
  return out;
}

export function installProof(api) {
  const { S, st, SCENES, makeColumnScene, makeSlabScene, rebuild, waitSim, getSim } = api;

  const post = async (name, obj) => {
    try { const r = await __noServer('/result?name=' + encodeURIComponent(name), { method: 'POST', body: JSON.stringify(obj) }); return r.ok; } catch (e) { return false; }
  };
  const readPos = async () => getSim().readPositions();
  const energy = () => {   // from the last stats read-back
    const s = S.stats, sim = getSim();
    const pe = st.N * st.mp * G * (s.ymean - sim.groundY);
    return { ke: s.ke * st.mp, pe, e: s.ke * st.mp + pe };
  };
  const peOf = (p) => { const sim = getSim(); let sy = 0; for (let i = 0; i < st.N; i++) sy += p[4 * i + 1] - sim.groundY; return st.mp * G * sy; };
  const waitStats = async () => { const t0 = S.stats; for (let i = 0; i < 200 && S.stats === t0; i++) await new Promise((r) => setTimeout(r, 5)); };

  // Column measurement (TOLERANCES Test 2 definitions)
  function measureColumn(p, R0) {
    const sim = getSim(), N = st.N, s = sim.dx / 2;
    const rs = new Float64Array(N), ys = new Float64Array(N);
    const core = [], base = [];
    for (let i = 0; i < N; i++) {
      const x = p[4 * i] - 0.5, y = p[4 * i + 1] - sim.groundY, z = p[4 * i + 2] - 0.5;
      const r = Math.hypot(x, z); rs[i] = r; ys[i] = y;
      if (r < 0.25 * R0) core.push(y);
      if (r < R0) base.push(y);
    }
    const kCore = Math.PI * (0.25 * R0) ** 2 / (s * s), kBase = Math.PI * R0 * R0 / (s * s);
    const top = topMedian(core, kCore, true) + s / 2;
    const bottom = topMedian(base, kBase, false) - s / 2;
    const sorted = Float64Array.from(rs).sort();
    const R995 = sorted[Math.floor(0.995 * N)], R99 = sorted[Math.floor(0.99 * N)], Rmax = sorted[N - 1];
    const prof = surfaceProfile(rs, ys, s, 0, Rmax + s).map(([r, h, c]) => [+r.toFixed(5), +(h - bottom).toFixed(5), c]);
    let ymin = Infinity; for (let i = 0; i < N; i++) ymin = Math.min(ymin, p[4 * i + 1]);
    return { R995, R99, Rmax, H: top - bottom, top, bottom, prof, yminSim: ymin, clampY: 3 * sim.dx };
  }

  // Domain check: closest approach to the position clamp on the side walls and the top
  function wallCheck(p) {
    const sim = getSim(), N = st.N, dx = sim.dx;
    const lo = 3 * dx, hiX = (sim.nx - 3.01) * dx, hiY = (sim.ny - 3.01) * dx, hiZ = (sim.nz - 3.01) * dx;
    let dmin = Infinity, ymin = Infinity, bad = 0;
    for (let i = 0; i < N; i++) {
      const x = p[4 * i], y = p[4 * i + 1], z = p[4 * i + 2];
      if (!isFinite(x) || !isFinite(y) || !isFinite(z)) { bad++; continue; }
      const d = Math.min(x - lo, hiX - x, z - lo, hiZ - z, hiY - y);
      dmin = Math.min(dmin, d); ymin = Math.min(ymin, y);
    }
    return { minWallGapDx: dmin / dx, minYAboveClampDx: (ymin - lo) / dx, nonFinite: bad };
  }

  async function setup(scene, n, opts = {}) {
    st.paused = true;
    st.n = n; st.scene = scene;
    st.phiDeg = opts.phi ?? 33; st.cohKPa = opts.coh ?? 1.0; st.E = opts.E ?? 3.5e5;
    st.rheo = opts.rheo ?? 'dp'; st.muI = { dmu: 0.2616, I0: 0.279, d: 3.0e-4, rhoS: 2650, ...(opts.muI || {}) };
    await rebuild(true);
    st.paused = true;
    await new Promise((r) => setTimeout(r, 30));
  }

  // run until simTime >= t, then extend in 0.5 s steps (up to tMax) while KE > keFrac * scale
  async function runSettled(t, scale, keFrac, tMax) {
    await waitSim(t); await waitStats();
    while (energy().ke > keFrac * scale && st.simTime < tMax - 1e-6) { await waitSim(st.simTime + 0.5); await waitStats(); }
    return energy().ke / scale;
  }

  const common = () => {
    const sim = getSim(), mat = api.material();
    const L = S.statsLog || [];
    const N = st.N;
    return {
      n: st.n, dx: sim.dx, N, mp: st.mp, phi: st.phiDeg, E: st.E, coh: st.cohKPa, dt: st.lastDt, substeps: st.lastSub,
      cp: mat.cp, maxCFL: st.maxCFL, simTime: st.simTime,
      maxMassErr: L.length ? Math.max(...L.map((x) => Math.abs(x.gm / N - 1))) : null,
      countChanged: L.filter((x) => x.N !== N).length, nanSamples: L.filter((x) => x.nan || x.rep).length,
      outsideSamples: L.filter((x) => x.out).length, samples: L.length, errors: S.errors.slice(),
    };
  };

  // Test 2 / 4: one column run
  async function column({ a, R0, n = 128, wet = false, coh = 1.0, t = 2.0, tag = '', phi = 33, rheo = 'dp', muI }) {
    const H0 = a * R0;
    makeColumnScene(R0, H0, wet);
    await setup('labcol', n, { coh, phi, rheo, muI });
    const p0 = await readPos();
    const m0 = measureColumn(p0, R0);
    const pe0 = peOf(p0);
    const keRel = await runSettled(t, pe0, 1e-3, t + 2);
    const p = await readPos();
    const m = measureColumn(p, R0);
    const res = {
      test: 'column', a, R0, H0, wet, tag, rheo: st.rheo, muIParams: st.rheo === 'mui' ? st.muI : null, ...common(), keRel,
      t0: { R_R0: m0.R995 / R0, H_H0: m0.H / H0 }, pe0,
      dR_R0: (m.R995 - R0) / R0, H_R0: m.H / R0, H_H0: m.H / H0, R_R0: m.R995 / R0,
      dR99_R0: (m.R99 - R0) / R0, dRmax_R0: (m.Rmax - R0) / R0, prof: m.prof, wall: wallCheck(p),
    };
    const name = `col_a${String(a).replace('.', 'p')}_n${n}${wet ? '_wet' + String(coh).replace('.', 'p') : ''}${tag}`;
    res.saved = await post(name, res);
    S.results[name] = res;
    return res;
  }

  // Test 1: angle of repose on the pedestal
  async function repose({ n = 128, t = 4.0, tag = '', scene = 'repose', tMax, rheo = 'dp', muI } = {}) {
    await setup(scene, n, { rheo, muI });
    const sim = getSim();
    const pe0 = peOf(await readPos());
    const keRel = await runSettled(t, pe0, 1e-3, tMax ?? t + 3);
    const p = await readPos();
    const pl = SCENES[scene].plate, s = sim.dx / 2;
    const rsP = [], ysP = [], rsF = [], ysF = [];
    let onPlate = 0;
    for (let i = 0; i < st.N; i++) {
      const x = p[4 * i] - 0.5, y = p[4 * i + 1] - sim.groundY, z = p[4 * i + 2] - 0.5;
      const r = Math.hypot(x, z);
      if (y > pl.top + 0.3 * sim.dx && y < pl.top + 1.2 * pl.r && r < pl.r + sim.dx) { rsP.push(r); ysP.push(y); if (r < pl.r) onPlate++; }
      else if (y < pl.top - sim.dx && r > pl.r + sim.dx) { rsF.push(r); ysF.push(y); }
    }
    const prof = surfaceProfile(rsP, ysP, s, 0, pl.r);
    const sel = prof.filter(([r]) => r >= 0.2 * pl.r && r <= 0.85 * pl.r);
    const fit = linfit(sel.map((q) => q[0]), sel.map((q) => q[1]));
    const theta = Math.atan(-fit.slope) * 180 / Math.PI;
    // floor pile around the pedestal (diagnostic): fit over the middle 60 % of its radial extent
    const rOut = rsF.length ? pct(rsF, 0.99) : pl.r;
    const profF = surfaceProfile(rsF, ysF, s, pl.r + sim.dx, rOut);
    const r0f = pl.r + sim.dx, selF = profF.filter(([r]) => r > r0f + 0.2 * (rOut - r0f) && r < r0f + 0.8 * (rOut - r0f));
    const fitF = linfit(selF.map((q) => q[0]), selF.map((q) => q[1]));
    const plateMass = onPlate * st.mp;
    const res = {
      test: 'repose', tag, ...common(), keRel, plate: pl, theta, fit, prof, thetaFloor: Math.atan(-fitF.slope) * 180 / Math.PI, profF,
      apexH: prof.length ? prof[0][1] - pl.top : NaN, edgeH: (() => { const e = prof.filter(([r]) => r >= 0.8 * pl.r && r <= 0.9 * pl.r); return e.length ? e.reduce((a, q) => a + q[1], 0) / e.length - pl.top : NaN; })(), plateMass, plateForceY: st.forces[0][1], plateWeight: plateMass * G,
      wall: wallCheck(p),
    };
    const name = `${scene}_n${n}${tag}`;
    res.saved = await post(name, res);
    S.results[name] = res;
    return res;
  }

  // Test 3: 60 s conservation / stability, column a = 3
  async function long({ a = 3, R0 = 0.08, n = 128, T = 60, every = 5, tag = "", rheo = 'dp', muI } = {}) {
    const H0 = a * R0;
    makeColumnScene(R0, H0, false);
    await setup('labcol', n, { rheo, muI });
    const ep0 = peOf(await readPos());
    const checks = [];
    let m2 = null;
    for (let t = every; t <= T + 1e-6; t += every) {
      if (t > 2 && !m2) { await waitSim(2.0); await waitStats(); m2 = measureColumn(await readPos(), R0); }
      await waitSim(t); await waitStats();
      const p = await readPos();
      checks.push({ t: st.simTime, ...wallCheck(p), ...energy() });
    }
    const mEnd = measureColumn(await readPos(), R0);
    const L = (S.statsLog || []).map((x) => ({ t: x.t, ke: x.ke, e: x.ke + st.N * st.mp * G * (x.y - getSim().groundY), gm: x.gm, N: x.N }));
    // energy rise between read-backs >= 0.1 s apart
    let maxRise = -Infinity, last = null;
    for (const x of L) { if (last && x.t - last.t >= 0.1 - 1e-9) { maxRise = Math.max(maxRise, x.e - last.e); last = x; } else if (!last) last = x; }
    const keLate = Math.max(...L.filter((x) => x.t >= 10).map((x) => x.ke));
    const thin = L.filter((_, i) => i % 6 === 0);
    const res = {
      test: 'long', a, R0, H0, ...common(), Ep0: ep0, maxRiseRel: maxRise / ep0, keLateRel: keLate / ep0,
      dR2: (m2.R995 - R0) / R0, H2: m2.H / R0, dREnd: (mEnd.R995 - R0) / R0, HEnd: mEnd.H / R0,
      creepR: (mEnd.R995 - m2.R995) / (m2.R995 - R0), creepH: (mEnd.H - m2.H) / m2.H,
      checks, series: thin,
    };
    res.saved = await post(`long_a${a}_n${n}${tag}`, res);
    S.results.long = res;
    return res;
  }

  // Diagnostic: run a scene (or a lab column) to time t and save particle positions (world metres)
  async function dump({ scene = 'repose', n = 128, t = 1.0, a, R0, wet = false, coh = 1.0, phi, name } = {}) {
    if (scene === 'labcol') makeColumnScene(R0, a * R0, wet);
    await setup(scene, n, { coh, phi });
    if (t > 0) { await waitSim(t); await waitStats(); }
    const p = await readPos(), sim = getSim();
    const out = new Array(3 * st.N);
    for (let i = 0; i < st.N; i++) {
      out[3 * i] = +(p[4 * i] - 0.5).toFixed(5); out[3 * i + 1] = +(p[4 * i + 1] - sim.groundY).toFixed(5); out[3 * i + 2] = +(p[4 * i + 2] - 0.5).toFixed(5);
    }
    const res = { test: 'dump', scene, ...common(), pos: out };
    const nm = (name || `dump_${scene}_n${n}_t${t}`).replace(/\./g, 'p');
    const ok = await post(nm, res);
    return { N: st.N, simTime: st.simTime, saved: ok, name: nm };
  }

  // Diagnostic: floor (or plate) Coulomb friction. A slab sliding at v0 must have its centre of mass
  // decelerate at <= mu g (exactly mu g for a rigid slab), so COM travel >= v0^2 / (2 mu g).
  async function slide({ n = 128, v0 = 1.0, hx = 0.05, h = 0.02, hz = 0.05, t = 1.0, elastic = false, onPlate = false, phi = 33 } = {}) {
    const PL = onPlate ? { r: 0.2, top: 0.10 } : null;
    makeSlabScene(hx, h, hz, [v0, 0, 0], onPlate ? PL.top + 0.6 * getSim().dx : 0, PL);
    if (onPlate) SCENES.slab.bbox[0] -= 0.1, SCENES.slab.bbox[3] -= 0.1;
    await setup('slab', n, { phi });
    const com = (p) => { let x = 0, y = 0; for (let i = 0; i < st.N; i++) { x += p[4 * i]; y += p[4 * i + 1]; } return [x / st.N, y / st.N]; };
    const p0 = await readPos(); const c0 = com(p0);
    const series = [];
    for (let k = 1; k * 0.05 <= t + 1e-9; k++) { await waitSim(k * 0.05); const c = com(await readPos()); series.push([+st.simTime.toFixed(3), +(c[0] - c0[0]).toFixed(5), +(c[1] - c0[1]).toFixed(5)]); }
    const mu = Math.tan(phi * Math.PI / 180);
    const res = { test: 'slide', n, v0, elastic, onPlate, mu, expectTravel: v0 * v0 / (2 * mu * G), travel: series[series.length - 1][1], series, ...common() };
    const nm = `slide_n${n}${onPlate ? '_plate' : ''}${elastic ? '_el' : ''}`;
    res.saved = await post(nm, res);
    return res;
  }

  S.proof = { column, repose, long, dump, slide, measureColumn, wallCheck, post, energy };
}
