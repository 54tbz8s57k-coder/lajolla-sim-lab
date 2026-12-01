// Walk audio v2 (5 Nov): the soundscape layer, the sources that have a driver in the walk's state but are not surf,
// wind, robot or the v1 recorded layers. Called from engine.js update() once per audio step with the engine's helpers
// (H). Reads only window.__walk (through snap.w): time, date, weather (wx.audio, wx.cur, wx.ground), the cliff runoff
// state (runoff.seep / wetFloor / dry), the far break line the engine built (G.far) and the swell.
// Each source: when (hour, weekday, month, weather) and where (map frame: x east, z south, metres) from
// datasets/sound_inventory.json (its "when", "where" and level_dbA [min, max] at at_m); the rates and positions it
// does not give are marked [estimate]. Levels below are dB SPL at 1 m unless named.
//   rain_light / rain_heavy   recorded rain textures round the listener, cross-faded by rain rate (synthesised
//                             per-surface beds stay in engine.js; together they sit inside the inventory's range)
//   rain_pier_drips           drips off the deck while it rains and for about 40 min after, under the deck only
//   rain_cliff_runoff         rill trickle at the bluff toe north of the pier from rain now and runoff.js's seeps
//   wind_santa_ana            recorded desert gust bed + aeolian tones (Strouhal f = 0.2 v / d) on rails and halyards
//   wind_flag_tower           flag and halyard at the main lifeguard station (Kellogg Park), by wind, flag up by day
//   people_lifeguard_truck    patrol passes along the upper beach, day, more in summer (synth engine + tyre on sand)
//   people_pa_whistle         whistle blasts from a tower, rare, staffed hours, more with crowds (PA voice: none)
//   people_surfers            paddle strokes, board slaps and calls in the line-up when the swell is up, by day
//   people_kayaks             tour groups from the foot of Avenida de la Playa toward the Cove, summer mornings
//   people_volleyball         a game near Kellogg Park, day, weekends and summer (court position unverified)
//   town_research_boats       a Scripps boat idling at the pier end and the hoist, workdays
//   town_outboards            passes 300 m - 1.5 km offshore, day, more in summer and at weekends; heard under water too
//   obj_pier_ladder           steel ladder at the pier end: clanks and creaks when crests lift it
//   obj_pier_gate             the shore-end gate: workday openings, rattles in gusts
// Footsteps: none (the avatar hovers). Sea lions: not added (20-45 dB at the Shores under 55+ dB of surf).

const TOWERS = [[5417.1, 4314.3, 13.2], [5486.7, 4136.0, 5.7], [5426.8, 4250.3, 6.9], [5363.8, 4377.1, 5.3], [5309.1, 4483.4, 6.5]];   // birds.js / city features (roof heights)
const MAIN = TOWERS[0];                 // the main station at Kellogg Park, its flagpole [presence unverified in the inventory]
const VOLLEY = [5428, 4262];           // courts on the sand next to Kellogg Park [estimate; inventory: presence unverified]
const LAUNCH = [5388, 4402];           // the kayak launch at the foot of Avenida de la Playa [estimate from the street map]
const COVE = [4150, 5120];             // La Jolla Cove caves, the tours' goal (about 2.4 km SW of the pier) [estimate]

export function makeScape(G, H) {
  const ctx = G.ctx, sr = ctx.sampleRate;
  const { clamp, smooth, db2p, REF, rnd, pick } = H;
  const S = { t0: null, ev: {}, kay: null, surfers: [], truck: null, boat: null, drips: null, lastRain: -1e9, toe: null };
  // ---------------------------------------------------------------- synthesised event buffers (seeded, built once)
  let s = 0x51ab3e7; const nz = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 2147483648 - 1; };
  const buf = (dur, fill) => { const n = Math.round(dur * sr), b = ctx.createBuffer(1, n, sr), d = b.getChannelData(0); fill(d, n); let q = 0; for (let i = 0; i < n; i++) q += d[i] * d[i]; return { buf: b, rms: 10 * Math.log10(q / n + 1e-12) }; };
  const onepole = (f) => 1 - Math.exp(-2 * Math.PI * f / sr);
  // a Minnaert bubble ring (f = 3.26 / r), damping beta = 0.043 f + 0.0014 f^1.5 (van den Doel 2005), pitch rising as it
  // nears the surface (xi ~ 0.1 per decay time, van den Doel); added into d from sample i0
  const ring = (d, i0, a, r, rise = 0.1) => { const f0 = 3.26 / r, b = 0.043 * f0 + 0.0014 * Math.pow(f0, 1.5); let ph = 0;
    for (let k = 0; i0 + k < d.length; k++) { const t = k / sr, e = Math.exp(-b * t); if (e < 1e-3) break; ph += 2 * Math.PI * f0 * (1 + rise * b * t) / sr; d[i0 + k] += a * e * Math.sin(ph); } };
  const R = (lo, hi) => lo + (hi - lo) * (nz() * 0.5 + 0.5);
  // paddle stroke (surfer, arm into the water): a splash 300 Hz - 4 kHz, 80 ms, and a few bubbles (inventory spectrum)
  const PADDLE = buf(0.4, (d, n) => { let l1 = 0, l2 = 0; const a1 = onepole(4000), a2 = onepole(300);
    for (let i = 0; i < n; i++) { const t = i / sr, x = nz(); l1 += a1 * (x - l1); l2 += a2 * (l1 - l2); d[i] = (l1 - l2) * Math.min(1, t / 0.008) * Math.exp(-t / 0.07); }
    for (let k = 0; k < 6; k++) ring(d, Math.round(R(0.01, 0.2) * sr), R(0.05, 0.15), R(1.2e-3, 4e-3)); });
  // kayak blade: entry plop, then drips off the raised blade (1-5 kHz bubbles) over half a second
  const KAYAK = buf(0.9, (d, n) => { let l1 = 0, l2 = 0; const a1 = onepole(2500), a2 = onepole(250);
    for (let i = 0; i < n * 0.25; i++) { const t = i / sr, x = nz(); l1 += a1 * (x - l1); l2 += a2 * (l1 - l2); d[i] = (l1 - l2) * Math.min(1, t / 0.01) * Math.exp(-t / 0.05); }
    ring(d, Math.round(0.01 * sr), 0.25, 3e-3, 0.05);
    for (let k = 0; k < 9; k++) { const i0 = Math.round(R(0.25, 0.85) * sr); d[i0] += 0.3; ring(d, i0, R(0.04, 0.12), R(0.65e-3, 3e-3)); } });
  // board slap (duck dive, pop-up, a board on the water): two low plate modes [estimate]
  const SLAP = buf(0.3, (d, n) => { for (let i = 0; i < n; i++) { const t = i / sr; d[i] = Math.exp(-t / 0.05) * (Math.sin(2 * Math.PI * 170 * t) + 0.6 * Math.sin(2 * Math.PI * 410 * t)) + nz() * 0.5 * Math.exp(-t / 0.006); } });
  // steel ladder tube struck: free-free beam modes 1 : 2.76 : 5.40 : 8.93 from 520 Hz (500 Hz - 5 kHz, inventory) [estimate]
  const CLANK = buf(1.4, (d, n) => { const m = [[1, 1, 0.9], [2.76, 0.7, 0.55], [5.4, 0.45, 0.35], [8.93, 0.3, 0.22]];
    for (let i = 0; i < n; i++) { const t = i / sr; let y = nz() * Math.exp(-t / 0.002) * 0.6; for (const [r, a, tau] of m) y += a * Math.sin(2 * Math.PI * 520 * r * t) * Math.exp(-t / tau); d[i] = y; } });
  // creak: stick-slip at a bolted joint, a pulse train 20-60 Hz exciting a 650 Hz resonance, gliding [estimate]
  const CREAK = buf(1.1, (d, n) => { let ph = 0, y1 = 0, y2 = 0; const f = 650, Q = 12, w = 2 * Math.PI * f / sr, al = Math.sin(w) / (2 * Q), c = Math.cos(w);
    for (let i = 0; i < n; i++) { const t = i / sr, env = Math.sin(Math.PI * t / 1.1) ** 2, rate = 22 + 35 * t; ph += rate / sr; let x = 0; if (ph >= 1) { ph -= 1; x = (0.6 + 0.4 * nz()) * env; }
      const y = (al * x - al * 0 + 2 * c * y1 - (1 - al) * y2) / (1 + al); y2 = y1; y1 = y; d[i] = y * 8; } });
  // halyard on an aluminium pole: one hit, modes 1.1 / 2.9 / 5.3 kHz (inventory: 1-4 kHz metallic ring) [estimate]
  const HALYARD = buf(0.7, (d, n) => { for (let i = 0; i < n; i++) { const t = i / sr; d[i] = Math.sin(2 * Math.PI * 1100 * t) * Math.exp(-t / 0.18) + 0.6 * Math.sin(2 * Math.PI * 2900 * t) * Math.exp(-t / 0.09) + 0.35 * Math.sin(2 * Math.PI * 5300 * t) * Math.exp(-t / 0.05) + nz() * Math.exp(-t / 0.002); } });
  // drips off the deck onto the sea, 6 per second for 20 s (played as grains; gain sets the rate's level): a click and a large-drop
  // bubble ring 500 Hz - 3 kHz (inventory), radii 1-5 mm
  const DRIPS = buf(20, (d, n) => { for (let t = -Math.log(nz() * 0.5 + 0.5 + 1e-9) / 6; t < 19.9; t += -Math.log(nz() * 0.5 + 0.5 + 1e-9) / 6) { const i0 = Math.round(t * sr), a = R(0.3, 1); d[i0] += a * 0.5; ring(d, i0 + 20, a * 0.4, R(1.1e-3, 5e-3), 0.15); } });
  // rill trickle (20 s, played as grains): a stream of small bubbles (van den Doel's water streams), 120 per second, radii 0.5-3 mm (1-6 kHz)
  const TRICKLE = buf(20, (d, n) => { for (let t = 0; t < 19.95; t += -Math.log(nz() * 0.5 + 0.5 + 1e-9) / 120) ring(d, Math.round(t * sr), R(0.02, 0.12), R(0.55e-3, 3e-3), 0.12); });
  for (const b of [PADDLE, KAYAK, SLAP, CLANK, CREAK, HALYARD, DRIPS, TRICKLE]) b.grains = [[0, b.buf.duration]];
  // ---------------------------------------------------------------- a bed: long grains of a clip at random offsets with
  // cross-fades (as engine.js's v1 beds), so nothing repeats on a fixed period; its level follows on() through kf
  let nb = 0;
  const loopBed = (b, group, gl = [6, 12], xf = 1.5) => {
    const B = { b, group, key: 'sc' + nb++, next: -1, k: 0, pos: null };
    B.set = (pos, L1, on, snap, t) => {
      B.pos = pos; G.bedPos[B.key] = pos;
      B.k = on > 0 ? Math.sqrt(db2p(L1 - REF)) * on * H.refr(pos) : 0;   // (the mute group is applied in kf, so a stem render schedules the same grains)
      if (B.k > 0 && t >= B.next - 0.05) {
        const dur = Math.min(gl[0] + (gl[1] - gl[0]) * rnd(), b.buf.duration * 0.6), off = rnd() * Math.max(0.1, b.buf.duration - dur - 0.2);
        H.voice(G, b, { t, off, dur, fade: Math.min(xf, dur / 3), rate: 0.98 + 0.04 * rnd(), amp: 1 / Math.sqrt(db2p(b.rms)), pos, vel: [0, 0, 0], t0: t, kind: 'bed', bed: B.key, kf: () => B.k * H.gm(group) });
        B.next = t + dur - Math.min(xf, dur / 3);
      }
      if (B.k === 0) B.next = -1;
    };
    return B;
  };
  const ev = (k, rate, t) => {   // Poisson scheduler (rate per second); true when one is due
    if (S.ev[k] === undefined) S.ev[k] = t + -Math.log(rnd() + 1e-9) / Math.max(rate, 1e-7);
    if (t >= S.ev[k]) { S.ev[k] = t + -Math.log(rnd() + 1e-9) / Math.max(rate, 1e-7); return rate > 1e-6; } return false;
  };
  const one = (b, pos, L1, t, o = {}) => H.voice(G, b, { t, off: o.off ?? 0, dur: o.dur ?? b.buf.duration - 0.01, fade: o.fade ?? 0.004, rate: o.rate ?? 1, amp: H.clipAmp(b, L1) * H.gm(o.group || 'people'), pos, vel: o.vel || [0, 0, 0], t0: t, kind: o.kind || 'sc' });
  // the noise for the aeolian tones (Strouhal shedding): three narrow band-passes whose centre follows the wind
  // (round 2) from worklet.js's unlooped 'walk-noise' node, one output each (v2 looped a shared 4 s buffer, so the tones'
  // warble repeated every 4 s): outputs 0-2 the aeolian tones, 3 the truck's tyre hiss
  const nzN = new AudioWorkletNode(ctx, 'walk-noise', { numberOfInputs: 0, numberOfOutputs: 4, outputChannelCount: [1, 1, 1, 1], processorOptions: { ch: ['w', 'w', 'w', 'w'], seed: 0x5ca9e } });
  const nzOut = (i) => { const g = ctx.createGain(); nzN.connect(g, i); return g; };
  let nzI = 0;
  const aeol = [0.012, 0.03, 0.06].map((dia) => {   // a halyard / stay wire, a rail tube, a lifeguard-tower post [diameters estimate]
    const src = nzOut(nzI++);
    const bp = ctx.createBiquadFilter(); bp.type = 'bandpass'; bp.Q.value = 35; const bp2 = ctx.createBiquadFilter(); bp2.type = 'bandpass'; bp2.Q.value = 35;
    const g = ctx.createGain(); g.gain.value = 0; src.connect(bp); bp.connect(bp2); bp2.connect(g); const c = G.chain(g, { refl: false });
    return { dia, bp, bp2, g, c, rms: -40 };   // (rms set per step from the centre frequency, below)
  });
  // the lifeguard truck: firing frequency (V8: rpm / 60 x 4) as a sawtooth pair through a low-pass, tyre-on-sand hiss
  const truck = (() => {
    const o1 = ctx.createOscillator(); o1.type = 'sawtooth'; const o2 = ctx.createOscillator(); o2.type = 'square';
    const lp = ctx.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 380; lp.Q.value = 0.9;
    const m1 = ctx.createGain(); m1.gain.value = 0.5; const m2 = ctx.createGain(); m2.gain.value = 0.18; o1.connect(m1); o2.connect(m2); m1.connect(lp); m2.connect(lp);
    const tn = nzOut(3); const tb = ctx.createBiquadFilter(); tb.type = 'bandpass'; tb.frequency.value = 1800; tb.Q.value = 0.6; const tg = ctx.createGain(); tg.gain.value = 0.25; tn.connect(tb); tb.connect(tg);
    const g = ctx.createGain(); g.gain.value = 0; lp.connect(g); tg.connect(g); const c = G.chain(g, { refl: true });
    o1.start(); o2.start();
    return { o1, o2, tg, g, c, rms: -8 };   // the mix's RMS at unit gain, dB: low-passed sawtooth 0.26 + square 0.17 + hiss 0.25 at 6 m/s [hand estimate]
  })();
  const rainL = G.clips.rain_light_bed, rainH = G.clips.rain_heavy_bed, gust = G.clips.wind_gusts_desert, flag = G.clips.flagpole_wind,
    volley = G.clips.volleyball_beach, diesel = G.clips.boat_diesel, winch = G.clips.pier_winch;
  const beds = {
    rainL1: rainL && loopBed(rainL, 'rain'), rainL2: rainL && loopBed(rainL, 'rain'), rainH1: rainH && loopBed(rainH, 'rain'), rainH2: rainH && loopBed(rainH, 'rain'),
    gust1: gust && loopBed(gust, 'wind'), gust2: gust && loopBed(gust, 'wind'), flag: flag && loopBed(flag, 'objects'), volley: volley && loopBed(volley, 'people'),
    diesel: diesel && loopBed(diesel, 'town'), winch: winch && loopBed(winch, 'town'), drips: loopBed(DRIPS, 'rain'), drips2: loopBed(DRIPS, 'rain'),
    trickle: [0, 1, 2].map(() => loopBed(TRICKLE, 'rain')),
  };
  S.lv = {}; G.scapeLv = S.lv;   // the level audit: expected dB SPL at the listener per source this step (A.last.scape)
  const audit = (k, L1, pos, Lp, on) => { if (on > 0.001) { const d = Math.max(Math.hypot(pos[0] - Lp[0], pos[1] - Lp[1], pos[2] - Lp[2]), 1); S.lv[k] = +(L1 + 20 * Math.log10(on) - 20 * Math.log10(d)).toFixed(1); } };

  // ---------------------------------------------------------------- per step
  return function update(snap, t) {
    const w = snap.w, st = snap.state, Lp = snap.cam.pos, hr = st.time, lev = snap.lev, under = snap.under;
    const doy = st.doy ?? 300, month = clamp(Math.floor((doy - 1) / 30.44), 0, 11), dow = ((st.day ?? 0) + 4) % 7, weekend = dow === 0 || dow === 6;
    const summer = 0.5 - 0.5 * Math.cos(2 * Math.PI * (doy - 20) / 365);   // 0 in late January, 1 in late July
    const X = w.wx?.audio || {}, Rr = X.rain || 0, v10 = G.windV?.v ?? 3, gn = X.gust ?? 0.3;
    const sun = H.sunTimes(st), day = smooth(sun.rise - 0.3, sun.rise + 0.3, hr) * (1 - smooth(sun.set - 0.2, sun.set + 0.5, hr));
    const staffed = smooth(8.8, 9.2, hr) * (1 - smooth(sun.set - 0.2, sun.set + 0.1, hr));   // lifeguards 9 am to dusk [estimate]
    // people leave the water and the sand in rain, and all of them with thunder about (lifeguards clear the beach for 30 min) [estimate]
    const fine = (G.thLast !== undefined && t - G.thLast < 1800) || Rr > 4 ? 0 : Rr > 0.3 ? 0.15 : 1;
    const gy = (x, z) => Math.max(lev, w.groundH(x, z));
    const P = (x, z, h) => [x, gy(x, z) + h, z];
    for (const k in S.lv) delete S.lv[k];
    const f = snap.force || {};
    // ---- rain textures (recorded): two sources 4 m either side of the listener, the light bed below 4 mm/h, heavy above 8
    { const on = Rr > 0.05 && !(X.drizzle > 0) ? 1 : 0, kH = smooth(2, 10, Rr), rel = clamp(Math.log10(Math.max(Rr, 0.01) / 0.3) / Math.log10(100 / 0.3), 0, 1);
      const Ld = 38 + 27 * rel - 3;   // the inventory's light 35-45 / heavy 50-70 dB(A) by rate, less 3 dB (the synthesised surfaces carry the other half)
      const hgt = clamp(1 - (Lp[1] - gy(Lp[0], Lp[2])) / 60, 0, 1), roof = H.underDeck(Lp) ? 0.25 : 1;   // under the deck: the deck shelters the near field
      const pa = [Lp[0] + 4, Lp[1] + 1.5, Lp[2] + 1], pb = [Lp[0] - 4, Lp[1] + 1.5, Lp[2] - 1];
      // clip RMS is the clip's own; the beds' level at 4 m equals Ld (each 3 dB less: two of them)
      const L1 = Ld - 3 + 20 * Math.log10(4);
      if (beds.rainL1) { beds.rainL1.set(pa, L1, on * (1 - kH) * hgt * roof, snap, t); beds.rainL2.set(pb, L1, on * (1 - kH) * hgt * roof, snap, t); }
      if (beds.rainH1) { beds.rainH1.set(pa, L1, on * kH * hgt * roof, snap, t); beds.rainH2.set(pb, L1, on * kH * hgt * roof, snap, t); }
      if (on) S.lv.rain_rec = +(Ld + 20 * Math.log10(Math.max(hgt * roof, 1e-3))).toFixed(1);
      G.rainRec = on && (rainL || rainH) ? 1 : 0;   // (engine.js takes 3 dB off its synthesised beds when these play)
    }
    // ---- pier drips: under the deck while it rains and about 40 min after (deck drains, e-fold 25 min) [estimate];
    // two drip lines at the deck's edges nearest the listener; rate from 1 to 6 per second per line with the rain
    { if (Rr > 0.05) S.lastRain = X.wt ?? t;
      const after = Math.max(0, (X.wt ?? t) - S.lastRain), wetK = Rr > 0.05 ? clamp(0.4 + Rr / 8, 0, 1) : 0.6 * Math.exp(-after / 1500) * (S.lastRain > -1e8 ? 1 : 0);
      const dk = H.deckAt(Lp);
      if (dk) { const p1 = w.pier.world(dk.a + 2, w.pier.deckSpan(dk.a)[0] + 0.2), p2 = w.pier.world(dk.a - 3, w.pier.deckSpan(dk.a)[1] - 0.2);
        const y = lev + 0.05, L1 = 45 + 20 * Math.log10(3) + 10 * Math.log10(Math.max(wetK, 1e-3) * 6 / 6);   // 30-50 dB at 3 m (inventory): 45 at 3 m at 6 drips/s
        beds.drips.set([p1[0], y, p1[1]], L1, wetK > 0.01 ? 1 : 0, snap, t); beds.drips2.set([p2[0], y, p2[1]], L1, wetK > 0.01 ? 1 : 0, snap, t);
        if (wetK > 0.01) audit('rain_pier_drips', L1, [p1[0], y, p1[1]], Lp, 1);
      } else { beds.drips.set(Lp, 0, 0, snap, t); beds.drips2.set(Lp, 0, 0, snap, t); }
    }
    // ---- cliff runoff: the bluff toe north of the pier (runoff.js's box), the three toe points nearest the listener;
    // flow from the rain now plus the seeps runoff.js keeps for days (mm/h); 35-60 dB at 5 m (inventory) by flow
    { if (!S.toe) S.toe = H.bluffToe(w, lev);
      const ro = w.runoff || {}, flow = (Rr > 0.05 ? Rr : 0) + 3 * (ro.seep || 0) + 2 * (ro.wetFloor || 0);
      const near = S.toe.map((p) => ({ p, d: Math.hypot(p[0] - Lp[0], p[2] - Lp[2]) })).sort((a, b) => a.d - b.d).slice(0, 3);
      const L5 = 35 + 25 * clamp(Math.log10(Math.max(flow, 1e-3) / 0.5) / Math.log10(60), 0, 1), on = flow > 0.2 ? 1 : 0;
      for (let i = 0; i < 3; i++) { const q = near[i]; if (!q) { beds.trickle[i].set(Lp, 0, 0, snap, t); continue; } beds.trickle[i].set(q.p, L5 + 20 * Math.log10(5), on, snap, t); if (on) audit('rain_cliff_runoff_' + i, L5 + 14, q.p, Lp, 1); }
    }
    // ---- Santa Ana: the recorded gust bed (two sources upwind, 30 m, at 2 m height) by speed (50-75 dB, inventory);
    // aeolian tones on the nearest structure (the pier within 120 m, else a lifeguard tower within 200 m) above 6 m/s
    { const sa = X.santaAna ? 1 : 0, vg = X.wind ?? v10;
      const Lsa = 50 + 25 * clamp((vg - 6) / 14, 0, 1);
      const up = G.windV ? [-G.windV.x / Math.max(G.windV.v, 0.1), -G.windV.z / Math.max(G.windV.v, 0.1)] : [1, 0];
      const pa = [Lp[0] + up[0] * 30 - up[1] * 12, Lp[1] + 2, Lp[2] + up[1] * 30 + up[0] * 12], pb = [Lp[0] + up[0] * 30 + up[1] * 12, Lp[1] + 2, Lp[2] + up[1] * 30 - up[0] * 12];
      if (beds.gust1) { const L1 = Lsa - 3 + 20 * Math.log10(30); beds.gust1.set(pa, L1, sa * (1 - under), snap, t); beds.gust2.set(pb, L1, sa * (1 - under), snap, t); if (sa) S.lv.wind_santa_ana = +Lsa.toFixed(1); }
      // the nearest structure for the tones
      const [pa_, pc_] = w.pier.local(Lp[0], Lp[2]), aa = clamp(pa_, 0, w.pier.len);
      let sp = null; { const q = w.pier.world(aa, clamp(pc_, w.pier.narrow[0], w.pier.narrow[1])); const d = Math.hypot(q[0] - Lp[0], q[1] - Lp[2]); if (d < 120) sp = [q[0], w.pier.deckTop(aa) + 1, q[1]]; }
      if (!sp) { let best = 1e9; for (const tw of TOWERS) { const d = Math.hypot(tw[0] - Lp[0], tw[1] - Lp[2]); if (d < 200 && d < best) { best = d; sp = [tw[0], tw[2] - 1, tw[1]]; } } }
      for (const a of aeol) {
        const vv = vg * (0.75 + 0.5 * gn), fr = clamp(0.2 * vv / a.dia, 40, 9000), on = sp ? smooth(6, 10, vg) * (0.3 + 0.7 * gn) : 0;
        a.bp.frequency.setTargetAtTime(fr, t, 0.4); a.bp2.frequency.setTargetAtTime(fr, t, 0.4);
        a.rms = 10 * Math.log10(0.0224 * fr / (sr / 2));   // unit-variance noise through two RBJ band-passes (Q 35): power ~ 0.785 (f / Q) / (fs / 2) x 1 [two-stage ENBW estimate]
        // 45-55 dB at 5 m in a strong wind [estimate: aeolian tones are faint unless a wire sings]
        const L1 = 42 + 14 * smooth(6, 16, vg) + 20 * Math.log10(5);
        if (sp) { const d = Math.max(Math.hypot(sp[0] - Lp[0], sp[1] - Lp[1], sp[2] - Lp[2]), 1), o = H.occ(sp); a.g.gain.setTargetAtTime(on > 0 ? Math.sqrt(db2p(L1 - REF)) / Math.sqrt(db2p(a.rms)) * on * H.gm('wind') : 0, t, 0.25); a.c.set(sp, o.g * (1 - under) / d, Math.min(o.lp, H.airCut(d) * 1.55), t); if (on > 0.01) audit('aeolian_' + a.dia, L1, sp, Lp, on); }
        else a.g.gain.setTargetAtTime(0, t, 0.3);
      }
    }
    // ---- flag and halyard at the main station: flag up while staffed; flap level 40-65 dB at 5 m by wind (inventory);
    // halyard hits by gusts whenever the wind is over 4 m/s (day or night)
    { const fp = [MAIN[0] + 3, MAIN[2] + 4, MAIN[1] - 3], vf = X.wind ?? v10;
      const Lf = 40 + 25 * clamp((vf - 2) / 12, 0, 1), on = staffed * smooth(1.5, 3, vf) * fine;
      if (beds.flag) { beds.flag.set(fp, Lf + 20 * Math.log10(5), on, snap, t); audit('wind_flag_tower', Lf + 14, fp, Lp, on); }
      if (Math.hypot(fp[0] - Lp[0], fp[2] - Lp[2]) < 250 && ev('halyard', smooth(4, 9, vf) * (0.05 + 0.4 * gn), t)) one(HALYARD, [fp[0], fp[1] + 2 * rnd(), fp[2]], 50 + 12 * rnd() + 20 * Math.log10(5), t, { group: 'objects', rate: 0.95 + 0.1 * rnd() });
    }
    // ---- lifeguard truck: a patrol along the upper beach from the main station to the pier and back, 15-25 km/h;
    // 1 pass an hour in winter to 3 in summer, staffed hours [estimate; inventory: day patrols, more in summer]; 64 dB at 10 m
    { if (!S.truck && (ev('truck', staffed * fine * (1 + 2 * summer) / 3600, t) || f.truck)) {
        f.truck = false; const path = (S.ub ??= H.upperBeach(w, lev)), dirN = rnd() < 0.5;   // (the path once: 25k ground samples)
        // start where the pass reaches the listener in about 20 s
        const pts = dirN ? path : path.slice().reverse(); let k0 = 0, best = 1e9; pts.forEach((p, i) => { const d = Math.hypot(p[0] - Lp[0], p[1] - Lp[2]); if (d < best) { best = d; k0 = i; } });
        S.truck = { pts, s: Math.max(0, H.cum(pts, k0) - 110), v: 5 + 2 * rnd(), t0: t };
      }
      if (S.truck) {
        const T = S.truck, dt = 1 / 30; T.s += T.v * dt; const q = H.along(T.pts, T.s);
        if (!q) { S.truck = null; truck.g.gain.setTargetAtTime(0, t, 0.2); }
        else { const pos = P(q[0], q[1], 0.8), d = Math.max(Math.hypot(pos[0] - Lp[0], pos[1] - Lp[1], pos[2] - Lp[2]), 1), o = H.occ(pos), rpm = 1300 + 300 * Math.sin(t * 0.7) + 120 * T.v;
          truck.o1.frequency.setTargetAtTime(rpm / 60 * 4, t, 0.2); truck.o2.frequency.setTargetAtTime(rpm / 60 * 2, t, 0.2); truck.tg.gain.setTargetAtTime(0.12 * T.v, t, 0.2);
          const L1 = 64 + 20, a = Math.sqrt(db2p(L1 - REF)) / Math.sqrt(db2p(truck.rms)) * H.gm('people');
          truck.g.gain.setTargetAtTime(a, t, 0.1); truck.c.set(pos, o.g * H.refr(pos) * (1 - 0.97 * under) / d, Math.min(o.lp, H.airCut(d) * 1.55), t, H.reflection(Lp, pos, gy(Lp[0], Lp[2]), lev)); audit('people_lifeguard_truck', L1, pos, Lp, 1); }
      }
    }
    // ---- whistle: rare blasts from a tower while staffed (0.5 an hour, plus 3 an hour at a full crowd) [estimate];
    // 70-95 dB at 20 m (inventory): 85 dB at 20 m
    { const crowd = H.crowd(st, month, weekend), wh = G.clips.whistle;
      if (wh && (ev('whistle', staffed * fine * (0.5 + 3 * crowd) / 3600, t) || f.whistle)) { f.whistle = false;
        let tw = TOWERS[0], best = 1e9; for (const q of TOWERS) { const d = Math.hypot(q[0] - Lp[0], q[1] - Lp[2]) * (0.6 + rnd()); if (d < best) { best = d; tw = q; } }
        const pos = [tw[0], tw[2] - 1.5, tw[1]], n = 1 + (rnd() < 0.4 ? 1 : 0);
        for (let i = 0; i < n; i++) one(wh, pos, 85 + 20 * Math.log10(20) - 4 * rnd(), t + i * 0.9, { dur: Math.min(wh.buf.duration - 0.05, 1.1 + rnd() * 1.4), fade: 0.01, group: 'people' });
        audit('people_pa_whistle', 111, pos, Lp, 1);
      }
    }
    // ---- surfers: when the swell is up (from H 0.5 m, full at 1.3 m), most at dawn patrol and evening, by day; up to 30 along the
    // 1 km of break round the listener (a popular break; count [estimate]), kept
    // 60 m off the pier, sitting 15-30 m outside the far break points; a surfer paddles in bouts and calls now and then.
    // Paddle 60 dB at 1 m, board slap 66, calls 72 (35-60 dB at 20 m, inventory)
    { const Hs = snap.H, act = day * fine * clamp((Hs - 0.5) / 0.8, 0, 1) * clamp(0.35 + Math.exp(-((hr - (sun.rise + 1)) ** 2) / 3) + 0.8 * Math.exp(-((hr - (sun.set - 1.5)) ** 2) / 3), 0, 1);
      const want = Math.round(act * 30), pts = (G.far || []).filter((p) => Math.abs(p.c) > 60);
      while (S.surfers.length < want && pts.length) { const p = pick(pts), n = [p.x - p.sh?.x || 0, p.z - p.sh?.z || 0], nl = Math.hypot(...n) || 1, o = 15 + 15 * rnd();
        S.surfers.push({ x: p.x + n[0] / nl * o + 6 * (rnd() - 0.5), z: p.z + n[1] / nl * o + 6 * (rnd() - 0.5), next: t + rnd() * 10, bout: 0, side: 0 }); }
      while (S.surfers.length > want) S.surfers.pop();
      const vo = G.clips.voices_beach;
      for (const q of S.surfers) {
        const d = Math.hypot(q.x - Lp[0], q.z - Lp[2]); if (d > 250) continue;
        if (t >= q.next) {
          if (q.bout > 0) { q.bout--; q.side ^= 1; const pos = [q.x + (q.side ? 0.4 : -0.4), lev + 0.05, q.z]; one(PADDLE, pos, 60 + 3 * rnd(), t, { rate: 0.9 + 0.2 * rnd() }); q.next = t + 0.55 + 0.15 * rnd(); }
          else { q.bout = rnd() < 0.5 ? 6 + Math.floor(rnd() * 20) : 0; q.next = t + (q.bout ? 0.2 : 4 + 12 * rnd());
            if (rnd() < 0.12) one(SLAP, [q.x, lev + 0.1, q.z], 66, t, { rate: 0.9 + 0.2 * rnd() });
            if (vo && rnd() < 0.1) one(vo, [q.x, lev + 1, q.z], 72 + 20 * Math.log10(1) - 0, t, { off: rnd() * (vo.buf.duration - 2), dur: 0.6 + 0.6 * rnd(), fade: 0.05, rate: 1.0 + 0.06 * rnd() }); }
        }
      }
      if (S.surfers.length) S.lv.people_surfers = S.surfers.length;
    }
    // ---- kayaks: tours leave the launch from 8 to 11 in summer (Jun-Sep; a few in May and Oct), more at weekends;
    // a group of 4-10 at 1.3 m/s, out through the break and south-west toward the Cove 150-300 m off the sand;
    // each paddler a blade stroke every 0.65 s, 62 dB at 1 m, the guide's voice 68 dB [40-60 dB at 20 m for the group, inventory]
    { const seas = smooth(4.3, 5.3, month + 0.5) * (1 - smooth(9.2, 10.2, month + 0.5)), morn = smooth(7.8, 8.3, hr) * (1 - smooth(11, 12.5, hr));
      if (!S.kay && (ev('kayak', seas * morn * fine * (weekend ? 2 : 1) / 1800, t) || f.kayaks)) {
        const n = 4 + Math.floor(rnd() * 7), route = [LAUNCH, [5250, 4440], [4900, 4650], COVE];
        S.kay = { route, s: f.kayakS ?? 0, n, k: Array.from({ length: n }, (_, i) => ({ off: i * 7 + 3 * rnd(), lat: (rnd() - 0.5) * 8, next: t + rnd() })), nextV: t + 3 }; f.kayaks = false;
      }
      if (S.kay) { const K = S.kay; K.s += 1.3 / 30; let any = false;
        for (const q of K.k) { const c = H.along(K.route, K.s - q.off); if (!c) continue; any = true; const pos = [c[0] + q.lat * 0.3, lev + 0.1, c[1] + q.lat];
          if (Math.hypot(pos[0] - Lp[0], pos[2] - Lp[2]) < 300 && t >= q.next) { one(KAYAK, pos, 62 + 3 * rnd(), t, { rate: 0.92 + 0.16 * rnd() }); q.next = t + 0.6 + 0.12 * rnd(); }
          q.pos = pos; }
        const vo = G.clips.voices_beach, lead = K.k[0].pos;
        if (vo && lead && t >= K.nextV) { one(vo, [lead[0], lead[1] + 0.9, lead[2]], 68, t, { off: rnd() * (vo.buf.duration - 4), dur: 1.5 + 2.5 * rnd(), fade: 0.2 }); K.nextV = t + 4 + 8 * rnd(); }
        if (lead) audit('people_kayaks', 62 + 10 * Math.log10(K.n), lead, Lp, 1);
        if (!any) S.kay = null;
      }
    }
    // ---- volleyball near Kellogg Park: 10:00 to dusk, at weekends nearly always in summer, a third of the time on weekdays
    // and less in winter [estimate]; one game, 60 dB at 15 m (50-70, inventory)
    { const p = (weekend ? 0.9 : 0.35) * (0.3 + 0.7 * summer), playing = (S.vb ??= rnd()) < p ? 1 : 0;
      if (Math.floor(t / 1800) !== S.vbK) { S.vbK = Math.floor(t / 1800); S.vb = rnd(); }
      const on = (f.volley ? 1 : playing) * smooth(9.8, 10.2, hr) * (1 - smooth(sun.set - 0.5, sun.set, hr)) * fine;
      if (beds.volley) { const pos = P(VOLLEY[0], VOLLEY[1], 1.5); beds.volley.set(pos, 60 + 20 * Math.log10(15), on, snap, t); audit('people_volleyball', 60 + 23.5, pos, Lp, on); }
    }
    // ---- a research boat at the pier end on workdays, 8 to 16: about 1.5 visits a day of 5-15 min [estimate];
    // diesel 58 dB at 50 m (40-70, inventory), the hoist's motor 52 dB at 50 m in 20-40 s runs during a visit
    { const work = !weekend && hr > 8 && hr < 16;
      if (!S.boat && (ev('boat', work ? 1.5 / (8 * 3600) : 0, t) || f.boat)) { f.boat = false; S.boat = { until: t + 300 + 600 * rnd(), hoist: t + 20 + 60 * rnd() }; }
      const end = w.pier.world(w.pier.len + 15, 6), bp = [end[0], lev + 1.5, end[1]], hp = (() => { const q = w.pier.world(w.pier.len - 8, 4); return [q[0], w.pier.deckTop(w.pier.len) + 3, q[1]]; })();
      const on = S.boat && t < S.boat.until ? 1 : 0; if (S.boat && !on) S.boat = null;
      if (beds.diesel) { beds.diesel.set(bp, 58 + 20 * Math.log10(50), on, snap, t); audit('town_research_boats', 92, bp, Lp, on); }
      const hoist = on && t > S.boat.hoist && t < S.boat.hoist + 30 ? 1 : 0;
      if (beds.winch) beds.winch.set(hp, 52 + 20 * Math.log10(50), hoist, snap, t);
    }
    // ---- outboards and jet skis offshore: day 7 to dusk, 0.6 an hour in winter to 2.5 in summer, x 1.5 at weekends
    // [estimate]; a pass 300 m - 1.5 km out along the shore at 8-15 m/s, 52 dB at 300 m (40-65, inventory); the clip
    // holds its own pass (loudest mid-clip), the engine adds the distance change; under water the hydrophone take
    { const ob = G.clips.outboard_pass, obw = G.clips.outboard_pass_uw;
      if (ob && (ev('outboard', smooth(6.8, 7.2, hr) * (1 - smooth(sun.set - 0.3, sun.set + 0.2, hr)) * fine * (0.6 + 1.9 * summer) * (weekend ? 1.5 : 1) / 3600, t) || f.outboard)) {
        const r = f.outboardR ?? (300 + 1200 * rnd()); f.outboard = false;
        const sea = [-w.pier.U[0], -w.pier.U[1]], al = [w.pier.V[0], w.pier.V[1]], sp = 8 + 7 * rnd(), dir = rnd() < 0.5 ? 1 : -1, dur = ob.buf.duration;
        // the shore point nearest the listener, then r offshore of it
        const c0 = [Lp[0] - w.pier.U[0] * r, Lp[2] - w.pier.U[1] * r], start = [c0[0] - al[0] * dir * sp * dur / 2, lev + 1, c0[1] - al[1] * dir * sp * dur / 2];
        const vel = [al[0] * dir * sp, 0, al[1] * dir * sp];
        H.voice(G, ob, { t, off: 0, dur: dur - 0.05, fade: 1.5, rate: 1, amp: H.clipAmp(ob, 52 + 20 * Math.log10(300)) * H.gm('town'), pos: start, vel, t0: t, kind: 'air', rmin: r, offshore: true });
        if (obw) S.uwBoat = { t0: t, dur, start, vel, r };
        audit('town_outboards', 52 + 49.5, [c0[0], lev, c0[1]], Lp, 1);
      }
      // under water: the hydrophone take on the water bus, spreading cylindrical past the depth [level estimate]
      if (obw && S.uwBoat) { const B = S.uwBoat, age = t - B.t0;
        if (age > B.dur) { S.uwBoat = null; if (S.uwV) S.uwV.g.gain.setTargetAtTime(0, t, 0.2); }
        else { if (!S.uwV || S.uwV.t0 !== B.t0) { const src = ctx.createBufferSource(); src.buffer = obw.buf; const g = ctx.createGain(); g.gain.value = 0; src.connect(g); g.connect(G.water); src.start(t, 0); S.uwV = { g, t0: B.t0 }; }
          const p = [B.start[0] + B.vel[0] * age, B.start[2] + B.vel[2] * age], d = Math.max(Math.hypot(p[0] - Lp[0], p[1] - Lp[2]), 5);
          // a boat dominates the ambient under water: at 300 m in 5 m of water it plays at half full scale on the water bus [level estimate, not calibrated]
          S.uwV.g.gain.setTargetAtTime(under * 0.5 * Math.sqrt(300 / d) * Math.sqrt(5 / Math.max(snap.depthHere, 2)) * H.gm('town'), t, 0.2); }
      }
    }
    // ---- the pier ladder (pier end, the north side): a crest lifting the bottom rungs clanks it (60%) or makes the
    // joint creak (40%) when the crest is over 0.3 m; 55 dB at 5 m (40-65, inventory)
    { const lq = w.pier.world(w.pier.len - 2, w.pier.narrow[0] - 0.3), y = w.waterH(lq[0], lq[1]);
      const h = S.lad ??= { hist: [], tr: null, last: -9 };
      h.hist.push(y); if (h.hist.length > 3) h.hist.shift(); if (h.tr === null || y < h.tr) h.tr = y;
      if (h.hist.length === 3 && h.hist[1] > h.hist[0] && h.hist[1] >= h.hist[2] && t - h.last > 2) { const Hw = h.hist[1] - h.tr; h.tr = y; h.last = t;
        const lp = [lq[0], y + 0.6, lq[1]];
        if (Hw > 0.3 && Math.hypot(lp[0] - Lp[0], lp[2] - Lp[2]) < 300) { if (rnd() < 0.6) one(CLANK, lp, 55 + 20 * Math.log10(5) + 5 * clamp(Hw - 0.6, -1, 1) - 3 * rnd(), t + rnd() * 0.5, { group: 'objects', rate: 0.97 + 0.06 * rnd() }); else one(CREAK, [lp[0], lp[1] + 1.5, lp[2]], 50 + 14, t, { group: 'objects', rate: 0.85 + 0.3 * rnd() }); audit('obj_pier_ladder', 69, lp, Lp, 1); } }
    }
    // ---- the shore-end gate: workday openings (8 to 17, 4 an hour) as a clasp clank; rattles in gusts over 6 m/s;
    // 65 dB at 5 m for a clank, 52 for a rattle (45-75, inventory)
    { const gc = G.clips.gate_clasp, g0 = w.pier.world(3, 0), gp = [g0[0], w.pier.deckTop(3) + 1.1, g0[1]];
      if (gc && gc.grains?.length && Math.hypot(gp[0] - Lp[0], gp[2] - Lp[2]) < 200) {
        const work = !weekend && hr > 8 && hr < 17 ? 1 : 0, vg = X.wind ?? v10;
        if (ev('gateUse', work * 4 / 3600, t) || f.gate) { f.gate = false; const g = pick(gc.grains); one(gc, gp, 65 + 14, t, { off: g[0], dur: g[1], fade: 0.005, group: 'objects' }); audit('obj_pier_gate', 79, gp, Lp, 1); }
        if (ev('gateRattle', smooth(6, 12, vg) * (0.05 + 0.5 * gn), t)) { const g = pick(gc.grains); one(gc, gp, 52 + 14, t, { off: g[0], dur: Math.min(g[1], 0.4), fade: 0.005, group: 'objects', rate: 1.1 + 0.2 * rnd() }); }
      }
    }
  };
}
