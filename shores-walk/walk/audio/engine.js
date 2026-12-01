// Walk audio engine v1 (5 Nov). Web Audio + one AudioWorklet (worklet.js), started on the first click or key (browsers
// need a gesture); M mutes; a Sound slider is added to the Esc panel. It only reads the walk's state (window.__walk).
// Sources: surf from the walk's own crests (the surf window's breaking columns, read back from the GPU 5 times a second)
// and from far breakers along the shore (the walk's water surface sampled at each point's break depth), swash and
// backwash, pile slaps, wind, the robot, under-water rumble (Pekeris waveguide), bubbles and snapping shrimp, and recorded
// layers (gulls, voices, children, traffic, aircraft, a quiet real surf bed) from walk/audio/clips (licences in clips.json).
// Spatialisation: PannerNode HRTF for direction only (rolloff 0); distance, line-source spreading, ISO 9613-1 air
// absorption, ground reflection (image source), occlusion by the pier deck and the robot are computed here.
// Levels: digital RMS 1.0 = REF dB SPL. All levels are dB SPL estimates unless a source is named.
// v2 (5 Nov): the foam hiss fades per wave (FOAM_TAU), the far break line follows the listener alongshore, the shelf's
// low band under water in deeper water (LF_AMB), wind refraction (refr), a thunder bus with scene ducking, people at
// Kellogg Park, and scape.js (rain textures, pier drips, cliff runoff, Santa Ana tones, the lifeguard station, surfers,
// kayaks, volleyball, boats, the pier ladder and gate). Offline checks: tools/harness.html (no walk renderer, no GPU).
import { thunderSynth } from '../storm.js';   // (v127) thunder from the lightning channel's own geometry
import { airCut, airTable, mackenzie, pekerisCutoff, evanK, bolinL30, segI, db2p, clamp, smooth, cAir, fgAlpha } from './phys.js';
import { makeScape } from './scape.js';   // (v2) rain textures, drips, runoff, Santa Ana, lifeguards, surfers, kayaks, boats, pier ladder and gate

const BASE = new URL('./', import.meta.url).href;
const REF = 92;                     // dB SPL at digital RMS 1 (with the slider at 1)
const NS = 8, NWIN = 3;             // surf slots: 0-2 the surf window (3 bins alongshore), 3-7 far shore sectors
// unit-parameter RMS of the worklet's components (measured by calib(), see engine notes in REQUESTS.md)
const K = { hiss: 0.769, roar: 0.141, plume: 0.0826, swUp: 0.829, swBack: 0.844, slap: 1, robot: 0.308, wind: 0.0232 };   // A.calib(), 5 Nov
const T_AIR = 18, RH = 75, T_SEA = 16, S_SEA = 33.5;
// (v2) the foam's hiss after a wave has broken fades with this e-fold time, in wave periods. v1 held a constant floor for
// each of the last four waves, which summed to a near-steady hiss (per-wave rise above 1 kHz 3.3 dB against Osborne
// Head's 6-7 dB). Chosen on tools/harness.js surf_stand (180 s, 14 waves, H 1.0 m, T 12 s, far line only): the v1 rule
// gives 4.0 dB, tau 0.2 / 0.3 / 0.5 give 6.9 / 6.8 / 6.3 dB (Osborne Head 6-7). A fit to that figure, not a measured decay.
const FOAM_TAU = 0.3;
// (v2) the plume's low burst decay time (0.8 + 0.8 x plunging share s) is scaled by PLUME_K; 1 is v1's value
const PLUME_K = 1;
// (v2) the shelf's ambient low band under water (msg.uw.lf, worklet units), see update()
const LF_AMB = 7e-3;
// (v2) mute groups for stem renders: A.mute = new Set(['surf', 'rain', ...]); gm(g) is 0 for a muted group
const gm = (g) => (A.mute && A.mute.has(g) ? 0 : 1);
airTable(T_AIR, RH);
const C_AIR = cAir(T_AIR);

const A = { started: false, muted: false, vol: 0.8, cpu: null, frames: 0, log: [], missing: [] };
window.__walkAudio = A;

// ------------------------------------------------------------------ deterministic randomness for event scheduling
let seed = 0x1234567;
const rnd = () => { seed ^= seed << 13; seed >>>= 0; seed ^= seed >>> 17; seed ^= seed << 5; seed >>>= 0; return seed / 4294967296; };
const pick = (a) => a[Math.floor(rnd() * a.length)];

// ------------------------------------------------------------------ graph
async function build(ctx, opts = {}) {
  const G = { ctx, opts, t0: ctx.currentTime };
  await ctx.audioWorklet.addModule(BASE + 'worklet.js');
  const node = new AudioWorkletNode(ctx, 'walk-audio', { numberOfInputs: 0, numberOfOutputs: 13, outputChannelCount: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2] });
  G.acks = new Map(); G.seq = 0;
  node.port.onmessage = (e) => { if (e.data.cpu) A.cpu = e.data.cpu; if (e.data.nan) A.log.push('NaN in output ' + e.data.nan.out + ' at ' + e.data.nan.t.toFixed(2) + ' s ' + e.data.nan.st); if (e.data.ack !== undefined) { const f = G.acks.get(e.data.ack); if (f) { G.acks.delete(e.data.ack); f(); } } };
  G.send = (m, wait) => { if (!wait) { node.port.postMessage(m); return null; } m.seq = ++G.seq; const p = new Promise((r) => G.acks.set(m.seq, r)); node.port.postMessage(m); return p; };
  G.node = node;
  G.master = ctx.createGain(); G.master.gain.value = A.muted ? 0 : A.vol;
  G.lim = ctx.createDynamicsCompressor(); G.lim.threshold.value = -10; G.lim.knee.value = 4; G.lim.ratio.value = 20; G.lim.attack.value = 0.003; G.lim.release.value = 0.15;
  G.master.connect(G.lim); G.lim.connect(ctx.destination);
  // air bus (everything heard through the air) with the under-water muffling; water bus direct
  G.air = ctx.createGain(); G.airLP = ctx.createBiquadFilter(); G.airLP.type = 'lowpass'; G.airLP.frequency.value = 22000; G.airLP.Q.value = 0.5;
  // (v2) the scene is ducked under loud thunder (G.duck); the thunder itself has its own bus straight into the muffling
  G.duck = ctx.createGain(); G.air.connect(G.duck); G.duck.connect(G.airLP); G.airLP.connect(G.master);
  G.thBus = ctx.createGain(); G.thBus.connect(G.airLP);
  // under the pier: early reflections from the deck and the piles (a short generated IR), sent from the surf sources
  G.rev = ctx.createConvolver(); G.rev.normalize = false; G.revIn = ctx.createGain(); G.revIn.gain.value = 0; G.revIn.connect(G.rev); G.rev.connect(G.air);
  G.revH = -1;
  const L = ctx.listener;
  G.setListener = (p, f, u, t) => {
    const at = (prm, v) => prm.setTargetAtTime(v, t, 0.02);
    if (L.positionX) { at(L.positionX, p[0]); at(L.positionY, p[1]); at(L.positionZ, p[2]); at(L.forwardX, f[0]); at(L.forwardY, f[1]); at(L.forwardZ, f[2]); at(L.upX, u[0]); at(L.upY, u[1]); at(L.upZ, u[2]); }
    else { L.setPosition(p[0], p[1], p[2]); L.setOrientation(f[0], f[1], f[2], u[0], u[1], u[2]); }
  };
  // a spatial chain: in -> (direct + ground image) -> occlusion/air filter -> gain -> HRTF panner -> air bus
  G.chain = (src, { refl = true } = {}) => {
    const c = { dir: ctx.createGain(), sum: ctx.createGain(), lp: ctx.createBiquadFilter(), g: ctx.createGain(), pan: ctx.createPanner() };
    c.lp.type = 'lowpass'; c.lp.Q.value = 0.6; c.lp.frequency.value = 20000; c.g.gain.value = 0;
    Object.assign(c.pan, { panningModel: 'HRTF', distanceModel: 'linear', rolloffFactor: 0, refDistance: 1, maxDistance: 1e5 });
    src.connect(c.dir); c.dir.connect(c.sum);
    if (refl) { c.dl = ctx.createDelay(0.1); c.rg = ctx.createGain(); c.rg.gain.value = 0; c.rlp = ctx.createBiquadFilter(); c.rlp.type = 'lowpass'; c.rlp.frequency.value = 4000;
      src.connect(c.dl); c.dl.connect(c.rlp); c.rlp.connect(c.rg); c.rg.connect(c.sum); }
    c.sum.connect(c.lp); c.lp.connect(c.g); c.g.connect(c.pan); c.pan.connect(G.air);
    c.set = (pos, gain, lp, t, rf) => {
      if (![...pos, gain, lp, ...(rf ? [rf.dt, rf.R, rf.lp] : [])].every(Number.isFinite)) { if (A.log.length < 20) A.log.push('non-finite set ' + (c.name || '') + ' ' + JSON.stringify([pos, gain, lp, rf]) + ' ' ); return; }
      const at = (prm, v, k = 0.03) => prm.setTargetAtTime(v, t, k);
      if (c.pan.positionX) { at(c.pan.positionX, pos[0], 0.02); at(c.pan.positionY, pos[1], 0.02); at(c.pan.positionZ, pos[2], 0.02); } else c.pan.setPosition(pos[0], pos[1], pos[2]);
      at(c.g.gain, gain); at(c.lp.frequency, clamp(lp, 60, 20000));
      if (c.dl && rf) { at(c.dl.delayTime, clamp(rf.dt, 0, 0.099), 0.02); at(c.rg.gain, rf.R); at(c.rlp.frequency, rf.lp); }
      else if (c.dl) at(c.rg.gain, 0);
    };
    return c;
  };
  G.slot = []; for (let i = 0; i < NS; i++) { const c = G.chain(outputOf(G, i), { refl: false }); G.slot.push(c); c.sendR = ctx.createGain(); c.sendR.gain.value = 1; c.lp.connect(c.sendR); c.sendR.connect(G.revIn); }
  G.swash = G.chain(outputOf(G, 8), { refl: false }); G.swash.lp.connect(G.revIn);
  G.slap = G.chain(outputOf(G, 9), { refl: false }); G.slap.lp.connect(G.revIn);
  G.robot = G.chain(outputOf(G, 10)); G.robotUW = ctx.createGain(); G.robotUW.gain.value = 0; G.robot.lp.connect(G.robotUW); G.robotUW.connect(G.master);
  G.wind = ctx.createGain(); outputOf(G, 11).connect(G.wind); G.wind.connect(G.air);
  G.water = ctx.createGain(); G.water.gain.value = 0.18; outputOf(G, 12).connect(G.water); G.water.connect(G.master);
  // (under-water bus at -15 dB: matched by level to the beach mix, no listening test)
  G.voices = []; G.beds = {}; G.bedPos = {};
  G.wxb = wxBeds(ctx, G);   // (v126) the weather's beds: rain per surface, drizzle, blowing sand
  G.clips = await loadClips(ctx);
  G.scape = makeScape(G, helpers(G));
  return G;
}
// one GainNode per worklet output, so each can feed a chain
function outputOf(G, i) { G.outs = G.outs || []; if (!G.outs[i]) { const g = G.ctx.createGain(); G.node.connect(g, i); G.outs[i] = g; } return G.outs[i]; }

async function loadClips(ctx) {
  const out = {};
  try {
    const man = await (await fetch(BASE + 'clips.json', { cache: 'no-store' })).json();
    A.clipManifest = man;
    await Promise.all(man.clips.map(async (c) => {
      if (c.missing) { A.missing.push(c.id); return; }
      try { const b = await ctx.decodeAudioData(await (await fetch(BASE + c.file)).arrayBuffer()); out[c.id] = { ...c, buf: b, rms: c.rms_dbfs_before_norm + 20 * Math.log10(c.norm_gain) }; }
      catch (e) { A.missing.push(c.id); }
    }));
  } catch (e) { A.log.push('no clips.json: ' + e); }
  return out;
}

// ------------------------------------------------------------------ walk state helpers
const W = () => window.__walk;
function shoreFrame(w) {   // the pier frame: a along the pier (offshore), c across it; which way is south
  const p0 = w.pier.world(0, 0), p1 = w.pier.world(0, 100);
  return { south: Math.sign(p1[1] - p0[1]) || 1 };
}
const depthAt = (w, x, z) => w.waterH(x, z) - w.groundH(x, z);
// far breakers: every 40 m alongshore (c -480..480), the point offshore where the still depth reaches the breaking depth
// of the day's swell (H / 0.78); each point samples the walk's own water surface there and sounds when a crest passes
// (v2) centred on the listener's alongshore position (snapped to 40 m), so the beach a kilometre south at Kellogg Park has
// its own breakers; v1 kept c -480..480 round the pier and the Shores south of that heard only far points
function farLine(w, H, c0 = 0) {
  const pts = [], lev = w.waterH(w.pier.world(400, 0)[0], w.pier.world(400, 0)[1]);
  const hb = Math.max(H, 0.2) / 0.78, cc = Math.round(c0 / 40) * 40;
  for (let c = cc - 480; c <= cc + 480; c += 40) {
    // (v2) searched from offshore toward the land: the first point shallower than the breaking depth, so inland low ground
    // or unloaded tiles behind the beach can never be taken for the sea (a reaches -400: the Shores lie landward of the pier base)
    let prev = null, pa = null;
    for (let a = 520; a > -400; a -= 4) {
      const p = w.pier.world(a, c), d = lev - w.groundH(p[0], p[1]);
      if (prev !== null && prev >= hb && d < hb) { const q = w.pier.world(pa, c); pts.push({ c, a: pa, x: q[0], z: q[1], d: prev, sh: shore(w, c, lev, pa), hist: [], tr: null, ev: [] }); break; }
      prev = d; pa = a;
    }
  }
  return pts;
}
function shore(w, c, lev, a0) {   // the still waterline at this c (for the swash and the bore's run time), walking in from the break
  for (let a = a0; a > a0 - 400; a -= 1) { const p = w.pier.world(a, c); if (lev - w.groundH(p[0], p[1]) <= 0) { const q = w.pier.world(a + 1, c); return { a: a + 1, x: q[0], z: q[1] }; } }
  return null;
}

// ------------------------------------------------------------------ the per-frame update
function update(G, snap, t) {
  const ctx = G.ctx, w = snap.w, cam = snap.cam, bot = snap.bot, st = snap.state;
  const L = cam.pos, under = clamp(snap.underK, 0, 1);
  G.setListener(L, cam.fwd, cam.up, t);
  const H = snap.H, T = snap.T;
  // the far line is rebuilt when the tide or swell moved enough
  const lev = snap.lev;
  const cL = w.pier.local(L[0], L[2])[1];
  if (!G.far || Math.abs(G.farLev - lev) > 0.15 || Math.abs(G.farH - H) > 0.1 || Math.abs(cL - G.farC) > 120) { G.far = farLine(w, H, cL); G.farLev = lev; G.farH = H; G.farC = cL; G.sf = shoreFrame(w); }
  const msg = { slots: [], thumps: [], slaps: [] };
  const occ = (p) => occlusion(w, L, p, bot, cam);
  const dist = (p) => Math.hypot(p[0] - L[0], p[1] - L[1], p[2] - L[2]);
  // ---- far breakers: detect crests at each break point from the walk's water surface
  const now = snap.simTime;
  for (const p of G.far) {
    const y = w.waterH(p.x, p.z);
    p.hist.push(y); if (p.hist.length > 3) p.hist.shift();
    if (p.tr === null || y < p.tr) p.tr = y;
    if (p.hist.length === 3 && p.hist[1] > p.hist[0] && p.hist[1] >= p.hist[2]) {
      const Hw = p.hist[1] - p.tr;
      if (Hw > 0.08 && now - (p.lastT ?? -99) > 0.45 * T) {
        // a breaking wave here: plunging share from the Iribarren number of the local bed slope (estimate 0.02-0.04 here)
        const slope = 0.03, xi = slope / Math.sqrt(Hw / (9.81 * T * T / (2 * Math.PI))), pl = clamp((xi - 0.3) / 0.25, 0, 1);
        const run = p.sh ? Math.hypot(p.x - p.sh.x, p.z - p.sh.z) : 60, Tb = clamp(2 * run / Math.sqrt(9.81 * p.d * 1.78), 3, 30);
        p.ev.push({ t: now, H: Hw, pl, Tb, thumped: false }); p.lastT = now; p.tr = y;
        if (p.ev.length > 4) p.ev.shift();
      }
    }
  }
  // (a fresh line has heard no crest yet: seed each point with the two waves before now, so the surf does not start silent)
  for (const p of G.far) if (!p.seeded) { p.seeded = true; const u = rnd() * T, run = p.sh ? Math.hypot(p.x - p.sh.x, p.z - p.sh.z) : 60, Tb = clamp(2 * run / Math.sqrt(9.81 * p.d * 1.78), 3, 30);
    for (const k of [1, 0]) p.ev.push({ t: now - u - k * T, H: H * (0.8 + 0.4 * rnd()), pl: 0.5, Tb, thumped: true }); }
  // surf window crests (live from the GPU readback, if any are inside the window)
  const win = snap.crests;
  // ---- power per far point now: hiss (spilling foam), roar (bore), plume (low)
  const Lm = bolinL30(H);   // the day's mean level (Bolin and Abom) at 30 m from an infinite breaking line
  const qMean = db2p(Lm - REF);
  const shareH = 0.35, shareR = 0.40, shareP = 0.25;   // component shares of the broadband level [estimate]
  const inWin = (x, z) => { if (!win || !win.n) return false; const l = w.surf.local(x, z); return l[0] >= 0 && l[1] >= 0 && l[0] <= w.surf.NX * w.surf.DX && l[1] <= w.surf.NZ * w.surf.DX; };
  const sec = Array.from({ length: NS - NWIN }, () => ({ h: 0, r: 0, p: 0, wx: 0, wy: 0, wz: 0, ws: 0, rd: 0, plc: 0, thump: 0, occ: 0 }));
  const edges = [-1e9, -220, -80, 80, 220, 1e9];
  let swash = { up: 0, back: 0, x: 0, z: 0, ws: 0 };
  let uwLF = 0, uwHF = 0, uwEv = 0;
  const hUW = Math.max(0.5, snap.depthHere), cw = mackenzie(T_SEA, S_SEA, hUW / 2), fcut = pekerisCutoff(cw, hUW);
  for (const p of G.far) {
    let eh = 0, er = 0, ep = 0, thump = 0;
    for (const e of p.ev) {
      const u = now - e.t; if (u < 0) continue;
      const k = Math.pow(e.H / Math.max(H, 0.1), 2.5) * (T / 1);   // energy of this wave relative to the day's mean wave, x T
      const ta = 0.15 + 0.6 * (1 - e.pl);
      const att = u < ta ? u / ta : 1, q = clamp(1 - u / e.Tb, 0, 1), bore = q * q * q * q;
      // per-wave envelopes normalised so the long-term mean equals Bolin and Abom; floors keep the foam between waves
      const tf = (A.foamTau ?? FOAM_TAU) * T;   // (v2) the foam floor decays per wave and is normalised: each wave's hiss integrates to 1 / T as before
      if (A.foamV1) eh += k * att * (0.15 + 0.85 * bore) * (5 / e.Tb) / T;   // (the v1 rule, kept for the before/after check)
      else eh += k * att * (0.85 * bore * (5 / e.Tb) + 0.15 * Math.exp(-u / tf) / tf) / T;
      er += k * att * bore * (5 / e.Tb) / T;
      const tp = (0.8 + 0.8 * e.pl) * (A.plumeK ?? PLUME_K);
      ep += k * att * (0.4 * 5 / e.Tb + Math.exp(-u / tp) / tp) / T;   // (a floor from the standing bubble plumes)
      if (!e.thumped && e.pl > 0.25 && u >= ta) { e.thumped = true; thump = Math.max(thump, e.pl); }
      // swash: the bore reaches the shore after Tb; up-rush for 0.35 T then backwash for 0.5 T
      const us = u - e.Tb;
      if (us > 0 && us < 0.85 * T) { const s = Math.pow(e.H, 2); if (us < 0.35 * T) e.up = s * Math.sin(Math.PI * us / (0.35 * T)); else { const v = 1 - (us - 0.35 * T) / (0.5 * T); e.up = 0; e.back = s * v * v; } } else { e.up = 0; e.back = 0; }
    }
    const pos = [p.x, lev, p.z], d = dist(pos), seg = segI(-20, 20, d);   // this point stands for 40 m of breaking line
    if (!inWin(p.x, p.z)) {
      const cs = (p.c - cL) * G.sf.south, si = edges.findIndex((e, i) => cs >= e && cs < edges[i + 1]);   // (v2: sectors round the listener)
      const S = sec[clamp(si, 0, sec.length - 1)], I = qMean * seg;
      S.h += I * shareH * eh; S.r += I * shareR * er; S.p += I * shareP * ep;
      const wt = I * (eh + er + ep) + 1e-12; S.wx += wt * p.x; S.wz += wt * p.z; S.ws += wt; S.rd += wt * d;
      if (thump > 0) S.thump = Math.max(S.thump, thump * plungeAmp(p.ev[p.ev.length - 1].H, d));
    }
    // under water: each point's plume and bore noise through the waveguide (cylindrical beyond the depth), low band evanescent
    if (under > 0.01) {
      const r = Math.max(d, 1), src = qMean * (eh * shareH + er * shareR + ep * shareP) * 40;
      uwHF += src * (1 / (r * Math.max(hUW, 1))) * Math.pow(10, -fgAlpha(1, T_SEA, S_SEA, hUW) * r / 1e4) * Math.exp(-r / 600);
      uwEv += qMean * ep * 40 / (r * r) * Math.exp(-2 * evanK(30, fcut, cw) * Math.max(0, r - 2));
    }
    // swash at this c
    if (p.sh) { let up = 0, back = 0; for (const e of p.ev) { up += e.up || 0; back += e.back || 0; }
      if (up + back > 0) { const sp = [p.sh.x, lev, p.sh.z], ds = Math.max(dist(sp), 1), I = 1 / (ds * ds); swash.up += up * I; swash.back += back * I; swash.x += (up + back) * I * sp[0]; swash.z += (up + back) * I * sp[2]; swash.ws += (up + back) * I; } }
  }
  // ---- surf window crests (columns of the crest the walk's sim is breaking right now), 3 bins alongshore
  const wins = Array.from({ length: NWIN }, () => ({ h: 0, r: 0, p: 0, wx: 0, wy: 0, wz: 0, ws: 0, rd: 0 }));
  if (win && win.n) {
    for (const r of win.list) {
      const b = clamp(Math.floor(r.i / (w.surf.NX / NWIN)), 0, NWIN - 1), S = wins[b];
      const pos = [r.xz[0], r.yt, r.xz[1]], d = Math.max(dist(pos), 0.7);
      const I = db2p(bolinL30(Math.max(r.Hs, 0.1)) - REF) * 30 * w.surf.DX / (Math.PI * d * d);   // a 5 cm column of the line: segI for a short element
      const td = r.ttd ?? 0.6, act = r.tau < 0 ? 0.03 : r.tau < td ? 0.25 + 0.5 * r.tau / td : Math.exp(-(r.tau - td) / 3.5);
      const roarK = r.tau > td ? 1 : 0.2;
      S.h += I * act * shareH * 1.2 * r.w; S.r += I * act * shareR * roarK * r.w; S.p += I * act * shareP * (r.tau > td && r.tau < td + 1.5 ? 2.5 : 0.4) * r.w;
      const wt = I * act * r.w + 1e-12; S.wx += wt * pos[0]; S.wy += wt * pos[1]; S.wz += wt * pos[2]; S.ws += wt; S.rd += wt * d;
      if (under > 0.01) { uwHF += I * act * 40 * d * d / (d * Math.max(hUW, 1)); uwEv += I * act * shareP * 40 * Math.exp(-2 * evanK(30, fcut, cw) * Math.max(0, d - 2)); }
    }
    for (const th of win.thumps) msg.thumps.push({ slot: clamp(Math.floor(th.i / (w.surf.NX / NWIN)), 0, NWIN - 1), amp: plungeAmp(th.Hs, dist([th.xz[0], lev, th.xz[1]])) * th.w, f0: 55 + 25 / Math.max(th.Hs, 0.3), lip: 1 });
    win.thumps.length = 0;
  }
  // ---- post the slots
  const all = [...wins, ...sec];
  for (let i = 0; i < NS; i++) {
    const S = all[i], c = G.slot[i];
    if (S.ws > 0) { S.pos = [S.wx / S.ws, (S.wy || lev * S.ws) / S.ws, S.wz / S.ws]; S.d = S.rd / S.ws; c.last = S.pos; c.lastD = S.d; }
    else { S.pos = c.last || [L[0], lev, L[2] - 50]; S.d = c.lastD || 50; }
    const o = occ(S.pos), lp = airCut(S.d) * 1.55;
    msg.slots.push({ hiss: S.h / K.hiss / K.hiss, roar: S.r / K.roar / K.roar, plume: S.p / K.plume / K.plume, fc: clamp(Math.sqrt(3 * 1.4 * 101325 / (1025 * 0.1)) / (2 * Math.PI * 0.25 * Math.max(H, 0.3)), 15, 60), lp });   // plume: the bubble cloud's breathing mode (radius H / 4, void fraction 0.1; bench cloudFreq)
    c.set(S.pos, (1 - under) * o.g * refr(G, S.pos, L) * gm('surf'), o.lp, t);
    c.sendR.gain.setTargetAtTime(1, t, 0.05);
    if (i >= NWIN && S.thump) msg.thumps.push({ slot: i, amp: S.thump, f0: 60, lip: 1 });
  }
  // ---- swash and backwash (a point at the nearest active waterline); level 45-60 dB at 2 m for 1 m waves [estimate]
  if (swash.ws > 0) {
    const sp = [swash.x / swash.ws, lev + 0.05, swash.z / swash.ws], d = Math.max(dist(sp), 1), o = occ(sp);
    G.swPos = sp;
    const k = db2p(54 - REF) * 4;   // 54 dB at 2 m for H = 1 m
    msg.swash = { up: swash.up * k / K.swUp / K.swUp, back: swash.back * k * 0.8 / K.swBack / K.swBack, lp: airCut(d) * 1.55 };
    G.swash.set(sp, (1 - under) * o.g * gm('surf'), o.lp, t);
  } else msg.swash = { up: 0, back: 0, lp: 16000 };
  // ---- pile slaps: the six nearest piles standing in water; a slap when the walk's surface there passes a crest
  G.piles = G.piles || w.pier.caps.map((k) => ({ k, hist: [], tr: null, lastT: -9 }));
  const near = G.piles.map((p) => ({ p, d: Math.hypot(p.k.X - L[0], p.k.Z - L[2]) })).sort((a, b) => a.d - b.d).slice(0, 6);
  let slapPos = null, slapBest = 0;
  for (const { p, d } of near) {
    if (d > 60) continue;
    const y = w.waterH(p.k.X, p.k.Z), g = w.groundH(p.k.X, p.k.Z); if (y - g < 0.2) continue;
    p.hist.push(y); if (p.hist.length > 3) p.hist.shift(); if (p.tr === null || y < p.tr) p.tr = y;
    if (p.hist.length === 3 && p.hist[1] > p.hist[0] && p.hist[1] >= p.hist[2] && now - p.lastT > 2) {
      const Hw = p.hist[1] - p.tr; p.tr = y; p.lastT = now;
      if (Hw > 0.1) { const dd = Math.max(Math.hypot(d, p.k.Y ?? 0), 1), a = Math.sqrt(db2p(65 - REF) * 25 * Math.pow(Hw / 1.0, 2)) / dd / K.slap; if (a > slapBest) { slapBest = a; slapPos = [p.k.X, y, p.k.Z]; } }
    }
  }
  if (slapPos) { msg.slaps.push(slapBest); const o = occ(slapPos); G.slap.set(slapPos, (1 - under) * o.g * gm('surf'), o.lp, t); msg.slapLp = airCut(dist(slapPos)) * 1.55; }
  // ---- under the pier: the listener below the deck -> early reflections on
  const dk = deckOver(w, L);
  const upier = dk ? clamp(1 - (dk.top - L[1]) / 14, 0, 1) : 0;
  G.revIn.gain.setTargetAtTime(upier * 0.55 * (1 - under) * gm('surf'), t, 0.15);   // (v2: the deck's reflections are the surf's, muted with it)
  if (dk && Math.abs(dk.top - L[1] - G.revH) > 0.5) { G.revH = dk.top - L[1]; G.rev.buffer = pierIR(G.ctx, Math.max(G.revH, 1)); }
  // ---- wind: the date's wind (sunset.js, at sunset) with an afternoon sea breeze [estimate], log profile with height
  const hr = st.time, v10 = (st.dayP?.wind ?? 2.5) * (0.55 + 0.75 * smooth(9, 14, hr) - 0.45 * smooth(17.5, 21, hr));
  const zA = Math.max(1, L[1] - Math.max(lev, w.groundH(L[0], L[2]))), vz = v10 * Math.log(zA / 2e-4) / Math.log(10 / 2e-4);
  const rel = Math.hypot(bot.vx, bot.vz, bot.fly ? bot.flyV : 0);   // the robot's own motion through the air
  msg.wind = { v: Math.hypot(vz, 0.6 * rel), g: K.wind, gust: 0.25 + 0.15 * (st.dayP?.windX ?? 0.4), ear: 0.25 };
  // (v126) a forced weather state's wind and gusts (wind_santa_ana: short sharp gusts, fast attack); then the weather's beds
  if (w.wx && w.wx.mode === 'forced' && w.wx.audio.wind !== undefined) {
    const v10w = w.wx.audio.wind, vzw = v10w * Math.log(zA / 2e-4) / Math.log(10 / 2e-4);
    msg.wind.v = Math.hypot(vzw, 0.6 * rel); msg.wind.gust = w.wx.audio.santaAna ? 0.7 : 0.25 + 0.3 * w.wx.audio.gust;
  }
  // (v2) the wind at 10 m as a vector (map frame, the way it blows to) for refraction and the scape's sources
  { const forced = w.wx && w.wx.mode === 'forced' && w.wx.audio.wind !== undefined, vv = forced ? w.wx.audio.wind : v10, dr = ((w.wx?.cur?.windDir ?? 280) + 180) * Math.PI / 180;
    G.windV = { v: vv, x: Math.sin(dr) * vv, z: -Math.cos(dr) * vv }; }
  wxBedsUpdate(G, w, t, under, L, lev);
  thunder(G, w, t, L, under);
  G.wind.gain.setTargetAtTime((1 - under) * gm('wind'), t, 0.1);
  G.water.gain.setTargetAtTime(0.18 * gm('uw'), t, 0.1);
  // ---- the robot: hum by thrust and speed and mode, servo chirps, LED blips, splashes [design levels 25-40 dB at 1 m]
  const bp = [bot.x, bot.y, bot.z], hs = Math.hypot(bot.vx, bot.vz);
  const mode = bot.mode, thr = mode === 'fly' ? 0.65 + 0.25 * clamp(bot.flyV / 5, -1, 1) + hs / 40 : mode === 'walk' ? 0.35 + hs * 0.06 : mode === 'swim' ? 0.18 + hs * 0.08 : 0.25 + hs * 0.1;
  const servo = clamp(Math.abs(bot.headYawV || 0) * 0.3 + Math.hypot(...(bot.armV || [0, 0])) * 0.4 + Math.abs(bot.yawRate || 0) * 0.15, 0, 1);
  const gnd = Math.max(lev, w.groundH(bot.x, bot.z)), nearG = clamp(1 - (bot.y - 0.31 - gnd) / 2.5, 0, 1);
  const led = [], splash = [];
  if (G.lastMode && G.lastMode !== mode) {
    led.push(mode === 'fly' ? { f0: 880, f1: 1760, dur: 0.18 } : mode === 'dive' ? { f0: 1200, f1: 600, dur: 0.22 } : { f0: 990, f1: 1320, dur: 0.12 });
    if ((G.lastMode === 'walk' || G.lastMode === 'fly') && (mode === 'swim' || mode === 'dive')) splash.push(0.5);
  }
  if (bot.mood !== G.lastMood && G.lastMood !== undefined) led.push({ f0: 1400 + 300 * rnd(), f1: 1700 + 400 * rnd(), dur: 0.09 }, { f0: 2000, f1: 1500, dur: 0.07 });
  if ((bot.lookT ?? 0) > (G.lastLookT ?? 0) + 0.5) led.push({ f0: 1600 + 400 * rnd(), f1: 1900 + 500 * rnd(), dur: 0.06 });
  G.lastMode = mode; G.lastMood = bot.mood; G.lastLookT = bot.lookT;
  const dB = Math.max(dist(bp), 0.3), botL = (mode === 'fly' ? 40 : 34) - REF;
  msg.robot = { thr, sp: hs, servo, near: nearG, f0: 88 * (1 + 0.35 * thr) * (mode === 'fly' ? 1.25 : 1), gain: Math.sqrt(db2p(botL)) / dB / K.robot, lp: mode === 'dive' ? 1800 : 16000, led, splash };
  { const o = occ(bp, true); const rf = reflection(L, bp, gnd, lev); G.robot.set(bp, o.g * gm('robot'), o.lp, t, rf); G.robotUW.gain.setTargetAtTime(under * 0.6 / Math.max(dB, 1) * gm('robot'), t, 0.08); }
  // ---- under water bed: waveguide rumble above the Pekeris cut-off, evanescent low band near the break, shrimp, bubbles
  const nearPile = near.length ? near[0].d : 999;
  const nightK = 1 + 0.6 * (1 - smooth(6.5, 8, hr)) + 0.6 * smooth(17.5, 19.5, hr);   // dawn and dusk peaks [Au and Banks 1998, shape only]
  // (v2) the shelf's own low band: wind-driven surface noise, distant ships and fish (Wenz), guided like the surf only
  // above the local Pekeris cut-off, so it is absent in 2-3 m of water (cut-off 300-450 Hz; the band ends at 200 Hz, where Wenz's shipping band ends) and
  // grows as the water deepens (cut-off 135 Hz at 6 m, 46 Hz at 20 m). Level: set on the harness (tools/harness.js uw_depth)
  // so that in 20 m of water the band under 200 Hz sits 11 dB over the 1-4 kHz band (+3 dB at 6 m, -12 dB at 3 m), inside
  // what the SanctSound hydrophones at CI01 and CI03 (16-25 m on the Southern California shelf, data/raw/audio/
  // noaa_sanctsound, first 120 s of each) show: under 200 Hz 21-86 % of the energy, 1-4 kHz 2-9 %, i.e. +4 to +16 dB;
  // it rises with the wind (x 0.5 calm to x 2 at 15 m/s) [the wind law an estimate]. The breakers' own
  // low band stays evanescent: sound made in 1-2 m of water below that depth's cut-off cannot become a mode further out
  // (adiabatic mode theory), so deeper water hears the shelf's rumble, not the plume's.
  const vW = G.windV ? G.windV.v : 3, lfAmb = (A.lfAmb ?? LF_AMB) * (0.5 + 0.5 * clamp(vW / 5, 0, 3));
  msg.uw = { on: under, hf: uwHF / 40, lf: lfAmb, ev: uwEv / 4, cut: fcut, shrimp: under > 0.01 ? (25 + 350 * Math.exp(-nearPile / 25)) * nightK : 0, bub: mode === 'dive' ? 4 + 10 * hs + 10 * Math.abs(bot.yeV || 0) : 0 };   // the robot's own bubbles [design]
  G.airLP.frequency.setTargetAtTime(under > 0.5 ? 700 : 22000, t, 0.08);
  G.air.gain.setTargetAtTime(1 - 0.97 * under, t, 0.08);
  G.pending = G.send(msg, !!G.opts.offline);
  // ---- recorded layers, then the v2 soundscape, then every voice is moved
  snap.under = under; G.L = L;
  if (!A.noLayers) layers(G, snap, t, under, occ, dist);
  if (G.scape && !A.noScape) { try { G.scape(snap, t); } catch (e) { if (A.log.length < 30) A.log.push('scape: ' + (e && e.stack || e)); } }
  moveVoices(G, snap, t, under, occ, dist);
  A.last = { uw: [msg.uw.hf, msg.uw.ev, msg.uw.shrimp, msg.uw.bub].map((v) => +v.toExponential(2)), sw: [msg.swash.up, msg.swash.back].map((v) => +v.toExponential(2)), t: +t.toFixed(2), mode, under: +under.toFixed(2), upier: +upier.toFixed(2), Lm: +Lm.toFixed(1), fcut: +fcut.toFixed(0), far: G.far.length, win: win ? win.n : 0, voices: G.voices.length,
    slots: msg.slots.map((s) => +(10 * Math.log10(s.hiss + s.roar + s.plume + 1e-12) + REF).toFixed(1)), scape: G.scapeLv ? { ...G.scapeLv } : null, duck: +G.duck.gain.value.toFixed(2) };
}
// (v2) wind refraction near the ground: sound travelling upwind bends up into a shadow zone beyond r_s, downwind it bends
// down and gains a little. Excess attenuation upwind grows about 15 dB per decade past r_s to at most 20 dB, downwind up to
// +4 dB [estimates after Embleton 1996 and ISO 9613-2's meteorological term; r_s = 120 m at 5 m/s, ~ 1 / sqrt(v)].
// This is what turns the scene round on a Santa Ana day: the surf (upwind of the beach) fades, the town carries.
function refr(G, p, L) {
  const W = G.windV; if (!W || W.v < 1 || A.noRefr) return 1;
  const dx = L[0] - p[0], dz = L[2] - p[2], d = Math.hypot(dx, dz); if (d < 20) return 1;
  const u = (W.x * dx + W.z * dz) / d / W.v, rs = 120 * Math.sqrt(5 / W.v);
  const dB = u < 0 ? u * clamp(15 * Math.log10(d / rs), 0, 20) : u * clamp(1.5 + 3 * Math.log10(d / rs), 0, 4) * Math.min(1, d / rs);
  return Math.pow(10, dB / 20);
}
// sunrise and sunset (local clock hours, Pacific with US daylight time) for the walk's date at La Jolla (NOAA's simple form)
function sunTimes(st) {
  const doy = st.doy ?? 300, lat = 32.867 * Math.PI / 180, g = 2 * Math.PI / 365 * (doy - 1);
  const decl = 0.006918 - 0.399912 * Math.cos(g) + 0.070257 * Math.sin(g) - 0.006758 * Math.cos(2 * g) + 0.000907 * Math.sin(2 * g);
  const eqt = 229.18 * (0.000075 + 0.001868 * Math.cos(g) - 0.032077 * Math.sin(g) - 0.014615 * Math.cos(2 * g) - 0.040849 * Math.sin(2 * g));
  const ha = Math.acos(clamp(Math.cos(90.833 * Math.PI / 180) / (Math.cos(lat) * Math.cos(decl)) - Math.tan(lat) * Math.tan(decl), -1, 1)) * 180 / Math.PI;
  const noon = (720 - 4 * -117.257 - eqt) / 60 - 8 + (doy >= 68 && doy < 307 ? 1 : 0);   // UTC-8, +1 in daylight time (2nd Sun Mar - 1st Sun Nov, approx.)
  return { rise: noon - ha / 15, set: noon + ha / 15 };
}
// the engine's helpers handed to scape.js
function helpers(G) {
  const W0 = () => W();
  const occ = (p) => { const w = W0(); return occlusion(w, G.L || w.cam.pos, p, w.bot, w.cam); };
  const polyLen = (pts, k) => { let s = 0; for (let i = 1; i <= k && i < pts.length; i++) s += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); return s; };
  const along = (pts, sAt) => { if (sAt < 0) return null; let s = 0; for (let i = 1; i < pts.length; i++) { const l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); if (s + l >= sAt) { const u = (sAt - s) / l; return [pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * u, pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * u]; } s += l; } return null; };
  return { clamp, smooth, db2p, REF, rnd, pick, voice, clipAmp, airCut, gm, occ, sunTimes,
    refr: (p) => refr(G, p, G.L || W0().cam.pos), reflection,
    deckAt: (L) => deckOver(W0(), L), underDeck: (L) => !!deckOver(W0(), L),
    crowd: (st, month, weekend) => smooth(8, 11, st.time) * (1 - smooth(18.5, 20.5, st.time)) * (weekend ? 1 : 0.55) * (0.5 + 0.5 * Math.sin(Math.PI * (month - 2) / 6) ** 2),
    cum: polyLen, along,
    // the upper beach from the main lifeguard station to the pier: 30 m above the still waterline, every 20 m (birds.js's line)
    upperBeach: (w, lev) => { const out = []; for (let k = 0; k <= 50; k++) { const u = k / 50, x0 = 5440 + (5660 - 5440) * u, z0 = 4300 + (3360 - 4300) * u, nx = -0.97, nz = -0.25;
      let x = x0 - nx * 200, z = z0 - nz * 200, wl = null; for (let i = 0; i < 500; i++) { if (w.groundH(x, z) < lev) { wl = [x, z]; break; } x += nx; z += nz; } if (wl) out.push([wl[0] - nx * 30, wl[1] - nz * 30]); } return out; },
    // the bluff toe north of the pier (runoff.js's box, z 2600-3250): marching inland, the first 4 m rise steeper than 1:2
    bluffToe: (w, lev) => { const out = []; for (let z = 2600; z <= 3250; z += 30) { for (let x = 5560; x < 6000; x += 2) { const h0 = w.groundH(x, z), h1 = w.groundH(x + 4, z); if (h0 > lev + 1 && h1 - h0 > 2) { out.push([x, h0 + 0.5, z]); break; } } } return out; },
  };
}
// plunging lip landing: 70-88 dB at 20 m (inventory surf_plunge, estimate) for H 0.5-2 m, amplitude at distance d
const plungeAmp = (H, d) => Math.sqrt(db2p(clamp(70 + 18 * Math.log10(Math.max(H, 0.3) / 0.5) / Math.log10(4), 64, 88) - REF)) * 20 / Math.max(d, 4);
function deckOver(w, L) {
  const [a, c] = w.pier.local(L[0], L[2]), span = w.pier.deckSpan(a);
  if (!span || c < span[0] || c > span[1]) return null;
  const top = w.pier.deckTop(a); if (L[1] > top) return null;
  return { top: top - w.pier.struct, a, c };
}
function occlusion(w, L, p, bot, cam, self) {
  let g = 1, lp = 20000;
  // the pier deck: any of 12 points on the segment inside the slab
  for (let k = 1; k < 12; k++) {
    const u = k / 12, x = L[0] + (p[0] - L[0]) * u, y = L[1] + (p[1] - L[1]) * u, z = L[2] + (p[2] - L[2]) * u;
    const [a, c] = w.pier.local(x, z), sp = w.pier.deckSpan(a);
    if (sp && c >= sp[0] && c <= sp[1]) { const top = w.pier.deckTop(a); if (y <= top && y >= top - w.pier.struct - w.pier.capDepth) { g = 0.35; lp = 900; break; } }
  }
  // the robot's body (third person): within 0.4 m of the segment, between the camera and the source
  if (!self && !cam.first) {
    const b = [bot.x, bot.y, bot.z], d = [p[0] - L[0], p[1] - L[1], p[2] - L[2]], l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    const u = ((b[0] - L[0]) * d[0] + (b[1] - L[1]) * d[1] + (b[2] - L[2]) * d[2]) / Math.max(l2, 1e-6);
    if (u > 0 && u < 1) { const q = [L[0] + d[0] * u - b[0], L[1] + d[1] * u - b[1], L[2] + d[2] * u - b[2]]; if (Math.hypot(...q) < 0.4) { g *= 0.8; lp = Math.min(lp, 5000); } }
  }
  return { g, lp };
}
// ground reflection, image source: path difference and a reflection factor (water 0.95; sand ~0.7, low-passed) [estimate]
function reflection(L, p, gY, lev) {
  const hs = Math.max(p[1] - gY, 0.05), hr = Math.max(L[1] - gY, 0.05), d = Math.hypot(p[0] - L[0], p[2] - L[2]);
  const dd = Math.hypot(d, hs + hr) - Math.hypot(d, hs - hr), water = gY <= lev + 0.01;
  return { dt: dd / C_AIR, R: water ? 0.95 : 0.7, lp: water ? 16000 : 3000 };
}
function pierIR(ctx, h) {   // deck reflection at 2h / c, pile scatter 5-60 ms, short tail (enclosed slosh) [shape only]
  const fs = ctx.sampleRate, n = Math.round(fs * 0.45), b = ctx.createBuffer(2, n, fs);
  for (let ch = 0; ch < 2; ch++) {
    const d = b.getChannelData(ch), t1 = Math.round(2 * h / C_AIR * fs);
    if (t1 < n) d[t1] = 0.55;
    if (2 * t1 < n) d[2 * t1] = -0.25;
    for (let k = 0; k < 40; k++) { const i = Math.round(fs * (0.005 + 0.055 * rnd())); if (i < n) d[i] += (rnd() - 0.5) * 0.25; }
    for (let i = 0; i < n; i++) d[i] += (rnd() * 2 - 1) * 0.05 * Math.exp(-i / (fs * 0.09));
  }
  return b;
}

// ------------------------------------------------------------------ recorded layers
const DATA = fetch(BASE + 'data.json').then((r) => r.json()).catch(() => null);
let data = null; DATA.then((d) => { data = d; });
function presence(id, hr, month) {
  const s = data?.species?.[id]; if (!s) return { p: 0, air: 0 };
  const h = clamp(Math.floor(hr), 0, 23); return { p: (s.abund[h] ?? 0) * (s.monthly?.[month] ?? 0.5), air: s.air[h] ?? 0.2, act: s.activity[h] };
}
function voice(G, clip, o) {   // one grain of a clip as a moving (or fixed) source with its own chain
  const ctx = G.ctx, src = ctx.createBufferSource(); src.buffer = clip.buf;
  const env = ctx.createGain(); env.gain.value = 0; src.connect(env);
  const c = G.chain(env, { refl: true });
  const v = { clip, src, env, c, ...o };
  const t = o.t, dur = o.dur, fade = Math.min(o.fade ?? 0.02, dur / 3);
  env.gain.setValueAtTime(0, t); env.gain.linearRampToValueAtTime(o.amp, t + fade); env.gain.setValueAtTime(o.amp, t + dur - fade); env.gain.linearRampToValueAtTime(0, t + dur);
  src.playbackRate.value = o.rate ?? 1;
  src.start(t, o.off, dur + 0.05); src.stop(t + dur + 0.1); v.end = t + dur + 0.1;
  src.onended = () => { try { c.pan.disconnect(); } catch (e) { } };
  G.voices.push(v); return v;
}
// a clip's gain for a target level L dB SPL at distance r0 (clip RMS is the full clip's RMS after the prep's normalisation)
const clipAmp = (clip, Lr0) => Math.sqrt(db2p(Lr0 - REF)) / Math.sqrt(db2p(clip.rms));
function layers(G, snap, t, under, occ, dist) {
  const cl = G.clips, w = snap.w, st = snap.state, L = snap.cam.pos, hr = st.time, month = clamp(Math.floor(((st.doy ?? 300) - 1) / 30.44), 0, 11);
  const lev = snap.lev, south = G.sf.south;
  const dow = ((st.day ?? 0) + 4) % 7, weekend = dow === 0 || dow === 6;
  const wet = (st.dayP?.regime === 'rain' || /rain|storm/.test(st.dayP?.name || '')) ? 0.2 : 1;
  G.sched = G.sched || {};
  const due = (k, rate) => { if (G.sched[k] === undefined) G.sched[k] = t + -Math.log(rnd() + 1e-9) / Math.max(rate, 1e-6); if (t >= G.sched[k]) { G.sched[k] = t + -Math.log(rnd() + 1e-9) / Math.max(rate, 1e-6); return rate > 1e-5; } return false; };
  // gulls: presence from creature_daily_movement.json; calls Poisson, rate ~ presence [0.3 calls/s at full presence, estimate]
  for (const [id, clipId, Lc] of [['western_gull', 'gull_western', 74], ['ring_billed_gull', 'gull_ringbilled', 66]]) {
    const c = cl[clipId]; if (!c || !c.grains?.length) continue;
    const pr = presence(id, hr, month), sleepy = /sleep/.test(pr.act || '') ? 0.15 : 1;
    if (due(id, 0.12 * pr.p * sleepy * (snap.forceGulls ? 4 : 1))) {
      let flying = rnd() < pr.air, ang = rnd() * 2 * Math.PI, r = 15 + 140 * rnd();
      const x = L[0] + Math.cos(ang) * r, z = L[2] + Math.sin(ang) * r, gy = Math.max(lev, w.groundH(x, z));
      let pos = [x, flying ? gy + 4 + 20 * rnd() : gy + 0.25, z];
      // (v125) from a real gull of that species in the 3D birds when there is one in earshot
      const nb = w.birds?.birdsNear?.(L, 160, id === 'western_gull' ? 1 : 4);
      if (nb && nb.length) { const b = pick(nb); pos = [b.p[0], b.p[1] + 0.1, b.p[2]]; flying = b.mode !== 3 && b.mode !== 4; }
      const g = pick(c.grains), short = rnd() < 0.3, off = short ? g[0] + rnd() * Math.max(0, g[1] - 0.3) : g[0], dur = short ? Math.min(0.3, g[1]) : g[1];
      const vel = nb && nb.length ? [0, 0, 0] : flying ? [Math.cos(ang + 1.6) * 8, 0, Math.sin(ang + 1.6) * 8] : [0, 0, 0];
      voice(G, c, { t, off, dur, fade: 0.01, rate: 0.97 + 0.06 * rnd(), amp: clipAmp(c, Lc + 20 + 4 * (rnd() - 0.5)) /* level at 1 m: 60-80 dB at 10 m */, pos, vel, t0: t, kind: 'gull', group: 'life' });
    }
  }
  birdSounds(G, snap, t, L);
  // beds: long randomised grains (6-12 s, 1.5 s cross-fades, random offsets and +-3% rate), so nothing repeats audibly
  const crowd = smooth(8, 11, hr) * (1 - smooth(18.5, 20.5, hr)) * (weekend ? 1 : 0.55) * (0.5 + 0.5 * Math.sin(Math.PI * (month - 2) / 6) ** 2) * wet;
  const traffic = (0.25 + 0.75 * smooth(6, 8, hr) * (1 - smooth(20, 23, hr)) + 0.3 * Math.exp(-((hr - 8) ** 2) / 1.5) + 0.3 * Math.exp(-((hr - 17) ** 2) / 2));
  const beds = [
    // [key, clip, position, level dB at r0 = 1 m equivalent, on]
    ['voices1', 'voices_beach', w.pier.world(-10, 260 * south), 60 + 10 * Math.log10(40 * crowd + 1e-3) + 0, crowd > 0.03],   // ~40 people at full crowd, 60 dB at 1 m each
    ['voices2', 'voices_promenade', w.pier.world(-30, 520 * south), 60 + 10 * Math.log10(80 * crowd + 1e-3), crowd > 0.03],
    ['kids', 'children_beach', w.pier.world(5, 330 * south), 64 + 10 * Math.log10(8 * crowd + 1e-3), crowd > 0.1],
    // (v2) Kellogg Park's beach and boardwalk, the busiest stretch of the Shores (a kilometre south of the pier, by the main
    // lifeguard station): three times the pier stretch's people [estimate]; v1 had people only round the pier
    ['voicesK', 'voices_beach', [5395, 4300], 60 + 10 * Math.log10(120 * crowd + 1e-3), crowd > 0.03],
    ['kidsK', 'children_beach', [5375, 4355], 64 + 10 * Math.log10(20 * crowd + 1e-3), crowd > 0.1],
    ['promK', 'voices_promenade', [5452, 4330], 60 + 10 * Math.log10(80 * crowd + 1e-3), crowd > 0.03],
    ['traffic1', 'traffic_street', w.pier.world(-260, 150 * south), 76 + 10 * Math.log10(traffic), true],   // La Jolla Shores Dr, position estimated
    ['traffic2', 'traffic_street', w.pier.world(-240, -250 * south), 74 + 10 * Math.log10(traffic), true],
    ['surfbed', 'surf_bed_silverstrand', null, 0, true],
  ];
  G.bedPos = {};
  for (const [k, clipId, pos0, Lc, on] of beds) {
    const c = cl[clipId]; if (!c) continue;
    let pos = pos0 ? [pos0[0], w.groundH(pos0[0], pos0[1]) + 1.2, pos0[1]] : null;
    let amp;
    if (k === 'surfbed') {   // the real San Diego surf bed at low gain under the synthesis, at the nearest far sector (texture)
      const s = G.slot[NWIN + 2]; pos = s.last || [L[0], lev, L[2] - 60];
      amp = clipAmp(c, bolinL30(snap.H) - 14 + 20 * Math.log10(30));
    } else amp = clipAmp(c, Lc);
    G.bedPos[k] = pos;
    const B = G.beds[k] = G.beds[k] || { next: t };
    if (on && t >= B.next - 0.05) {
      const dur = 6 + 6 * rnd(), off = rnd() * Math.max(0.1, c.buf.duration - dur - 0.2);
      voice(G, c, { t, off, dur, fade: 1.5, rate: 0.97 + 0.06 * rnd(), amp, pos, vel: [0, 0, 0], t0: t, kind: 'bed', bed: k, group: k === 'surfbed' ? 'surf' : /traffic/.test(k) ? 'town' : 'people' });
      B.next = t + dur - 1.5;
    }
  }
  // aircraft: a pass every few minutes by day [rate estimate]; the clip's own loudest moment at the closest approach
  const air = [['jet_sandiego', 0.5, 1200], ['jet_military', 0.2, 900], ['prop_plane', 0.2, 500], ['helicopter', 0.1, 300]];
  const dayK = smooth(6.5, 8, hr) * (1 - smooth(22, 23.5, hr)) + 0.1;
  if (due('aircraft', dayK / 300) || snap.forceAircraft) {
    snap.forceAircraft = false;
    let u = rnd(), sel = air[0]; for (const a of air) { if ((u -= a[1]) < 0) { sel = a; break; } }
    const c = cl[sel[0]];
    if (c) {
      const alt = sel[2] * (0.6 + 0.8 * rnd()), ang = rnd() * 2 * Math.PI, sp = sel[0] === 'helicopter' ? 50 : sel[0] === 'prop_plane' ? 60 : 110, dur = c.buf.duration;
      const off = 300 * (rnd() - 0.5), dir = [Math.cos(ang), 0, Math.sin(ang)], nrm = [-dir[2], 0, dir[0]];
      const half = dur / 2, start = [L[0] + nrm[0] * off - dir[0] * sp * half, lev + alt, L[2] + nrm[2] * off - dir[2] * sp * half];
      const rmin = Math.hypot(off, alt);
      voice(G, c, { t, off: 0, dur: dur - 0.05, fade: 0.8, rate: 1, amp: clipAmp(c, 60 + 20 * Math.log10(1000)) * 1, pos: start, vel: [dir[0] * sp, 0, dir[2] * sp], t0: t, kind: 'air', rmin, group: 'town' });
    }
  }
}
// (v2) move, attenuate, filter, Doppler: every voice (v1 layers and the scape), after both have scheduled theirs
function moveVoices(G, snap, t, under, occ, dist) {
  const w = snap.w, L = snap.cam.pos, lev = snap.lev;
  G.voices = G.voices.filter((v) => v.end > t);
  for (const v of G.voices) {
    const age = t - v.t0, p = v.kind === 'bed' ? (G.bedPos[v.bed] || v.pos) : [v.pos[0] + v.vel[0] * age, v.pos[1] + v.vel[1] * age, v.pos[2] + v.vel[2] * age];
    const d = Math.max(dist(p), 1), o = occ(p);
    let g = 1 / d;
    if (v.kind === 'air') g = v.rmin / d / v.rmin;   // the recording already holds the pass; this adds the distance change
    const rf = reflection(L, p, Math.max(lev, w.groundH(L[0], L[2])), lev);
    v.c.set(p, g * o.g * (1 - 0.97 * under) * (v.kf ? v.kf() : refr(G, p, L)) * gm(v.group), Math.min(o.lp, airCut(d) * 1.55), t, v.kind === 'bed' ? null : rf);   // (kf: a scape bed's own level, refraction included)
    if (v.kind === 'air' || v.kind === 'gull') {   // Doppler: rate = c / (c + dr/dt)
      const rd = v.lastD !== undefined ? (d - v.lastD) / Math.max(t - v.lastT, 1e-3) : 0; v.lastD = d; v.lastT = t;
      v.src.playbackRate.setTargetAtTime((v.rate ?? 1) * C_AIR / (C_AIR + clamp(rd, -150, 150)), t, 0.1);
    }
  }
}

// (v125) the 3D birds (walk/birds.js): a wing whoosh on each downstroke of a pelican flapping within 25 m, and the
// splash of a plunge dive. Both synthesised once (shaped noise), levels [estimates]: whoosh 60 dB at 1 m, splash 88 dB
// at 1 m, the splash's level scaled by nothing yet (entry speed is not in the readback).
// (v126) weather beds (datasets/sound_inventory.json rain_on_sand, rain_on_water, rain_on_shell, rain_light /
// rain_heavy (roofs), rain_drizzle, wind_sand; wind_santa_ana drives the worklet's wind below): unlooped noise or a
// Poisson click train through each surface's filter, the level set from the weather each update. Spectra as the
// inventory gives them; levels inside its dB(A) ranges by rain rate, all estimates (the inventory's own basis).
function wxBeds(ctx, G) {
  // (round 2) the noise comes from worklet.js's 'walk-noise' node, one independent unlooped output per bed. v1 looped one
  // shared 4 s buffer (and a 4 s click buffer for the shell), so every bed repeated every 4 s and all seven were the same
  // noise at different offsets; the storm render's top octave correlated 0.82 with itself 4 s later.
  // Drop impacts on the shell: a decaying burst, a little of the shell's ring at 900 Hz, 300 a second [modal shape, estimate]
  const ch = ['w', 'w', 'w', { clicks: 300, ring: 0.5, f: 900 }, 'w', 'w', 'w'];
  const nz = new AudioWorkletNode(ctx, 'walk-noise', { numberOfInputs: 0, numberOfOutputs: ch.length, outputChannelCount: ch.map(() => 1), processorOptions: { ch, seed: 0x1234567 } });
  let i = 0;
  const bed = (filt) => {
    const o = ctx.createGain(); nz.connect(o, i++); let x = o;
    const fs = filt.map(([type, f, Q]) => { const b = ctx.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = Q; x.connect(b); x = b; return b; });
    const g = ctx.createGain(); g.gain.value = 0; x.connect(g); g.connect(G.air);
    return { g, f: fs };
  };
  return {
    sand: bed([['bandpass', 700, 0.5], ['lowpass', 2000, 0.7]]),
    water: bed([['bandpass', 13000, 1.2]]),
    waterL: bed([['bandpass', 5000, 0.8]]),
    shell: bed([['highpass', 300, 0.7], ['peaking', 900, 2]]),
    roof: bed([['bandpass', 1500, 0.6], ['lowpass', 5000, 0.7]]),
    drizzle: bed([['highpass', 7000, 0.6]]),
    sandBlow: bed([['bandpass', 7000, 0.7]]),
  };
}
// the beds from window.__walk.wx.audio: a: 0..1 how much of the listener's surround is that surface
function wxBedsUpdate(G, w, t, under, L, lev) {
  const B = G.wxb, X = w.wx && w.wx.audio; if (!B || !X) return;
  // (v2) 3 dB less while the recorded rain textures (scape.js) play, so the two halves together stay inside the inventory's range
  const rec = G.rainRec ? -3 : 0;
  const R = X.rain || 0, Dm = X.Dm || 1, set = (b, db, on, own) => b.g.gain.setTargetAtTime(on > 0 ? Math.sqrt(db2p(db + (own ? 0 : rec) - REF)) * on * (1 - under) * gm('rain') : 0, t, 0.3);
  const dB = (lo, hi) => lo + (hi - lo) * clamp(Math.log10(Math.max(R, 0.01) / 0.3) / Math.log10(100 / 0.3), 0, 1);   // the inventory's range over 0.3 .. 100 mm/h
  const gnd = w.groundH(L[0], L[2]), overSea = clamp((lev - gnd + 0.5) / 2, 0, 1), height = clamp(1 - (L[1] - Math.max(gnd, lev)) / 60, 0, 1);
  const rainOn = R > 0.05 && X.drizzle <= 0 ? 1 : 0;
  set(B.sand, dB(30, 55), rainOn * (1 - 0.6 * overSea) * height);
  B.sand.f[1].frequency.setTargetAtTime(2000 + 4000 * (1 - X.sandDry), t, 0.5);   // wet sand rings brighter, dry sand absorbs the highs
  // the sea: small drops' bubble peak near 15 kHz (Nystuen), the big drops' 2-10 kHz ring; the sea is always in earshot of the beach
  const big = clamp((Dm - 1.2) / 1.5, 0, 1);
  set(B.water, dB(35, 60), rainOn * (1 - big) * (0.45 + 0.55 * overSea) * height);
  set(B.waterL, dB(38, 65), rainOn * big * (0.45 + 0.55 * overSea) * height);
  // the shell: the robot's own, close to the ear when the camera follows it (third person, 3 m)
  const bot = w.bot, dBot = Math.hypot(bot.x - L[0], bot.y - L[1], bot.z - L[2]);
  set(B.shell, dB(35, 60) - 20 * Math.log10(Math.max(dBot, 1)), rainOn * (bot.wet ? 0 : 1), true);
  // roofs and paving: the town behind the beach, heard from the beach a little and in the streets fully
  // (v2) inland by distance from the still waterline (the far line's shore points), not by x: v1 compared x with the pier
  // base's x, which put Kellogg Park and the Village (west of x 5702) on the beach and the bluff top in town
  let dSh = 1e9; for (const p of G.far || []) if (p.sh) dSh = Math.min(dSh, Math.hypot(p.sh.x - L[0], p.sh.z - L[2]));
  const inTown = clamp((dSh - 150) / 150, 0, 1);
  set(B.roof, dB(35, 62), rainOn * (0.15 + 0.85 * inTown) * height);
  // drizzle: very faint hiss, the bubble peak on the water
  set(B.drizzle, 25 + 10 * clamp(X.drizzle / 0.5, 0, 1), X.drizzle > 0 ? 1 : 0, true);
  // blowing sand: above the saltation threshold (about 7 m/s at 10 m on dry sand) and only dry, near the ground
  const salt = clamp((X.wind - 7) / 6, 0, 1) * X.sandDry * clamp(1 - (L[1] - gnd) / 4, 0, 1) * (1 - overSea);
  set(B.sandBlow, 35 + 20 * salt, salt > 0.01 ? 1 : 0, true);
}
// (v127) thunder: each new flash in storm.js's queue becomes a buffer from its channel (storm.js thunderSynth: the
// pieces' arrival times at 343 m/s, the clap and the rumble, air absorption, the echoes), started when its first sound
// reaches the listener; heard from the channel's middle (direction only, the distance is in the buffer)
function thunder(G, w, t, L, under) {
  const q = w.storm && w.storm.thunderQ; if (!q || !q.length) return;
  G.thSeen = G.thSeen || 0;
  for (const ev of q) {
    if (ev.id <= G.thSeen) continue;
    G.thSeen = ev.id; G.thLast = t;
    const T = w.wx?.cur?.air ?? 15, RH = w.wx?.cur?.rh ?? 85;
    const th = thunderSynth(ev, [L[0], L[1], L[2]], G.ctx.sampleRate, T, RH, REF);
    if (!th) continue;
    // (v2) the mix under thunder: a near stroke peaks at 100-128 dB SPL, 8-36 dB over REF + 0 dBFS. The clap is compressed
    // in its own buffer to a ceiling (THC, digital) with a 5 ms attack and 400 ms release, and the rest of the scene is
    // ducked by half of that gain reduction in dB (at most 9 dB), so the thunder keeps its place over the surf without
    // the master limiter pumping everything. The rumble below the ceiling passes untouched.
    const duck = compressThunder(th.buf, G.ctx.sampleRate);
    const b = G.ctx.createBuffer(1, th.buf.length, G.ctx.sampleRate); b.copyToChannel(th.buf, 0);
    const src = G.ctx.createBufferSource(); src.buffer = b;
    const g = G.ctx.createGain(); g.gain.value = (1 - 0.9 * under) * gm('thunder');
    const pan = G.ctx.createPanner(); Object.assign(pan, { panningModel: 'HRTF', distanceModel: 'linear', rolloffFactor: 0, refDistance: 1, maxDistance: 1e5 });
    const d = [th.at[0] - L[0], th.at[1] - L[1], th.at[2] - L[2]], dl = Math.hypot(...d) || 1;
    if (pan.positionX) { pan.positionX.value = L[0] + d[0] / dl * 50; pan.positionY.value = L[1] + d[1] / dl * 50; pan.positionZ.value = L[2] + d[2] / dl * 50; }
    src.connect(g); g.connect(pan); pan.connect(G.thBus);
    const late = Math.max(0, (performance.now() - ev.wall) / 1000);
    const at = Math.max(0, th.delay - late);
    src.start(t + at, Math.max(0, late - th.delay));
    if (duck && gm('thunder')) { const t1 = t + at, skip = Math.max(0, late - th.delay), k0 = Math.floor(skip * duck.rate), cv = duck.curve.subarray(k0);
      if (cv.length > 2) { try { G.duck.gain.cancelScheduledValues(t1); G.duck.gain.setValueAtTime(1, t1); G.duck.gain.setValueCurveAtTime(cv, t1 + 1e-3, cv.length / duck.rate); } catch (e) { A.log.push('duck: ' + e); } }
      A.duckMinDb = Math.min(A.duckMinDb ?? 0, +(20 * Math.log10(Math.min(...cv))).toFixed(1)); }
    A.log.push(`thunder ${ev.kind} ${(th.rmin / 1000).toFixed(1)} km, ${th.peakDb.toFixed(0)} dB, in ${at.toFixed(1)} s`); if (A.log.length > 40) A.log.shift();
  }
}
// the thunder clap's ceiling and the duck curve (100 Hz) for the scene; changes buf in place
const THC = 0.5;   // digital ceiling of the thunder bus (REF - 6 dB = 86 dB SPL at full volume) [mix choice]
function compressThunder(x, fs) {
  const hop = Math.round(fs / 100), n = Math.ceil(x.length / hop), env = new Float32Array(n);
  for (let k = 0; k < n; k++) { let m = 0; for (let i = k * hop; i < Math.min(x.length, (k + 1) * hop); i++) m = Math.max(m, Math.abs(x[i])); env[k] = m; }
  const g = new Float32Array(n), aA = 1 - Math.exp(-1 / (0.005 * 100)), aR = 1 - Math.exp(-1 / (0.4 * 100));
  let y = 1, any = false;
  for (let k = 0; k < n; k++) { const want = Math.min(1, THC / Math.max(env[Math.min(n - 1, k + 1)], env[k], 1e-9)); y += (want < y ? aA : aR) * (want - y); g[k] = y; if (y < 0.999) any = true; }
  if (!any) return null;
  for (let i = 0; i < x.length; i++) { const u = i / hop, k = Math.min(n - 1, Math.floor(u)), k1 = Math.min(n - 1, k + 1), f = u - k; x[i] *= g[k] * (1 - f) + g[k1] * f; }
  const curve = new Float32Array(n + 40); for (let k = 0; k < curve.length; k++) { const gg = k < n ? g[k] : 1 - (1 - g[n - 1]) * Math.exp(-(k - n) / 10); curve[k] = Math.max(Math.pow(10, -9 / 20), Math.sqrt(gg)); }
  return { curve, rate: 100 };
}
function synthClip(ctx, dur, fn) {
  const n = Math.round(dur * ctx.sampleRate), b = ctx.createBuffer(1, n, ctx.sampleRate), d = b.getChannelData(0);
  let s = 0x2545f491, lp1 = 0, lp2 = 0, ss = 0; const nz = () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 2147483648 - 1; };
  for (let i = 0; i < n; i++) { const t = i / ctx.sampleRate; const v = fn(t, nz(), (x, k) => (lp1 += k * (x - lp1)), (x, k) => (lp2 += k * (x - lp2))); d[i] = v; ss += v * v; }
  return { buf: b, rms: 10 * Math.log10(ss / n + 1e-12), grains: [[0, dur]] };
}
function birdSounds(G, snap, t, L) {
  const B = snap.w.birds; if (!B?.readback) return;
  const ctx = G.ctx;
  if (!G.whoosh) {
    // a downstroke: band-limited noise (about 150-900 Hz), a soft swell and fall over 0.2 s
    G.whoosh = synthClip(ctx, 0.22, (t, x, lpA, lpB) => { const a = lpA(x, 0.12), b = lpB(x, 0.02); return (a - b) * Math.sin(Math.PI * Math.min(t / 0.22, 1)) ** 2; });
    // a plunge: the impact's crack, then a bubbly, lowpassed wash decaying over half a second, a few drops
    G.splash = synthClip(ctx, 0.9, (t, x, lpA) => { const imp = x * Math.exp(-t / 0.012); const wash = lpA(x, 0.18) * Math.exp(-t / 0.22) * 2.5; const drop = Math.sin(2 * Math.PI * (1400 + 900 * Math.sin(t * 37)) * t) * Math.exp(-((t * 7) % 1) * 30) * 0.15 * Math.exp(-t / 0.4); return imp + wash + drop; });
    G.lastSplash = performance.now();
  }
  G.birdNext = G.birdNext || {};
  // the nearest flapping pelicans (two at most): one whoosh per wingbeat (2.7 Hz)
  const near = B.birdsNear(L, 25, 0).filter((b) => b.flap > 0.5 && b.mode !== 3 && b.mode !== 4).sort((a, b) => Math.hypot(...a.p.map((v, k) => v - L[k])) - Math.hypot(...b.p.map((v, k) => v - L[k]))).slice(0, 2);
  for (const b of near) {
    if ((G.birdNext[b.i] ?? 0) > t) continue;
    G.birdNext[b.i] = t + 1 / 2.7;
    voice(G, G.whoosh, { t, off: 0, dur: 0.22, fade: 0.01, rate: 0.9 + 0.2 * rnd(), amp: clipAmp(G.whoosh, 44 + 3 * (rnd() - 0.5)), pos: b.p, vel: b.v, t0: t, kind: 'gull', group: 'life' });   // (v2: 44 dB at 1 m = 30 at 5 m, the inventory's 20-40; v1 had 60)
  }
  // splashes since the last look
  for (const e of B.events) {
    if (e.kind !== 'splash' || e.t <= (G.lastSplash ?? 0)) continue;
    G.lastSplash = e.t;
    if (Math.hypot(e.p[0] - L[0], e.p[2] - L[2]) > 400) continue;
    voice(G, G.splash, { t, off: 0, dur: 0.88, fade: 0.003, rate: 0.92 + 0.16 * rnd(), amp: clipAmp(G.splash, 86), pos: e.p, vel: [0, 0, 0], t0: t, kind: 'bed2', group: 'life' });   // (v2: 60 dB at 20 m, the middle of the inventory's 50-70)
  }
}

// ------------------------------------------------------------------ live crests from the surf window
async function pollCrests(G) {
  const w = W(); if (!w?.surf?.on || !w.surf.readBrk) return null;
  const L = await w.surf.readBrk();
  const list = [], thumps = [];
  G.colTau = G.colTau || new Map();
  for (const r of L) {
    if (r.slot !== 0 && r.w < 0.3) continue;
    let td = 0.6; try { const v = w.surf.AT.profiles[w.surf.profOf(r.k)].t_td; if (Number.isFinite(v) && v > 0.05) td = v; } catch (e) { }
    if (![r.tau, r.Hs, r.w, r.xz?.[0], r.xz?.[1], r.yt].every(Number.isFinite)) continue;
    r.ttd = td; list.push(r);
    // plunging lip landing: the column's phase crosses the touchdown time
    const key = r.i * 2 + r.slot, prev = G.colTau.get(key);
    if (prev !== undefined && prev < td && r.tau >= td && r.i % 40 === 0) thumps.push({ i: r.i, Hs: r.Hs, xz: r.xz, w: Math.min(1, r.w) });
    G.colTau.set(key, r.tau);
  }
  return { n: list.length, list, thumps };
}

// ------------------------------------------------------------------ snapshot of the walk
function snapshot(G) {
  const w = W(), cam = w.cam, bot = w.bot, st = w.state;
  const lev = w.waterH(cam.pos[0], cam.pos[2]);
  return { w, cam, bot, state: st, lev: stillLevel(w),
    H: Math.hypot(w.swells?.[0]?.H ?? 0.8, w.swells?.[1]?.H ?? 0), T: w.swells?.[0]?.T ?? 12, simTime: st.simTime,
    underK: Math.max(cam.underK ?? 0, cam.pos[1] < lev - 0.05 ? 1 : 0), depthHere: Math.max(0.3, lev - w.groundH(cam.pos[0], cam.pos[2])), crests: G.crests };
}
// the still level: the surf env's lev (tide) if exposed, else the average of the surface far offshore
function stillLevel(w) { try { return w.surfEnv().lev; } catch (e) { return w.state.tide ?? 0.8; } }

// ------------------------------------------------------------------ live start, mute, slider
let G = null, polling = false;
async function start() {
  if (A.started) return; A.started = true;
  try {
    const ctx = new AudioContext({ latencyHint: 'interactive', sampleRate: 48000 });
    G = await build(ctx); A.G = G; await ctx.resume();
    const loop = () => {
      if (W() && !A.paused) {
        try {
          if (!polling && (A.frames % 12 === 0)) { polling = true; pollCrests(G).then((c) => { if (c) { const old = G.crests; if (old && old.thumps.length) c.thumps.push(...old.thumps); G.crests = c; } }).catch(() => { }).finally(() => { polling = false; }); }
          update(G, snapshot(G), ctx.currentTime); A.frames++;
        } catch (e) { if (A.log.length < 20) A.log.push(String(e && e.stack || e)); }
      }
      requestAnimationFrame(loop);
    };
    loop();
    status();
  } catch (e) { A.log.push('start failed: ' + (e && e.stack || e)); A.started = false; }
}
// (v124) the walk's auto-pause: the context suspends with the render loop and resumes with it
A.pause = (on) => { A.paused = !!on; if (G) { if (on) G.ctx.suspend().catch(() => { }); else G.ctx.resume().catch(() => { }); } };
function status() { const s = document.getElementById('audS'); if (s) s.textContent = !A.started ? 'click to start' : A.muted ? 'muted (M)' : 'on (M mutes)'; }
function setVol() { if (G) G.master.gain.setTargetAtTime(A.muted ? 0 : A.vol, G.ctx.currentTime, 0.05); status(); }
function ui() {
  const panel = document.getElementById('panel'); if (!panel || document.getElementById('audVol')) return;
  const lab = document.createElement('label');
  lab.innerHTML = 'Sound <input id="audVol" type="range" min="0" max="1" step="0.01"><span id="audS" class="val" style="min-width:70px">click to start</span>';
  panel.insertBefore(lab, panel.querySelector('.help'));
  const r = document.getElementById('audVol'); r.value = A.vol;
  r.oninput = () => { A.vol = +r.value; if (!A.started) start(); setVol(); };
  credits(panel);
}
// sound credits in the Esc panel, from clips.json: CC BY and CC BY-SA need visible attribution once the walk is public
async function credits(panel) {
  try {
    const man = await (await fetch(BASE + 'clips.json', { cache: 'no-store' })).json();
    const d = document.createElement('details'); d.id = 'audCredits'; d.style.cssText = 'font-size:11px;opacity:.8;margin:4px 0';
    const s = document.createElement('summary'); s.textContent = 'Sound credits'; d.appendChild(s);
    for (const c of man.clips) {
      const p = document.createElement('div'), a = document.createElement('a');
      a.href = c.source; a.target = '_blank'; a.rel = 'noopener'; a.textContent = c.id.replace(/_/g, ' ');
      // (round 2) the licence as a link: CC BY 3.0 and BY-SA 3.0 (section 4) ask for the licence's URI with the credit
      const m = /CC BY(-SA)? (\d\.\d)/.exec(c.licence), lu = m ? 'https://creativecommons.org/licenses/by' + (m[1] ? '-sa' : '') + '/' + m[2] + '/'
        : /CC0/.test(c.licence) ? 'https://creativecommons.org/publicdomain/zero/1.0/' : /Mark/.test(c.licence) ? 'https://creativecommons.org/publicdomain/mark/1.0/' : '';
      let li = c.licence; if (lu) { li = document.createElement('a'); li.href = lu; li.target = '_blank'; li.rel = 'noopener'; li.textContent = c.licence; }
      p.append(a, ' by ' + c.author + ', ', li, (/SA/.test(c.licence) ? ' (cropped; the crop keeps this licence)' : /BY/.test(c.licence) ? ' (cropped)' : ''));
      d.appendChild(p);
    }
    panel.insertBefore(d, panel.querySelector('.help'));
  } catch (e) { A.log.push('credits: ' + e); }
}
if (new URLSearchParams(location.search).get('audio') !== '0') {
  ui();
  addEventListener('pointerdown', start, { capture: true });
  addEventListener('keydown', (e) => {
    const tg = e.target; if (tg && /^(INPUT|SELECT|TEXTAREA)$/.test(tg.tagName) && tg.id !== 'audVol') return;
    if (e.code === 'KeyM') { A.muted = !A.muted; setVol(); }
    start();
  }, { capture: true });
}

// ------------------------------------------------------------------ offline: calibration, CPU bench, the walk-through WAV
A.K = K; A.REF = REF;
A.calib = async () => {   // RMS of each component at unit parameters (1 s offline each), stored in K
  const fs = 48000, run = async (msg, out, ch = 0) => {
    const oc = new OfflineAudioContext(2, fs * 1.5, fs); await oc.audioWorklet.addModule(BASE + 'worklet.js');
    const n = new AudioWorkletNode(oc, 'walk-audio', { numberOfInputs: 0, numberOfOutputs: 13, outputChannelCount: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2], processorOptions: { init: msg } });
    const g = oc.createGain(); n.connect(g, out); g.connect(oc.destination);
    const b = await oc.startRendering(), d = b.getChannelData(ch); let s = 0; for (let i = fs * 0.5; i < d.length; i++) s += d[i] * d[i]; return Math.sqrt(s / (d.length - fs * 0.5));
  };
  const z = { hiss: 0, roar: 0, plume: 0, fc: 30, lp: 20000 }, sl = (o) => ({ slots: [{ ...z, ...o }] });
  K.hiss = await run(sl({ hiss: 1 }), 0); K.roar = await run(sl({ roar: 1 }), 0); K.plume = await run(sl({ plume: 1 }), 0);
  K.swUp = await run({ swash: { up: 1, back: 0, lp: 20000 } }, 8); K.swBack = await run({ swash: { up: 0, back: 1, lp: 20000 } }, 8);
  K.robot = await run({ robot: { thr: 0.4, sp: 0, servo: 0, near: 0, f0: 100, gain: 1, lp: 20000 } }, 10);
  // wind: 45 dB at 5 m/s (inventory 35-50 dB, estimate) -> the scale passed as wind.g
  K.wind = Math.sqrt(db2p(45 - REF)) / await run({ wind: { v: 5, g: 1, gust: 0, ear: 0 } }, 11);
  return { ...K };
};
A.bench = async (sec = 20) => {   // the worklet alone, every source active, offline: CPU per second of audio
  const fs = 48000, oc = new OfflineAudioContext(2, fs * sec, fs); await oc.audioWorklet.addModule(BASE + 'worklet.js');
  const slots = Array.from({ length: NS }, () => ({ hiss: 1e-3, roar: 1e-3, plume: 1e-3, fc: 30, lp: 8000 }));
  const init = { slots, swash: { up: 1e-3, back: 1e-3, lp: 9000 }, robot: { thr: 0.5, sp: 1, servo: 0.3, near: 0.5, f0: 100, gain: 0.1, lp: 16000 }, wind: { v: 4, g: 1, gust: 0.3, ear: 0.3 }, uw: { on: 1, hf: 1e-3, lf: 0, ev: 1e-3, cut: 150, shrimp: 300, bub: 40 } };
  const n = new AudioWorkletNode(oc, 'walk-audio', { numberOfInputs: 0, numberOfOutputs: 13, outputChannelCount: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2], processorOptions: { init } });
  const m = oc.createChannelMerger(2); for (let i = 0; i < 13; i++) n.connect(m, i, 0); m.connect(oc.destination);
  const t0 = performance.now(); await oc.startRendering(); const ms = performance.now() - t0;
  return { audio_s: sec, wall_ms: +ms.toFixed(0), cpu_pct_one_core: +(ms / (sec * 10)).toFixed(2) };
};
// the walk-through: beach -> under the pier -> dive -> fly, driven through the walk's own controls at a fixed 60 Hz
// step (two draws per 1/30 s audio step), rendered offline so the result does not depend on the machine's speed
A.render = async (sec = 60, outPath = '../../comparisons/walk_audio_v1.wav', still = false) => {
  const w = W(); const fs = 48000, oc = new OfflineAudioContext(2, fs * sec, fs);
  const RG = await build(oc, { offline: true }); RG.master.gain.value = 1;
  w.setRunning(false); window.__fixDt = 1 / 60;
  const keys = w.keys, pw = (a, c) => w.pier.world(a, c), bot = w.bot;
  // the path in the pier frame (a along the pier, c across it), moved each step; heights, modes and the camera are the walk's own
  const KF = still ? [[0, 22, 45], [1e4, 22, 45]] : [[0, 22, 45], [7, 22, 45], [13, 40, 0], [24, 120, 0], [28, 175, 1], [41, 235, 1], [43, 240, 1], [60, 180, 260]];
  const at = (t) => { let k = 0; while (k < KF.length - 2 && t > KF[k + 1][0]) k++; const [t0, a0, c0] = KF[k], [t1, a1, c1] = KF[k + 1], u = clamp((t - t0) / (t1 - t0), 0, 1); return pw(a0 + (a1 - a0) * u, c0 + (c1 - c0) * u); };
  const keysAt = (t) => still ? [] : (t >= 29 && t < 31 ? ['KeyC', 'ShiftLeft'] : t >= 31 && t < 33 ? ['KeyC'] : t >= 43.5 && t < 49.5 ? ['Space', 'ShiftLeft'] : []);
  w.setFly(false); bot.dive = 0; bot.wet = false; { const p = at(0); bot.x = p[0]; bot.z = p[1]; bot.y = 0; bot.vx = bot.vz = 0; }
  const step = 1 / 30, track = [];
  let frames = 0, drawMs = 0;
  const tick = async (k) => {
    const t = k * step;
    for (const c of ['KeyW', 'KeyC', 'Space', 'ShiftLeft']) keys[c] = false;
    for (const c of keysAt(t)) keys[c] = true;
    if (!still && t >= 42 && !bot.fly) w.setFly(true);
    const p = at(t), q = at(t + 0.5), look = t < 7 || still ? pw(220, 45) : q;
    bot.vx = (q[0] - p[0]) / 0.5; bot.vz = (q[1] - p[1]) / 0.5; bot.x = p[0]; bot.z = p[1];
    const yw = Math.atan2(look[0] - p[0], -(look[1] - p[1]));
    if (Math.hypot(look[0] - p[0], look[1] - p[1]) > 0.5) w.cam.yaw += Math.atan2(Math.sin(yw - w.cam.yaw), Math.cos(yw - w.cam.yaw)) * (k === 0 ? 1 : 0.08);
    const d0 = performance.now(); w.draw(); w.draw(); drawMs += performance.now() - d0; frames += 2;
    if (k % 6 === 0) { const c = await pollCrests(RG); if (c) { if (RG.crests?.thumps.length) c.thumps.push(...RG.crests.thumps); RG.crests = c; } }
    const sn = snapshot(RG); if (!still && Math.abs(t - 46) < step / 2) sn.forceAircraft = true; if (t > 1 && t < 12) sn.forceGulls = true;
    update(RG, sn, t);
    if (RG.pending) await RG.pending;
    if (k % 15 === 0) track.push({ t: +t.toFixed(1), mode: bot.mode, x: +bot.x.toFixed(1), y: +bot.y.toFixed(1), z: +bot.z.toFixed(1), camY: +w.cam.pos[1].toFixed(1), ...A.last });
  };
  const n = Math.round(sec / step);
  const t0 = performance.now();
  for (let k = 0; k < n; k++) oc.suspend(k * step).then(async () => { try { await tick(k); } catch (e) { A.log.push('render ' + k + ': ' + (e && e.stack || e)); } oc.resume(); });
  const buf = await oc.startRendering();
  const wall = performance.now() - t0;
  delete window.__fixDt; for (const c of ['KeyW', 'KeyC', 'Space', 'ShiftLeft']) keys[c] = false; w.setRunning(true);
  const r = outPath ? await fetch(new URL(outPath, BASE).href, { method: 'PUT', body: wav16(buf) }) : { status: 'not saved' };
  A.renderBuf = buf;
  return { put: r.status, wall_ms: +wall.toFixed(0), draw_ms: +drawMs.toFixed(0), frames, track, stats: wavStats(buf) };
};
// (v132) the demo video's sound: an offline render whose every 1/fps step first runs the caller's frame (it moves the
// camera, steps the walk and encodes the picture), then hears that state; opts(t) may force gulls or an aircraft
A.renderWith = async (sec, frame, { fps = 30, opts = null } = {}) => {
  seed = 0x1234567;   // (v2) the same event schedule every render, so stems of one scene line up
  const fs = 48000, oc = new OfflineAudioContext(2, Math.round(fs * sec), fs);
  const RG = await build(oc, { offline: true }); RG.master.gain.value = 1;
  const step = 1 / fps, n = Math.round(sec * fps);
  const tick = async (k) => {
    const t = k * step; await frame(k, t);
    if (k % 6 === 0) { const c = await pollCrests(RG); if (c) { if (RG.crests?.thumps.length) c.thumps.push(...RG.crests.thumps); RG.crests = c; } }
    const sn = snapshot(RG); if (opts) Object.assign(sn, opts(t) || {});
    update(RG, sn, t); if (RG.pending) await RG.pending;
  };
  for (let k = 0; k < n; k++) oc.suspend(k * step).then(async () => { try { await tick(k); } catch (e) { A.log.push('renderWith ' + k + ': ' + (e && e.stack || e)); } oc.resume(); });
  const buf = await oc.startRendering();
  return { buf, wav: wav16(buf), stats: wavStats(buf) };
};
function wav16(b) {
  const n = b.length, ch = b.numberOfChannels, buf = new ArrayBuffer(44 + n * ch * 2), v = new DataView(buf), s = (o, t) => { for (let i = 0; i < t.length; i++) v.setUint8(o + i, t.charCodeAt(i)); };
  s(0, 'RIFF'); v.setUint32(4, 36 + n * ch * 2, true); s(8, 'WAVE'); s(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, ch, true);
  v.setUint32(24, b.sampleRate, true); v.setUint32(28, b.sampleRate * ch * 2, true); v.setUint16(32, ch * 2, true); v.setUint16(34, 16, true); s(36, 'data'); v.setUint32(40, n * ch * 2, true);
  const d = [...Array(ch)].map((_, i) => b.getChannelData(i));
  for (let i = 0, o = 44; i < n; i++) for (let c = 0; c < ch; c++, o += 2) v.setInt16(o, Math.max(-32767, Math.min(32767, Math.round(d[c][i] * 32767))), true);
  return buf;
}
function wavStats(b) {   // RMS dBFS per 5 s, peak, NaN check
  const d = b.getChannelData(0), fs = b.sampleRate, out = []; let pk = 0, nan = 0;
  for (let s = 0; s < d.length; s += fs * 5) { let q = 0; const e = Math.min(d.length, s + fs * 5); for (let i = s; i < e; i++) { const x = d[i]; if (x !== x) nan++; q += x * x; pk = Math.max(pk, Math.abs(x)); } out.push(+(10 * Math.log10(q / (e - s) + 1e-12)).toFixed(1)); }
  return { rms5s: out, peak: +pk.toFixed(3), nan };
}

// per-wave level change, Osborne Head's method (Dallas and Tollefsen): 0.4 s frames every 0.2 s, band levels; for each wave
// the rise from the minimum before it to its peak. Bands: 50 Hz (1/3 octave) and above 1 kHz
A.modulation = async (buf, T) => {
  const band = async (type, f, Q) => { const oc = new OfflineAudioContext(1, buf.length, buf.sampleRate), s = oc.createBufferSource(); s.buffer = buf;
    const b = oc.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = Q; const b2 = oc.createBiquadFilter(); b2.type = type; b2.frequency.value = f; b2.Q.value = Q;
    s.connect(b); b.connect(b2); b2.connect(oc.destination); s.start(); return (await oc.startRendering()).getChannelData(0); };
  const lev = (x) => { const fs = buf.sampleRate, N = Math.round(0.4 * fs), H = Math.round(0.2 * fs), out = [];
    for (let i = 0; i + N <= x.length; i += H) { let s = 0, ws = 0; for (let k = 0; k < N; k++) { const w = 0.5 - 0.5 * Math.cos(2 * Math.PI * k / N); s += w * x[i + k] * x[i + k]; ws += w; } out.push(10 * Math.log10(s / ws + 1e-20)); } return out; };
  const rises = (L) => { const m = Math.round(T / 0.2 / 2), r = [];
    for (let i = m; i < L.length - m; i++) { let pk = true; for (let k = i - m; k <= i + m; k++) if (L[k] > L[i]) { pk = false; break; } if (!pk) continue;
      let mn = 1e9; for (let k = Math.max(0, i - 2 * m); k < i; k++) mn = Math.min(mn, L[k]); r.push(+(L[i] - mn).toFixed(1)); }
    return r; };
  const l50 = lev(await band('bandpass', 50, 4.3)), l1k = lev(await band('highpass', 1000, 0.7));
  const r50 = rises(l50), r1k = rises(l1k), mean = (a) => (a.length ? +(a.reduce((x, y) => x + y, 0) / a.length).toFixed(1) : null);
  return { T, waves50: r50.length, rise50: mean(r50), rise1k: mean(r1k), r50, r1k, target: '12 dB at 50 Hz, 6-7 dB above 1 kHz (Dallas and Tollefsen, Osborne Head)' };
};
