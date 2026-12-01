// Walk audio worklet (v1, 5 Nov): every synthesised source of the walk in one AudioWorkletProcessor.
// No noise tables: all noise comes from a xorshift128 generator (period 2^128 - 1), so nothing loops (the bench's
// crowd table repeated every 10.9 s). Parameters arrive from engine.js about 30 times a second and are ramped
// linearly over each 128-sample block.
// Outputs (mono unless said): 0-7 surf line slots, 8 swash, 9 pile slap, 10 robot, 11 wind (stereo), 12 under water (stereo).
const NS = 8, TAU = 2 * Math.PI;
const sq = (x) => (x > 0 ? Math.sqrt(x) : 0);   // (ramps can end a hair below zero)

let s0 = 0x9e3779b9 | 0, s1 = 0x243f6a88 | 0, s2 = 0xb7e15162 | 0, s3 = 0x7f4a7c15 | 0;
function u32() { let t = s3; const s = s0; s3 = s2; s2 = s1; s1 = s; t ^= t << 11; t ^= t >>> 8; s0 = t ^ s ^ (s >>> 19); return s0 >>> 0; }
const rnd = () => u32() / 4294967296;
const wn = () => (u32() / 2147483648) - 1;   // white, uniform in [-1, 1), variance 1/3
const WN = sq(3);                     // to unit variance

class BQ {   // RBJ biquad, transposed direct form II
  constructor() { this.b0 = 1; this.b1 = 0; this.b2 = 0; this.a1 = 0; this.a2 = 0; this.z1 = 0; this.z2 = 0; }
  set(type, f, Q, fs) {
    f = Math.min(Math.max(f, 5), fs * 0.45);
    const w = TAU * f / fs, c = Math.cos(w), al = Math.sin(w) / (2 * Q), a0 = 1 + al;
    if (type === 'lp') { this.b0 = (1 - c) / 2 / a0; this.b1 = (1 - c) / a0; this.b2 = this.b0; }
    else if (type === 'hp') { this.b0 = (1 + c) / 2 / a0; this.b1 = -(1 + c) / a0; this.b2 = this.b0; }
    else { this.b0 = al / a0; this.b1 = 0; this.b2 = -al / a0; }   // band-pass, 0 dB peak
    this.a1 = -2 * c / a0; this.a2 = (1 - al) / a0; return this;
  }
  run(x) { const y = this.b0 * x + this.z1; this.z1 = this.b1 * x - this.a1 * y + this.z2; this.z2 = this.b2 * x - this.a2 * y; return y; }
}
class OP {   // one-pole low-pass
  constructor() { this.a = 1; this.y = 0; }
  set(f, fs) { this.a = 1 - Math.exp(-TAU * Math.min(f, fs * 0.45) / fs); return this; }
  run(x) { this.y += this.a * (x - this.y); return this.y; }
}
// a pool of Minnaert bubbles: each a damped sinusoid y = A e^{-beta t} sin(2 pi f t), f = 3.26 / r (r in m, at 1 atm),
// damping from van den Doel's (2005) fit beta = 0.043 f + 0.0014 f^1.5; radii drawn from Deane and Stokes (2002):
// r^-3/2 below the Hinze scale (1 mm), r^-10/3 above, 0.2-5 mm unless a range is given.
function sampleR(lo, hi) {
  const aH = 1e-3, s1 = -1.5, s2 = -10 / 3, seg = (a, b, s) => (Math.pow(b, s + 1) - Math.pow(a, s + 1)) / (s + 1);
  const L = Math.max(lo, 2e-4), H = Math.min(hi, 5e-3);
  const w1 = L < aH ? seg(L, Math.min(aH, H), s1) : 0, w2 = H > aH ? Math.pow(aH, s1 - s2) * seg(Math.max(aH, L), H, s2) : 0;
  const inv = (a, b, s, u) => Math.pow(Math.pow(a, s + 1) + u * (Math.pow(b, s + 1) - Math.pow(a, s + 1)), 1 / (s + 1));
  return rnd() * (w1 + w2) < w1 ? inv(L, Math.min(aH, H), s1, rnd()) : inv(Math.max(aH, L), H, s2, rnd());
}
class Bubbles {   // only live bubbles are run (swap-removed when they have rung down 60 dB)
  constructor(n, fs) { this.n = n; this.fs = fs; this.c = new Float64Array(n); this.s = new Float64Array(n); this.y1 = new Float64Array(n); this.y2 = new Float64Array(n); this.a0 = new Float64Array(n); this.na = 0; this.acc = 0; this.k = 0; }
  spawn(amp, lo, hi, rise) {
    const k = this.na < this.n ? this.na++ : (u32() % this.n);
    const r = sampleR(lo, hi), f = Math.min(3.26 / r * (rise || 1), this.fs * 0.45), b = 0.043 * f + 0.0014 * Math.pow(f, 1.5);
    const w = TAU * f / this.fs, e = Math.exp(-b / this.fs);
    this.c[k] = 2 * e * Math.cos(w); this.s[k] = e * e;
    const A = amp * (r / 1e-3) * (0.5 + rnd());   // initial amplitude ~ radius (the bench's rule)
    this.y1[k] = A * Math.sin(w); this.y2[k] = 0; this.a0[k] = Math.abs(A) * 1e-3 + 1e-9;
  }
  // rate in bubbles per second; returns one sample
  run(rate, amp, lo, hi) {
    if (rate > 0) { this.acc += rate / this.fs; while (this.acc > rnd() * 2) { this.acc -= 1; this.spawn(amp, lo, hi); } }
    let y = 0; const na = this.na, c = this.c, s = this.s, y1 = this.y1, y2 = this.y2;
    for (let i = 0; i < na; i++) { const v = c[i] * y1[i] - s[i] * y2[i]; y2[i] = y1[i]; y1[i] = v; y += v; }
    if ((++this.k & 63) === 0) for (let i = this.na - 1; i >= 0; i--) if (Math.abs(y1[i]) + Math.abs(y2[i]) < this.a0[i]) { const l = --this.na; c[i] = c[l]; s[i] = s[l]; y1[i] = y1[l]; y2[i] = y2[l]; this.a0[i] = this.a0[l]; }
    return y;
  }
}
// a parameter ramped over the block: p.v is the value now, p.t the target from the last message
const P = (v) => ({ v, t: v, d: 0 });
const ramp = (p, n) => { if (!(p.t === p.t) || !isFinite(p.t)) p.t = 0; if (!(p.v === p.v)) p.v = 0; p.d = (p.t - p.v) / n; };
const fin = (x, d = 0) => (Number.isFinite(x) ? x : d);

class Surf {   // one line slot: spilling hiss, bore roar, plume rumble, plunging thumps, air absorption
  constructor(fs) {
    this.fs = fs; this.hiss = P(0); this.roar = P(0); this.plume = P(0); this.fc = 30; this.lp = 12000;
    this.bh = new BQ().set('bp', 1400, 0.45, fs); this.bh2 = new BQ().set('hp', 300, 0.7, fs);
    this.br = new BQ().set('lp', 380, 0.6, fs); this.br2 = new BQ().set('hp', 70, 0.7, fs);
    this.bp = new BQ().set('bp', 30, 1.4, fs); this.a1 = new OP().set(12000, fs); this.a2 = new OP().set(12000, fs);
    this.bub = new Bubbles(20, fs); this.th = []; this.lpNow = 12000;
  }
  thump(amp, f0, lip) { this.th.push({ t: 0, amp, f0, dur: 0.9, burst: lip }); }
}

class WalkAudio extends AudioWorkletProcessor {
  constructor(opt) {
    super();
    const fs = this.fs = sampleRate;
    this.S = Array.from({ length: NS }, () => new Surf(fs));
    // swash: up-rush crackle (small bubbles, fizz), backwash rattle (sand grain clicks) and gurgle
    this.sw = { up: P(0), back: P(0), lp: 14000, fz: new BQ().set('hp', 2500, 0.7, fs), bub: new Bubbles(24, fs), gur: new Bubbles(10, fs),
      g1: new BQ().set('bp', 4200, 1.2, fs), g2: new BQ().set('bp', 1700, 1.0, fs), acc: 0, a1: new OP().set(14000, fs) };
    this.slap = { ev: [], n1: new BQ().set('bp', 420, 0.8, fs), n2: new BQ().set('bp', 1300, 1.0, fs), bub: new Bubbles(12, fs), a1: new OP().set(14000, fs), lp: 14000 };
    // robot: hover hum (three detuned partials and rotor-wash noise), servo FM chirps, LED blips, splash
    this.rb = { thr: P(0), sp: P(0), servo: P(0), near: P(0), f0: P(92), gain: P(0), ph: [0, 0, 0, 0], led: [], splash: [], lp: 16000,
      wash: new BQ().set('bp', 700, 0.9, fs), gnd: new BQ().set('hp', 3000, 0.7, fs), a1: new OP().set(16000, fs), bub: new Bubbles(16, fs) };
    // wind: speed and gustiness set from the weather; the gusts are an Ornstein-Uhlenbeck process run here
    this.wd = { v: P(0), gust: 0.35, ou: 0, ouT: 4, ear: P(0), L: [new BQ(), new BQ()], R: [new BQ(), new BQ()], eL: new OP().set(90, fs), eR: new OP().set(90, fs), k: 0 };
    // under water: surf rumble through the shallow-water waveguide (high-passed at the Pekeris cut-off), bubble crowd,
    // snapping shrimp, the robot's own bubbles
    this.uw = { on: P(0), lf: P(0), hf: P(0), cut: 150, ev: P(0), shrimp: 0, bubR: 0, h1: new BQ(), h2: new BQ(), l1: new BQ().set('lp', 60, 0.7, fs), l2: new BQ().set('lp', 60, 0.7, fs),
      top: new BQ().set('lp', 2500, 0.7, fs), a1: new BQ(), a2: new BQ(), aL: new BQ().set('lp', 200, 0.7, fs), aL2: new BQ().set('lp', 200, 0.7, fs), crowdL: new Bubbles(24, fs), crowdR: new Bubbles(24, fs), own: new Bubbles(16, fs), shL: 0, shR: 0, shP: 0, acc: 0 };
    this.cut(150);
    this.cpu = { ms: 0, n: 0, t0: 0 };
    this.port.onmessage = (e) => this.msg(e.data);
    if (opt?.processorOptions?.init) this.msg(opt.processorOptions.init);
  }
  cut(f) { const u = this.uw; u.cut = f; u.h1.set('hp', f, 0.8, this.fs); u.h2.set('hp', f, 0.8, this.fs); u.top.set('lp', 2.5 * f, 0.7, this.fs); u.a1.set('hp', f, 0.8, this.fs); u.a2.set('hp', f, 0.8, this.fs); }   // (the modes just above cut-off carry the rumble)
  msg(m) {
    const fs = this.fs;
    if (m.slots) for (let i = 0; i < NS; i++) {
      const s = this.S[i], q = m.slots[i]; if (!q) continue;
      s.hiss.t = Math.max(0, fin(q.hiss)); s.roar.t = Math.max(0, fin(q.roar)); s.plume.t = Math.max(0, fin(q.plume));
      q.fc = fin(q.fc, 30); q.lp = fin(q.lp, 12000);
      if (Math.abs(q.fc - s.fc) > 0.5) { s.fc = q.fc; s.bp.set('bp', q.fc, 1.4, fs); }
      if (Math.abs(q.lp - s.lp) > s.lp * 0.03) { s.lp = q.lp; s.a1.set(q.lp, fs); s.a2.set(q.lp, fs); }
    }
    if (m.thumps) for (const t of m.thumps) if (Number.isFinite(t.amp) && Number.isFinite(t.f0) && this.S[t.slot]) this.S[t.slot].thump(t.amp, t.f0, t.lip);
    if (m.swash) { const w = this.sw; w.up.t = Math.max(0, fin(m.swash.up)); w.back.t = Math.max(0, fin(m.swash.back)); if (Math.abs(m.swash.lp - w.lp) > w.lp * 0.03) { w.lp = m.swash.lp; w.a1.set(w.lp, fs); } }
    if (m.slaps) for (const a of m.slaps) if (Number.isFinite(a)) this.slap.ev.push({ t: 0, amp: a });
    if (m.slapLp && Math.abs(m.slapLp - this.slap.lp) > this.slap.lp * 0.03) { this.slap.lp = m.slapLp; this.slap.a1.set(m.slapLp, fs); }
    if (m.robot) {
      const r = this.rb, q = m.robot; r.thr.t = q.thr; r.sp.t = q.sp; r.servo.t = q.servo; r.near.t = q.near; r.f0.t = q.f0; r.gain.t = q.gain;
      if (Math.abs(q.lp - r.lp) > r.lp * 0.03) { r.lp = q.lp; r.a1.set(q.lp, fs); }
      for (const l of q.led || []) r.led.push({ t: 0, ...l });
      for (const s of q.splash || []) r.splash.push({ t: 0, amp: s });
    }
    if (m.wind) {
      const w = this.wd; w.v.t = Math.max(0, fin(m.wind.v)); w.gust = m.wind.gust; w.ear.t = m.wind.ear; w.g = m.wind.g ?? 1;
    }
    if (m.uw) {
      const u = this.uw, q = m.uw; u.on.t = fin(q.on); u.lf.t = Math.max(0, fin(q.lf)); u.hf.t = Math.max(0, fin(q.hf)); q.ev = Math.max(0, fin(q.ev)); q.shrimp = Math.max(0, fin(q.shrimp)); q.bub = Math.max(0, fin(q.bub)); q.cut = fin(q.cut, 150); u.shrimp = q.shrimp; u.bubR = q.bub; u.ev.t = q.ev;
      if (Math.abs(q.cut - u.cut) > u.cut * 0.05) this.cut(q.cut);
    }
    if (m.seq !== undefined) this.port.postMessage({ ack: m.seq });
    if (m.reset) { for (const s of this.S) s.th.length = 0; this.slap.ev.length = 0; this.rb.led.length = 0; this.rb.splash.length = 0; }
  }
  process(_in, outs) {
    const t0 = Date.now();
    const fs = this.fs, n = outs[0][0].length;
    // ---- surf slots
    for (let i = 0; i < NS; i++) {
      const s = this.S[i], o = outs[i][0];
      ramp(s.hiss, n); ramp(s.roar, n); ramp(s.plume, n);
      const idle = s.hiss.v + s.hiss.t + s.roar.v + s.roar.t + s.plume.v + s.plume.t < 1e-7 && !s.th.length;
      if (idle) { o.fill(0); s.hiss.v = s.hiss.t; s.roar.v = s.roar.t; s.plume.v = s.plume.t; continue; }
      const nb = 0.8, bubRate = 900 * sq(s.hiss.v + s.hiss.t);   // bubble crackle rides on the hiss level
      for (let k = 0; k < n; k++) {
        const h = s.hiss.v += s.hiss.d, r = s.roar.v += s.roar.d, p = s.plume.v += s.plume.d;
        const x = wn() * WN;
        let y = sq(h) * (s.bh2.run(s.bh.run(x)) * 1.9) + sq(r) * s.br2.run(s.br.run(wn() * WN)) * 1.3 + sq(p) * s.bp.run(wn() * WN) * 2.4;
        y += sq(h) * 0.5 * s.bub.run(bubRate, 0.35, 3e-4, 4e-3) * nb;
        for (let j = s.th.length - 1; j >= 0; j--) {   // plunging lip landing: a falling low sine and a noise and bubble burst
          const e = s.th[j], tt = e.t / fs;
          if (tt > e.dur) { s.th.splice(j, 1); continue; }
          const f = e.f0 * (1 - 0.45 * Math.min(tt / 0.5, 1));
          e.ph = (e.ph || 0) + TAU * f / fs;
          y += e.amp * (Math.sin(e.ph) * Math.exp(-tt / 0.22) * 1.6 + wn() * WN * Math.exp(-tt / 0.08) * 0.7);
          if (e.burst && e.t % 32 === 0 && tt < 0.35) s.bub.spawn(e.amp * 0.6, 1e-3, 5e-3);
          e.t++;
        }
        o[k] = s.a2.run(s.a1.run(y));
      }
    }
    // ---- swash
    { const w = this.sw, o = outs[8][0]; ramp(w.up, n); ramp(w.back, n);
      if (w.up.v + w.up.t + w.back.v + w.back.t < 1e-8) { o.fill(0); w.up.v = w.up.t; w.back.v = w.back.t; }
      else for (let k = 0; k < n; k++) {
        const u = w.up.v += w.up.d, b = w.back.v += w.back.d;
        let y = sq(u) * (w.fz.run(wn() * WN) * 0.8 + w.bub.run(4000 * sq(u) + 50, 0.6, 2e-4, 1.2e-3));
        // sand rattle: Poisson grain clicks (rate ~ backwash speed), each an impulse through two resonances
        w.acc += (6000 * sq(b)) / fs; let imp = 0; if (w.acc > rnd() * 2) { w.acc -= 1; imp = wn() * 3; }
        y += sq(b) * (w.g1.run(imp) * 2.2 + w.g2.run(imp) * 1.2) + sq(b) * w.gur.run(30 * sq(b) + 4, 0.5, 2e-3, 5e-3);
        o[k] = w.a1.run(y);
      }
    }
    // ---- pile slaps
    { const sl = this.slap, o = outs[9][0];
      if (!sl.ev.length) o.fill(0);
      else for (let k = 0; k < n; k++) {
        let x = 0, th = 0;
        for (let j = sl.ev.length - 1; j >= 0; j--) { const e = sl.ev[j], tt = e.t / fs; if (tt > 0.5) { sl.ev.splice(j, 1); continue; }
          x += e.amp * wn() * WN * Math.exp(-tt / 0.03); th += e.amp * Math.sin(TAU * 85 * tt) * Math.exp(-tt / 0.06);
          if (e.t % 64 === 0 && tt < 0.2) sl.bub.spawn(e.amp * 0.5, 1e-3, 4e-3); e.t++; }
        o[k] = sl.a1.run(sl.n1.run(x) * 2.0 + sl.n2.run(x) * 1.2 + th * 1.4 + sl.bub.run(0, 0, 0, 0));
      }
    }
    // ---- robot
    { const r = this.rb, o = outs[10][0]; ramp(r.thr, n); ramp(r.sp, n); ramp(r.servo, n); ramp(r.near, n); ramp(r.f0, n); ramp(r.gain, n);
      for (let k = 0; k < n; k++) {
        const th = r.thr.v += r.thr.d, sp = r.sp.v += r.sp.d, sv = r.servo.v += r.servo.d, nr = r.near.v += r.near.d, f0 = r.f0.v += r.f0.d, g = r.gain.v += r.gain.d;
        r.ph[0] += TAU * f0 / fs; r.ph[1] += TAU * f0 * 2.012 / fs; r.ph[2] += TAU * f0 * 3.005 / fs; r.ph[3] += TAU * 0.7 / fs;
        let y = (Math.sin(r.ph[0]) * 0.6 + Math.sin(r.ph[1]) * 0.3 * (1 + 0.3 * Math.sin(r.ph[3])) + Math.sin(r.ph[2]) * 0.12) * (0.25 + th);
        y += r.wash.run(wn() * WN) * (0.15 * th * th + 0.03 * sp);
        y += r.gnd.run(wn() * WN) * 0.08 * nr * th;
        if (sv > 1e-3) { r.sph = (r.sph || 0) + TAU * (900 + 1500 * Math.min(sv, 1)) / fs * (1 + 0.25 * Math.sin((r.sph || 0) * 0.31)); y += Math.sin(r.sph) * 0.12 * Math.min(sv, 1); }
        for (let j = r.led.length - 1; j >= 0; j--) { const e = r.led[j], tt = e.t / fs; if (tt > e.dur) { r.led.splice(j, 1); continue; }
          const u = tt / e.dur, f = e.f0 + (e.f1 - e.f0) * u; e.ph = (e.ph || 0) + TAU * f / fs; y += Math.sin(e.ph) * 0.18 * Math.sin(Math.PI * u) ** 2; e.t++; }
        for (let j = r.splash.length - 1; j >= 0; j--) { const e = r.splash[j], tt = e.t / fs; if (tt > 0.8) { r.splash.splice(j, 1); continue; }
          y += e.amp * wn() * WN * Math.exp(-tt / 0.07) * 0.8; if (e.t % 48 === 0 && tt < 0.4) r.bub.spawn(e.amp * 0.6, 5e-4, 4e-3); e.t++; }
        y += r.bub.run(0, 0, 0, 0);
        o[k] = r.a1.run(y) * g;
      }
    }
    // ---- wind (stereo, decorrelated, shared gust envelope)
    { const w = this.wd, oL = outs[11][0], oR = outs[11][1] || outs[11][0]; ramp(w.v, n); ramp(w.ear, n);
      // OU gust process, one step per block: dg = -g / tau dt + sigma sqrt(2 dt / tau) N
      const dtb = n / fs; w.ou += -w.ou / w.ouT * dtb + w.gust * sq(2 * dtb / w.ouT) * (wn() + wn() + wn());
      const v = Math.max(0, w.v.v * (1 + w.ou)), fc = 220 + 45 * v;
      if (++w.k % 8 === 1) { w.L[0].set('bp', fc, 0.55, fs); w.R[0].set('bp', fc * 1.07, 0.55, fs); w.L[1].set('lp', 1500 + 150 * v, 0.6, fs); w.R[1].set('lp', 1450 + 150 * v, 0.6, fs); }
      const gA = (w.g ?? 1) * 0.04 * v * v, gE = (w.g ?? 1) * w.ear.v * 0.006 * v * v * v;
      for (let k = 0; k < n; k++) {
        oL[k] = gA * w.L[1].run(w.L[0].run(wn() * WN)) + gE * w.eL.run(wn() * WN) * 4;
        oR[k] = gA * w.R[1].run(w.R[0].run(wn() * WN)) + gE * w.eR.run(wn() * WN) * 4;
      }
      w.v.v = w.v.t; w.ear.v = w.ear.t;
    }
    // ---- under water
    { const u = this.uw, oL = outs[12][0], oR = outs[12][1] || outs[12][0]; ramp(u.on, n); ramp(u.lf, n); ramp(u.hf, n); ramp(u.ev, n);
      if (u.on.v + u.on.t < 1e-4) { oL.fill(0); oR.fill(0); u.on.v = u.on.t; u.lf.v = u.lf.t; u.hf.v = u.hf.t; u.ev.v = u.ev.t; }
      else for (let k = 0; k < n; k++) {
        const on = u.on.v += u.on.d, lf = u.lf.v += u.lf.d, hf = u.hf.v += u.hf.d, ev = u.ev.v += u.ev.d;
        const x = wn() * WN;
        // waveguide: modes above the Pekeris cut-off carry the plume and bore noise; the evanescent part only near the break
        const guided = u.top.run(u.h2.run(u.h1.run(x))) * sq(hf) * 6;
        const near = u.l2.run(u.l1.run(wn() * WN)) * sq(ev) * 3.0;
        // (v2) the shelf's ambient low band (wind and distant ships), guided: above the local cut-off, below 200 Hz
        const amb = u.aL2.run(u.aL.run(u.a2.run(u.a1.run(wn() * WN)))) * sq(lf) * 6;
        const cr = sq(hf) * 6;
        let L = guided + near + amb + u.crowdL.run(300 * sq(hf) * 30, 0.4 * cr, 6e-4, 5e-3);
        let R = guided * 0.9 + near + amb * 0.95 + u.crowdR.run(300 * sq(hf) * 30, 0.4 * cr, 6e-4, 5e-3);
        // snapping shrimp: Poisson clicks, amplitudes exponential (near and far shrimp), each a 2-sample broadband snap
        u.acc += u.shrimp / fs;
        if (u.acc > rnd() * 2) { u.acc -= 1; const a = -Math.log(rnd() + 1e-9) * 0.05, p = rnd(); u.shL += a * (1 - p * 0.8); u.shR += a * (0.2 + p * 0.8); }
        const cL = u.shL - u.shP, cR = u.shR - (u.shQ || 0); u.shP = u.shL; u.shQ = u.shR; L += cL; R += cR; u.shL *= 0.35; u.shR *= 0.35;
        const own = u.own.run(u.bubR, 0.08, 1e-3, 4e-3);
        oL[k] = on * (L + own); oR[k] = on * (R + own * 0.9);
      }
    }
    if (!this.nanSent) for (let i = 0; i < outs.length; i++) { const v = outs[i][0][n - 1]; if (v !== v) { this.nanSent = true; const S0 = this.S[i]; this.port.postMessage({ nan: { out: i, t: currentTime, st: S0 ? JSON.stringify({ h: [S0.hiss.v, S0.hiss.t], r: [S0.roar.v, S0.roar.t], p: [S0.plume.v, S0.plume.t], fc: S0.fc, lp: S0.lp, th: S0.th.map((e) => [e.amp, e.f0, e.t]), a1: S0.a1.a, bp: [S0.bp.b0, S0.bp.a1, S0.bp.a2] }) : '' } }); break; } }
    const dt = Date.now() - t0; this.cpu.ms += dt; this.cpu.n++;
    if (this.cpu.n >= 750) { this.port.postMessage({ cpu: { msPerBlock: this.cpu.ms / this.cpu.n, block: n, budgetMs: n / fs * 1000 } }); this.cpu.ms = 0; this.cpu.n = 0; }
    return true;
  }
}
registerProcessor('walk-audio', WalkAudio);

// (round 2, 5 Nov) unlooped noise for engine.js's weather beds and scape.js's aeolian tones and truck hiss. Those
// played a 4 s noise buffer on loop, and the drizzle's top octave in the storm mix repeated every 4 s (r 0.82 at
// 8-16 kHz). One mono output per channel description, each unit RMS, never repeating:
//   'w'                            white noise (own xorshift128 state per node, seeded from processorOptions.seed)
//   { clicks: rate, ring, f }      Poisson drop impacts: a 0.8 ms noise burst plus a ring at f x U(0.8, 1.2) decaying
//                                  over 6 ms, amplitude 0.3 + U(0, 1) (as wxBeds' v1 click buffer), scaled to unit RMS
class WalkNoise extends AudioWorkletProcessor {
  constructor(o) {
    super();
    const p = (o && o.processorOptions) || {}; let s = (p.seed >>> 0) || 0x2545f491;
    const sm = () => { s = (s + 0x6d2b79f5) >>> 0; let z = s; z = Math.imul(z ^ (z >>> 15), z | 1); z ^= z + Math.imul(z ^ (z >>> 7), z | 61); return (z ^ (z >>> 14)) >>> 0; };
    this.s = [sm() | 1, sm() | 0, sm() | 0, sm() | 0];
    this.ch = (p.ch || ['w']).map((c) => {
      if (c === 'w') return { w: true };
      // E[a^2] = 1/12 + 0.8^2; energy per click = (1/3) x 0.0008 / 2 (uniform burst) + ring^2 / 2 x 0.006 / 2
      const pw = c.clicks * (1 / 12 + 0.64) * (0.0004 / 3 + c.ring * c.ring * 0.0015);
      return { rate: c.clicks, ring: c.ring, f: c.f, k: 1 / Math.sqrt(pw), next: 0, act: [] };
    });
  }
  u() { const S = this.s; let t = S[3]; const s = S[0]; S[3] = S[2]; S[2] = S[1]; S[1] = s; t ^= t << 11; t ^= t >>> 8; S[0] = t ^ s ^ (s >>> 19); return (S[0] >>> 0) / 4294967296; }
  process(_, outs) {
    const fs = sampleRate, n = outs[0][0].length;
    for (let i = 0; i < this.ch.length && i < outs.length; i++) {
      const o = outs[i][0], c = this.ch[i];
      if (c.w) { for (let k = 0; k < n; k++) o[k] = (this.u() * 2 - 1) * 1.7320508; continue; }
      const d1 = Math.exp(-1 / (0.0008 * fs)), d2 = Math.exp(-1 / (0.006 * fs));
      for (let k = 0; k < n; k++) {
        while (c.next <= 0) { c.act.push({ a: 0.3 + this.u(), e1: 1, e2: 1, w: TAU * c.f * (0.8 + 0.4 * this.u()) / fs, ph: 0 }); c.next += -Math.log(this.u() + 1e-12) * fs / c.rate; }
        c.next -= 1; let y = 0;
        for (let j = c.act.length - 1; j >= 0; j--) {
          const q = c.act[j]; y += q.a * ((this.u() * 2 - 1) * q.e1 + c.ring * Math.sin(q.ph) * q.e2);
          q.e1 *= d1; q.e2 *= d2; q.ph += q.w;
          if (q.e2 < 0.0067) c.act.splice(j, 1);   // 30 ms, as the buffer version
        }
        o[k] = y * c.k;
      }
    }
    return true;
  }
}
registerProcessor('walk-noise', WalkNoise);
