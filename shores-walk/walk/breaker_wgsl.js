// (v123) The Barrel Lab v2 parametric breaker section (artifacts/barrel_lab/v2_wgsl.js geom + sdfSec, v2_geom.js per-crest
// strength) and its bubbly foam (v2_wgsl.js worley + foamPat), for the walk's surf window. The section is driven per crest
// point by the walk's own tracker: the Iribarren number brkScan measures from the lidar bed under the face (+-1.2 m) and
// the face height give S0 and the strength beta (Battjes' xi mapped to S0 as in the lab), the touchdown time and the tip
// thickness come from the lab's BEM fit (barrel_params.json t_td, lip_thick on its six S0 nodes; linear here), and the
// amplitude after touchdown from the sim's own crest-to-trough height, so a steep bar face barrels, a gentle bar top
// spills and a bore on the terrace closes out. Section lengths are in Hs (the height at detection); the wave runs +u.
export const paramLib = /* wgsl */`
fn plH22(p: vec2f) -> f32 { var p3 = fract(vec3f(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
fn plH2v(p: vec2f) -> vec2f { var p3 = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1030, 0.0973)); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.xx + p3.yz) * p3.zy); }
fn plH13(p: vec3f) -> f32 { var p3 = fract(p * 0.1031); p3 += dot(p3, p3.zyx + 31.32); return fract((p3.x + p3.y) * p3.z); }
fn plN2(p: vec2f) -> f32 { let i = floor(p); let f = p - i; let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(plH22(i), plH22(i + vec2f(1.0, 0.0)), u.x), mix(plH22(i + vec2f(0.0, 1.0)), plH22(i + vec2f(1.0, 1.0)), u.x), u.y); }
fn plN3(p: vec3f) -> f32 { let i = floor(p); let f = p - i; let u = f * f * (3.0 - 2.0 * f);
  let a = mix(mix(plH13(i), plH13(i + vec3f(1.0, 0.0, 0.0)), u.x), mix(plH13(i + vec3f(0.0, 1.0, 0.0)), plH13(i + vec3f(1.0, 1.0, 0.0)), u.x), u.y);
  let b = mix(mix(plH13(i + vec3f(0.0, 0.0, 1.0)), plH13(i + vec3f(1.0, 0.0, 1.0)), u.x), mix(plH13(i + vec3f(0.0, 1.0, 1.0)), plH13(i + vec3f(1.0, 1.0, 1.0)), u.x), u.y);
  return mix(a, b, u.z); }
struct Sp { H: f32, tl: f32, be: f32, td: f32, tc: f32, lf: f32, lt: f32, amp: f32 };
fn plTab(v: array<f32, 6>, u: f32) -> f32 {
  var vv = v;
  var n = array<f32, 6>(-3.839229, -3.131882, -2.785308, -2.635256, -2.379843, -2.17711);
  if (u <= n[0]) { return vv[0]; }
  for (var k = 0; k < 5; k++) { if (u < n[k + 1]) { return mix(vv[k], vv[k + 1], (u - n[k]) / (n[k + 1] - n[k])); } }
  return vv[5];
}
// the section's state at one crest point: Hs (m), phase tl (sqrt(Hs/g), 0 at the vertical face), Iribarren number, the
// current crest-to-trough height over Hs
fn plState(Hs: f32, tl: f32, xi: f32, hNow: f32) -> Sp {
  var s: Sp;
  let S0 = 0.025 * pow(0.30 / 0.025, log(max(xi, 0.05) / 0.4) / log(5.0));
  let ln = log(S0);
  s.H = max(Hs, 0.05); s.tl = tl;
  s.be = clamp((ln - log(0.032)) / (log(0.20) - log(0.032)), 0.0, 1.0);
  let lc = clamp(ln, -3.839229, -2.17711);
  s.td = plTab(array<f32, 6>(1.127089, 1.327644, 1.410568, 1.47891, 1.530132, 1.58383), lc) + 0.6 * max(0.0, ln + 2.17711);
  s.tc = 0.75 / sqrt(s.H / 9.81);
  // (v130) the lip's root thickness in Hs: the strongest sections throw thin lips, 5-8% of the face (La Jolla video
  // measurements: 5-10%), weak plungers a thick one, 10-16%; the tip from the BEM fit (lt) as before
  let stS = smoothstep(0.18, 0.55, s.be); let hk = smoothstep(2.0, 5.0, s.H);
  s.lf = mix(mix(0.10, 0.16, hk), mix(0.05, 0.08, hk), stS);
  s.lt = max(plTab(array<f32, 6>(0.012321, 0.013623, 0.017841, 0.019097, 0.026435, 0.034546), lc), 0.02);
  s.amp = mix(1.0, clamp(hNow, 0.3, 1.0), smoothstep(s.td + s.tc, s.td + s.tc + 4.0, tl));
  return s;
}
struct Gm { A: f32, uc: f32, wb: f32, wf: f32, cav: f32, a: f32, bu: f32, bl: f32, cu: f32, cv: f32, psT: f32, th0: f32, thT: f32,
            mh: f32, mu: f32, mw: f32, post: f32, tau: f32, bore: f32, pre: f32 };
fn plGeom(s: Sp, z: f32) -> Gm {
  var g: Gm;
  let tl = s.tl; let td = s.td; let tc = s.tc; let be = s.be;
  let tau = clamp(tl / td, 0.0, 1.0);
  let pre = smoothstep(-7.0, 0.0, tl);
  let post = clamp((tl - td) / tc, 0.0, 1.0);
  let bore = smoothstep(td + tc, td + tc + 6.0, tl);
  let strong = smoothstep(0.18, 0.55, be);
  g.tau = tau; g.post = post; g.bore = bore; g.pre = pre;
  g.A = s.amp * (1.0 - 0.32 * bore);
  g.uc = -(0.22 * strong * smoothstep(0.0, 1.0, tau) + 0.12 * post * strong);
  g.wb = mix(2.4, 1.3, pre) + 1.4 * bore;
  g.wf = mix(mix(1.9, mix(0.55, 0.30, be), pre), 0.30, bore);
  g.cav = smoothstep(0.0, 0.12, tl) * smoothstep(0.1, 0.3, be) * (1.0 - smoothstep(0.75, 1.0, post));
  g.th0 = s.lf * (1.0 + 1.2 * post);
  g.thT = s.lt * (1.0 + 2.0 * post);
  let grow = smoothstep(0.0, 0.8, tau);
  let top = (0.95 * g.A - g.th0) * (1.0 - 0.45 * post);
  let hgt = max(top - 0.03, 0.05);
  g.bu = 0.5 * hgt * mix(0.32, 1.0, be) * mix(0.45, 1.0, grow) * pow(1.0 - post, 0.8) + 0.004;
  g.a = g.bu * mix(1.0, 1.18, be);
  g.cv = top - g.bu;
  g.bl = max(g.cv - 0.02, g.bu);
  g.cu = g.uc + 0.08 + 0.85 * g.a;
  let reach = mix(3.14159265 * 0.5 + 0.9, 3.14159265 * 1.5 - 0.2, strong);
  let rip = (plN2(vec2f(z * 0.55, 3.1)) - 0.5) * 0.22 + (plN2(vec2f(z * 1.7, 9.4)) - 0.5) * 0.08;
  g.psT = mix(3.14159265 * 0.5 + 0.1, reach, pow(smoothstep(0.0, 1.0, tau), 0.85)) + rip * tau * (1.0 - post);
  let rise = smoothstep(td - 0.2, td + 0.7 * tc, tl);
  let riseS = smoothstep(0.0, 2.5, tl);
  let ui = g.cu + 0.6 * g.a;
  g.mh = g.A * (strong * 1.25 * rise + (1.0 - strong) * 0.42 * riseS) * (1.0 - 0.62 * bore);
  g.mu = mix(mix(g.uc + 0.2 * g.wf, ui - 0.2, strong * rise), g.uc + 0.15, bore);
  g.mw = g.A * mix(mix(0.45, 0.8, strong * rise), 0.55, bore);
  return g;
}
fn plSmin(a: f32, b: f32, k: f32) -> f32 { let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0); return mix(b, a, h) - k * h * (1.0 - h); }
fn plEll(q: vec2f, ab: vec2f) -> f32 { let k0 = length(q / ab); let k1 = length(q / (ab * ab)); return k0 * (k0 - 1.0) / max(k1, 1e-5); }
struct Sec { d: f32, dm: f32, lipw: f32, psi: f32, th: f32 };
// (water distance, whitewater mound distance, lip weight, angle round the cavity, lip thickness there) in Hs units; p is
// (along-shore m, height m, onshore m) for the noise, t the clock (s), c the wave speed (m/s); rough adds the throat's
// roughness and the roller's tumbling lumps (the shading's own calls; the foam sources leave them out)
fn plSec(u: f32, v: f32, g: Gm, p: vec3f, H: f32, t: f32, c: f32, rough: bool) -> Sec {
  var o: Sec; o.dm = 1e3; o.lipw = 0.0; o.psi = 0.0; o.th = 2.0;
  let du = u - g.uc;
  let w = select(g.wb, g.wf, du > 0.0);
  let e = exp(-(du / w) * (du / w));
  let eta = g.A * e - 0.05 * g.A * exp(-(du / (3.0 * w)) * (du / (3.0 * w)));
  let deta = g.A * e * (-2.0 * du / (w * w));
  var d = (v - eta) / sqrt(1.0 + deta * deta);
  if (g.cav > 0.01) {
    let q = vec2f(u - g.cu, v - g.cv);
    let bb = select(g.bl, g.bu, q.y > 0.0);
    let ck = mix(0.6, 1.0, g.cav) * smoothstep(0.01, 0.45, g.cav);
    let ab = max(vec2f(g.a, bb) * ck, vec2f(1e-3));
    let de0 = plEll(q, ab);
    var de = de0;
    if (rough && abs(de0) < 0.08) { de += (plN3(mat3x3f(0.8, 0.36, -0.48, -0.6, 0.48, -0.64, 0.0, 0.8, 0.6) * (p / H) * 7.0) - 0.5) * 0.006 * (1.0 - smoothstep(0.0, 0.08, abs(de0))); }
    d = max(d, -de);
    let psi = 3.14159265 - atan2(q.y / ab.y, q.x / ab.x);
    o.psi = psi;
    var lip = 1e3;
    if (psi > 0.8 && psi < g.psT) {
      let th = mix(g.th0, g.thT, smoothstep(3.14159265 * 0.5, max(g.psT, 3.14159265 * 0.5 + 0.05), psi));
      lip = abs(de - 0.5 * th) - 0.5 * th; o.th = th;
    }
    let ft = 3.14159265 - g.psT;
    let bt = select(g.bl, g.bu, sin(ft) > 0.0) * ck;
    let ct = vec2f(g.cu + (ab.x + 0.5 * g.thT) * cos(ft), g.cv + (bt + 0.5 * g.thT) * sin(ft));
    lip = plSmin(lip, length(vec2f(u, v) - ct) - 0.55 * g.thT * smoothstep(0.01, 0.3, g.cav), 0.006);
    o.lipw = smoothstep(0.02, -0.01, lip - d);
    d = plSmin(d, lip, 0.025);
  }
  if (g.mh > 0.01) {
    let mhd = 0.85 * g.mh;
    let qm = vec2f((u - g.mu) / g.mw, v / mhd);
    var dm = (length(qm) - 1.0) * min(g.mw, mhd);
    if (dm < 0.6 * g.mh && dm > -0.35 * g.mh && rough) {   // (the lumps only where they can reach the surface)
      // the roller tumbles: noise in a frame turning about the roller axis (top forward, toe back), two phases half a
      // period apart so the lumps re-form instead of turning like a wheel
      let per = 1.3;
      let om = 0.35 * c / (H * max(0.5 * g.mh, 0.1));
      let rq = vec2f(u - g.mu, v - 0.45 * g.mh);
      var nn = 0.0;
      for (var k = 0; k < 2; k++) {
        let tk = t / per + 0.5 * f32(k); let ph = fract(tk); let id = floor(tk);
        let an = om * ph * per; let ca = cos(an); let sa = sin(an);
        let r2 = vec2f(ca * rq.x - sa * rq.y, sa * rq.x + ca * rq.y);
        let q3 = vec3f(r2.x, r2.y, p.x / H) / 0.3 + vec3f(id * 7.31, id * 3.17, id * 5.3 + f32(k) * 11.0);
        let n1 = 1.0 - abs(plN3(q3) * 2.0 - 1.0);
        let n2 = 1.0 - abs(plN3(q3 * 2.3 + vec3f(5.1, 2.7, 1.3)) * 2.0 - 1.0);
        nn += (n1 * 0.62 + n2 * 0.38) * (1.0 - abs(ph * 2.0 - 1.0));
      }
      dm -= (nn - 0.42) * 0.75 * g.mh * smoothstep(-0.2, 0.15, v);
    }
    o.dm = dm;
    d = plSmin(d, dm, 0.05);
  }
  o.d = d;
  return o;
}
// the lab's u of a point from its distance ahead of the tracker's face (the steepest point, wf / sqrt 2 ahead of the crest)
fn plU(uFace: f32, g: Gm) -> f32 { return uFace + g.uc + 0.7071 * g.wf; }
`;

// the lab's bubbly foam (v2_wgsl.js worley + foamPat): multi-scale Worley cells at the water's material point m (metres),
// thickness F and age (s) from the advected field, churn, pixel footprint pix (m); t the clock for the bubbles' twinkle
export const foamLib = /* wgsl */`
struct Wy { f1: f32, f2: f32, id: f32, d: vec2f };
fn plWorley(p: vec2f, wob: f32, t: f32) -> Wy {
  let i = floor(p); let f = p - i;
  var o: Wy; o.f1 = 9.0; o.f2 = 9.0; o.id = 0.0; o.d = vec2f(0.0);
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let c = vec2f(f32(x), f32(y)); let h = plH2v(i + c);
      var jp = h;
      if (wob > 0.01) { jp += wob * 0.16 * vec2f(sin(t * (2.0 + 3.0 * h.x) + 6.28 * h.y), cos(t * (1.7 + 3.0 * h.y) + 6.28 * h.x)); }
      let r = c + clamp(jp, vec2f(0.04), vec2f(0.96)) - f;
      let d = dot(r, r);
      if (d < o.f1) { o.f2 = o.f1; o.f1 = d; o.id = h.x * 0.6 + h.y * 0.4; o.d = r; } else if (d < o.f2) { o.f2 = d; }
    }
  }
  o.f1 = sqrt(o.f1); o.f2 = sqrt(o.f2);
  return o;
}
struct FP { a: f32, sh: f32, nb: vec2f, gl: f32 };
fn foamPat(m: vec2f, F: f32, age: f32, turb: f32, pix: f32, t: f32) -> FP {
  var o: FP;
  let bs = 1.0;
  let D = clamp(F * 0.38, 0.0, 1.0);
  let lace = smoothstep(3.0, 16.0, age) * (1.0 - D);
  let wq0 = m + (vec2f(plN2(m * 0.45), plN2(m * 0.45 + 7.3)) - 0.5) * 1.8;
  let wq = wq0 + (vec2f(plN2(m * 1.7 + 3.1), plN2(m * 1.7 + 11.4)) - 0.5) * 0.6;
  let S1 = 1.7 * mix(1.0, bs, 0.4);
  let w1 = plWorley(wq / S1, turb * 0.5, t * 0.5);
  let l1 = clamp(S1 / (pix * 5.0) - 0.2, 0.0, 1.0);
  let w1b = plWorley(wq / (S1 * 0.45) + 9.1, turb, t * 0.7);
  let nA = plN2(wq * 0.9 + 4.0); let nB = plN2(wq * 2.3 + 1.0);
  let hole = (1.0 - D) * (0.4 + 0.5 * plN2(wq / S1 * 0.8 + 5.3)) + 0.22 * lace + (nA - 0.5) * 0.25 + 0.06 * (1.0 - D);
  let he = max(0.03, 1.5 * pix / S1);
  let keep1 = smoothstep(hole - he, hole + he, w1.f1 + (nB - 0.5) * 0.18);
  let wall1 = w1.f2 - w1.f1;
  let bead = plN2(wq * 5.5 + 2.7);
  let tw1 = (0.05 + 0.1 * D + 0.05 * (1.0 - lace)) * (0.5 + 1.0 * nA) * (0.5 + 1.0 * bead);
  let thrA = smoothstep(tw1, tw1 * 0.5, wall1) * smoothstep(0.35, 0.62, nB) * smoothstep(0.15, 0.5, F) * smoothstep(0.035, 0.07, tw1);
  let tw1b = 0.12 * (0.5 + nB) * (0.5 + bead);
  let thrB = smoothstep(tw1b, tw1b * 0.5, w1b.f2 - w1b.f1) * smoothstep(0.55, 0.78, nA) * smoothstep(0.08, 0.12, tw1b) * 0.85;
  let thr = max(thrA, thrB) * smoothstep(0.06, 0.35, F);
  var c1 = max(keep1, thr);
  c1 = mix(clamp(1.0 - hole * hole * 2.2, 0.08, 1.0) * smoothstep(0.0, 0.1, F), c1, l1);
  let S2 = 0.11 * bs;
  let l2 = clamp(S2 / (pix * 3.0) - 0.2, 0.0, 1.0);
  var c2 = 1.0; var dome2 = 0.0; var w2 = Wy(9.0, 9.0, 0.0, vec2f(0.0));
  if (l2 > 0.0) {
    w2 = plWorley(wq / S2 + 3.1, turb, t);
    let wall2 = w2.f2 - w2.f1;
    dome2 = smoothstep(0.0, 0.4, wall2);
    let pid = w2.id * 0.6 + (plN2(wq * 1.7 + 2.0) - 0.5) * 0.9 + 0.2;
    let pop2 = smoothstep(D * 1.1 + 0.08, D * 1.1 + 0.2, pid) * (1.0 - D) * l2;
    c2 = 1.0 - pop2 * (0.75 + 0.25 * smoothstep(0.08, 0.3, wall2));
  }
  let S3 = 0.028 * bs;
  let l3 = clamp(S3 / (pix * 3.0) - 0.2, 0.0, 1.0);
  var pop3 = 0.0; var dome3 = 0.0; var w3 = Wy(9.0, 9.0, 0.0, vec2f(0.0));
  if (l3 > 0.0) {
    w3 = plWorley(wq / S3 + 7.7, turb * 1.5, t * 1.3);
    dome3 = smoothstep(0.0, 0.35, w3.f2 - w3.f1);
    pop3 = smoothstep(D + 0.25, D + 0.35, w3.id) * (1.0 - D) * 0.7 * l3;
  }
  o.a = clamp(c1 * c2 * (1.0 - pop3) * (1.0 - exp(-5.0 * F)), 0.0, 1.0);
  o.sh = mix(1.0, mix(0.8, 0.9, 1.0 - D) + 0.2 * (1.0 - dome2) - 0.12 * w2.id, l2) * mix(1.0, 0.85 + 0.15 * (1.0 - dome3), l3);
  o.nb = -w2.d * 1.4 * dome2 * l2 - w3.d * 0.9 * dome3 * l3 - w1b.d * 0.9 * D * smoothstep(0.0, 0.5, w1b.f2 - w1b.f1);
  o.sh *= mix(1.0, 0.55 + 0.45 * smoothstep(0.0, 0.45, w1b.f2 - w1b.f1) + 0.15 * (nB - 0.5), D);
  let tw = pow(0.5 + 0.5 * sin(t * (4.0 + 9.0 * w3.id) + 40.0 * w3.id), 24.0) * smoothstep(0.4, 0.08, w3.f1) * l3
         + 0.5 * pow(0.5 + 0.5 * sin(t * (2.0 + 5.0 * w2.id) + 30.0 * w2.id), 30.0) * smoothstep(0.3, 0.05, w2.f1) * l2;
  o.gl = tw * (0.4 + 0.6 * D) * o.a;
  return o;
}
`;
