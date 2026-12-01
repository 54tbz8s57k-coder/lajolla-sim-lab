// (v126, M4 weather core) the weather in the composite pass: the marine layer as a volume you fly through and above,
// fog and the visibility's aerial perspective, rain streaks (world-anchored layers round the eye, motion blurred by
// the shutter), splashes on whatever is level near the eye, and the lightning's light. weather.js fills WU (8 vec4).
// Everything returns early when its weather is absent, so a clear day pays a few uniform reads.
export const WU_STRUCT = /* wgsl */`
struct WU {
  rain: vec4f,   // rate mm/h, Dm mm (mass-weighted mean), Nt m^-3, rain type (0 none, 1 drizzle, ...)
  fog: vec4f,    // extra extinction /m near the ground (beyond the clear air's), fog top m, type (0 mist, 1 advection, 2 radiation), over land 0..1
  gnd: vec4f,    // surface film, damp sand, puddles, roofs (0..1 each)
  wind: vec4f,   // wind blowing to x, z (map, m/s), lightning light, weather time s
  deck: vec4f,   // low deck cover, base m, top m, optical depth
  bolt: vec4f,   // flash azimuth rad, distance km, hail, rainbow
  air: vec4f,    // RH %, visibility m, the shoreline's x at the pier (m, map), convective share
  sun: vec4f,    // sunlight above the deck (rgb, scene units), camera inside/above the deck 0..1
};
`;
export const wxCompositeLib = /* wgsl */`
@group(0) @binding(10) var<uniform> X: WU;
var<private> wxWater: bool = false;   // (v129) set by the composite: the pixel is the sea
fn wxH(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453); }
fn wxVT(D: f32) -> f32 { return max(0.1, 9.65 - 10.3 * exp(-0.6 * D)); }
// the light that reaches a point in the air under or in the weather: the sky dome (RU.sh: up, sunward, away) and the sun
fn wxAmb() -> vec3f { return 0.5 * R.sh[0].xyz + 0.25 * (R.sh[1].xyz + R.sh[2].xyz); }
// the low deck's cover at a ground point (km, diorama frame), the sky's lowCov with the frame's cover
fn wxDeckCov(xz: vec2f, lod: f32) -> f32 {
  let uv = (xz - A.wind.xy) / TK_LOW + A.seed.xy;
  let t = textureSampleLevel(tile, rs, uv, lod);
  let big = textureSampleLevel(tile, rs, uv * 0.17 + 0.31, min(lod, 6.0)).r;
  let t2 = textureSampleLevel(tile, rs, vec2f(0.8 * uv.x - 0.6 * uv.y, 0.6 * uv.x + 0.8 * uv.y) * 2.6 + 0.19, min(lod + 1.0, 8.0));
  let v = t.r * 0.52 + big * 0.28 + t2.r * 0.2;
  let cv = X.deck.x; let th = mix(0.72, 0.16, cv);
  return smoothstep(th, th + 0.2, v);
}
// (v129) the stratocumulus top's cells (map m): open-ish convective cells 1-2 km across (the deck's depth times 5-8),
// domed, with lower lanes between them; 1 at a cell's centre falling to about 0.6 in the lanes [estimate, the cell
// aspect ratio of marine stratocumulus]
fn wxCell(xz: vec2f) -> f32 {
  let q = xz / 1400.0; let i = floor(q); let f = q - i; var d1 = 9.0; var d2 = 9.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let c = vec2f(f32(x), f32(y)); let o = vec2f(wxH(i + c), wxH(i + c + 17.3));
    let d = length(c + o - f); if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
  } }
  return 0.6 + 0.4 * smoothstep(0.0, 0.5, d2 - d1) * (1.0 - 0.3 * d1 * d1);
}
// the deck as a volume along the ray [0, tmax] (map frame, m): (in-scattered light, transmittance)
fn wxDeck(ro: vec3f, rd: vec3f, tmax: f32, jit: f32) -> vec4f {
  let b = X.deck.y; let top = X.deck.z;
  if (X.deck.x <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  var t0 = 0.0; var t1 = tmax;
  if (abs(rd.y) > 1e-4) {
    let ta = (b - ro.y) / rd.y; let tb = (top - ro.y) / rd.y;
    t0 = max(min(ta, tb), 0.0); t1 = min(max(ta, tb), tmax);
  } else if (ro.y < b || ro.y > top) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  t1 = min(t1, t0 + 40000.0);
  if (t1 <= t0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let thick = max(top - b, 30.0); let sigma = X.deck.w / thick;
  let L = R.sunMap.xyz;
  let cs = dot(rd, L);
  let ph = 0.7 * hgP(cs, 0.8) + 0.3 * hgP(cs, -0.2);
  let amb = wxAmb();
  let cellsOn = ro.y > b + 0.5 * (top - b);   // (v129: the top's cells only matter seen from above or in it)
  let n = select(18, 30, cellsOn);   // (v129: the domed top from above banded in 18 steps)
  var Tr = 1.0; var acc = vec3f(0.0);
  // steps denser near the eye (the march is long across the deck's top at a grazing look)
  for (var i = 0; i < n; i++) {
    let f0 = (f32(i) + jit) / f32(n); let f1 = (f32(i) + 1.0 + jit) / f32(n);
    let ta = t0 + (t1 - t0) * f0 * f0; let tb = t0 + (t1 - t0) * min(f1 * f1, 1.0);
    let t = 0.5 * (ta + tb); let dt = max(tb - ta, 0.0);
    let P = ro + rd * t;
    let rel = clamp((P.y - b) / thick, 0.0, 1.0);
    let xz = vec2f(-P.z, P.x) * 0.001;
    let lod = clamp(log2(max(t * 2.0 * R.camRight.w / R.res.y / 0.001 / (TK_LOW / 1024.0), 1e-3)), 0.0, 8.0);
    let cv = wxDeckCov(xz, lod);
    if (cv <= 0.002) { continue; }
    let duv = xz / (TK_LOW * 0.14) + A.seed.xy + vec2f(rel * 0.11, -rel * 0.07);
    let dt0 = textureSampleLevel(tile, rs, duv, min(lod + 1.0, 8.0));
    let det = dt0.a * 0.6 + dt0.r * 0.4;
    let cK = select(1.0, wxCell(vec2f(P.x, P.z)), cellsOn);
    let topH = (0.3 + 0.7 * sqrt(cv)) * cK;
    let u0 = rel / topH;
    let fd = cv * (1.0 - u0 * u0) - (1.0 - det) * (0.28 + 0.5 * rel);
    let d = smoothstep(0.0, 0.16, fd) * smoothstep(0.0, 0.05, rel);
    if (d <= 0.004) { continue; }
    // the sun through the deck above this point, with the multiple-scattering floor of a thick cloud; the top in sun is
    // a bright diffuse reflector (albedo about 0.8), the base lit by what diffuses down. One tap 25 m toward the sun
    // (the billow's own detail there) gives the tops their relief: sunward faces lit, the far sides in their own shade
    let Ps = P + L * 25.0; let rs0 = clamp((Ps.y - b) / thick, 0.0, 1.0);
    let ds0 = textureSampleLevel(tile, rs, (vec2f(-Ps.z, Ps.x) * 0.001) / (TK_LOW * 0.14) + A.seed.xy + vec2f(rs0 * 0.11, -rs0 * 0.07), min(lod + 1.0, 8.0));
    let topS = select(topH, (0.3 + 0.7 * sqrt(cv)) * wxCell(vec2f(Ps.x, Ps.z)), cellsOn);
    let fs0 = cv * (1.0 - (rs0 / topS) * (rs0 / topS)) - (1.0 - (ds0.a * 0.6 + ds0.r * 0.4)) * (0.28 + 0.5 * rs0);
    let dS = smoothstep(0.0, 0.16, fs0) * select(1.0, 0.0, Ps.y > top);
    // (v129) the cloud over this point along the sun: its own top, or the next cell's dome 250 m sunward when that stands
    // higher (the lee slopes of the cells in their neighbours' shade at a low sun)
    let Lh = normalize(vec3f(L.x, 0.0, L.z) + vec3f(1e-4, 0.0, 0.0));
    let topC = select(topH, max(topH, (0.3 + 0.7 * sqrt(cv)) * wxCell(vec2f(P.x, P.z) + Lh.xz * 250.0) - 250.0 * max(L.y, 0.05) / max(length(L.xz), 0.1) / thick), cellsOn);
    let od = sigma * (dS * 25.0 + 0.15 * max(topC * thick - (P.y - b), 0.0) / max(L.y, 0.12));
    let Tms = 0.6 * exp(-od) + 0.4 * exp(-0.25 * od);
    let Ls = X.sun.rgb * Tms * (0.9 * max(L.y, 0.05) + ph * 1.2) * smoothstep(-0.05, 0.02, L.y) + amb * (0.45 + 0.35 * rel);
    let a = 1.0 - exp(-sigma * d * dt);
    acc += Tr * a * Ls; Tr *= 1.0 - a;
    if (Tr < 0.01) { break; }
  }
  return vec4f(acc, Tr);
}
// fog and the visibility along the ray: extinction X.fog.x below the fog top (soft above it), an advection bank over
// the water (west of the shore) or radiation fog over the land; light from the sky dome and the sun (forward peak)
fn wxFog(ro: vec3f, rd: vec3f, tmax0: f32, jit: f32) -> vec4f {
  let bF = X.fog.x;
  if (bF <= 1e-7) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let top = X.fog.y; let Hs = 0.15 * top + 20.0;
  var tmax = min(tmax0, 30000.0);
  if (rd.y > 1e-3) { tmax = min(tmax, max((top + 4.0 * Hs - ro.y) / rd.y, 0.0)); }
  if (tmax <= 0.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let L = R.sunMap.xyz;
  let cs = dot(rd, L);
  let Lf = wxAmb() * 0.95 + R.sunCol.rgb * (0.2 * max(L.y, 0.0) + 0.5 * hgP(cs, 0.75)) * smoothstep(-0.03, 0.03, L.y);
  let n = 10;
  var od = 0.0; var acc = vec3f(0.0); var Tr = 1.0;
  for (var i = 0; i < n; i++) {
    let f0 = (f32(i) + jit) / f32(n); let f1 = (f32(i) + 1.0 + jit) / f32(n);
    let ta = tmax * f0 * f0; let tb = tmax * min(f1 * f1, 1.0);
    let P = ro + rd * (0.5 * (ta + tb));
    var k = select(exp(-(P.y - top) / Hs), 1.0, P.y < top);
    // the bank: advection fog thick over the sea, thinning inland a few hundred metres; radiation fog the other way
    let shore = P.x - X.air.z;
    if (X.fog.z > 0.5 && X.fog.z < 1.5) { k *= mix(0.25, 1.0, smoothstep(300.0, -200.0, shore)); }
    if (X.fog.z > 1.5) { k *= mix(0.3, 1.0, smoothstep(-300.0, 200.0, shore)); }
    let a = 1.0 - exp(-bF * k * (tb - ta));
    acc += Tr * a * (Lf + ltIso(P) * 0.04); Tr *= 1.0 - a;   // (v127: + the lightning's light, isotropic 1 / 4 pi)
  }
  return vec4f(acc, Tr);
}
// one layer of rain at radius z round the eye: streaks fixed in the world's directions (azimuth, height on a cylinder),
// falling at the terminal speed of their drop, blown by the wind, as long as the shutter (1/60 s) lets them run.
// Coverage per pixel is physical: the drop's width over the pixel's, times the share of the exposure it spends there.
fn wxRainLayer(rd: vec3f, z: f32, sceneD: f32, pixA: f32, Ld: vec3f, li: f32) -> f32 {
  let hz = length(rd.xz);
  if (hz < 0.05) { return 0.0; }
  if (z / hz > sceneD) { return 0.0; }
  let az = atan2(rd.x, rd.z);
  let tng = vec2f(cos(az), -sin(az));
  let Dm = max(X.rain.y, 0.08);
  let vT = wxVT(Dm);
  // (v129) the drift: the wind at the drops' height, not the 10 m wind (log profile over sand and swash, z0 about 2 mm,
  // the streaks seen within a few metres of the ground: ln(1 / z0) / ln(10 / z0) = 0.73), relative to the camera (walk.js
  // takes the eye's motion out); slant atan(w / vT): 1.5 mm drops (5.5 m/s) in a 10 m/s front about 50 deg, a 4 m/s
  // breeze about 30 deg. (0.85 of the 10 m wind and its 20 m/s gust peak drew the cold front's rain near level.)
  let wt = dot(X.wind.xy, tng) * 0.73;
  let Texp = 1.0 / 60.0;
  let len = vT * Texp + Dm * 0.001;
  let ch = max(len * 2.6, 6.0 * pixA * z);
  // (v129) one drop per cell at most: where the rain holds more than one visible drop in a 5-pixel column cell, the
  // columns narrow until it holds one (to 1.2 px), so a downpour is many thin streaks, not one streak brightened x3
  let lam0 = 4.0 / Dm; let Dv0 = select(1.0, 0.3, X.rain.w > 0.5 && X.rain.w < 1.5);
  let cw0 = max(5.0 * pixA * z, Dm * 0.004);
  let n0 = X.rain.z * exp(-lam0 * Dv0) * 0.9 * z * cw0 * ch;
  let cw = max(cw0 / clamp(n0, 1.0, 4.0), 1.2 * pixA * z);
  var u = az * z + li * 17.3; var v = z * rd.y / hz;
  u += v * wt / vT;
  let col = floor(u / cw);
  v += vT * X.wind.w + wxH(vec2f(col, li)) * 97.0;
  let cell = vec2f(col, floor(v / ch));
  let fu = u / cw - cell.x; let fv = v / ch - cell.y;
  // drops per cell: the number density in the layer (dz about 0.9 z) over the cell's area, only those big enough to
  // show (D > Dv: 1 mm in rain, 0.3 mm in drizzle), from the exponential tail with Lambda = 4 / Dm; their sizes from it
  let lam = 4.0 / Dm; let Dv = select(1.0, 0.3, X.rain.w > 0.5 && X.rain.w < 1.5);
  let nC = X.rain.z * exp(-lam * Dv) * 0.9 * z * cw * ch;
  let h0 = wxH(cell + li * 3.1);
  if (h0 > nC) { return 0.0; }
  let D = Dv - log(max(wxH(cell * 1.7 + 4.0), 1e-3)) / lam;
  let x0 = 0.15 + 0.7 * wxH(cell * 2.3 + 1.0); let y0 = 0.1 + 0.5 * wxH(cell * 3.1 + 2.0);
  let lD = len * (vT / wxVT(D)) / ch;
  let wpx = D * 0.001 / (z * pixA);
  // (v128) the distance across a slanted streak is the horizontal one times its cosine (wind-blown streaks were drawn
  // as wide as the column's shear made them: blocky dashes in a downpour), and its ends are soft over a pixel
  let sl = wt / vT;
  let dx = abs(fu - x0) * cw / (z * pixA) / sqrt(1.0 + sl * sl);
  let across = 1.0 - smoothstep(max(wpx, 0.7) * 0.5, max(wpx, 0.7) * 0.5 + 0.8, dx);
  let e1 = max(pixA * z / ch, 0.02);
  // the ends cut square to the streak, not level (a level cut across a wind-blown streak left a pointed block)
  let fvS = fv - sl * (fu - x0) * cw / ((1.0 + sl * sl) * ch);
  let along = smoothstep(y0 - e1, y0, fvS) * smoothstep(y0 + lD + e1, y0 + lD, fvS);
  let tf = min(1.0, (pixA * z + D * 0.001) / (wxVT(D) * Texp));
  // (v129) the drop is a lens: it shows the bright sky above and behind the eye inverted, its rim bright, its middle a
  // little dimmer; along a streak that gives a brighter core line [estimate: 1.2x on the axis, 0.8x off it]
  let core = 0.8 + 0.4 * (1.0 - smoothstep(0.0, max(wpx, 0.7) * 0.5, dx));
  return across * along * min(wpx, 1.0) * tf * min(nC, 1.0) * 1.1 * core;
}
fn wxRain(rd: vec3f, sceneD: f32, pixA: f32) -> f32 {
  if (X.rain.x <= 0.0 || R.uw.w > 0.5) { return 0.0; }
  var a = 0.0;
  let nl = select(4, 2, X.rain.w > 0.5 && X.rain.w < 1.5);   // drizzle: only the near layers show at all
  for (var i = 0; i < 4; i++) { if (i >= nl) { break; } let z = 0.9 * pow(2.2, f32(i)); a += wxRainLayer(rd, z, sceneD, pixA, vec3f(0.0), f32(i)); }
  return min(a, 0.6);
}
// splashes on level ground, the pier, the robot's top: each 12 cm cell takes drops at the rain's mass flux in drops of Dm
// (R / (pi/6 Dm^3)), each crown a ring for 60 ms
fn wxSplash(P: vec3f, nrm: vec3f, d: f32) -> f32 {
  if (X.rain.x <= 0.3 || d > 30.0 || nrm.y < 0.6 || X.rain.w < 1.5) { return 0.0; }
  let Dm = max(X.rain.y, 0.3) * 0.001;
  let flux = X.rain.x / 3.6e6 / (0.5236 * Dm * Dm * Dm);
  // (v128) one crown per cell at a time: past a 12 cm cell's share of 0.35 of the time (flux s^2 life > 0.35, about
  // 3 mm/h) every cell held a ring all the time and the rings stood in a lattice; the cell now shrinks with the flux,
  // and each row of cells is shifted by its own random amount
  let life = 0.06; let s = clamp(sqrt(0.35 / max(flux * life, 1e-3)), 0.035, 0.12);
  var q = P.xz / s; q.x += wxH(vec2f(floor(q.y), 7.3)) * 7.0; let cell = floor(q); let f = q - cell;
  let h = wxH(cell + 0.37);
  let rate = flux * s * s;
  let ph = X.wind.w * rate + h * 13.0;
  let age = fract(ph) / max(rate, 1e-3);
  if (age > life) { return 0.0; }
  let c = vec2f(0.2 + 0.6 * wxH(cell + floor(ph) * 0.13), 0.2 + 0.6 * wxH(cell + floor(ph) * 0.29 + 5.0));
  let r = (Dm * 3.0 + 0.25 * age) / s;   // (v128: crowns to about 2 cm, inside the smaller cells)
  let dd = length(f - c);
  // the crown's rim is a few mm wide: past the distance where a pixel is wider, its light spreads over the pixel
  let w0 = 0.004 / s; let w = max(w0, d * 2.0 * R.camRight.w / R.res.y / s);
  return (1.0 - smoothstep(0.0, w, abs(dd - r))) * (w0 / w) * (1.0 - age / life) * 0.5 * smoothstep(20.0, 4.0, d);
}
// all of it on one pixel: c the scene (or sky) colour, d its distance (6e4 for the sky)
fn wxApply(c0: vec3f, rdm: vec3f, d: f32, isSky: bool, P: vec3f, nrm: vec3f, jit: f32) -> vec3f {
  var c = c0;
  let ro = R.camPos.xyz;
  let tmax = select(d, 1e6, isSky);
  // the deck: from below the sky map draws it (skip the sky), from in or above it this volume does
  // (v128) a forced deck thicker than the sky map's optical depth 9 (X.sun.w < 0: minus the share, 0..1, from 9 to 13):
  // its base from below is this volume too (neutral multiply-scattered sunlight), blended in by that share
  let kB = max(-X.sun.w, 0.0);
  if (X.deck.x > 0.0 && (!isSky || X.sun.w > 0.0 || kB > 0.0)) {
    let dk = wxDeck(ro, rdm, tmax, jit);
    // (v129) seen from under it the deep deck's light is the sun and the sky above it diffused through tens of optical
    // depths: spectrally flat cloud, so neutral grey with the sky's blue share (about a fifth at a 30-40 deg sun), not the
    // warm sun alone (the base read brown-grey)
    let dkN = mix(dk.rgb, dot(dk.rgb, vec3f(0.2126, 0.7152, 0.0722)) * vec3f(0.95, 1.0, 1.07), 0.85);
    if (isSky && X.sun.w <= 0.0) { c = mix(c, c * dk.a + dkN, kB); } else { c = c * dk.a + dk.rgb; }
  }
  let fg = wxFog(ro, rdm, tmax, jit);
  // (v129) the sea mirrors the sky it sees near the horizon, and in fog or rain that sky is the veil itself: the sky map's
  // clear horizon in the water (Fresnel near 1 at grazing) stayed a bright band under a dark rain sky. The mirrored path
  // runs on at the same grazing angle through the same air (a few km): its veil replaces the mirrored part, ~Fresnel
  if (wxWater && X.fog.x > 1e-7) {
    let L = R.sunMap.xyz; let cs = dot(vec3f(rdm.x, -rdm.y, rdm.z), L);
    let Lf = wxAmb() * 0.95 + R.sunCol.rgb * (0.2 * max(L.y, 0.0) + 0.5 * hgP(cs, 0.75)) * smoothstep(-0.03, 0.03, L.y);
    let fr = 0.02 + 0.98 * pow(1.0 - clamp(-rdm.y, 0.0, 1.0), 5.0);
    let tR = exp(-X.fog.x * min(max(X.fog.y, 50.0) / max(-rdm.y, 0.02), 30000.0));
    c = mix(c, Lf, fr * (1.0 - tR) * 0.9);
  }
  c = c * fg.a + fg.rgb;
  if (X.rain.x > 0.0) {
    let pixA = 2.0 * R.camRight.w / R.res.y;
    let Ld = wxAmb() * 1.25 + R.sunCol.rgb * (0.06 + 1.2 * pow(max(dot(rdm, R.sunMap.xyz), 0.0), 16.0)) + ltIso(ro) * 0.03;   // (v127: drops lit by the flash)
    let a = wxRain(rdm, tmax, pixA);
    c = mix(c, Ld, a);
    if (!isSky) { c = mix(c, Ld * 1.3, wxSplash(P, nrm, d)); }
  }
  // lightning: the cloud base and everything under it lit from above for a few ms (cool white) [estimate]
  // (v127: the sky's own deck only, with the cell overhead; the scene is lit by the channel itself, storm.js / ltE)
  if (X.wind.z > 0.0 && isSky) { c += X.wind.z * 0.03 * vec3f(0.82, 0.86, 1.0); }
  return c;
}
`;
