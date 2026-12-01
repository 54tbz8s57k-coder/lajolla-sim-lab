// (v126, M4 weather core) The WeatherFrame of datasets/weather_states.json for the walk: one state per day from the real
// calendar (the day's sky regime from sunset.js, so the sky the sky tests check is unchanged) or forced from the Esc
// panel's picker (any base state, any overlay or event), blended over minutes of weather time, a speed-up for that clock,
// and the rain's history on the ground (film, damp sand, puddles). It writes the cloud layers into atmos.js's atm when a
// state is forced, and hands the shaders a small uniform block (wxU) and the audio a few numbers (wx.audio).
// Units SI unless named. Values [lo, typ, hi] in the json are sampled per day from a seeded hash inside the range.
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
function hash(...k) {   // murmur-style finaliser over the key's chars and numbers: stable across sessions
  let h = 0x9e3779b9;
  for (const v of k) { const s = String(v); for (let i = 0; i < s.length; i++) { h = Math.imul(h ^ s.charCodeAt(i), 0x85ebca6b); h ^= h >>> 13; } h = Math.imul(h, 0xc2b2ae35); h ^= h >>> 16; }
  return (h >>> 0) / 4294967296;
}
// a range value: [lo, typ, hi] sampled on a triangle with its mode at typ; a number as is; anything else the fallback
function pick(v, u, fb) {
  if (typeof v === 'number') return v;
  if (Array.isArray(v) && v.length === 3 && v.every((x) => typeof x === 'number')) {
    const [a, m, b] = v; if (b <= a) return m;
    const f = (m - a) / (b - a);
    return u < f ? a + Math.sqrt(u * (b - a) * (m - a)) : b - Math.sqrt((1 - u) * (b - a) * (b - m));
  }
  return fb;
}
const typ = (v, fb) => (Array.isArray(v) ? v[1] : typeof v === 'number' ? v : fb);
// drop terminal speed (Atlas et al. 1973), D mm -> m/s
export const vTerm = (D) => Math.max(0.1, 9.65 - 10.3 * Math.exp(-0.6 * D));
// the drop size distribution for a rain rate: N0 (m^-3 mm^-1), mu, Lambda (/mm), Dm (mass-weighted mean, mm), Nt (m^-3)
export function dsdOf(dsd, R) {
  if (!dsd || R <= 0) return { N0: 0, mu: 0, lam: 10, Dm: 0, Nt: 0 };
  if (dsd.model === 'gamma') {
    const mu = dsd.mu ?? 2, D0 = 0.9 * Math.pow(R, 0.21), lam = (3.67 + mu) / D0;
    let I = 0; for (let D = 0.05; D < 8; D += 0.05) I += vTerm(D) * Math.pow(D, 3 + mu) * Math.exp(-lam * D) * 0.05;
    const N0 = R / (6 * Math.PI * 1e-4 * I), g = [1, 1, 2, 6, 24][Math.round(mu)] ?? 2;
    return { N0, mu, lam, Dm: (4 + mu) / lam, Nt: N0 * g / Math.pow(lam, mu + 1) };
  }
  const a = parseFloat(String(dsd.lambda)) || 4.1, N0 = dsd.N0_m3mm ?? 8000, lam = a * Math.pow(R, -0.21);
  return { N0, mu: 0, lam, Dm: 4 / lam, Nt: N0 / lam };
}
const RAIN_TYPES = ['none', 'drizzle', 'stratiform', 'stratiform_heavy', 'stratiform_with_convective_bursts', 'showers', 'virga_or_showers', 'convective', 'convective_band'];
const LOW = /^(Stratus|Stratocumulus|Stratus fractus|Cumulus|Nimbostratus|Cumulonimbus)/, MID = /^Alto/, HIGH = /^Cirr/;
// the panel's picker: names for the menu, in the plan's order (D11)
export const PICK = [
  ['clear_sea_breeze', 'clear, sea breeze'], ['marine_overcast', 'marine layer (May Gray)'], ['broken_marine_burnoff', 'marine layer burning off'],
  ['marine_drizzle_eddy', 'drizzle (eddy, deep marine layer)'], ['high_mid_cloud', 'high and middle cloud'], ['postfrontal_clear', 'clear behind a front'],
  ['frontal_stratiform_rain', 'steady rain (front)'], ['atmospheric_river', 'heavy steady rain (atmospheric river)'], ['cold_front_rainband', 'downpour (cold-front band)'],
  ['postfrontal_showers', 'showers behind a front'], ['cutoff_low_showers', 'showers (cut-off low)'], ['monsoon_convection', 'monsoon, high-based storms'],
  ['tropical_remnant_rain', 'tropical remnant rain'], ['santa_ana_warm', 'Santa Ana, warm'], ['santa_ana_cold', 'Santa Ana, cold'], ['wildfire_smoke', 'wildfire smoke'],
];
export const PICK_OVER = [
  ['advection_sea_fog', 'sea fog (advection)'], ['radiation_fog_drift', 'valley fog drifting out (radiation)'], ['thunderstorm', 'thunderstorm'],
  ['hail_graupel', 'graupel / small hail'], ['marine_haze', 'marine haze'], ['sea_spray_aerosol', 'sea-spray haze'], ['waterspout', 'waterspout'], ['rainbow', 'rainbow'],
];

export async function makeWeather(url = new URL('../datasets/weather_states.json', import.meta.url)) {
  const data = await (await fetch(url, { cache: 'no-store' })).json();
  const S = Object.fromEntries(data.states.map((s) => [s.id, s]));
  const monthOf = (day) => new Date(day * 864e5).getUTCMonth();
  // ---- one frame: a base state and overlays sampled for a day (flat numbers, so two frames blend)
  function frameOf(base, overlays, day) {
    const s = S[base] || S.clear_sea_breeze, u = (k) => hash(day, base, k);
    const F = { base, overlays: overlays.slice(), legacy: s.legacy_regime || 'K',
      low: { cover: 0, base: 600, top: 900, tau: 0, conv: 0 }, mid: { cover: 0, h: 4500, tau: 0, sheet: 0 }, high: { cover: 0, h: 9500, tau: 0 },
      aod: 0.1, alpha: 1, smoke: 0, vis: 30000, rh: 70, td: 12, air: 20, wind: 3, windDir: 280, gust: 6, gustPeriod: 30,
      fogBeta: 0, fogTop: 0, fogType: 0, fogLand: 0,
      rain: 0, rainType: 0, Dm: 0, Nt: 0, cover: 0, flash: 0, cg: 0, nearKm: 30, hail: 0, bow: 0,
      // (v127) the cumulonimbus for storm.js (base, top m; summer: the high-based monsoon type; ts: a thunderstorm event),
      // and the base state's own sky and rain before a thunderstorm overlay (storm.js blends by how near the cell is)
      cb: { on: 0, base: 1000, top: 8000, cover: 0, summer: 0, ts: 0 }, pre: { rain: 0, vis: 30000, low: 0, mid: 0, high: 0, lowTau: 6 } };
    // clouds, genus by genus into the sky's three layers (a WMO genus -> low / mid / high); tau = beta * thickness,
    // beta = 1.5 LWC / (rho_w reff) (schema derivations; LWC g/m3, reff um -> /m)
    const lowL = [];
    (s.clouds || []).forEach((c, i) => {
      const k = (n) => u('c' + i + n);
      // (base and top from one draw: a low base goes with a low top, the deck keeps its typical thickness)
      const cover = pick(c.cover, k('cv'), 0), b = pick(c.base_m, k('b'), 600), t = Math.max(pick(c.top_m, k('b'), b + 300), b + 50);
      const lwc = pick(c.lwc_gm3, k('l'), 0.2), re = pick(c.reff_um, k('r'), 10), tau = 1.5 * lwc / re * (t - b);
      const g = c.genus || '';
      if (HIGH.test(g)) { F.high.cover = 1 - (1 - F.high.cover) * (1 - cover); F.high.h = b; F.high.tau = clamp(Math.max(F.high.tau, tau), 0.1, 3); }
      else if (MID.test(g)) { F.mid.cover = 1 - (1 - F.mid.cover) * (1 - cover); F.mid.h = (b + t) / 2; F.mid.tau = clamp(Math.max(F.mid.tau, tau), 0.5, 14); F.mid.sheet = /stratus/.test(g) ? 0.8 : F.mid.sheet; }
      else if (LOW.test(g)) lowL.push({ g, cover, b, t, tau });
    });
    for (const L of lowL) {
      // the low deck: the stratiform genus sets the base; a cumulonimbus or nimbostratus also hangs a dark sheet mid-level
      // (its body above the deck) and an anvil into the high layer
      F.low.cover = 1 - (1 - F.low.cover) * (1 - L.cover);
      if (!F.low.set || /^Strat|^Nimbo/.test(L.g)) { F.low.base = L.b; F.low.top = Math.min(L.t, L.b + 1500); F.low.set = 1; }
      F.low.tau = clamp(Math.max(F.low.tau, Math.min(L.tau, 30)), 3, 30);
      if (/^Cumulus|^Cumulonimbus/.test(L.g)) F.low.conv = Math.max(F.low.conv, L.cover);
      if (/^Nimbo|^Cumulonimbus/.test(L.g)) { F.mid.cover = Math.max(F.mid.cover, L.cover * 0.9); F.mid.sheet = 1; F.mid.tau = 14; F.mid.h = Math.min(L.t, 5000); }
      if (/^Cumulonimbus/.test(L.g)) { F.high.cover = Math.max(F.high.cover, L.cover); F.high.tau = Math.max(F.high.tau, 2);
        F.cb = { on: 1, base: L.b, top: L.t, cover: L.cover, summer: L.b > 2000 ? 1 : 0, ts: 0 }; }
    }
    delete F.low.set;
    // air: aerosol, humidity, temperature, wind, visibility
    const ae = s.aerosol || {}, mo = monthOf(day);
    F.aod = pick(ae.aod500, u('aod'), [0.075, 0.08, 0.09, 0.1, 0.11, 0.13, 0.12, 0.12, 0.11, 0.09, 0.08, 0.075][mo]);
    F.alpha = pick(ae.angstrom, u('ae'), 1.0);
    if (base === 'wildfire_smoke') { F.smoke = F.aod * 0.75; F.aod *= 0.3; }
    F.rh = pick(s.humidity?.rh_pct, u('rh'), 70); F.td = pick(s.humidity?.td_c, u('td'), 12); F.air = pick(s.temp_c?.air, u('ta'), 18);
    F.wind = pick(s.wind?.speed_ms, u('w'), 3); F.windDir = pick(s.wind?.dir_from_deg, u('wd'), 280); F.gust = Math.max(F.wind, pick(s.wind?.gust_ms, u('wg'), F.wind * 1.6));
    F.gustPeriod = s.family === 'santa_ana' ? 8 : 30;
    F.vis = pick(s.visibility_m, u('vis'), 30000);
    // rain
    const rn = s.rain || {};
    rainInto(F, rn, u, 1);
    // fog in a base state: mist / rain mist through the layer under the cloud, high fog with the base on the bluffs
    if (s.fog && s.fog.vis_m) { const v = pick(s.fog.vis_m, u('fv'), 4000); F.vis = Math.min(F.vis, v); }
    if (s.fog?.type === 'high_fog' && F.low.base < 250) F.fogTop = F.low.base;
    // lightning
    const lt = s.lightning || {};
    F.flash = pick(lt.flash_rate_per_min, u('fl'), 0); F.cg = pick(lt.cg_fraction, u('cg'), 0); F.nearKm = pick(lt.nearest_km, u('nk'), 30);
    // overlays and events on top
    for (const id of overlays) {
      const o = S[id]; if (!o) continue; const v = (k) => hash(day, id, k);
      if (o.fog) {
        const vis = pick(o.fog.vis_m, v('v'), 300), top = pick(o.fog.top_m, v('t'), 100);
        F.fogType = o.fog.type === 'advection' ? 1 : 2; F.fogTop = Math.max(F.fogTop, top); F.fogVis = vis; F.fogLand = o.fog.type === 'radiation' ? 1 : 0;
        F.rh = Math.max(F.rh, 97);
      }
      if (o.aerosol && o.aerosol.aod500) { F.aod = Math.max(F.aod, pick(o.aerosol.aod500, v('a'), 0.2)); F.alpha = pick(o.aerosol.angstrom, v('al'), F.alpha); }
      if (o.visibility_m) F.vis = Math.min(F.vis, pick(o.visibility_m, v('vv'), F.vis));
      if (id === 'sea_spray_aerosol') F.spray = 1;
      if (id === 'thunderstorm') {
        F.pre = { rain: F.rain, vis: F.vis, low: F.low.cover, mid: F.mid.cover, high: F.high.cover, lowTau: F.low.tau };
        const summer = base === 'monsoon_convection';
        F.cb = { on: 1, base: F.cb.on ? F.cb.base : summer ? 3500 : 800, top: F.cb.on ? Math.max(F.cb.top, summer ? 12500 : 9000) : summer ? 12500 : 9000, cover: Math.max(F.cb.cover, 0.3), summer: summer ? 1 : 0, ts: 1 };
        rainInto(F, o.rain, v, 1);
        F.flash = Math.max(F.flash, pick(o.lightning?.flash_rate_per_min, v('f'), 0.5)); F.cg = pick(o.lightning?.cg_fraction, v('c'), 0.4); F.nearKm = pick(o.lightning?.nearest_km, v('n'), 8);
        F.low.cover = Math.max(F.low.cover, 0.9); F.low.tau = 30; F.low.conv = 1; F.low.base = Math.min(F.low.base, 800);
        F.mid.cover = Math.max(F.mid.cover, 0.9); F.mid.sheet = 1; F.mid.tau = 14; F.high.cover = Math.max(F.high.cover, 0.8); F.high.tau = 2.5;
        F.vis = Math.min(F.vis, 10.7e3 * Math.pow(F.rain, -0.63)); F.gust = Math.max(F.gust, 15); F.wind = Math.max(F.wind, 6);
      }
      if (id === 'hail_graupel') F.hail = 1;
      if (id === 'rainbow') F.bow = 1;
    }
    if (F.fogVis) F.vis = Math.min(F.vis, F.fogVis);
    // the visibility without the rain's own share: the rain's (schema: Vis_km ~ 10.7 R^-0.63) is added in tick() with the
    // rain falling now, so a shower's veil comes and goes with it
    F.visBase = F.vis;
    if (F.rain > 0.05 && F.rainType !== 1) F.vis = Math.min(F.vis, 10.7e3 * Math.pow(F.rain, -0.63));
    F.fogBeta = fogBetaOf(F, F.visBase);
    if (!F.fogTop) F.fogTop = F.rain > 0 || F.rainType ? Math.max(F.low.base, 300) : Math.min(Math.max(F.low.base, 200), 800);
    return F;
  }
  // extinction beyond the clear air's own (the scene has the aerosol through airHaze already): 3.912 / vis, only where
  // the visibility is really down (under 8-12 km), so a clear or overcast day keeps the sky tests' look
  function fogBetaOf(F, vis) { const bAir = 1.2e-5 + F.aod / 600; return Math.max(0, 3.912 / vis - bAir) * smooth(12000, 8000, vis); }
  function rainInto(F, rn, u, w) {
    if (!rn || !rn.type || rn.type === 'none') return;
    const R = pick(rn.rate_mmh, u('rr'), 0);
    const d = dsdOf(rn.dsd, Math.max(R, 0.01));
    F.rain = R * w; F.rainType = RAIN_TYPES.indexOf(rn.type); F.Dm = d.Dm; F.Nt = d.Nt; F.cover = pick(rn.coverage, u('rc'), 1);
    if (rn.type === 'virga_or_showers' && u('vg') < 0.6) { F.rain = 0; }   // most of it evaporates (state note)
  }
  // ---- the real calendar: the day's regime from sunset.js, the state inside it by the monthly shares, the overlays by
  // their days per month; precipitation in a seeded window of the day (it rains for hours, not all day)
  function calendar(day, dayP) {
    const mo = monthOf(day), rg = dayP?.regime || 'K';
    const cand = data.states.filter((s) => s.kind === 'base' && s.legacy_regime === rg);
    const pct = data.base_state_percent_by_month;
    let base = rg === 'K' ? 'clear_sea_breeze' : cand[0]?.id || 'clear_sea_breeze';
    if (cand.length > 1) {
      const w = cand.map((s) => pct[s.id]?.[mo] ?? 0.1), tot = w.reduce((a, b) => a + b, 0);
      let x = hash(day, 'state') * tot; for (let i = 0; i < cand.length; i++) { x -= w[i]; if (x <= 0) { base = cand[i].id; break; } }
    }
    const ov = [];
    if (dayP?.fog) ov.push(rg === 'A' || mo < 2 || mo === 11 ? 'radiation_fog_drift' : 'advection_sea_fog');   // sunset.js's dense-fog night
    for (const o of data.states.filter((s) => s.kind !== 'base')) {
      if (o.id === 'advection_sea_fog' || o.id === 'radiation_fog_drift' || !o.days_per_month) continue;
      const ap = (o.applies_to || []).map((a) => a.split(' ')[0]);
      if (!ap.includes(base) && !ap.includes('all')) continue;
      // the event's days per month spread over the days of the states it applies to
      const share = ap.reduce((a, id) => a + (pct[id]?.[mo] ?? 0), 0) / 100 || 0.1;
      if (hash(day, o.id) < clamp(o.days_per_month[mo] / 30 / share, 0, 0.9)) ov.push(o.id);
    }
    // the window: precipitating states rain from a seeded start for their typical duration
    const dur = { drizzle: [4, 10], showers: [0.3, 2], convective: [0.5, 2] };
    const st = S[base], rt = st?.rain?.type || 'none';
    const [d0, d1] = dur[rt] || [3, 12];
    const start = 24 * hash(day, 'rs'), len = lerp(d0, d1, hash(day, 'rl'));
    return { base, overlays: ov, rainWin: [start, start + len], showerPeriod: rt === 'showers' ? 0.5 + hash(day, 'sp') : 0 };
  }
  // ---- the live state
  const W = { data, S, mode: 'date', base: 'clear_sea_breeze', overlays: [], transMin: 10, speed: 1, t: 0,
    from: null, to: null, k: 1, cur: null, day: null, cal: null,
    ground: { film: 0, damp: 0, pud: 0, roof: 0 }, flashT: -1, flashD: 10, flashN: 0, flash: 0, nextFlash: 1e9, bolt: [0, 0], audio: {}, u: new Float32Array(32) };
  // rain at hour h of the calendar day (window and shower pulses); 1 inside a forced rainy state
  function rainGate(h) {
    if (W.mode === 'forced') {   // a forced shower state comes and goes (10-40 min showers, the rain's coverage the share of time raining)
      const F = W.cur; if (!F || !(F.rainType === 5 || F.rainType === 6 || F.rainType === 7)) return 1;
      const x = 0.5 + 0.5 * Math.cos(2 * Math.PI * (W.t - (W.t0 || 0)) / 2400), c0 = 1 - Math.max(F.cover, 0.25);
      return smooth(c0, Math.min(c0 + 0.15, 1), x);
    }
    if (W.mode !== 'date' || !W.cal) return 1;
    const [a, b] = W.cal.rainWin, x = ((h - a) % 24 + 24) % 24, len = b - a;
    let g = smooth(0, 0.3, x) * smooth(len, len - 0.3, x);
    if (W.cal.showerPeriod) g *= smooth(0.55, 0.8, 0.5 + 0.5 * Math.sin(2 * Math.PI * h / W.cal.showerPeriod + 1.3));   // showers 10-40 min, sun between
    // the calendar keeps the hour round sunset dry: sunset.js's regime and its evening sky come from sunset-hour
    // observations, and its sky (the sky tests' frames) is drawn for an evening the sun gets through to
    if (W.sunsetH !== undefined) g *= smooth(0.75, 1.5, Math.abs(h - W.sunsetH));
    return g;
  }
  function target() { return frameOf(W.base, W.overlays, W.day ?? 0); }
  // set the day (calendar or forced): instant unless smooth
  W.setDay = (day, dayP, mode, h) => {
    W.day = day; W.mode = mode;
    if (mode === 'date') { W.cal = calendar(day, dayP); W.base = W.cal.base; W.overlays = W.cal.overlays; }
    else if (mode === 'clear') { W.cal = null; W.base = 'clear_sea_breeze'; W.overlays = []; }
    W.from = W.to = W.cur = target(); W.k = 1;
    history(h ?? 12);
  };
  // force a state from the picker, blended over transMin minutes of weather time
  W.force = (base, overlays) => {
    W.mode = 'forced'; W.cal = null; W.base = base; W.overlays = overlays; W.t0 = W.t;
    W.from = W.cur ? { ...W.cur, low: { ...W.cur.low }, mid: { ...W.cur.mid }, high: { ...W.cur.high } } : target(); W.to = target(); W.k = W.transMin > 0 ? 0 : 1;
  };
  function blend(a, b, k) {
    const o = {};
    for (const key of Object.keys(b)) {
      const x = a[key], y = b[key];
      if (typeof y === 'number' && typeof x === 'number') o[key] = lerp(x, y, k);
      else if (y && typeof y === 'object' && !Array.isArray(y)) o[key] = blend(x || y, y, k);
      else o[key] = k < 0.5 && x !== undefined ? x : y;
    }
    // drop size and the rain type switch where the rain is: a fading rain keeps its drops
    if (a.rain > 0 && b.rain <= 0) { o.Dm = a.Dm; o.Nt = a.Nt * (1 - k); o.rainType = a.rainType; }
    if (b.rain > 0 && a.rain <= 0) { o.Dm = b.Dm; o.Nt = b.Nt * k; o.rainType = b.rainType; }
    return o;
  }
  // the ground's water from the rain history (mm): a surface film up to 0.5 mm, damp sand's pore water up to 3 mm
  // (drains by gravity in an hour or so, dries by evaporation), standing water in the low spots of the paving up to 8 mm.
  // Evaporation (mm/h) from the air's dryness, the wind and the sun [estimate, the shape of a Penman bulk formula]
  function groundStep(dtH, R, F, sunUp) {
    const g = W.ground, E = (0.06 + 0.05 * F.wind) * (1 - clamp(F.rh, 0, 100) / 100) * (1 + 2 * sunUp) + 0.01;
    const inF = R * dtH;
    g.film = clamp(g.film + inF - E * dtH * 1.5, 0, 0.5);
    g.damp = clamp(g.damp + inF * 0.8 - (E * 0.6 + 0.25 * g.damp / 3) * dtH, 0, 3);
    g.pud = clamp(g.pud + Math.max(0, inF - 0.2 * dtH) * 1.2 - (E * 0.5 + 0.15) * dtH * (g.pud > 0 ? 1 : 0), 0, 8);
    g.roof = clamp(g.roof + inF - E * dtH * 2.5, 0, 0.3);
  }
  // the last 24 hours of the day's weather run on the ground at load, so a morning after a night of rain is wet
  function history(h) {
    W.ground = { film: 0, damp: 0, pud: 0, roof: 0 };
    if (W.mode !== 'date' || !W.cur.rain) return;
    for (let x = h - 24; x < h; x += 0.1) { const hh = ((x % 24) + 24) % 24; groundStep(0.1, x < 0 ? 0 : W.cur.rain * rainGate(hh), W.cur, hh > 7 && hh < 17 ? 1 : 0); }
  }
  // one frame: dt real seconds; h the clock in La Jolla; sunUp 0..1
  W.tick = (dt, h, sunUp) => {
    const dw = dt * W.speed;
    W.t += dw; W.rt = (W.rt || 0) + dt;
    if (W.k < 1) { W.k = Math.min(1, W.k + dw / Math.max(W.transMin * 60, 1)); }
    W.cur = W.k >= 1 ? W.to : blend(W.from, W.to, smooth(0, 1, W.k));
    const F = W.cur, gate = rainGate(h);
    // (v127) a thunderstorm's rain falls under its cell: storm.js says how near (1 under it, 0 far off)
    const ts = F.cb && F.cb.ts > 0.5 && W.tsNear !== undefined, near = ts ? W.tsNear : 1;
    const R = (ts ? lerp(F.pre.rain, F.rain, near) : F.rain) * gate;
    W.rainNow = R; W.gate = gate;
    // the rain's own veil comes and goes with it, and so does a rain mist (a base state's fog with no fog type of its own)
    const vb = F.rainType > 1 && !F.fogType ? lerp(Math.max(F.visBase ?? F.vis, 15000), F.visBase ?? F.vis, gate) : (F.visBase ?? F.vis);
    const vb2 = ts ? lerp(Math.max(F.pre.vis, vb), vb, near) : vb;
    W.visNow = R > 0.05 && F.rainType !== 1 ? Math.min(vb2, 10.7e3 * Math.pow(R, -0.63)) : vb2;
    groundStep(dw / 3600, R, F, sunUp);
    // lightning: flashes as a Poisson train at the frame's rate (inside the rain window), each 3-4 return strokes over
    // 0.2-0.5 s [stroke count and gaps: typical values, estimate]; its light falls off with the distance squared
    const rate = F.flash * (W.mode === 'date' ? gate : 1) / 60;
    if (rate > 0) {
      if (W.nextFlash > 1e8) W.nextFlash = W.t - Math.log(Math.random()) / rate;
      if (W.t >= W.nextFlash) { W.flashT = W.t; W.flashRT = W.rt; W.flashN = 2 + Math.floor(Math.random() * 3); W.flashD = Math.max(1, F.nearKm * (0.3 + Math.random())); W.bolt = [Math.random() * 6.283, W.flashD]; W.nextFlash = W.t - Math.log(Math.random()) / rate; }
    } else W.nextFlash = 1e9;
    const ft = W.rt - (W.flashRT ?? -9);   // (real seconds: the strokes keep their own timing at any speed-up)
    let fl = 0;
    if (W.flashT >= 0 && ft < 0.6) for (let i = 0; i < W.flashN; i++) { const t0 = i * 0.07 + (i ? 0.02 : 0); fl = Math.max(fl, Math.exp(-Math.max(ft - t0, 0) / 0.025) * (ft >= t0 ? 1 : 0) * (i ? 0.6 : 1)); }
    W.flash = fl * Math.min(1, 25 / (W.flashD * W.flashD + 1)) * 40;   // relative to the noon sun on a white surface [estimate]
    // gusts: a slow random envelope with mean gap gustPeriod (Santa Ana: short, sharp) [estimate]
    const gp = Math.max(F.gustPeriod, 4), gn = Math.pow(0.5 + 0.5 * Math.sin(W.t * 6.283 / gp + Math.sin(W.t * 6.283 / (gp * 2.7)) * 2), 4);
    W.windNow = F.wind + (F.gust - F.wind) * gn;
    const g = W.ground;
    W.audio = { rain: R, Dm: F.Dm, drizzle: F.rainType === 1 ? R : 0, wind: W.windNow, gust: gn, santaAna: /santa_ana/.test(F.base) ? 1 : 0, sandDry: 1 - clamp(g.damp / 0.5, 0, 1), hail: F.hail * (R > 1 ? 1 : 0), flash: W.flash, flashD: W.flashD ?? 10, flashT: W.flashT, wt: W.t };
    // the uniform block (wxU, 8 vec4) for the scene and the composite
    const dirR = (F.windDir + 180) * Math.PI / 180;   // the way the wind blows to, map frame (x east, z south)
    const wx = Math.sin(dirR) * W.windNow, wz = -Math.cos(dirR) * W.windNow;
    const fogB = fogBetaOf(F, W.visNow);
    W.u.set([
      R, F.Dm, F.Nt * (R > 0 ? Math.min(1, R / Math.max(F.rain, 1e-3)) : 0), F.rainType,
      fogB, F.fogTop, F.fogType, F.fogLand,
      clamp(g.film / 0.12, 0, 1), clamp(g.damp / 0.6, 0, 1), clamp(g.pud / 3, 0, 1), clamp(g.roof / 0.08, 0, 1),
      wx, wz, W.flash, W.t,
      F.low.cover, F.low.base, F.low.top, F.low.tau,
      W.bolt[0], W.bolt[1], F.hail, F.bow,
      F.rh, W.visNow, W.shoreX ?? 4600, F.low.conv,
      0, 0, 0, 0,
    ]);
    return F;
  };
  // the forced frame's clouds and aerosol into atmos.js's atm (km); in date mode sunset.js has set them already
  // (v129) and in date mode too (the calendar's own state at every hour: a marine-overcast day is overcast at noon),
  // unless ?wx=sunsetsky (W.sunsetSky: sunset.js's date-seeded sky at all hours, the sky tests' frames)
  W.ownClouds = () => W.mode === 'forced' || (W.mode === 'date' && !W.sunsetSky);
  W.applyAtm = (atm) => {
    if (!W.ownClouds() || !W.cur) return;
    const F = W.cur;
    atm.low.cover = F.low.cover; atm.low.base = F.low.base / 1000; atm.low.top = Math.max(F.low.top, F.low.base + 60) / 1000; atm.low.tau = F.low.tau;
    atm.mid.cover = F.mid.cover; atm.mid.h = F.mid.h / 1000; atm.mid.tau = F.mid.tau; atm.mid.sheet = F.mid.sheet;
    atm.high.cover = F.high.cover; atm.high.h = F.high.h / 1000; atm.high.tau = F.high.tau;
    if (Math.abs(atm.aod - F.aod) > 1e-3 || Math.abs(atm.smokeAod - F.smoke) > 1e-3) { atm.aod = F.aod; atm.alpha = F.alpha; atm.smokeAod = F.smoke; atm.dirty = true; }
    atm.gapKm = 0;
  };
  // the ground as it would be after h hours of the current frame's rain (a forced state seen at once, the test views)
  W.soak = (h = 2) => { const F = W.cur; for (let x = 0; x < h; x += 0.05) groundStep(0.05, F.rain, F, 0.5); };
  W.frameOf = frameOf; W.calendar = calendar; W.rainGate = rainGate;
  return W;
}
