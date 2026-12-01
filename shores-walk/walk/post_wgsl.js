// (v122, 4 Nov) depth of field, motion blur and bloom for the walk (new).
//
// Depth of field: a thin lens on the marcher's depth. The scene's alpha is the ray distance (negative on water, over
// 5e4 for sky); planar depth z = d cos(off-axis angle). Circle of confusion on a 24 mm-tall (full-frame equivalent)
// sensor: c = A f |z - S| / (z (S - f)), A = f / N, in scene pixels; the radius is capped at DU.d2.x.
// Pass 1 (tile, 16 px): the largest near-field radius round each tile (its 3x3 tiles), so a blurred foreground spreads
// over the sharp pixels behind it. Pass 2 (gather): 40 taps on a Vogel disc of the larger of that and the pixel's own
// radius, rotated per frame and per pixel so TAA integrates it. Two layers: the pixel's own depth layer (taps behind it
// clamped to its own radius, so the background never bleeds over a sharper foreground) and the nearer taps whose discs
// reach it, composited by their coverage. Each tap's weight is its area share over its own disc, so a bright highlight
// spreads its energy evenly over a round disc (bokeh). Sky pixels: the composite draws the sky; a nearer blurred object
// reaching over one is written premultiplied, with its coverage as alpha = 60000 + 1000 * coverage.
// The pass runs on the jittered scene before TAA, which keeps the pixel's own distance for its reprojection.
export const dofWGSL = /* wgsl */`
struct DU { d0: vec4f, d1: vec4f, d2: vec4f, d3: vec4f };
struct TU { pos: vec4f, right: vec4f, up: vec4f, fwd: vec4f, ppos: vec4f, pright: vec4f, pup: vec4f, pfwd: vec4f, res: vec4f, jit: vec4f };
@group(0) @binding(0) var<uniform> D: DU;
@group(0) @binding(1) var<uniform> T: TU;
@group(0) @binding(2) var sceneT: texture_2d<f32>;
@group(0) @binding(3) var tileT: texture_2d<f32>;
struct VO { @builtin(position) pos: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO { var o: VO; o.pos = vec4f(vec2f(f32(i & 1u), f32(i >> 1u)) * 4.0 - 1.0, 0.0, 1.0); return o; }
fn cosOff(px: vec2f) -> f32 {
  let ndc = vec2f(px.x / D.d0.x * 2.0 - 1.0, 1.0 - px.y / D.d0.y * 2.0);
  let a = ndc.x * D.d0.z * D.d0.w; let b = ndc.y * D.d0.z;
  return inverseSqrt(1.0 + a * a + b * b);
}
// signed radius in pixels (+ far, - near) for planar depth z; d1 = (S, A, f, pixels per metre of sensor)
fn cocR(z: f32) -> f32 {
  let S = D.d1.x; let A = D.d1.y; let f = D.d1.z;
  let c = A * f * (z - S) / (max(z, 1e-3) * max(S - f, 1e-3));
  return clamp(0.5 * c * D.d1.w, -D.d2.x, D.d2.x);
}
// (v129) the air's own softening: light from an object that reaches the eye after a small-angle (forward) scatter on its
// way arrives spread round it. Fog, mist and the rain veil's droplets (5-20 um) throw about half their scatter into a
// diffraction lobe a few degrees wide (lambda / d), the boundary layer's aerosol about a fifth into a few pixels; of the
// object's light that still arrives, the share in the lobe is tau f / (1 + tau f) (single scatter). Drawn as a disc of
// radius (that share) x the cap, so the pier fades and softens together with distance instead of staying crisp up to
// where the veil takes it. tau along the ray: the fog below its top (d3.z, eased over 0.15 top + 20 m), the clear air
// everywhere (d3.y); d3.x the droplets' extinction (/m). Far side of the focus only (adds to the lens's far radius).
fn rAir(px: vec2f, dist: f32) -> f32 {
  if (D.d3.w < 0.5) { return 0.0; }
  let ndc = vec2f(px.x / D.d0.x * 2.0 - 1.0, 1.0 - px.y / D.d0.y * 2.0);
  let rd = normalize(T.fwd.xyz + T.right.xyz * ndc.x * T.right.w * T.up.w + T.up.xyz * ndc.y * T.right.w);
  let y0 = T.pos.y; let y1 = T.pos.y + rd.y * dist; let top = D.d3.z + 0.15 * D.d3.z + 20.0;
  var inF = 1.0;
  if (abs(y1 - y0) > 1e-3) { inF = clamp((top - min(y0, y1)) / abs(y1 - y0), 0.0, 1.0); } else if (y0 > top) { inF = 0.0; }
  let tf = D.d3.x * dist * inF * 0.5 + D.d3.y * dist * 0.2;
  return D.d2.x * 0.85 * tf / (1.0 + tf);
}
fn cocInf() -> f32 { let S = D.d1.x; let A = D.d1.y; let f = D.d1.z; return min(0.5 * A * f / max(S - f, 1e-3) * D.d1.w, D.d2.x); }
// pass 1: the near-field radius, max over this 16 px tile and its eight neighbours (every second pixel)
@fragment fn fsTile(i: VO) -> @location(0) vec4f {
  let tp = vec2i(i.pos.xy); let mx = vec2i(D.d0.xy) - 1;
  var nearM = 0.0;
  for (var y = -16; y < 32; y += 2) {
    for (var x = -16; x < 32; x += 2) {
      let p = clamp(tp * 16 + vec2i(x, y), vec2i(0), mx);
      let s = textureLoad(sceneT, p, 0);
      if (abs(s.a) > 5e4) { continue; }
      nearM = max(nearM, -cocR(abs(s.a) * cosOff(vec2f(p) + 0.5)));
    }
  }
  return vec4f(nearM, 0.0, 0.0, 1.0);
}
// pass 2: the gather (and, when d2.w > 0, camera motion blur over that fraction of the frame)
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let p = vec2i(i.pos.xy); let mx = vec2i(D.d0.xy) - 1;
  let c0 = textureLoad(sceneT, p, 0);
  let sky = abs(c0.a) > 5e4;
  let zc = select(abs(c0.a) * cosOff(i.pos.xy), 1e9, sky);
  var rc = select(cocR(zc), cocInf(), sky);
  if (!sky) { let ra = rAir(i.pos.xy, abs(c0.a)); if (ra > 0.05) { rc = select(-1.0, 1.0, rc >= 0.0) * min(sqrt(rc * rc + ra * ra), D.d2.x); } }
  let nearT = textureLoad(tileT, p / 16, 0).x;
  let K = min(max(nearT, abs(rc)), D.d2.x);
  var outc = c0;
  if (D.d2.z > 0.5 && K >= 0.5) {   // (v129: from 0.5 px, where a neighbour's share starts at zero; 0.75 left a step)
    let N = 40;
    let ign = fract(52.9829189 * fract(dot(i.pos.xy, vec2f(0.06711056, 0.00583715))));
    let rot = 6.2831853 * fract(ign + D.d2.y * 0.6180339);
    let share = K * K / f32(N);
    let rcA = max(abs(rc), 0.5);
    // own layer: the centre (its own pixel's share) and the taps at its depth or behind it
    var bgW = select(1.0 / (3.14159 * rcA * rcA), 0.0, sky);
    var bgC = c0.rgb * bgW;
    var fgC = vec3f(0.0); var fgW = 0.0; var skyW = 0.0;
    for (var k = 0; k < N; k++) {
      let fk = f32(k) + 0.5;
      let rho = K * sqrt(fk / f32(N)); let th = fk * 2.3999632 + rot;
      let q = clamp(p + vec2i(round(vec2f(cos(th), sin(th)) * rho)), vec2i(0), mx);
      let s = textureLoad(sceneT, q, 0);
      let tSky = abs(s.a) > 5e4;
      let zt = select(abs(s.a) * cosOff(vec2f(q) + 0.5), 1e9, tSky);
      var rt = abs(select(cocR(zt), cocInf(), tSky));
      if (!tSky) { let ra = rAir(vec2f(q) + 0.5, abs(s.a)); rt = min(sqrt(rt * rt + ra * ra), D.d2.x); }
      let dl = length(vec2f(q - p));
      if (zt < zc * 0.92 - 0.05) {
        // nearer than the pixel: it covers it where its own disc reaches
        let cov = clamp(rt - dl + 0.5, 0.0, 1.0);
        let w = cov * share / max(rt * rt, 0.25);
        fgC += s.rgb * w; fgW += w;
      } else if (!tSky) {
        // the pixel's own layer or behind it: no wider than the pixel's own disc
        let re = min(rt, rcA);
        let cov = clamp(re - dl + 0.5, 0.0, 1.0);
        let w = cov * share / max(re * re, 0.25);
        bgC += s.rgb * w; bgW += w;
      } else if (!sky) {
        // (v122 check) sky behind a blurred pixel: its share of the pixel's own disc. The sky's colour is drawn by the
        // composite, so the pixel goes out in the sky encoding (premultiplied, the non-sky share in alpha) and its
        // silhouette against the sky blurs on both sides instead of keeping a hard inner edge
        let re = min(rt, rcA);
        let cov = clamp(re - dl + 0.5, 0.0, 1.0);
        skyW += cov * share / max(re * re, 0.25);
      }
    }
    let a = clamp(fgW, 0.0, 1.0);
    let fgc = fgC / max(fgW, 1e-6);
    if (sky) { outc = vec4f(fgc * a, 60000.0 + 1000.0 * a); }
    else if (bgW > 0.0) {
      let sk = skyW / (bgW + skyW);
      if (sk > 0.004) { let ks = (1.0 - a) * sk; outc = vec4f((1.0 - a) * (1.0 - sk) * (bgC / bgW) + a * fgc, 60000.0 + 1000.0 * (1.0 - ks)); }
      else { outc = vec4f(mix(bgC / bgW, fgc, a), c0.a); }
    }
  }
  // motion blur: the pixel's screen motion from the camera's (reprojected as TAA does), over d2.w of the frame
  if (D.d2.w > 0.0 && !sky && outc.a < 5e4) {
    let res = D.d0.xy;
    let ndc = vec2f((i.pos.x + T.jit.x) / res.x * 2.0 - 1.0, 1.0 - (i.pos.y + T.jit.y) / res.y * 2.0);
    let rd = normalize(T.fwd.xyz + T.right.xyz * ndc.x * T.right.w * T.up.w + T.up.xyz * ndc.y * T.right.w);
    let v = T.pos.xyz + rd * abs(c0.a) - T.ppos.xyz; let z = dot(v, T.pfwd.xyz);
    if (z > 0.01) {
      let pn = vec2f(dot(v, T.pright.xyz) / (z * T.right.w * T.up.w), dot(v, T.pup.xyz) / (z * T.right.w));
      let pp = vec2f((pn.x + 1.0) * 0.5 * res.x, (1.0 - pn.y) * 0.5 * res.y);
      var vel = (i.pos.xy - pp) * D.d2.w;
      let vl = length(vel); if (vl > 24.0) { vel *= 24.0 / vl; }
      if (vl > 1.0) {
        var acc = outc.rgb; var n = 1.0;
        for (var k = 1; k <= 8; k++) {
          let q = clamp(p + vec2i(round(vel * (f32(k) / 8.0 - 0.5 - 1.0 / 16.0))), vec2i(0), mx);
          let s = textureLoad(sceneT, q, 0);
          if (abs(s.a) > 5e4 || abs(s.a) < abs(c0.a) * 0.8) { continue; }
          acc += s.rgb; n += 1.0;
        }
        outc = vec4f(acc / n, outc.a);
      }
    }
  }
  return outc;
}
`;
// Bloom: a chain of half-size levels (the 13-tap downsample of Jimenez 2014) from the image after DOF and TAA; the
// composite adds them with weights that fall the way a lens's glare tail does in its wings [estimate]. Sky pixels carry
// no colour here (the composite draws the sky), so the sun's own glare is analytic in the composite.
export const bloomWGSL = /* wgsl */`
@group(0) @binding(0) var srcT: texture_2d<f32>;
@group(0) @binding(1) var lin: sampler;
struct VO { @builtin(position) pos: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO { var o: VO; o.pos = vec4f(vec2f(f32(i & 1u), f32(i >> 1u)) * 4.0 - 1.0, 0.0, 1.0); return o; }
fn tap(uv: vec2f) -> vec3f { return textureSampleLevel(srcT, lin, uv, 0.0).rgb; }   // (sky pixels hold 0, or a premultiplied blurred foreground)
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let src = vec2f(textureDimensions(srcT)); let px = 1.0 / src;
  let uv = i.pos.xy / (src * 0.5);
  let a = tap(uv + px * vec2f(-2.0, -2.0)); let b = tap(uv + px * vec2f(0.0, -2.0)); let c = tap(uv + px * vec2f(2.0, -2.0));
  let d = tap(uv + px * vec2f(-1.0, -1.0)); let e = tap(uv + px * vec2f(1.0, -1.0));
  let f = tap(uv + px * vec2f(-2.0, 0.0)); let g = tap(uv); let h = tap(uv + px * vec2f(2.0, 0.0));
  let j = tap(uv + px * vec2f(-1.0, 1.0)); let k = tap(uv + px * vec2f(1.0, 1.0));
  let l = tap(uv + px * vec2f(-2.0, 2.0)); let m = tap(uv + px * vec2f(0.0, 2.0)); let n = tap(uv + px * vec2f(2.0, 2.0));
  let o = (d + e + j + k) * 0.125 + (a + c + l + n) * 0.03125 + (b + f + h + m) * 0.0625 + g * 0.125;
  return vec4f(min(o, vec3f(6e4)), 1.0);
}
`;
