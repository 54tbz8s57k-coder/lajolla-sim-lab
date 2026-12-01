// WGSL for the 3D MLS-MPM sand solver. See NOTES.md for the equations.
// Fixed-point scale for P2G atomics (i32): 2^19.

export const FP_SCALE = 524288.0;
export const IMP_SCALE = 16.0;

export const UNIFORM_WGSL = /* wgsl */`
struct Uni {
  dims: vec4<u32>,   // nx, ny, nz, N
  g0: vec4<f32>,     // dx, invDx, dt, time
  m0: vec4<f32>,     // lambda, mu, alpha, rho0
  m1: vec4<f32>,     // k0 (cohesion, DP k in Pa), floorMu, gravity, wetTarget
  m2: vec4<f32>,     // damage qc, wetRate (1/s), statsFlag, yCount (sim y)
  b0p: vec4<f32>, b0v: vec4<f32>, b0q: vec4<f32>,
  b1p: vec4<f32>, b1v: vec4<f32>, b1q: vec4<f32>,
  f0: vec4<f32>,     // funnel cx, cz, neckY, enabled
  f1: vec4<f32>,     // neckR, tanA, topY, halfThick
  f2: vec4<f32>,     // tubeLen, plugClosed, wallMu, -
  m3: vec4<f32>,     // floorY, vmaxClamp, vcMode, elastic
  m4: vec4<f32>,     // dryFront (m, <0 off), bed rim top (sim y, 0 off), bed half x, bed half z
  m5: vec4<f32>,     // mu(I) on, d_alpha = sqrt(2)/3 (mu2 - mus), I0, d * sqrt(rho_s)
};
`;

// Signed distance functions shared by the sim and the renderer (sim coordinates, metres).
export const SDF_WGSL = /* wgsl */`
fn sdSeg2(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
  let pa = p - a; let ba = b - a;
  let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
  return length(pa - ba * h);
}
fn sdEll(p: vec3<f32>, r: vec3<f32>) -> f32 {
  let k0 = length(p / r); let k1 = length(p / (r * r));
  return k0 * (k0 - 1.0) / max(k1, 1e-6);
}
fn smin(a: f32, b: f32, k: f32) -> f32 {
  let h = max(k - abs(a - b), 0.0) / k;
  return min(a, b) - h * h * k * 0.25;
}
fn sdCapV(p: vec3<f32>, a: vec3<f32>, h: f32, r: f32) -> f32 {
  let q = p - a;
  return length(vec3<f32>(q.x, q.y - clamp(q.y, 0.0, h), q.z)) - r;
}
// Right foot, toes toward +z, big toe on +x (medial). mir = -1 gives a left foot.
// o = point on the sole plane under the foot centre.
const BALL_Z: f32 = 0.045;
fn sdFoot(pw: vec3<f32>, o: vec3<f32>, yaw: f32, mir: f32, pitch: f32) -> f32 {
  var p = pw - o;
  let c = cos(yaw); let s = sin(yaw);
  p = vec3<f32>(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
  p.x = p.x * mir;
  // toe-off: the foot is rotated by +pitch about the ball line (heel up); evaluate at R^-1 p
  if (pitch != 0.0) {
    let cp = cos(pitch); let sp = sin(pitch);
    let qz = p.z - BALL_Z;
    p = vec3<f32>(p.x, p.y * cp + qz * sp, -p.y * sp + qz * cp + BALL_Z);
  }
  var d = sdEll(p - vec3<f32>(0.0, 0.031, -0.085), vec3<f32>(0.031, 0.031, 0.040));          // heel
  d = smin(d, sdEll(p - vec3<f32>(-0.004, 0.028, 0.040), vec3<f32>(0.046, 0.028, 0.044)), 0.02); // ball
  d = smin(d, sdEll(p - vec3<f32>(-0.018, 0.027, -0.022), vec3<f32>(0.024, 0.027, 0.060)), 0.03); // lateral midfoot
  d = smin(d, sdEll(p - vec3<f32>(0.0, 0.062, -0.015), vec3<f32>(0.040, 0.036, 0.095)), 0.035);  // instep
  d = smin(d, sdEll(p - vec3<f32>(0.026, 0.015, 0.096), vec3<f32>(0.015, 0.015, 0.019)), 0.012);   // big toe
  d = smin(d, sdEll(p - vec3<f32>(0.003, 0.011, 0.099), vec3<f32>(0.010, 0.011, 0.014)), 0.010);
  d = smin(d, sdEll(p - vec3<f32>(-0.015, 0.010, 0.093), vec3<f32>(0.0095, 0.010, 0.013)), 0.010);
  d = smin(d, sdEll(p - vec3<f32>(-0.030, 0.0095, 0.084), vec3<f32>(0.009, 0.0095, 0.012)), 0.010);
  d = smin(d, sdEll(p - vec3<f32>(-0.043, 0.009, 0.071), vec3<f32>(0.0085, 0.009, 0.011)), 0.010);
  d = smin(d, sdCapV(p, vec3<f32>(0.0, 0.07, -0.065), 0.6, 0.036), 0.04);  // ankle / leg
  return d;
}
fn sdCap(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
  let pa = p - a; let ba = b - a;
  let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
  return length(pa - ba * h) - r;
}
// Raking hand: four spread fingers with the tips at o, knuckles up and ahead (+z = drag direction).
fn sdHand(pw: vec3<f32>, o: vec3<f32>, yaw: f32, r: f32) -> f32 {
  var p = pw - o;
  let c = cos(yaw); let s = sin(yaw);
  p = vec3<f32>(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
  var d = 1e9;
  for (var i = 0; i < 4; i++) {
    let x = (f32(i) - 1.5) * 0.030;
    let tip = vec3<f32>(x, r, -0.004 * abs(f32(i) - 1.5));
    let mid = vec3<f32>(x * 0.92, 0.040, 0.018);
    let kn = vec3<f32>(x * 0.75, 0.072, 0.030);
    d = min(d, smin(sdCap(p, tip, mid, r), sdCap(p, mid, kn, r * 1.08), 0.006));
  }
  d = smin(d, sdEll(p - vec3<f32>(0.0, 0.088, 0.052), vec3<f32>(0.050, 0.020, 0.048)), 0.02);   // palm
  d = smin(d, sdCap(p, vec3<f32>(-0.052, 0.080, 0.050), vec3<f32>(-0.060, 0.045, 0.010), 0.010), 0.012);  // thumb
  d = smin(d, sdCap(p, vec3<f32>(0.0, 0.095, 0.085), vec3<f32>(0.0, 0.55, 0.42), 0.030), 0.03);  // wrist / forearm
  return d;
}
// bp: xyz position (stick: tip, foot: sole centre, hand: fingertips), w = type (0 none, 1 stick, 2 foot, 3 plate, 4 hand)
// bv: xyz velocity, w = yaw.  bq: stick/plate/hand: radius, length, -, friction; foot: pitch, pitch rate, mirror, friction
fn bodySdf(p: vec3<f32>, bp: vec4<f32>, bv: vec4<f32>, bq: vec4<f32>) -> f32 {
  if (bp.w < 0.5) { return 1e9; }
  if (bp.w < 1.5) { return sdCapV(p, bp.xyz + vec3<f32>(0.0, bq.x, 0.0), bq.y, bq.x); }
  if (bp.w > 3.5) { return sdHand(p, bp.xyz, bv.w, bq.x); }
  if (bp.w > 2.5) {   // static pedestal ("plate"): vertical cylinder radius bq.x, top face at bp.y, no bottom
    let q = vec2<f32>(length(p.xz - bp.xz) - bq.x, p.y - bp.y);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0)));
  }
  return sdFoot(p, bp.xyz, bv.w, bq.z, bq.x);
}
// rigid-body velocity at p: translation, plus the foot's toe-off rotation about the ball line
fn bodyVel(p: vec3<f32>, bp: vec4<f32>, bv: vec4<f32>, bq: vec4<f32>) -> vec3<f32> {
  var v = bv.xyz;
  if (bp.w > 1.5 && bp.w < 2.5 && bq.y != 0.0) {
    let c = cos(bv.w); let s = sin(bv.w);
    let ax = vec3<f32>(c, 0.0, -s);                       // foot lateral axis (world)
    let piv = bp.xyz + BALL_Z * vec3<f32>(s, 0.0, c);
    v = v + bq.y * cross(ax, p - piv);
  }
  return v;
}
// Raised rim around a sunken sand bed (the beach surface around the sim patch): solid where outside the
// bed rectangle and below the rim top. Returns (inside, normal).
fn rimSolid(xp: vec3<f32>, m4: vec4<f32>, dx: f32) -> vec4<f32> {
  if (m4.y <= 0.0 || xp.y >= m4.y) { return vec4<f32>(0.0); }
  let xw = xp.x - 0.5; let zw = xp.z - 0.5;
  let ox = abs(xw) - m4.z; let oz = abs(zw) - m4.w;
  let ph = max(ox, oz);
  if (ph <= 0.25 * dx) { return vec4<f32>(0.0); }
  if (ph < m4.y - xp.y) {
    if (ox > oz) { return vec4<f32>(-sign(xw), 0.0, 0.0, 1.0); }
    return vec4<f32>(0.0, 0.0, -sign(zw), 1.0);
  }
  return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
fn funnelSdf(p: vec3<f32>, f0: vec4<f32>, f1: vec4<f32>, f2: vec4<f32>) -> f32 {
  if (f0.w < 0.5) { return 1e9; }
  let r = length(p.xz - f0.xy);
  let q = vec2<f32>(r, p.y - f0.z);
  // shell centre line pushed out by the half thickness so the INNER wall sits at the nominal radius
  let R0 = f1.x + f1.w; let tl = f2.x; let H = f1.z - f0.z;
  let a = vec2<f32>(R0, -tl); let b = vec2<f32>(R0, 0.0); let c = vec2<f32>(R0 + H * f1.y, H);
  var d = min(sdSeg2(q, a, b), sdSeg2(q, b, c));
  if (f2.y > 0.5) { d = min(d, sdSeg2(q, vec2<f32>(0.0, -tl), a)); }
  return d - f1.w;
}
`;

const SDF_NORMALS = /* wgsl */`
fn bodyN(p: vec3<f32>, bp: vec4<f32>, bv: vec4<f32>, bq: vec4<f32>, e: f32) -> vec3<f32> {
  let k = vec2<f32>(1.0, -1.0);
  let n = k.xyy * bodySdf(p + k.xyy * e, bp, bv, bq) + k.yyx * bodySdf(p + k.yyx * e, bp, bv, bq)
        + k.yxy * bodySdf(p + k.yxy * e, bp, bv, bq) + k.xxx * bodySdf(p + k.xxx * e, bp, bv, bq);
  return normalize(n + vec3<f32>(0.0, 1e-9, 0.0));
}
fn funnelN(p: vec3<f32>, e: f32) -> vec3<f32> {
  let k = vec2<f32>(1.0, -1.0);
  let n = k.xyy * funnelSdf(p + k.xyy * e, U.f0, U.f1, U.f2) + k.yyx * funnelSdf(p + k.yyx * e, U.f0, U.f1, U.f2)
        + k.yxy * funnelSdf(p + k.yxy * e, U.f0, U.f1, U.f2) + k.xxx * funnelSdf(p + k.xxx * e, U.f0, U.f1, U.f2);
  return normalize(n + vec3<f32>(0.0, 1e-9, 0.0));
}
// Hu 2018 Eq. 25, "separate" boundary with Coulomb friction mu.
fn projSep(v: vec3<f32>, n: vec3<f32>, mu: f32) -> vec3<f32> {
  let vn = dot(v, n);
  if (vn >= 0.0) { return v; }
  let vt = v - vn * n;
  let lt = length(vt);
  if (lt < 1e-9) { return vec3<f32>(0.0); }
  return vt * (max(0.0, lt + mu * vn) / lt);
}
`;

const HEAD = UNIFORM_WGSL + `
@group(0) @binding(0) var<uniform> U: Uni;
const FPS: f32 = ${FP_SCALE.toFixed(1)};
const INV_FPS: f32 = ${(1 / FP_SCALE).toExponential(8)};
const IMPS: f32 = ${IMP_SCALE.toFixed(1)};
` + SDF_WGSL + SDF_NORMALS;

// ---------------------------------------------------------------- P2G
export const P2G_WGSL = HEAD + /* wgsl */`
@group(1) @binding(0) var<storage, read> pos: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> vel: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> Cm: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read> tau: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read_write> grid: array<atomic<i32>>;

fn toFix(x: f32) -> i32 { return i32(round(clamp(x, -4000.0, 4000.0) * FPS)); }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= U.dims.w) { return; }
  let dx = U.g0.x; let invDx = U.g0.y; let dt = U.g0.z;
  let xp = pos[p].xyz;
  let v = vel[p].xyz;
  let C = mat3x3<f32>(Cm[3u*p].xyz, Cm[3u*p+1u].xyz, Cm[3u*p+2u].xyz);
  let t0 = tau[2u*p]; let t1 = tau[2u*p+1u];
  let T = mat3x3<f32>(vec3<f32>(t0.x, t0.w, t1.x), vec3<f32>(t0.w, t0.y, t1.y), vec3<f32>(t1.x, t1.y, t0.z));
  // Hu 2018 Eq. 16/18 folded into the APIC affine matrix (Q_p / m_p, §6)
  let A = C - (dt * 4.0 * invDx * invDx / U.m0.w) * T;
  let gx = xp * invDx;
  let base = vec3<i32>(floor(gx - 0.5));
  let fx = gx - vec3<f32>(base);
  var w: array<vec3<f32>, 3>;
  w[0] = 0.5 * (1.5 - fx) * (1.5 - fx);
  w[1] = 0.75 - (fx - 1.0) * (fx - 1.0);
  w[2] = 0.5 * (fx - 0.5) * (fx - 0.5);
  let ny = i32(U.dims.y); let nz = i32(U.dims.z);
  for (var i = 0; i < 3; i++) {
    for (var j = 0; j < 3; j++) {
      for (var k = 0; k < 3; k++) {
        let wt = w[i].x * w[j].y * w[k].z;
        let dpos = (vec3<f32>(f32(i), f32(j), f32(k)) - fx) * dx;
        let mom = wt * (v + A * dpos);
        let n = base + vec3<i32>(i, j, k);
        let idx = u32((n.x * ny + n.y) * nz + n.z) * 4u;
        atomicAdd(&grid[idx], toFix(wt));
        atomicAdd(&grid[idx + 1u], toFix(mom.x));
        atomicAdd(&grid[idx + 2u], toFix(mom.y));
        atomicAdd(&grid[idx + 3u], toFix(mom.z));
      }
    }
  }
}
`;

// ---------------------------------------------------------------- per-frame counting sort into 4^3-cell blocks
const SORT_HEAD = HEAD + /* wgsl */`
fn blockOf(x: vec3<f32>) -> u32 {
  let c = vec3<u32>(clamp(vec3<i32>(floor(x * U.g0.y)), vec3<i32>(0), vec3<i32>(U.dims.xyz) - 1)) / 4u;
  let nb = U.dims.xyz / 4u;
  return (c.x * nb.y + c.y) * nb.z + c.z;
}
`;
export const SORT_COUNT_WGSL = SORT_HEAD + /* wgsl */`
@group(1) @binding(0) var<storage, read> pos: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> bcount: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> rank: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= U.dims.w) { return; }
  rank[p] = atomicAdd(&bcount[blockOf(pos[p].xyz)], 1u);
}
`;
export const SORT_SCAN_WGSL = SORT_HEAD + /* wgsl */`
@group(1) @binding(0) var<storage, read_write> bcount: array<atomic<u32>>;
@group(1) @binding(1) var<storage, read_write> bstart: array<u32>;
var<workgroup> sums: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  let nb3 = U.dims.xyz / 4u;
  let nb = nb3.x * nb3.y * nb3.z;
  let per = (nb + 255u) / 256u;
  let b0 = li * per;
  var s = 0u;
  for (var i = 0u; i < per; i++) { let b = b0 + i; if (b < nb) { s = s + atomicLoad(&bcount[b]); } }
  sums[li] = s;
  workgroupBarrier();
  // Hillis-Steele inclusive scan over 256 partial sums
  for (var off = 1u; off < 256u; off = off << 1u) {
    var v = 0u;
    if (li >= off) { v = sums[li - off]; }
    workgroupBarrier();
    sums[li] = sums[li] + v;
    workgroupBarrier();
  }
  var run = 0u;
  if (li > 0u) { run = sums[li - 1u]; }
  for (var i = 0u; i < per; i++) {
    let b = b0 + i;
    if (b < nb) { bstart[b] = run; run = run + atomicLoad(&bcount[b]); atomicStore(&bcount[b], 0u); }
  }
}
`;
export const SORT_SCATTER_WGSL = SORT_HEAD + /* wgsl */`
@group(1) @binding(0) var<storage, read> pos: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> bstart: array<u32>;
@group(1) @binding(2) var<storage, read> rank: array<u32>;
@group(1) @binding(3) var<storage, read_write> order: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= U.dims.w) { return; }
  order[bstart[blockOf(pos[p].xyz)] + rank[p]] = p;
}
`;

// ---------------------------------------------------------------- P2G with a shared-memory tile
// Each workgroup takes 256 consecutive particles of the block-sorted order. Their 27-node stencils
// are accumulated with workgroup atomics into an 8x8x12 node tile anchored at the smallest base
// cell of the group, then the tile is flushed with one global atomic per non-zero entry.
// Particles whose stencil does not fit the tile scatter straight to global memory (same result).
export const P2G_TILED_WGSL = HEAD + /* wgsl */`
@group(1) @binding(0) var<storage, read> pos: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> vel: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read> Cm: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read> tau: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read_write> grid: array<atomic<i32>>;
@group(1) @binding(5) var<storage, read> order: array<u32>;

const TX: i32 = 8; const TY: i32 = 8; const TZ: i32 = 12;
const TN: u32 = 768u;
var<workgroup> tile: array<atomic<i32>, 3072>;
var<workgroup> anc: array<atomic<i32>, 3>;

fn toFix(x: f32) -> i32 { return i32(round(clamp(x, -4000.0, 4000.0) * FPS)); }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  for (var j = li; j < 3072u; j = j + 256u) { atomicStore(&tile[j], 0); }
  if (li < 3u) { atomicStore(&anc[li], 1000000); }
  workgroupBarrier();
  let valid = gid.x < U.dims.w;
  let dx = U.g0.x; let invDx = U.g0.y; let dt = U.g0.z;
  var p = 0u;
  if (valid) { p = order[gid.x]; }
  let xp = pos[p].xyz;
  let gx = xp * invDx;
  let base = vec3<i32>(floor(gx - 0.5));
  if (valid) { atomicMin(&anc[0], base.x); atomicMin(&anc[1], base.y); atomicMin(&anc[2], base.z); }
  workgroupBarrier();
  let a = vec3<i32>(atomicLoad(&anc[0]), atomicLoad(&anc[1]), atomicLoad(&anc[2]));
  let ny = i32(U.dims.y); let nz = i32(U.dims.z);
  if (valid) {
    let v = vel[p].xyz;
    let C = mat3x3<f32>(Cm[3u*p].xyz, Cm[3u*p+1u].xyz, Cm[3u*p+2u].xyz);
    let t0 = tau[2u*p]; let t1 = tau[2u*p+1u];
    let T = mat3x3<f32>(vec3<f32>(t0.x, t0.w, t1.x), vec3<f32>(t0.w, t0.y, t1.y), vec3<f32>(t1.x, t1.y, t0.z));
    let A = C - (dt * 4.0 * invDx * invDx / U.m0.w) * T;
    let fx = gx - vec3<f32>(base);
    var w: array<vec3<f32>, 3>;
    w[0] = 0.5 * (1.5 - fx) * (1.5 - fx);
    w[1] = 0.75 - (fx - 1.0) * (fx - 1.0);
    w[2] = 0.5 * (fx - 0.5) * (fx - 0.5);
    let lb = base - a;
    let inTile = lb.x + 2 < TX && lb.y + 2 < TY && lb.z + 2 < TZ;
    for (var i = 0; i < 3; i++) {
      for (var j = 0; j < 3; j++) {
        for (var k = 0; k < 3; k++) {
          let wt = w[i].x * w[j].y * w[k].z;
          let dpos = (vec3<f32>(f32(i), f32(j), f32(k)) - fx) * dx;
          let mom = wt * (v + A * dpos);
          if (inTile) {
            let t = u32(((lb.x + i) * TY + (lb.y + j)) * TZ + (lb.z + k)) * 4u;
            atomicAdd(&tile[t], toFix(wt));
            atomicAdd(&tile[t + 1u], toFix(mom.x));
            atomicAdd(&tile[t + 2u], toFix(mom.y));
            atomicAdd(&tile[t + 3u], toFix(mom.z));
          } else {
            let n = base + vec3<i32>(i, j, k);
            let idx = u32((n.x * ny + n.y) * nz + n.z) * 4u;
            atomicAdd(&grid[idx], toFix(wt));
            atomicAdd(&grid[idx + 1u], toFix(mom.x));
            atomicAdd(&grid[idx + 2u], toFix(mom.y));
            atomicAdd(&grid[idx + 3u], toFix(mom.z));
          }
        }
      }
    }
  }
  workgroupBarrier();
  let nx = i32(U.dims.x);
  for (var j = li; j < TN; j = j + 256u) {
    let m = atomicLoad(&tile[j * 4u]);
    if (m != 0) {
      let tz = i32(j) % TZ; let ty = (i32(j) / TZ) % TY; let tx = i32(j) / (TZ * TY);
      let n = a + vec3<i32>(tx, ty, tz);
      if (n.x < nx && n.y < ny && n.z < nz) {
        let idx = u32((n.x * ny + n.y) * nz + n.z) * 4u;
        atomicAdd(&grid[idx], m);
        atomicAdd(&grid[idx + 1u], atomicLoad(&tile[j * 4u + 1u]));
        atomicAdd(&grid[idx + 2u], atomicLoad(&tile[j * 4u + 2u]));
        atomicAdd(&grid[idx + 3u], atomicLoad(&tile[j * 4u + 3u]));
      }
    }
  }
}
`;

// ---------------------------------------------------------------- grid update
export const GRID_WGSL = HEAD + /* wgsl */`
@group(1) @binding(0) var<storage, read_write> grid: array<atomic<i32>>;
@group(1) @binding(1) var<storage, read_write> gridV: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> bodyImp: array<atomic<i32>>;
@group(1) @binding(3) var<storage, read_write> gmPart: array<f32>;

var<workgroup> wImp: array<atomic<i32>, 6>;
var<workgroup> wMass: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  if (li < 6u) { atomicStore(&wImp[li], 0); }
  workgroupBarrier();
  let nx = U.dims.x; let ny = U.dims.y; let nz = U.dims.z;
  let total = nx * ny * nz;
  let idx = gid.x + gid.y * nwg.x * 256u;
  var mass = 0.0;
  if (idx < total) {
    let mi = atomicExchange(&grid[idx * 4u], 0);
    let px = atomicExchange(&grid[idx * 4u + 1u], 0);
    let py = atomicExchange(&grid[idx * 4u + 2u], 0);
    let pz = atomicExchange(&grid[idx * 4u + 3u], 0);
    var v = vec3<f32>(0.0);
    if (mi > 0) {
      mass = f32(mi) * INV_FPS;
      v = vec3<f32>(f32(px), f32(py), f32(pz)) * INV_FPS / mass;
      v.y = v.y - U.m1.z * U.g0.z;                      // gravity, Eq. 26
      let z = idx % nz; let y = (idx / nz) % ny; let x = idx / (ny * nz);
      let dx = U.g0.x;
      let xp = vec3<f32>(f32(x), f32(y), f32(z)) * dx;
      if (xp.y < U.m3.x) { v = projSep(v, vec3<f32>(0.0, 1.0, 0.0), U.m1.y); }  // beach floor
      let rim = rimSolid(xp, U.m4, dx);
      if (rim.w > 0.5) { v = projSep(v, rim.xyz, U.m1.y); }                      // beach around a sunken bed
      if (x < 3u && v.x < 0.0) { v.x = 0.0; }
      if (x > nx - 4u && v.x > 0.0) { v.x = 0.0; }
      if (z < 3u && v.z < 0.0) { v.z = 0.0; }
      if (z > nz - 4u && v.z > 0.0) { v.z = 0.0; }
      if (y > ny - 4u && v.y > 0.0) { v.y = 0.0; }
      if (U.f0.w > 0.5) {
        if (funnelSdf(xp, U.f0, U.f1, U.f2) < 0.0) { v = projSep(v, funnelN(xp, 0.3 * dx), U.f2.z); }
      }
      if (U.b0p.w > 0.5) {
        if (bodySdf(xp, U.b0p, U.b0v, U.b0q) < 0.0) {
          let n = bodyN(xp, U.b0p, U.b0v, U.b0q, 0.3 * dx);
          let vb = bodyVel(xp, U.b0p, U.b0v, U.b0q);
          let vn = vb + projSep(v - vb, n, U.b0q.w);
          let imp = mass * (v - vn) * IMPS;
          atomicAdd(&wImp[0], i32(round(imp.x))); atomicAdd(&wImp[1], i32(round(imp.y))); atomicAdd(&wImp[2], i32(round(imp.z)));
          v = vn;
        }
      }
      if (U.b1p.w > 0.5) {
        if (bodySdf(xp, U.b1p, U.b1v, U.b1q) < 0.0) {
          let n = bodyN(xp, U.b1p, U.b1v, U.b1q, 0.3 * dx);
          let vb = bodyVel(xp, U.b1p, U.b1v, U.b1q);
          let vn = vb + projSep(v - vb, n, U.b1q.w);
          let imp = mass * (v - vn) * IMPS;
          atomicAdd(&wImp[3], i32(round(imp.x))); atomicAdd(&wImp[4], i32(round(imp.y))); atomicAdd(&wImp[5], i32(round(imp.z)));
          v = vn;
        }
      }
    }
    gridV[idx] = vec4<f32>(v, mass);
  }
  wMass[li] = mass;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (li < s) { wMass[li] = wMass[li] + wMass[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u && U.m2.z > 0.5) { gmPart[wid.x + wid.y * nwg.x] = wMass[0]; }
  if (li < 6u) {
    let val = atomicLoad(&wImp[li]);
    if (val != 0) { atomicAdd(&bodyImp[li], val); }
  }
}
`;

// ---------------------------------------------------------------- G2P + F update + plasticity + advection
export const G2P_WGSL = HEAD + /* wgsl */`
@group(1) @binding(0) var<storage, read_write> pos: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> vel: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> Cm: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> Fm: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read_write> tau: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read> gridV: array<vec4<f32>>;
@group(1) @binding(6) var<storage, read_write> counters: array<atomic<u32>>;

fn jacobiRot(A: ptr<function, mat3x3<f32>>, V: ptr<function, mat3x3<f32>>, p: u32, q: u32) {
  let apq = (*A)[q][p];
  if (abs(apq) < 1e-30) { return; }
  let app = (*A)[p][p]; let aqq = (*A)[q][q];
  let theta = (aqq - app) / (2.0 * apq);
  var t = 1.0 / (abs(theta) + sqrt(theta * theta + 1.0));
  if (theta < 0.0) { t = -t; }
  let c = 1.0 / sqrt(t * t + 1.0); let s = t * c;
  var J = mat3x3<f32>(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  J[p][p] = c; J[q][q] = c; J[q][p] = s; J[p][q] = -s;
  *A = transpose(J) * (*A) * J;
  *V = (*V) * J;
}

struct SVD { U: mat3x3<f32>, S: vec3<f32>, V: mat3x3<f32> };

fn anyPerp(u: vec3<f32>) -> vec3<f32> {
  var a = vec3<f32>(1.0, 0.0, 0.0);
  if (abs(u.x) > 0.8) { a = vec3<f32>(0.0, 1.0, 0.0); }
  return normalize(a - dot(a, u) * u);
}

fn svd3(F: mat3x3<f32>) -> SVD {
  var A = transpose(F) * F;
  var V = mat3x3<f32>(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  for (var sw = 0; sw < 5; sw++) {
    jacobiRot(&A, &V, 0u, 1u);
    jacobiRot(&A, &V, 0u, 2u);
    jacobiRot(&A, &V, 1u, 2u);
  }
  var d = vec3<f32>(A[0][0], A[1][1], A[2][2]);
  // sort descending, keep det(V) = +1 (swap two columns and negate one)
  if (d.x < d.y) { let t = d.x; d.x = d.y; d.y = t; let c = V[0]; V[0] = V[1]; V[1] = -c; }
  if (d.x < d.z) { let t = d.x; d.x = d.z; d.z = t; let c = V[0]; V[0] = V[2]; V[2] = -c; }
  if (d.y < d.z) { let t = d.y; d.y = d.z; d.z = t; let c = V[1]; V[1] = V[2]; V[2] = -c; }
  let B = F * V;
  let s1 = length(B[0]);
  var u1 = vec3<f32>(1.0, 0.0, 0.0);
  if (s1 > 1e-12) { u1 = B[0] / s1; }
  let b2 = B[1] - dot(u1, B[1]) * u1;
  let s2 = length(b2);
  var u2 = anyPerp(u1);
  if (s2 > 1e-12) { u2 = b2 / s2; }
  let u3 = cross(u1, u2);
  let s3 = dot(u3, B[2]);
  var r: SVD;
  r.U = mat3x3<f32>(u1, u2, u3);
  r.S = vec3<f32>(s1, s2, s3);
  r.V = V;
  return r;
}

fn badf(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }
fn bad3(v: vec3<f32>) -> bool { return badf(v.x) || badf(v.y) || badf(v.z); }

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = gid.x;
  if (p >= U.dims.w) { return; }
  let dx = U.g0.x; let invDx = U.g0.y; let dt = U.g0.z;
  let P0 = pos[p];
  let xp = P0.xyz;
  let gx = xp * invDx;
  let base = vec3<i32>(floor(gx - 0.5));
  let fx = gx - vec3<f32>(base);
  var w: array<vec3<f32>, 3>;
  w[0] = 0.5 * (1.5 - fx) * (1.5 - fx);
  w[1] = 0.75 - (fx - 1.0) * (fx - 1.0);
  w[2] = 0.5 * (fx - 0.5) * (fx - 0.5);
  let ny = i32(U.dims.y); let nz = i32(U.dims.z);
  var v = vec3<f32>(0.0);
  var B = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
  for (var i = 0; i < 3; i++) {
    for (var j = 0; j < 3; j++) {
      for (var k = 0; k < 3; k++) {
        let wt = w[i].x * w[j].y * w[k].z;
        let dpos = (vec3<f32>(f32(i), f32(j), f32(k)) - fx) * dx;
        let n = base + vec3<i32>(i, j, k);
        let gv = gridV[u32((n.x * ny + n.y) * nz + n.z)].xyz;
        v = v + wt * gv;
        B = B + mat3x3<f32>(gv * (wt * dpos.x), gv * (wt * dpos.y), gv * (wt * dpos.z));
      }
    }
  }
  var C = B * (4.0 * invDx * invDx);                              // Eq. 28 (APIC D_p^-1 = 4/dx^2)
  let f0 = Fm[3u*p]; let f1 = Fm[3u*p+1u]; let f2 = Fm[3u*p+2u];
  // The buffer stores D = F - I, not F: near I an f32 F loses diagonal increments below 6e-8 (dt C is
  // often 1e-8), which biased F against the real deformation (Test 3 creep). (I + dt C)(I + D) - I:
  let I3 = mat3x3<f32>(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  let D0 = mat3x3<f32>(f0.xyz, f1.xyz, f2.xyz);
  let dC = dt * C;
  var Dn = D0 + dC + dC * D0;                                       // Eq. 17
  var F = I3 + Dn;

  // ---- wetness (drives cohesion and colour)
  let V0 = vel[p];
  var wet = V0.w;
  let wr = U.m2.y * dt;
  var wtgt = U.m1.w;
  // drying front (castle): a particle dries once the front, moving in from the surface, passes its
  // noisy depth (stored in F row 1 .w at seeding), so the shell dries first and clods keep a damp core
  if (U.m4.x >= 0.0) { wtgt = select(1.0, 0.0, f1.w < U.m4.x); }
  wet = wet + clamp(wtgt - wet, -wr, wr);

  // ---- Drucker-Prager return mapping (Klar 2016 §7.3) with cohesion apex shift
  let t1old = tau[2u*p+1u];
  var q = t1old.z; var vc = t1old.w;
  let lam = U.m0.x; let mu = U.m0.y; let alpha = U.m0.z;
  let gdot0 = Cm[3u*p].w;                 // plastic shear rate of the previous substep (mu(I))
  let kc = U.m1.x * wet * f0.w * max(0.0, 1.0 - q / U.m2.x);
  let trApex = kc / (alpha * (3.0 * lam + 2.0 * mu));
  let sv = svd3(F);
  let sig = max(sv.S, vec3<f32>(1e-4));
  let lsig = log(sig);
  if (U.m3.z < 0.5) { vc = 0.0; }
  let e = lsig + vec3<f32>(vc / 3.0);
  let tr = e.x + e.y + e.z;
  let eh = e - vec3<f32>(tr / 3.0);
  let en = length(eh);
  var enew = e;
  var gdot = 0.0;
  if (U.m3.w > 0.5) {
    // debug: purely elastic
  } else if (tr >= trApex) {
    enew = vec3<f32>(trApex / 3.0);
    q = q + length(e - enew);
  } else {
    // mu(I) (Jop, Forterre & Pouliquen 2006): friction rises with the inertial number
    // I = gdot d / sqrt(P / rho_s); alpha = sqrt(2)/3 mu matches the cone to mu in simple shear.
    var al = alpha;
    if (U.m5.x > 0.5) {
      let P = max(-(3.0 * lam + 2.0 * mu) * tr / 3.0, 1.0);
      let I = gdot0 * U.m5.w / sqrt(P);
      al = alpha + U.m5.y * I / (U.m5.z + I);
    }
    let dg = en + (3.0 * lam + 2.0 * mu) / (2.0 * mu) * al * (tr - trApex);
    if (dg > 0.0 && en > 1e-12) { enew = e - (dg / en) * eh; gdot = 1.41421356 * dg / dt; }
  }
  vc = vc + (lsig.x + lsig.y + lsig.z) - (enew.x + enew.y + enew.z);
  // Rebuild F = U exp(enew) V^T as a multiplicative correction of the trial F (= U Sigma V^T):
  // F_new = F V diag(exp(enew - ln Sigma)) V^T, applied to D = F - I. Inside the cone with vc = 0 the
  // correction is exactly I and D is kept bit for bit. Proof bug (Test 3): re-composing U exp(ln Sigma) V^T
  // every substep in f32 (plus storing F rather than F - I) gave a biased ~3e-7 relative error per
  // substep, so resting piles slowly swelled (+7 % potential energy in 60 s).
  let dl = enew - lsig;
  if (all(sv.S > vec3<f32>(1e-4))) {
    if (any(dl != vec3<f32>(0.0))) {
      // exp(dl) - 1 without cancellation for small dl
      let em = select(exp(dl) - vec3<f32>(1.0), dl * (vec3<f32>(1.0) + dl * (vec3<f32>(0.5) + dl / 6.0)), abs(dl) < vec3<f32>(1e-2));
      let Mi = sv.V * mat3x3<f32>(em.x, 0.0, 0.0, 0.0, em.y, 0.0, 0.0, 0.0, em.z) * transpose(sv.V);
      Dn = Dn + Mi + Dn * Mi;                                       // (I + Dn)(I + Mi) - I
    }
  } else {
    let sn = exp(enew);
    Dn = sv.U * mat3x3<f32>(sn.x, 0.0, 0.0, 0.0, sn.y, 0.0, 0.0, 0.0, sn.z) * transpose(sv.V) - I3;
  }
  F = I3 + Dn;
  let trn = enew.x + enew.y + enew.z;
  let ts = 2.0 * mu * enew + vec3<f32>(lam * trn);
  let Tm = sv.U * mat3x3<f32>(ts.x, 0.0, 0.0, 0.0, ts.y, 0.0, 0.0, 0.0, ts.z) * transpose(sv.U);

  // ---- advection + boundaries
  let vmax = U.m3.y;
  let sp = length(v);
  if (sp > vmax) { v = v * (vmax / sp); }
  var x = xp + dt * v;
  // No particle clamp at the floor: support and Coulomb friction come from the grid BC nodes
  // (y < floorY) as in Hu's mls-mpm88; a frictionless particle clamp made the bed slippery.
  if (U.f0.w > 0.5) {
    let d = funnelSdf(x, U.f0, U.f1, U.f2);
    if (d < 0.0) {
      let n = funnelN(x, 0.3 * dx);
      x = x - d * n;
      v = projSep(v, n, U.f2.z);   // Coulomb friction here too (a frictionless push-out made walls slippery)
    }
  }
  // Bodies: push particles out with the same Coulomb rule as the grid BC (Eq. 25). The static plate
  // (type 3) gets NO particle push-out, exactly like the floor: support and friction come from its grid
  // nodes only. Proof bug: the frictionless push-out let a slab slide across the plate at constant speed.
  if (U.b0p.w > 0.5 && abs(U.b0p.w - 3.0) > 0.5) {
    let d = bodySdf(x, U.b0p, U.b0v, U.b0q);
    if (d < 0.0) {
      // push out at most 0.25 dx per substep and remove only the approaching normal velocity: a full
      // push-out of deep particles (thin toes, fast contact) flung them out of the far side of the body
      let n = bodyN(x, U.b0p, U.b0v, U.b0q, 0.3 * dx);
      x = x + min(-d, 0.25 * dx) * n;
      let vb = bodyVel(x, U.b0p, U.b0v, U.b0q);
      let vn = dot(v - vb, n);
      if (vn < 0.0) { v = v - vn * n; }
    }
  }
  if (U.b1p.w > 0.5 && abs(U.b1p.w - 3.0) > 0.5) {
    let d = bodySdf(x, U.b1p, U.b1v, U.b1q);
    if (d < 0.0) {
      // push out at most 0.25 dx per substep and remove only the approaching normal velocity: a full
      // push-out of deep particles (thin toes, fast contact) flung them out of the far side of the body
      let n = bodyN(x, U.b1p, U.b1v, U.b1q, 0.3 * dx);
      x = x + min(-d, 0.25 * dx) * n;
      let vb = bodyVel(x, U.b1p, U.b1v, U.b1q);
      let vn = dot(v - vb, n);
      if (vn < 0.0) { v = v - vn * n; }
    }
  }
  let lo = vec3<f32>(3.0 * dx);
  let hi = vec3<f32>(f32(U.dims.x) - 3.01, f32(U.dims.y) - 3.01, f32(U.dims.z) - 3.01) * dx;
  x = clamp(x, lo, hi);

  var Cs = C;
  var Fs = Dn;
  var Ts = Tm;
  if (bad3(x) || bad3(v) || bad3(F[0]) || bad3(F[1]) || bad3(F[2]) || bad3(Tm[0]) || bad3(Tm[1]) || bad3(Tm[2]) || badf(vc)) {
    atomicAdd(&counters[0], 1u);
    x = xp; v = vec3<f32>(0.0);
    Cs = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));
    Fs = mat3x3<f32>(vec3<f32>(0.0), vec3<f32>(0.0), vec3<f32>(0.0));   // D = 0, F = I
    Ts = Cs; vc = 0.0; gdot = 0.0;
  }
  pos[p] = vec4<f32>(x, P0.w);
  vel[p] = vec4<f32>(v, wet);
  Cm[3u*p] = vec4<f32>(Cs[0], min(gdot, 1e4)); Cm[3u*p+1u] = vec4<f32>(Cs[1], 0.0); Cm[3u*p+2u] = vec4<f32>(Cs[2], 0.0);
  Fm[3u*p] = vec4<f32>(Fs[0], f0.w); Fm[3u*p+1u] = vec4<f32>(Fs[1], f1.w); Fm[3u*p+2u] = vec4<f32>(Fs[2], f2.w);
  tau[2u*p] = vec4<f32>(Ts[0][0], Ts[1][1], Ts[2][2], Ts[1][0]);
  tau[2u*p+1u] = vec4<f32>(Ts[2][0], Ts[2][1], q, vc);
}
`;

// ---------------------------------------------------------------- per-frame particle statistics
export const STATS_WGSL = HEAD + /* wgsl */`
@group(1) @binding(0) var<storage, read> pos: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read> vel: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> part: array<vec4<f32>>;
var<workgroup> sa: array<vec4<f32>, 256>;
var<workgroup> sb: array<vec4<f32>, 256>;
fn badf(x: f32) -> bool { return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u; }
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let p = gid.x;
  var a = vec4<f32>(0.0); var b = vec4<f32>(0.0);
  if (p < U.dims.w) {
    let x = pos[p].xyz; let v = vel[p].xyz;
    let bad = badf(x.x) || badf(x.y) || badf(x.z) || badf(v.x) || badf(v.y) || badf(v.z);
    var nb = 0.0; if (bad) { nb = 1.0; }
    let dx = U.g0.x;
    let lo = 2.9 * dx;
    let hi = vec3<f32>(f32(U.dims.x) - 2.9, f32(U.dims.y) - 2.9, f32(U.dims.z) - 2.9) * dx;
    var outside = 0.0;
    if (!bad && (any(x < vec3<f32>(lo)) || any(x > hi))) { outside = 1.0; }
    var below = 0.0; if (x.y < U.m2.w) { below = 1.0; }
    var sp = 0.0; var ke = 0.0; var y = 0.0;
    if (!bad) { sp = length(v); ke = 0.5 * dot(v, v); y = x.y; }
    a = vec4<f32>(nb, ke, sp, y);
    b = vec4<f32>(below, 1.0, outside, vel[p].w);
  }
  sa[li] = a; sb[li] = b;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (li < s) {
      let o = sa[li + s];
      sa[li] = vec4<f32>(sa[li].x + o.x, sa[li].y + o.y, max(sa[li].z, o.z), sa[li].w + o.w);
      sb[li] = sb[li] + sb[li + s];
    }
    workgroupBarrier();
  }
  if (li == 0u) { part[2u * wid.x] = sa[0]; part[2u * wid.x + 1u] = sb[0]; }
}
`;

// ---------------------------------------------------------------- AO / occupancy volume (half resolution)
export const AO_WGSL = HEAD + /* wgsl */`
@group(1) @binding(0) var<storage, read> gridV: array<vec4<f32>>;
@group(1) @binding(1) var aoTex: texture_storage_3d<rgba16float, write>;

fn occ(c: vec3<i32>) -> f32 {
  let nx = i32(U.dims.x); let ny = i32(U.dims.y); let nz = i32(U.dims.z);
  let dx = U.g0.x;
  let p = vec3<f32>(c) * dx;
  if (p.y < U.m3.x) { return 1.0; }
  if (rimSolid(p, U.m4, dx).w > 0.5) { return 1.0; }
  if (any(c < vec3<i32>(0)) || c.x >= nx || c.y >= ny || c.z >= nz) { return 0.0; }
  var o = clamp(gridV[u32((c.x * ny + c.y) * nz + c.z)].w * 0.2, 0.0, 1.0);
  if (bodySdf(p, U.b0p, U.b0v, U.b0q) < 0.0) { o = 1.0; }
  if (bodySdf(p, U.b1p, U.b1v, U.b1q) < 0.0) { o = 1.0; }
  if (funnelSdf(p, U.f0, U.f1, U.f2) < 0.0) { o = 1.0; }
  return o;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(aoTex);
  if (any(gid >= dims)) { return; }
  let c = vec3<i32>(gid) * 2;
  var dirs = array<vec3<f32>, 5>(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.71, 0.71, 0.0), vec3<f32>(-0.71, 0.71, 0.0),
                                 vec3<f32>(0.0, 0.71, 0.71), vec3<f32>(0.0, 0.71, -0.71));
  var dist = array<f32, 5>(1.5, 3.0, 5.0, 8.0, 13.0);
  var vis = 0.0;
  for (var d = 0; d < 5; d++) {
    var t = 1.0;
    for (var s = 0; s < 5; s++) {
      let q = vec3<i32>(round(vec3<f32>(c) + dirs[d] * dist[s]));
      t = t * (1.0 - 0.75 * occ(q));
    }
    vis = vis + t;
  }
  textureStore(aoTex, gid, vec4<f32>(vis / 5.0, occ(c), 0.0, 1.0));
}
`;
