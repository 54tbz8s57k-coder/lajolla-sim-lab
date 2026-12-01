// Public build: the local capture/test server is not available, so its POSTs answer 503 without a request.
const __noServer = () => Promise.resolve(new Response('no capture server in the public build', { status: 503 }));
// sand_mpm: 3D MLS-MPM sand (Hu et al. 2018 + Klar et al. 2016) in WebGPU.
import { Sim, MAX_SUB } from './sim.js';
import { SPLAT_WGSL, BLUR_WGSL, COMPOSITE_WGSL } from './render_wgsl.js';
import { SCENES, buildParticles, COLUMN, FUNNEL, makeColumnScene, makeSlabScene } from './scenes.js';
import { installProof } from './proof.js';

const $ = (id) => document.getElementById(id);
const S = window.__sand = { errors: [], results: {}, log: [], stats: null, ready: false };
const logErr = (m) => { S.errors.push(String(m)); const e = $('err'); e.textContent = S.errors.slice(-6).join('\n'); e.style.display = 'block'; };
window.addEventListener('error', (e) => logErr(e.message));
window.addEventListener('unhandledrejection', (e) => logErr(e.reason && e.reason.message || e.reason));

// ------------------------------------------------------------ small matrix library (column-major)
const M = {
  mul(a, b) { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; } return o; },
  persp(fy, asp, n, f) { const t = 1 / Math.tan(fy / 2); return new Float32Array([t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, f / (n - f), -1, 0, 0, n * f / (n - f), 0]); },
  ortho(l, r, b, t, n, f) { return new Float32Array([2 / (r - l), 0, 0, 0, 0, 2 / (t - b), 0, 0, 0, 0, 1 / (n - f), 0, (l + r) / (l - r), (t + b) / (b - t), n / (n - f), 1]); },
  lookAt(e, c, up) {
    const z = norm(sub(e, c)), x = norm(cross(up, z)), y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1]);
  },
  invRigid(m) { // inverse of rotation+translation
    const r = [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]];
    const t = [m[12], m[13], m[14]];
    return new Float32Array([r[0], r[1], r[2], 0, r[3], r[4], r[5], 0, r[6], r[7], r[8], 0,
      -(r[0] * t[0] + r[3] * t[1] + r[6] * t[2]), -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2]), -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2]), 1]);
  },
};
function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function norm(a) { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const pct = (arr, p) => { const a = Float64Array.from(arr).sort(); return a[Math.min(a.length - 1, Math.floor(p * a.length))]; };

// ------------------------------------------------------------ state
const isPhone = /iPhone|iPad|Android|Mobile/i.test(navigator.userAgent);
const qs = new URLSearchParams(location.search);
const CFL_EL = +(qs.get('cfl') || 0.5);   // elastic CFL number (test switch)
const NORENDER = qs.get('norender') === '1';   // headless proof runner (proof/headless.js): compute only
const st = {
  scene: qs.get('scene') || 'castle',
  n: +(qs.get('n') || (isPhone ? 64 : 128)),
  paused: false, stepOnce: false,
  phiDeg: 33, cohKPa: 1.0, E: 3.5e5, nu: 0.3, rho0: 1600,
  wetTarget: 1, wetRate: 50, groundWet: 1,
  autoDry: true, dryAt: 2.0,
  maxSub: isPhone ? 48 : 120, renderScale: isPhone ? 1.0 : Math.min(window.devicePixelRatio || 1, 1.5),
  simTime: 0, frame: 0, lastSub: 0, lastDt: 0, dtEl: 0, dtV: 0, speed: 1, fps: 0, frameMs: 0,
  vmax: 0, gpuSimMs: 0, gpuRenderMs: 0,
  cam: { yaw: 0.6, pitch: 0.35, dist: 1.0, ty: 0.08 },
  interact: true,
  footLoad: 650, vcMode: +(qs.get('vc') ?? 1),
  // rheology: 'dp' = rate-independent Drucker-Prager, Klar 2016 cone (proofs 1-4); 'mui' = mu(I), see material()
  rheo: qs.get('rheo') || 'dp', muI: { dmu: 0.2616, I0: 0.279, d: 3.0e-4, rhoS: 2650 },
  dryStart: null, dryV: 0.004, gen: 0,
  external: false, capW: 0, capH: 0,
  bodies: [], forces: [[0, 0, 0], [0, 0, 0]],
  flow: [],
  fixedDt: qs.get('test') === '1', maxCFL: 0, renderEvery: qs.get('test') === '1' ? 15 : 1,
};
const fun = () => SCENES[st.scene].funnel || FUNNEL;
const funnelActive = () => SCENES[st.scene].funnel ? 1 : 0;
const plugClosedNow = () => (SCENES[st.scene].funnel && st.simTime < (fun().plugT ?? 0.4)) ? 1 : 0;
// sun 11 deg up, azimuth chosen to rake across the default views from camera-left
const SUN_EL = 11 * Math.PI / 180, SUN_AZ = -40 * Math.PI / 180;
const sunDir = norm([Math.sin(SUN_AZ) * Math.cos(SUN_EL), Math.sin(SUN_EL), Math.cos(SUN_AZ) * Math.cos(SUN_EL)]);
const SUN_COL = [1.0 * 3.1, 0.70 * 3.1, 0.46 * 3.1];
const DRY_ALB = [0.40, 0.33, 0.20];
// wet: 0.62 x dry and 35 % desaturated toward its own luminance (wet beach sand is grey-tan, not brown)
const WET_ALB = (() => { const l = 0.2126 * DRY_ALB[0] + 0.7152 * DRY_ALB[1] + 0.0722 * DRY_ALB[2]; return DRY_ALB.map((c) => 0.62 * (0.65 * c + 0.35 * l)); })();
const EXPOSURE = 0.66;
if (qs.get('cap')) { const m = qs.get('cap').split('x'); st.capW = +m[0]; st.capH = +m[1]; }

let device, ctx, format, sim, R = {};

// ------------------------------------------------------------ init
async function init() {
  if (!navigator.gpu) { logErr('WebGPU not available in this browser.'); return; }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) { logErr('No WebGPU adapter.'); return; }
  const feats = [];
  if (adapter.features.has('timestamp-query')) feats.push('timestamp-query');
  const lim = adapter.limits;
  device = await adapter.requestDevice({
    requiredFeatures: feats,
    requiredLimits: {
      maxStorageBufferBindingSize: Math.min(lim.maxStorageBufferBindingSize, 512 * 1024 * 1024),
      maxBufferSize: Math.min(lim.maxBufferSize, 512 * 1024 * 1024),
      maxStorageBuffersPerShaderStage: Math.min(lim.maxStorageBuffersPerShaderStage, 8),
      maxComputeWorkgroupStorageSize: Math.min(lim.maxComputeWorkgroupStorageSize, 16384),
    },
  });
  S.timestamps = feats.includes('timestamp-query');
  device.addEventListener('uncapturederror', (e) => logErr('GPU: ' + e.error.message));
  device.lost.then((i) => logErr('device lost: ' + i.message));
  S.adapterInfo = adapter.info ? `${adapter.info.vendor} ${adapter.info.architecture} ${adapter.info.description || ''}` : '';
  const canvas = $('c');
  ctx = canvas.getContext('webgpu');
  format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'opaque' });
  if (S.timestamps) {
    R.qs = device.createQuerySet({ type: 'timestamp', count: 4 });
    R.qBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    R.qStage = device.createBuffer({ size: 32, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    R.qPending = false;
  }
  if (!NORENDER) setupRenderPipelines();
  setupUI();
  setupInput(canvas);
  if (qs.get('ui') === '0') $('panel').style.display = 'none';
  await rebuild(true);
  S.ready = true;
  requestAnimationFrame(frame);
}

function setupRenderPipelines() {
  R.ruBuf = device.createBuffer({ size: 148 * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  R.ru = new Float32Array(148);
  const splat = device.createShaderModule({ code: SPLAT_WGSL, label: 'splat' });
  const blur = device.createShaderModule({ code: BLUR_WGSL, label: 'blur' });
  const comp = device.createShaderModule({ code: COMPOSITE_WGSL, label: 'composite' });
  R.modules = { splat, blur, comp };
  R.splatCam = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: splat, entryPoint: 'vsCam' },
    fragment: { module: splat, entryPoint: 'fsCam', targets: [{ format: 'r32float' }, { format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });
  R.groundZ = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: splat, entryPoint: 'vsGround' },
    fragment: { module: splat, entryPoint: 'fsGround', targets: [{ format: 'r32float' }, { format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
  });
  R.splatSun = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: splat, entryPoint: 'vsSun' },
    fragment: { module: splat, entryPoint: 'fsSun', targets: [] },
    primitive: { topology: 'triangle-list' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
  });
  R.blurH = device.createRenderPipeline({ layout: 'auto', vertex: { module: blur, entryPoint: 'vsFull' }, fragment: { module: blur, entryPoint: 'fsH', targets: [{ format: 'r32float' }] } });
  R.blurV = device.createRenderPipeline({ layout: 'auto', vertex: { module: blur, entryPoint: 'vsFull' }, fragment: { module: blur, entryPoint: 'fsV', targets: [{ format: 'r32float' }] } });
  R.comp = device.createRenderPipeline({ layout: 'auto', vertex: { module: comp, entryPoint: 'vsFull' }, fragment: { module: comp, entryPoint: 'fsComp', targets: [{ format }] } });
  R.shadow = device.createTexture({ size: [2048, 2048], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  R.cmpSamp = device.createSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' });
  R.linSamp = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
}

function resize() {
  if (NORENDER) return;
  const canvas = $('c');
  const w = st.capW || Math.max(1, Math.floor(canvas.clientWidth * st.renderScale));
  const h = st.capH || Math.max(1, Math.floor(canvas.clientHeight * st.renderScale));
  if (R.w === w && R.h === h && R.compBG) return;
  canvas.width = w; canvas.height = h; R.w = w; R.h = h;
  for (const k of ['linZ', 'attr', 'depth', 'tmpZ', 'smZ']) if (R[k]) R[k].destroy();
  const T = (f) => device.createTexture({ size: [w, h], format: f, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
  R.linZ = T('r32float'); R.attr = T('rgba8unorm'); R.depth = T('depth24plus'); R.tmpZ = T('r32float'); R.smZ = T('r32float');
  makeRenderBindGroups();
}

function makeRenderBindGroups() {
  if (!sim || !R.linZ || NORENDER) return;
  const ub = { buffer: R.ruBuf };
  R.splatCamBG = device.createBindGroup({ layout: R.splatCam.getBindGroupLayout(0), entries: [{ binding: 0, resource: ub }, { binding: 1, resource: { buffer: sim.pos } }, { binding: 2, resource: { buffer: sim.vel } }] });
  R.splatSunBG = device.createBindGroup({ layout: R.splatSun.getBindGroupLayout(0), entries: [{ binding: 0, resource: ub }, { binding: 1, resource: { buffer: sim.pos } }] });
  R.blurHBG = device.createBindGroup({ layout: R.blurH.getBindGroupLayout(0), entries: [{ binding: 0, resource: ub }, { binding: 1, resource: R.linZ.createView() }] });
  R.groundBG = device.createBindGroup({ layout: R.groundZ.getBindGroupLayout(0), entries: [{ binding: 0, resource: ub }] });
  R.blurVBG = device.createBindGroup({ layout: R.blurV.getBindGroupLayout(0), entries: [{ binding: 0, resource: ub }, { binding: 1, resource: R.tmpZ.createView() }] });
  R.blurH2BG = device.createBindGroup({ layout: R.blurH.getBindGroupLayout(0), entries: [{ binding: 0, resource: ub }, { binding: 1, resource: R.smZ.createView() }] });
  R.compBG = device.createBindGroup({ layout: R.comp.getBindGroupLayout(0), entries: [
    { binding: 0, resource: ub }, { binding: 1, resource: R.smZ.createView() }, { binding: 2, resource: R.attr.createView() },
    { binding: 3, resource: R.shadow.createView() }, { binding: 4, resource: R.cmpSamp },
    { binding: 5, resource: sim.aoTex.createView({ dimension: '3d' }) }, { binding: 6, resource: R.linSamp }] });
}

// ------------------------------------------------------------ scene (re)build
async function rebuild(resetCam) {
  st.loading = true;
  try { await rebuildInner(resetCam); } finally { st.loading = false; }
}
async function rebuildInner(resetCam) {
  if (!sim || sim.n !== st.n) {
    if (sim) sim.destroy();
    sim = new Sim(device, st.n, qs.get('p2g') !== 'plain');
    const msgs = await sim.checkCompile();
    for (const m of msgs) if (/error/i.test(m)) logErr(m);
  }
  const sc = SCENES[st.scene];
  st.wet = sc.wet;
  st.wetTarget = sc.wet ? 1 : 0; st.wetRate = 50; st.groundWet = st.wetTarget;
  st.autoDry = st.scene === 'castle' && $('autodry').checked;
  const parts = buildParticles(st.scene, sim.dx, sim.groundY, sc.wet, qs.get('order') === 'shuffle');
  sim.load(parts);
  st.N = parts.N;
  st.mp = st.rho0 * Math.pow(sim.dx / 2, 3);
  st.simTime = 0; st.frame = 0; st.flow = []; st.forces = [[0, 0, 0], [0, 0, 0]]; st.maxCFL = 0; S.statsLog = [];
  st.gen++; S.stats = null; st.dryStart = null; st.vmax = 0;
  st.bodies = makeBodies(st.scene);
  if (resetCam) Object.assign(st.cam, sc.cam);
  R.compBG = null;
  resize();
  makeRenderBindGroups();
  syncUI();
  S.log.push(`load ${st.scene} n=${st.n} N=${st.N}`);
}

// ------------------------------------------------------------ bodies (two-way coupled, see NOTES §4)
function makeBodies(scene) {
  const b = [];
  if (scene === 'drag') b.push({ type: 4, x: 0.0, y: 0.10, z: -0.17, vx: 0, vy: 0, vz: 0, yaw: 0, r: 0.0085, mu: 0.5, tipY: 0.012, auto: true, tx: 0.0, tz: -0.17 });
  if (scene === 'foot') {
    b.push({ type: 2, side: -1, x: 0.065, z: -0.15, y: 0.14, y0: 0.14, vx: 0, vy: 0, vz: 0, mu: 0.5, phase: 'down', hold: 0, delay: 0.3, pitch: 0, pr: 0 });
    b.push({ type: 2, side: 1, x: -0.065, z: 0.13, y: 0.14, y0: 0.14, vx: 0, vy: 0, vz: 0, mu: 0.5, phase: 'wait', hold: 0, delay: 0, pitch: 0, pr: 0 });
  }
  const pl = SCENES[scene].plate;   // static pedestal, friction tan(phi) like the floor
  if (pl) b.push({ type: 3, x: 0, y: pl.top, z: 0, vx: 0, vy: 0, vz: 0, r: pl.r, mu: Math.tan(st.phiDeg * Math.PI / 180) });
  return b;
}

function updateBodies(h) {
  const t = st.simTime;
  for (let i = 0; i < st.bodies.length; i++) {
    const b = st.bodies[i];
    const F = st.forces[i];
    if (b.type === 1 || b.type === 4) {
      if (b.auto) {   // slow S-curve across the bed, starting from the near edge
        const u = Math.max(0, t - 0.4);
        b.tx = 0.15 * Math.sin(0.9 * u); b.tz = -0.17 + 0.34 * (0.5 - 0.5 * Math.cos(0.45 * u));
      }
      const k = 600, c = 60, m = 1.5;
      const ax = (k * (b.tx - b.x) - c * b.vx + F[0]) / m, az = (k * (b.tz - b.z) - c * b.vz + F[2]) / m;
      b.vx += ax * h; b.vz += az * h;
      const sp = Math.hypot(b.vx, b.vz); if (sp > 1.2) { b.vx *= 1.2 / sp; b.vz *= 1.2 / sp; }
      b.vy = b.y > b.tipY ? -Math.min(0.25, (b.y - b.tipY) / h) : 0;
      const sp2 = Math.hypot(b.vx, b.vz);
      if (b.type === 4 && sp2 > 0.04) {   // the hand faces where it is going (smoothed)
        const want = Math.atan2(b.vx, b.vz); let d = want - b.yaw;
        d = Math.atan2(Math.sin(d), Math.cos(d)); b.yaw += d * Math.min(1, 4 * h);
      }
    } else if (b.type === 2) {
      b.vx = 0; b.vz = 0; b.vy = 0; b.pr = 0;
      if (b.phase === 'down') {
        if (b.delay > 0) { b.delay -= h; continue; }
        (S.footLog = S.footLog || []).push([+t.toFixed(3), i, +b.y.toFixed(4), +F[1].toFixed(1)]);
        const f = F[1] / st.footLoad;
        b.vy = -0.3 * Math.max(0.1, 1 - f);
        if (f >= 1 || b.y < -0.04) { b.phase = 'hold'; b.hold = 0.25; b.vy = 0; b.sink = b.y; }
      } else if (b.phase === 'hold') {
        b.hold -= h; if (b.hold <= 0) b.phase = 'roll';
      } else if (b.phase === 'roll') {   // toe-off: heel lifts about the ball line, toes dig and push back
        b.pr = 2.0; b.vz = -0.08;
        if (b.pitch >= 0.42) b.phase = 'up';
      } else if (b.phase === 'up') {
        b.vy = 0.5; b.vz = -0.03; if (b.pitch < 0.7) b.pr = 1.5;
        if (b.y >= b.y0) { b.vy = 0; b.vz = 0; b.pr = 0; b.pitch = 0; b.phase = 'idle'; const nx = st.bodies[(i + 1) % st.bodies.length]; if (nx.phase === 'wait') { nx.phase = 'down'; nx.delay = 0.1; } }
      }
    }
  }
}
function advanceBodies(h) { for (const b of st.bodies) { b.x += b.vx * h; b.y += b.vy * h; b.z += b.vz * h; if (b.pr) b.pitch += b.pr * h; } }

// uniforms of one body, tk seconds into the frame
function bodyVecs(b, sim, tk = 0) {
  if (!b) return [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
  const p = [b.x + 0.5 + b.vx * tk, b.y + sim.groundY + b.vy * tk, b.z + 0.5 + b.vz * tk, b.type];
  const v = [b.vx, b.vy, b.vz, b.yaw || 0];
  const q = b.type === 1 ? [b.r, b.len, 1, b.mu] : b.type === 3 ? [b.r, 0, 0, b.mu] : b.type === 4 ? [b.r, 0, 0, b.mu]
    : [(b.pitch || 0) + (b.pr || 0) * tk, b.pr || 0, b.side, b.mu];
  return [p, v, q];
}

// ------------------------------------------------------------ material and CFL
function material() {
  const E = st.E, nu = st.nu;
  const lambda = E * nu / ((1 + nu) * (1 - 2 * nu)), mu = E / (2 * (1 + nu));
  const phi = st.phiDeg * Math.PI / 180, sp = Math.sin(phi);
  const c = st.cohKPa * 1000;
  const cp = Math.sqrt((lambda + 2 * mu) / st.rho0);
  if (st.rheo === 'mui') {
    // mu(I), Jop et al. 2006: mu = mus + (mu2 - mus) / (I0 / I + 1), I = gdot d / sqrt(P / rho_s).
    // The cone is matched to mu in simple shear (||s||_F = sqrt(2) tau, tr tau = -3P): alpha = sqrt(2)/3 mu,
    // and Coulomb cohesion tau = c + mu P gives k = sqrt(2) c. mus = tan(phi).
    const mus = Math.tan(phi), m = st.muI;
    return { lambda, mu, alpha: Math.SQRT2 / 3 * mus, k0: Math.SQRT2 * c, cp,
      muI: [1, Math.SQRT2 / 3 * m.dmu, m.I0, m.d * Math.sqrt(m.rhoS)] };
  }
  const alpha = Math.sqrt(2 / 3) * 2 * sp / (3 - sp);
  const k0 = Math.sqrt(2 / 3) * 6 * c * Math.cos(phi) / (3 - sp);
  return { lambda, mu, alpha, k0, cp, muI: [0, 0, 1, 0] };
}

// ------------------------------------------------------------ frame
let lastNow = 0, hudT = 0, snapReq = null, lastRaf = 0, fallbackBusy = false;
function frame(now) {
  requestAnimationFrame(frame);
  lastRaf = performance.now();
  if (st.loading || st.external) return;
  try { frameInner(now); } catch (e) { logErr(e.stack || e.message); }
}
// Background-tab driver for automated tests (?pump=1 or __sand.pump(true)): rAF does not fire in a
// background tab and timers get throttled, so frames are chained on GPU completion + MessageChannel.
const mc = new MessageChannel(); let mcRes = null;
mc.port1.onmessage = () => { const r = mcRes; mcRes = null; if (r) r(); };
const yieldMC = () => new Promise((r) => { mcRes = r; mc.port2.postMessage(0); });
let pumping = false;
async function pumpLoop() {
  while (pumping) {
    if (S.ready && !st.loading && !st.external && performance.now() - lastRaf > 250) {
      try { frameInner(performance.now()); await device.queue.onSubmittedWorkDone(); } catch (e) { logErr(e.stack || e.message); }
    }
    await yieldMC();
  }
}
S.pump = (on) => { if (on && !pumping) { pumping = true; pumpLoop(); } else if (!on) pumping = false; return pumping; };
if (qs.get('pump') === '1') S.pump(true);

function frameInner(now, forceRender = false) {
  const realDt = lastNow ? clamp((now - lastNow) / 1000, 0, 0.25) : 1 / 60;
  lastNow = now;
  st.frameMs = st.frameMs * 0.92 + realDt * 1000 * 0.08;
  st.fps = 1000 / st.frameMs;
  resize();
  const mat = material();
  const enc = device.createCommandEncoder();
  const running = !st.paused || st.stepOnce;
  let simDtFrame = 0;
  if (running) {
    const want = (st.stepOnce || st.fixedDt) ? (st.capDt || 1 / 60) : Math.min(realDt, 1 / 45);
    st.dtEl = CFL_EL * sim.dx / mat.cp;
    let vb = 0; for (const b of st.bodies) vb = Math.max(vb, Math.hypot(b.vx, b.vy, b.vz));
    st.dtV = 0.3 * sim.dx / Math.max(st.vmax, vb, 1e-3);
    let dt, sub;
    if (st.fixedDt) {   // test mode: exactly 1/60 s per frame in equal substeps <= dt_el, no wall-clock or v_max input
      sub = Math.min(MAX_SUB, Math.ceil(want / st.dtEl - 1e-9)); dt = want / sub;
    } else {
      dt = Math.min(st.dtEl, st.dtV);
      sub = Math.ceil(want / dt);
      if (sub > st.maxSub) sub = st.maxSub; else dt = want / sub;
    }
    simDtFrame = sub * dt;
    st.speed = simDtFrame / Math.max(realDt, 1e-3);
    st.lastSub = sub; st.lastDt = dt;
    if (st.autoDry && st.simTime >= st.dryAt && st.wetTarget > 0) { startDrying(); st.autoDry = false; }
    updateBodies(simDtFrame);
    const plugClosed = plugClosedNow();
    const funnelOn = funnelActive();
    const FN = fun();
    const bed = SCENES[st.scene].bed;
    for (let k = 0; k < sub; k++) {
      const tk = k * dt;
      const [bp0, bv0, bq0] = bodyVecs(st.bodies[0], sim, tk), [bp1, bv1, bq1] = bodyVecs(st.bodies[1], sim, tk);
      sim.writeSlot(k, {
        dryFront: st.dryStart === null ? -1 : (st.simTime + tk - st.dryStart) * st.dryV,
        rimTop: bed ? sim.floorY + bed.H : 0, bedHx: bed ? bed.hx : 0, bedHz: bed ? bed.hz : 0, muI: mat.muI,
        dt, time: st.simTime + tk, lambda: mat.lambda, mu: mat.mu, alpha: mat.alpha, rho0: st.rho0,
        k0: mat.k0, floorMu: Math.tan(st.phiDeg * Math.PI / 180), gravity: 9.81, wetTarget: st.wetTarget,
        qc: 0.02, wetRate: st.wetRate, statsFlag: k === sub - 1 ? 1 : 0, yCount: FN.neckY - FN.tubeLen + sim.groundY,
        b0p: bp0, b0v: bv0, b0q: bq0, b1p: bp1, b1v: bv1, b1q: bq1,
        f0: [0.5, 0.5, FN.neckY + sim.groundY, funnelOn], f1: [FN.neckR, FN.tanA, FN.topY + sim.groundY, 1.25 * sim.dx],
        f2: [FN.tubeLen, plugClosed, 0.3, 0], vcMode: st.vcMode, elastic: +(qs.get('elastic') || 0),
      });
    }
    sim.uploadSlots(sub);
    enc.clearBuffer(sim.bodyImp);
    const pd = {};
    if (S.timestamps && !R.qPending) pd.timestampWrites = { querySet: R.qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    const pass = enc.beginComputePass(pd);
    sim.encodeSubsteps(pass, sub);
    sim.encodeAfter(pass, sub - 1);
    pass.end();
    advanceBodies(simDtFrame);
    st.simTime += simDtFrame;
    st.frame++;
    st.stepOnce = false;
  }
  // wetness of the visible beach floor follows the same rate as the particles
  const gTarget = st.dryStart !== null ? 0 : st.wetTarget, gRate = st.dryStart !== null ? 0.15 : st.wetRate;
  st.groundWet += clamp(gTarget - st.groundWet, -gRate * simDtFrame, gRate * simDtFrame);
  const doRender = !NORENDER && (st.external ? forceRender : (!st.fixedDt || st.frame % st.renderEvery === 0 || !running));
  if (doRender) { writeRenderUniforms(now); encodeRender(enc); }
  let copied = false;
  if (running) copied = sim.encodeReadback(enc);
  let tsCopied = false;
  if (S.timestamps && !R.qPending && running && doRender) {
    enc.resolveQuerySet(R.qs, 0, 4, R.qBuf, 0);
    enc.copyBufferToBuffer(R.qBuf, 0, R.qStage, 0, 32);
    R.qPending = true; tsCopied = true;
  }
  device.queue.submit([enc.finish()]);
  if (snapReq && doRender) { const r = snapReq; snapReq = null; try { r.resolve($('c').toDataURL('image/png')); } catch (e) { r.reject(e); } }
  if (copied) {
    const frameDt = simDtFrame, simRef = sim, gen = st.gen;
    // stats belong to the scene that encoded them: drop a read-back that lands after a reset
    simRef.readStats().then((s) => { if (gen === st.gen && simRef === sim) onStats(s, frameDt); }).catch(() => { simRef.readPending = false; });
  }
  if (tsCopied) {
    R.qStage.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigUint64Array(R.qStage.getMappedRange().slice(0));
      R.qStage.unmap(); R.qPending = false;
      const ms = (a, b) => Number(b - a) / 1e6;
      if (t[1] > t[0]) st.gpuSimMs = st.gpuSimMs * 0.85 + ms(t[0], t[1]) * 0.15;
      if (t[3] > t[2]) st.gpuRenderMs = st.gpuRenderMs * 0.85 + ms(t[2], t[3]) * 0.15;
    }).catch(() => { R.qPending = false; });
  }
  if (st.labStop && st.simTime >= st.labStop.t) { const r = st.labStop; st.labStop = null; st.paused = true; r.resolve(); }
  if (now - hudT > 250) { hudT = now; drawHud(); }
}

function onStats(s, frameDt) {
  S.stats = s;
  st.vmax = s.vmax;
  if (st.fixedDt && st.lastDt > 0) st.maxCFL = Math.max(st.maxCFL, s.vmax * st.lastDt / sim.dx);
  if (frameDt > 0) {
    for (let i = 0; i < 2; i++) {
      const imp = i === 0 ? s.imp0 : s.imp1;
      st.forces[i] = imp.map((v) => v * st.mp / frameDt);
    }
  }
  if (SCENES[st.scene].funnel) st.flow.push([st.simTime, s.below]);
  S.statsLog = S.statsLog || [];
  S.statsLog.push({ t: st.simTime, N: s.count, gm: s.gridMass, nan: s.nan, rep: s.nanRepairs, out: s.outside, ke: s.ke * st.mp, y: s.ymean, vmax: s.vmax, f0: st.forces[0].slice() });
  if (S.statsLog.length > 20000) S.statsLog.shift();
}

function camVectors() {
  const c = st.cam;
  const tgt = [0, c.ty, 0];
  const eye = [tgt[0] + c.dist * Math.cos(c.pitch) * Math.sin(c.yaw), tgt[1] + c.dist * Math.sin(c.pitch), tgt[2] + c.dist * Math.cos(c.pitch) * Math.cos(c.yaw)];
  return { eye, tgt };
}

function writeRenderUniforms(now) {
  const { eye, tgt } = camVectors();
  const view = M.lookAt(eye, tgt, [0, 1, 0]);
  const proj = M.persp(40 * Math.PI / 180, R.w / R.h, 0.01, 300);
  R.view = view; R.proj = proj; R.eye = eye;
  const invView = M.invRigid(view);
  const lc = [0, 0.12, 0];
  const lview = M.lookAt([lc[0] + sunDir[0] * 2, lc[1] + sunDir[1] * 2, lc[2] + sunDir[2] * 2], lc, [0, 1, 0]);
  const ext = 0.78;
  const lproj = M.ortho(-ext, ext, -ext, ext, 0.2, 4.0);
  const lvp = M.mul(lproj, lview);
  const u = R.ru;
  u.set(view, 0); u.set(proj, 16); u.set(invView, 32); u.set(lvp, 48);
  u.set([eye[0], eye[1], eye[2], (now * 0.001) % 1000], 64);
  u.set([sunDir[0], sunDir[1], sunDir[2], 0], 68);
  u.set([SUN_COL[0], SUN_COL[1], SUN_COL[2], 0], 72);
  u.set([R.w, R.h, 1 / R.w, 1 / R.h], 76);
  u.set([0.6 * sim.dx, sim.dx, sim.groundY, 1 / ext], 80);
  u.set([0.5, sim.groundY, 0.5, EXPOSURE], 84);
  u.set([1, 0.5, 1, 0], 88);
  const b0 = bodyVecs(st.bodies[0], sim), b1 = bodyVecs(st.bodies[1], sim);
  u.set(b0[0], 92); u.set(b0[1], 96); u.set(b0[2], 100);
  u.set(b1[0], 104); u.set(b1[1], 108); u.set(b1[2], 112);
  const funnelOn = funnelActive();
  const plug = plugClosedNow();
  const FN = fun();
  u.set([0.5, 0.5, FN.neckY + sim.groundY, funnelOn], 116);
  u.set([FN.neckR, FN.tanA, FN.topY + sim.groundY, 1.25 * sim.dx], 120);
  u.set([FN.tubeLen, plug, 0.3, 0], 124);
  const ringR = COLUMN.r0 * (1 + 1.24 * COLUMN.H0 / COLUMN.r0);
  u.set([ringR, st.scene === 'column' && $('ring').checked ? 1 : 0, 1 / 2048, clamp(st.groundWet, 0, 1)], 128);
  u.set([...DRY_ALB, 0], 132); u.set([...WET_ALB, 0], 136);
  u.set([sim.aoDims[0], sim.aoDims[1], sim.aoDims[2], 2 * sim.dx], 140);
  const bed = SCENES[st.scene].bed;   // beach plane height around a sunken bed = its resting sand surface
  // the beach plane overlaps the outer 1.2 dx of the bed, so no ray can slip into the gap at the bed wall
  u.set(bed ? [bed.H + 0.2 * sim.dx, bed.hx - 1.2 * sim.dx, bed.hz - 1.2 * sim.dx, 1] : [0, 0, 0, 0], 144);
  device.queue.writeBuffer(R.ruBuf, 0, u);
}

function encodeRender(enc) {
  const tsw = (b, e) => (S.timestamps && !R.qPending ? { timestampWrites: { querySet: R.qs, ...(b !== undefined ? { beginningOfPassWriteIndex: b } : {}), ...(e !== undefined ? { endOfPassWriteIndex: e } : {}) } } : {});
  let p = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: R.shadow.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' }, ...tsw(2, undefined) });
  p.setPipeline(R.splatSun); p.setBindGroup(0, R.splatSunBG); p.draw(6, sim.N); p.end();
  p = enc.beginRenderPass({
    colorAttachments: [
      { view: R.linZ.createView(), clearValue: { r: 1e6, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
      { view: R.attr.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: R.depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
  });
  p.setPipeline(R.groundZ); p.setBindGroup(0, R.groundBG); p.draw(3);
  p.setPipeline(R.splatCam); p.setBindGroup(0, R.splatCamBG); p.draw(6, sim.N); p.end();
  p = enc.beginRenderPass({ colorAttachments: [{ view: R.tmpZ.createView(), loadOp: 'clear', clearValue: { r: 1e6, g: 0, b: 0, a: 0 }, storeOp: 'store' }] });
  p.setPipeline(R.blurH); p.setBindGroup(0, R.blurHBG); p.draw(3); p.end();
  p = enc.beginRenderPass({ colorAttachments: [{ view: R.smZ.createView(), loadOp: 'clear', clearValue: { r: 1e6, g: 0, b: 0, a: 0 }, storeOp: 'store' }] });
  p.setPipeline(R.blurV); p.setBindGroup(0, R.blurVBG); p.draw(3); p.end();
  // second H+V iteration: the separable filter alone left streaks along curved walls
  p = enc.beginRenderPass({ colorAttachments: [{ view: R.tmpZ.createView(), loadOp: 'clear', clearValue: { r: 1e6, g: 0, b: 0, a: 0 }, storeOp: 'store' }] });
  p.setPipeline(R.blurH); p.setBindGroup(0, R.blurH2BG); p.draw(3); p.end();
  p = enc.beginRenderPass({ colorAttachments: [{ view: R.smZ.createView(), loadOp: 'clear', clearValue: { r: 1e6, g: 0, b: 0, a: 0 }, storeOp: 'store' }] });
  p.setPipeline(R.blurV); p.setBindGroup(0, R.blurVBG); p.draw(3); p.end();
  p = enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView(), loadOp: 'clear', clearValue: { r: 0, g: 0, b: 0, a: 1 }, storeOp: 'store' }], ...tsw(undefined, 3) });
  p.setPipeline(R.comp); p.setBindGroup(0, R.compBG); p.draw(3); p.end();
}

// Drying: a sandcastle dries from the surface inward (front speed st.dryV, per-particle depth from scenes.js);
// other scenes dry uniformly. Wetness drives cohesion and colour together.
function startDrying() {
  if (SCENES[st.scene].dries) { st.dryStart = st.simTime; st.wetTarget = 1; st.wetRate = 1.0; }
  else { st.wetTarget = 0; st.wetRate = 0.3; }
}

// ------------------------------------------------------------ HUD
function drawHud() {
  const s = S.stats;
  const mat = material();
  const f = (x, d = 2) => (x === undefined || x === null || !isFinite(x)) ? '-' : x.toFixed(d);
  const lines = [];
  lines.push(`fps ${f(st.fps, 1)}  frame ${f(st.frameMs, 1)} ms` + (S.timestamps ? `  GPU sim ${f(st.gpuSimMs, 1)} ms  render ${f(st.gpuRenderMs, 1)} ms` : ''));
  lines.push(`particles ${st.N.toLocaleString()}  grid ${sim.nx}x${sim.ny}x${sim.nz}  dx ${f(sim.dx * 1000, 2)} mm`);
  lines.push(`c_p ${f(mat.cp, 1)} m/s  dt_el ${st.dtEl.toExponential(2)}  dt_v ${st.dtV.toExponential(2)}`);
  lines.push(`dt ${st.lastDt.toExponential(2)} s  substeps ${st.lastSub}/frame  sim ${f(st.speed, 2)}x real time` + (st.lastSub >= st.maxSub ? ' (capped)' : ''));
  lines.push(`t ${f(st.simTime, 2)} s` + (st.paused ? '  PAUSED' : ''));
  if (s) {
    lines.push(`mass: grid/N ${f(s.gridMass / st.N, 6)}  count ${s.count}  NaN ${s.nan}  repairs ${s.nanRepairs}  outside ${s.outside}`);
    lines.push(`KE ${(s.ke * st.mp).toExponential(2)} J  vmax ${f(s.vmax, 2)} m/s  wetness ${f(s.wetMean, 2)}`);
  }
  if (st.bodies.length) {
    lines.push(st.bodies.map((b, i) => `${b.type === 1 ? 'stick' : b.type === 4 ? 'hand' : b.type === 3 ? 'plate' : (b.side < 0 ? 'L foot' : 'R foot')} F=(${st.forces[i].map((v) => v.toFixed(1)).join(', ')}) N` + (b.type === 2 ? ` ${b.phase} y=${(b.y * 100).toFixed(1)}cm` : '')).join('\n'));
  }
  if (SCENES[st.scene].funnel && st.flow.length > 2) {
    const fr = flowRate();
    if (fr) lines.push(`discharge ${f(fr, 2)} kg/s (Beverloo x hopper ~3.5)`);
  }
  $('hud').textContent = lines.join('\n');
  const res = S.results[st.scene];
  $('lab').textContent = res ? res.text : '';
}

function flowRate() {
  const tot = st.N; const fl = st.flow;
  const a = fl.find((p) => p[1] > 0.2 * tot), b = fl.find((p) => p[1] > 0.6 * tot);
  if (!a || !b || b[0] <= a[0]) return null;
  return (b[1] - a[1]) * st.mp / (b[0] - a[0]);
}

// ------------------------------------------------------------ lab tests
function waitSim(t) { return new Promise((resolve) => { st.labStop = { t, resolve }; st.paused = false; }); }

async function measureColumn() {
  const p = await sim.readPositions();
  const rs = [], hs = [];
  const half = sim.dx / 4;
  for (let i = 0; i < sim.N; i++) {
    const x = p[4 * i] - 0.5, y = p[4 * i + 1] - sim.groundY, z = p[4 * i + 2] - 0.5;
    const r = Math.hypot(x, z);
    rs.push(r);
    if (r < 0.25 * COLUMN.r0) hs.push(y);
  }
  const rinf = pct(rs, 0.99) + half, hinf = pct(hs, 0.95) + half;
  return { rinf, hinf, rr: rinf / COLUMN.r0, hr: hinf / COLUMN.r0 };
}

async function runColumnLab() {
  const out = [];
  const keepN = st.n;
  for (const n of [96, 128]) {
    st.n = n; st.scene = 'column'; await rebuild(false);
    await waitSim(1.5);
    const m = await measureColumn();
    out.push({ n, ...m });
  }
  const a = COLUMN.H0 / COLUMN.r0;
  const expR = 1 + 1.24 * a, expH = 0.88 * Math.pow(a, 1 / 6);
  const last = out[out.length - 1];
  const passR = Math.abs(last.rr / expR - 1) <= 0.2, passH = Math.abs(last.hr / expH - 1) <= 0.2;
  const conv = Math.abs(out[0].rr - out[1].rr) / out[1].rr;
  const text = `LAB A column a=${a.toFixed(2)} phi=${st.phiDeg}\n` + out.map((o) => `n=${o.n}: r_inf/r0=${o.rr.toFixed(3)} H_inf/r0=${o.hr.toFixed(3)}`).join('\n') +
    `\nLube 2004: r_inf/r0=${expR.toFixed(2)} H_inf/r0=${expH.toFixed(2)} (tol 20%)\nrunout ${passR ? 'PASS' : 'FAIL'}  height ${passH ? 'PASS' : 'FAIL'}  convergence ${(conv * 100).toFixed(1)}% ${conv <= 0.08 ? 'PASS' : 'FAIL'}`;
  S.results.column = { out, expR, expH, passR, passH, conv, text };
  st.n = keepN; syncUI();
  return S.results.column;
}

async function runPourLab() {
  st.scene = 'pour'; await rebuild(false);
  await waitSim(6.5);
  const p = await sim.readPositions();
  const neckBottom = FUNNEL.neckY - FUNNEL.tubeLen;
  const bins = new Float32Array(60).fill(-1);
  const rs = [];
  for (let i = 0; i < sim.N; i++) {
    const x = p[4 * i] - 0.5, y = p[4 * i + 1] - sim.groundY, z = p[4 * i + 2] - 0.5;
    if (y > neckBottom - 0.01) continue;
    const r = Math.hypot(x, z); rs.push(r);
    const bi = Math.floor(r / 0.005); if (bi < 60) bins[bi] = Math.max(bins[bi], y);
  }
  const redge = pct(rs, 0.99);
  const xs = [], ys = [];
  for (let i = 0; i < 60; i++) { const r = (i + 0.5) * 0.005; if (r > 0.3 * redge && r < 0.75 * redge && bins[i] > 0) { xs.push(r); ys.push(bins[i]); } }
  let slope = NaN;
  if (xs.length > 3) {
    const mx = xs.reduce((a, b) => a + b) / xs.length, my = ys.reduce((a, b) => a + b) / ys.length;
    let num = 0, den = 0; for (let i = 0; i < xs.length; i++) { num += (xs[i] - mx) * (ys[i] - my); den += (xs[i] - mx) ** 2; }
    slope = num / den;
  }
  const ang = Math.atan(-slope) * 180 / Math.PI;
  const W = flowRate();
  const text = `LAB B funnel: discharge ${W ? W.toFixed(2) : '-'} kg/s (expect ~3.5, accept 2.3-5.3) ${W && W > 2.3 && W < 5.3 ? 'PASS' : 'FAIL'}\n` +
    `pile angle ${ang.toFixed(1)} deg vs phi ${st.phiDeg} (±5) ${Math.abs(ang - st.phiDeg) <= 5 ? 'PASS' : 'FAIL'}  edge r ${(redge * 100).toFixed(1)} cm`;
  S.results.pour = { W, ang, redge, text };
  return S.results.pour;
}

// ------------------------------------------------------------ UI
function setupUI() {
  const sel = $('scene');
  for (const [k, v] of Object.entries(SCENES)) { const o = document.createElement('option'); o.value = k; o.textContent = v.label; sel.appendChild(o); }
  sel.onchange = () => { st.scene = sel.value; st.paused = false; rebuild(true); };
  $('res').onchange = () => { st.n = +$('res').value; rebuild(false); };
  $('phi').oninput = () => { st.phiDeg = +$('phi').value; syncUI(); };
  $('coh').oninput = () => { st.cohKPa = +$('coh').value; syncUI(); };
  $('stiff').onchange = () => { st.E = +$('stiff').value; };
  $('load').oninput = () => { st.footLoad = +$('load').value; syncUI(); };
  $('wetbtn').onclick = () => { st.wetTarget = st.wetTarget > 0.5 ? 0 : 1; st.wetRate = 5; st.dryStart = null; st.autoDry = false; syncUI(); };
  $('drybtn').onclick = () => { startDrying(); st.autoDry = false; syncUI(); };
  $('pause').onclick = () => { st.paused = !st.paused; syncUI(); };
  $('step').onclick = () => { st.paused = true; st.stepOnce = true; syncUI(); };
  $('reset').onclick = () => { st.paused = false; rebuild(false); };
  $('labbtn').onclick = async () => {
    try { if (st.scene === 'pour') await runPourLab(); else await runColumnLab(); } catch (e) { logErr(e.message); }
    st.paused = false; syncUI();
  };
  $('mode').onclick = () => { st.interact = !st.interact; syncUI(); };
  $('fold').onclick = () => { $('panel').classList.toggle('folded'); };
  $('res').value = String(st.n);
}
function syncUI() {
  $('scene').value = st.scene;
  $('res').value = String(st.n);
  $('phiv').textContent = st.phiDeg + '°';
  $('cohv').textContent = st.cohKPa.toFixed(1) + ' kPa';
  $('loadv').textContent = st.footLoad + ' N';
  $('wetbtn').textContent = st.wetTarget > 0.5 ? 'Wet ✓ (click: dry)' : 'Dry ✓ (click: wet)';
  $('pause').textContent = st.paused ? 'Play' : 'Pause';
  $('drybtn').style.display = st.wetTarget > 0.5 && st.dryStart === null ? '' : 'none';
  $('labbtn').style.display = (st.scene === 'column' || st.scene === 'pour') ? '' : 'none';
  $('loadrow').style.display = st.scene === 'foot' ? '' : 'none';
  $('mode').style.display = (st.scene === 'drag' || st.scene === 'foot') ? '' : 'none';
  $('mode').textContent = st.interact ? 'Touch: interact' : 'Touch: orbit';
  $('hint').textContent = st.scene === 'drag' ? 'Drag on the sand to pull the stick (right-drag / two fingers: orbit)'
    : st.scene === 'foot' ? 'Click the sand to step there (right-drag / two fingers: orbit)' : 'Drag to orbit, wheel / pinch to zoom';
  if (st.scene === 'drag') $('hint').textContent = 'Drag on the sand to pull the hand through it (right-drag / two fingers: orbit)';
}

// ------------------------------------------------------------ input
function rayFrom(px, py) {
  const canvas = $('c'); const rc = canvas.getBoundingClientRect();
  const nx = ((px - rc.left) / rc.width) * 2 - 1, ny = 1 - ((py - rc.top) / rc.height) * 2;
  const P = R.proj, V = M.invRigid(R.view);
  const d = [nx / P[0], ny / P[5], -1];
  const w = norm([V[0] * d[0] + V[4] * d[1] + V[8] * d[2], V[1] * d[0] + V[5] * d[1] + V[9] * d[2], V[2] * d[0] + V[6] * d[1] + V[10] * d[2]]);
  return { o: R.eye, d: w };
}
function hitPlane(px, py, y) {
  const r = rayFrom(px, py);
  if (Math.abs(r.d[1]) < 1e-5) return null;
  const t = (y - r.o[1]) / r.d[1];
  if (t <= 0) return null;
  return [r.o[0] + r.d[0] * t, y, r.o[2] + r.d[2] * t];
}

function setupInput(canvas) {
  const ptrs = new Map();
  let mode = null, down = null, pinch0 = 0;
  const interactive = () => (st.scene === 'drag' || st.scene === 'foot');
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId);
    ptrs.set(e.pointerId, [e.clientX, e.clientY]);
    down = { x: e.clientX, y: e.clientY, t: performance.now() };
    if (ptrs.size === 2) { mode = 'pinch'; const [a, b] = [...ptrs.values()]; pinch0 = Math.hypot(a[0] - b[0], a[1] - b[1]); return; }
    const wantInteract = interactive() && e.button === 0 && !e.shiftKey && (e.pointerType === 'mouse' || st.interact);
    mode = wantInteract ? 'interact' : 'orbit';
    if (mode === 'interact' && st.scene === 'drag') moveStick(e.clientX, e.clientY);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!ptrs.has(e.pointerId)) return;
    const prev = ptrs.get(e.pointerId);
    ptrs.set(e.pointerId, [e.clientX, e.clientY]);
    if (mode === 'pinch' && ptrs.size === 2) {
      const [a, b] = [...ptrs.values()]; const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      st.cam.dist = clamp(st.cam.dist * pinch0 / Math.max(d, 1), 0.25, 4); pinch0 = d;
      st.cam.yaw -= (e.clientX - prev[0]) * 0.0025; st.cam.pitch = clamp(st.cam.pitch + (e.clientY - prev[1]) * 0.0025, 0.03, 1.5);
      return;
    }
    if (mode === 'orbit') {
      st.cam.yaw -= (e.clientX - prev[0]) * 0.005;
      st.cam.pitch = clamp(st.cam.pitch + (e.clientY - prev[1]) * 0.005, 0.03, 1.5);
    } else if (mode === 'interact' && st.scene === 'drag') moveStick(e.clientX, e.clientY);
  });
  const up = (e) => {
    ptrs.delete(e.pointerId);
    if (mode === 'interact' && st.scene === 'foot' && down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 8) stepAt(e.clientX, e.clientY);
    if (ptrs.size === 0) mode = null;
  };
  canvas.addEventListener('pointerup', up);
  canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); st.cam.dist = clamp(st.cam.dist * Math.exp(e.deltaY * 0.001), 0.25, 4); }, { passive: false });
}
function moveStick(px, py) {
  const b = st.bodies[0]; if (!b) return;
  const h = hitPlane(px, py, 0.03); if (!h) return;
  b.auto = false; b.tx = clamp(h[0], -0.24, 0.24); b.tz = clamp(h[2], -0.24, 0.24);
}
let nextFoot = 0;
function stepAt(px, py) {
  const h = hitPlane(px, py, 0.05); if (!h) return;
  const b = st.bodies[nextFoot]; nextFoot = (nextFoot + 1) % st.bodies.length;
  b.x = clamp(h[0], -0.15, 0.15); b.z = clamp(h[2], -0.2, 0.2); b.y = b.y0; b.vy = 0; b.vz = 0; b.pitch = 0; b.pr = 0; b.phase = 'down'; b.delay = 0;
}

// ------------------------------------------------------------ test hooks
S.setScene = async (k, n) => { if (n) st.n = n; st.scene = k; st.paused = false; await rebuild(true); };
S.state = st;
S.material = material;
S.snapshot = () => new Promise((resolve, reject) => { snapReq = { resolve, reject }; });
S.saveShot = async (name) => {
  const url = await S.snapshot();
  const r = await __noServer('/save?name=' + encodeURIComponent(name), { method: 'POST', body: url });
  return r.text();
};
S.runColumnLab = runColumnLab;
// Smoke test: run a scene for `secs` of wall time, check invariants on every stats read-back,
// save screenshots when sim time passes each entry of shotTimes.
S.smoke = async (scene, secs = 30, shotTimes = [], n = st.n) => {
  await S.setScene(scene, n);
  S.statsLog = [];
  const t0 = performance.now(); const shots = []; let si = 0; const fpsS = []; const subS = []; const gpuS = [];
  while (performance.now() - t0 < secs * 1000) {
    await new Promise((r) => setTimeout(r, 100));
    fpsS.push(st.fps); subS.push(st.lastSub); gpuS.push(st.gpuSimMs);
    if (si < shotTimes.length && st.simTime >= shotTimes[si]) {
      const name = `${scene}_t${shotTimes[si].toFixed(1).replace('.', 'p')}`;
      try { await S.saveShot(name); shots.push(name); } catch (e) { shots.push('FAIL ' + name + ' ' + e.message); }
      si++;
    }
  }
  const L = S.statsLog;
  const N = st.N;
  const bad = L.filter((s) => s.N !== N || Math.abs(s.gm / N - 1) > 1e-4 || s.nan || s.rep || s.out);
  const med = (a) => { const b = a.filter((x) => x > 0).sort((x, y) => x - y); return b.length ? b[Math.floor(b.length / 2)] : 0; };
  const name = `${scene}_final`; try { await S.saveShot(name); shots.push(name); } catch (e) { shots.push('FAIL final'); }
  return { scene, n, N, simTime: +st.simTime.toFixed(2), samples: L.length, badSamples: bad.length, firstBad: bad[0] || null,
    maxMassErr: Math.max(...L.map((s) => Math.abs(s.gm / N - 1))), medFps: +med(fpsS).toFixed(1), medSub: med(subS), medGpuSimMs: +med(gpuS).toFixed(1),
    speed: +(st.simTime / secs).toFixed(2), errors: S.errors.slice(), shots };
};
S.quickColumn = async (n = 96, t = 1.0) => { st.n = n; st.scene = 'column'; await rebuild(false); await waitSim(t); const m = await measureColumn(); st.paused = false; return m; };
// SVD unit test on the GPU: reconstruction error, orthogonality, sorted singular values
S.svdTest = async (count = 4096) => {
  const { G2P_WGSL } = await import('./sim_wgsl.js');
  const svdSrc = G2P_WGSL.slice(G2P_WGSL.indexOf('fn jacobiRot'), G2P_WGSL.indexOf('fn badf'));
  const code = svdSrc + `
@group(0) @binding(0) var<storage, read> inp: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> outp: array<vec4<f32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x; if (i >= ${count}u) { return; }
  let F = mat3x3<f32>(inp[3u*i].xyz, inp[3u*i+1u].xyz, inp[3u*i+2u].xyz);
  let s = svd3(F);
  let R = s.U * mat3x3<f32>(s.S.x,0.0,0.0, 0.0,s.S.y,0.0, 0.0,0.0,s.S.z) * transpose(s.V);
  let E = R - F;
  let er = length(E[0]) + length(E[1]) + length(E[2]);
  let UU = transpose(s.U) * s.U; let VV = transpose(s.V) * s.V;
  let oe = abs(UU[0][1]) + abs(UU[0][2]) + abs(UU[1][2]) + abs(VV[0][1]) + abs(VV[0][2]) + abs(VV[1][2]) + abs(UU[0][0]-1.0) + abs(VV[2][2]-1.0);
  outp[i] = vec4<f32>(er, oe, s.S.x - s.S.y, s.S.y - abs(s.S.z));
}`;
  const mod = device.createShaderModule({ code });
  const info = await mod.getCompilationInfo(); if (info.messages.some((m) => m.type === 'error')) return info.messages.map((m) => m.message);
  const pipe = device.createComputePipeline({ layout: 'auto', compute: { module: mod, entryPoint: 'main' } });
  const inp = new Float32Array(count * 12);
  for (let i = 0; i < count; i++) for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) {
    const kind = i % 3; // 0: near identity, 1: random, 2: strongly anisotropic
    let v = (Math.random() - 0.5) * (kind === 0 ? 0.1 : 2);
    if (r === c) v += kind === 0 ? 1 : (kind === 2 ? [3, 1, 0.05][r] : 0);
    inp[i * 12 + c * 4 + r] = v;
  }
  const bi = device.createBuffer({ size: inp.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(bi, 0, inp);
  const bo = device.createBuffer({ size: count * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: count * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder(); const p = enc.beginComputePass();
  p.setPipeline(pipe); p.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: bi } }, { binding: 1, resource: { buffer: bo } }] }));
  p.dispatchWorkgroups(Math.ceil(count / 64)); p.end(); enc.copyBufferToBuffer(bo, 0, rb, 0, count * 16);
  device.queue.submit([enc.finish()]); await rb.mapAsync(GPUMapMode.READ);
  const o = new Float32Array(rb.getMappedRange().slice(0)); rb.unmap();
  let maxErr = 0, maxOrth = 0, unsorted = 0;
  for (let i = 0; i < count; i++) { maxErr = Math.max(maxErr, o[4 * i]); maxOrth = Math.max(maxOrth, o[4 * i + 1]); if (o[4 * i + 2] < -1e-5 || o[4 * i + 3] < -1e-5) unsorted++; }
  return { count, maxReconErr: maxErr, maxOrthErr: maxOrth, unsorted };
};
// time each kernel: reps dispatches of one stage inside a timestamped pass (debug only)
S.bench = async (reps = 40) => {
  if (!S.timestamps) return 'no timestamps';
  const qs = device.createQuerySet({ type: 'timestamp', count: 8 });
  const qb = device.createBuffer({ size: 64, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const rb = device.createBuffer({ size: 64, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  const pw = Math.ceil(sim.N / 256);
  const stages = [['p2g', sim.p2g, sim.p2gBG, pw], ['grid', sim.gridP, sim.gridBG, sim.gridWG], ['g2p', sim.g2p, sim.g2pBG, pw]];
  const was = st.paused; st.paused = true;
  stages.forEach(([, p, bg, n], i) => {
    const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
    pass.setBindGroup(0, sim.uniBG, [0]); pass.setPipeline(p.pipe); pass.setBindGroup(1, bg);
    for (let r = 0; r < reps; r++) pass.dispatchWorkgroups(n);
    pass.end();
  });
  enc.resolveQuerySet(qs, 0, 8, qb, 0); enc.copyBufferToBuffer(qb, 0, rb, 0, 64);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const t = new BigUint64Array(rb.getMappedRange().slice(0)); rb.unmap();
  st.paused = was;
  const out = {}; stages.forEach(([k], i) => { out[k] = (Number(t[2 * i + 1] - t[2 * i]) / 1e6 / reps).toFixed(4) + ' ms'; });
  return out;
};
S.runPourLab = runPourLab;
// Offline-paced capture (index.html?cap=1920x1080&ui=0): the page stops its own rAF loop and the caller
// advances the sim in fixed 1/60 s frames, rendering only the frames it grabs.
S.cap = {
  begin() { st.external = true; st.fixedDt = true; st.paused = false; },
  end() { st.external = false; st.fixedDt = qs.get('test') === '1'; },
  setCam(c) { Object.assign(st.cam, c); },
  setDt(h) { st.capDt = h; },          // sim seconds per frame (slow motion), default 1/60
  scene: (k, n) => S.setScene(k, n),
  async step(n = 1, render = true) {
    for (let i = 0; i < n; i++) { frameInner(performance.now(), render && i === n - 1); await device.queue.onSubmittedWorkDone(); }
  },
  async grab(name, type = 'image/jpeg', q = 0.94) {
    const url = $('c').toDataURL(type, q);   // same task as the last render: the swap-chain texture is still valid
    for (let k = 0; k < 4; k++) {   // retry: one POST in ~1000 failed transiently during the first capture
      try { const r = await __noServer('/save?name=' + encodeURIComponent(name), { method: 'POST', body: url }); if (r.ok) return true; } catch (e) { /* retry */ }
      await new Promise((res) => setTimeout(res, 500 * (k + 1)));
    }
    return false;
  },
  startDrying,
};
installProof({ S, st, SCENES, makeColumnScene, makeSlabScene, rebuild, waitSim, material, getSim: () => sim, getDevice: () => device });
S.compileInfo = async () => {
  const out = [];
  for (const [k, m] of Object.entries(R.modules)) { const i = await m.getCompilationInfo(); for (const x of i.messages) out.push(`${k}: ${x.type} ${x.lineNum}: ${x.message}`); }
  return out.concat(await sim.checkCompile());
};

init().catch((e) => logErr(e.stack || e.message));
