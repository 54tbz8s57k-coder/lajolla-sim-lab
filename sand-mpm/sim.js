// GPU MLS-MPM driver: buffers, pipelines, substep encoding, statistics read-back.
import { P2G_WGSL, P2G_TILED_WGSL, SORT_COUNT_WGSL, SORT_SCAN_WGSL, SORT_SCATTER_WGSL, GRID_WGSL, G2P_WGSL, STATS_WGSL, AO_WGSL, IMP_SCALE } from './sim_wgsl.js';

export const MAX_SUB = 160;
const SLOT = 512;           // bytes per uniform slot (dynamic offset alignment 256; struct is 272 bytes)

const SB = (b, type = 'storage') => ({ binding: b, visibility: GPUShaderStage.COMPUTE, buffer: { type } });

export class Sim {
  constructor(device, n, tiled = true) {
    this.tiled = tiled;
    this.device = device;
    this.n = n;
    this.nx = n; this.ny = n / 2; this.nz = n;
    this.dx = 1.0 / n;
    this.floorY = 4 * this.dx;              // grid nodes below this get the floor (friction) BC
    this.groundY = this.floorY - 0.8 * this.dx;   // where resting particle centres sit = world y 0
    this.numNodes = this.nx * this.ny * this.nz;
    this.N = 0;
    this.uniBuf = device.createBuffer({ size: SLOT * (MAX_SUB + 1), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uniData = new ArrayBuffer(SLOT * (MAX_SUB + 1));
    this.grid = device.createBuffer({ size: this.numNodes * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.gridV = device.createBuffer({ size: this.numNodes * 16, usage: GPUBufferUsage.STORAGE });
    this.gridWG = Math.ceil(this.numNodes / 256);
    this.gmPart = device.createBuffer({ size: this.gridWG * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.bodyImp = device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.counters = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.aoDims = [this.nx / 2, this.ny / 2, this.nz / 2];
    this.aoTex = device.createTexture({ size: this.aoDims, dimension: '3d', format: 'rgba16float',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });

    this.uniBGL = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 272 } }] });
    this.uniBG = device.createBindGroup({ layout: this.uniBGL, entries: [{ binding: 0, resource: { buffer: this.uniBuf, size: 272 } }] });

    const mk = (code, entries, label) => {
      const bgl = device.createBindGroupLayout({ entries });
      const module = device.createShaderModule({ code, label });
      const pipe = device.createComputePipeline({ label, layout: device.createPipelineLayout({ bindGroupLayouts: [this.uniBGL, bgl] }), compute: { module, entryPoint: 'main' } });
      return { bgl, pipe, module };
    };
    const R = 'read-only-storage';
    this.p2g = tiled ? mk(P2G_TILED_WGSL, [SB(0, R), SB(1, R), SB(2, R), SB(3, R), SB(4), SB(5, R)], 'p2g_tiled')
                     : mk(P2G_WGSL, [SB(0, R), SB(1, R), SB(2, R), SB(3, R), SB(4)], 'p2g');
    this.sCount = mk(SORT_COUNT_WGSL, [SB(0, R), SB(1), SB(2)], 'sort_count');
    this.sScan = mk(SORT_SCAN_WGSL, [SB(0), SB(1)], 'sort_scan');
    this.sScatter = mk(SORT_SCATTER_WGSL, [SB(0, R), SB(1, R), SB(2, R), SB(3)], 'sort_scatter');
    this.nBlocks = (this.nx / 4) * (this.ny / 4) * (this.nz / 4);
    this.bcount = device.createBuffer({ size: this.nBlocks * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.bstart = device.createBuffer({ size: this.nBlocks * 4, usage: GPUBufferUsage.STORAGE });
    this.scanBG = device.createBindGroup({ layout: this.sScan.bgl, entries: [this.bcount, this.bstart].map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    this.gridP = mk(GRID_WGSL, [SB(0), SB(1), SB(2), SB(3)], 'grid');
    this.g2p = mk(G2P_WGSL, [SB(0), SB(1), SB(2), SB(3), SB(4), SB(5, 'read-only-storage'), SB(6)], 'g2p');
    this.stats = mk(STATS_WGSL, [SB(0, 'read-only-storage'), SB(1, 'read-only-storage'), SB(2)], 'stats');
    this.ao = mk(AO_WGSL, [SB(0, 'read-only-storage'), { binding: 1, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: 'write-only', format: 'rgba16float', viewDimension: '3d' } }], 'ao');
    this.gridBG = device.createBindGroup({ layout: this.gridP.bgl, entries: [this.grid, this.gridV, this.bodyImp, this.gmPart].map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    this.aoBG = device.createBindGroup({ layout: this.ao.bgl, entries: [{ binding: 0, resource: { buffer: this.gridV } }, { binding: 1, resource: this.aoTex.createView({ dimension: '3d' }) }] });
    device.queue.writeBuffer(this.grid, 0, new Int32Array(this.numNodes * 4));
    this.readPending = false;
  }

  async checkCompile() {
    const out = [];
    for (const k of ['p2g', 'gridP', 'g2p', 'stats', 'ao', 'sCount', 'sScan', 'sScatter']) {
      const info = await this[k].module.getCompilationInfo();
      for (const m of info.messages) out.push(`${k}: ${m.type} line ${m.lineNum}: ${m.message}`);
    }
    return out;
  }

  load(parts) {
    const d = this.device;
    for (const k of ['pos', 'vel', 'C', 'F', 'tau', 'part', 'rank', 'order']) if (this[k]) this[k].destroy();
    this.N = parts.N;
    const N = this.N;
    const U = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const make = (arr) => { const b = d.createBuffer({ size: arr.byteLength, usage: U }); d.queue.writeBuffer(b, 0, arr); return b; };
    this.pos = make(parts.pos);
    this.vel = make(parts.vel);
    this.C = make(new Float32Array(N * 12));
    this.F = make(parts.F);
    this.tau = make(new Float32Array(N * 8));
    this.partWG = Math.ceil(N / 256);
    this.part = d.createBuffer({ size: this.partWG * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const bg = (p, bufs) => d.createBindGroup({ layout: p.bgl, entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    this.rank = d.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE });
    const ord = new Uint32Array(N); for (let i = 0; i < N; i++) ord[i] = i;
    this.order = make(ord);
    this.p2gBG = bg(this.p2g, this.tiled ? [this.pos, this.vel, this.C, this.tau, this.grid, this.order] : [this.pos, this.vel, this.C, this.tau, this.grid]);
    this.countBG = bg(this.sCount, [this.pos, this.bcount, this.rank]);
    this.scatterBG = bg(this.sScatter, [this.pos, this.bstart, this.rank, this.order]);
    d.queue.writeBuffer(this.bcount, 0, new Uint32Array(this.nBlocks));
    this.g2pBG = bg(this.g2p, [this.pos, this.vel, this.C, this.F, this.tau, this.gridV, this.counters]);
    this.statsBG = bg(this.stats, [this.pos, this.vel, this.part]);
    d.queue.writeBuffer(this.counters, 0, new Uint32Array(4));
    // read-back staging (pos for lab measurements is separate)
    if (this.staging) this.staging.destroy();
    this.stagingSize = 32 + 16 + this.partWG * 32 + this.gridWG * 4;
    this.staging = d.createBuffer({ size: this.stagingSize, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.readPending = false;
  }

  // p: params object for one substep. Writes slot k.
  writeSlot(k, p) {
    const f = new Float32Array(this.uniData, k * SLOT, 68);
    const u = new Uint32Array(this.uniData, k * SLOT, 4);
    u[0] = this.nx; u[1] = this.ny; u[2] = this.nz; u[3] = this.N;
    f.set([this.dx, 1 / this.dx, p.dt, p.time], 4);
    f.set([p.lambda, p.mu, p.alpha, p.rho0], 8);
    f.set([p.k0, p.floorMu, p.gravity, p.wetTarget], 12);
    f.set([p.qc, p.wetRate, p.statsFlag, p.yCount], 16);
    f.set(p.b0p, 20); f.set(p.b0v, 24); f.set(p.b0q, 28);
    f.set(p.b1p, 32); f.set(p.b1v, 36); f.set(p.b1q, 40);
    f.set(p.f0, 44); f.set(p.f1, 48); f.set(p.f2, 52);
    f.set([this.floorY, 15.0, p.vcMode || 0, p.elastic || 0], 56);
    f.set([p.dryFront ?? -1, p.rimTop || 0, p.bedHx || 0, p.bedHz || 0], 60);
    f.set(p.muI || [0, 0, 1, 0], 64);
  }

  uploadSlots(count) {
    this.device.queue.writeBuffer(this.uniBuf, 0, this.uniData, 0, SLOT * count);
  }

  encodeSubsteps(pass, count) {
    const pw = Math.ceil(this.N / 256);
    if (this.tiled) {   // once per frame: counting sort of particle indices by 4^3-cell block
      pass.setBindGroup(0, this.uniBG, [0]);
      pass.setPipeline(this.sCount.pipe); pass.setBindGroup(1, this.countBG); pass.dispatchWorkgroups(pw);
      pass.setPipeline(this.sScan.pipe); pass.setBindGroup(1, this.scanBG); pass.dispatchWorkgroups(1);
      pass.setPipeline(this.sScatter.pipe); pass.setBindGroup(1, this.scatterBG); pass.dispatchWorkgroups(pw);
    }
    for (let k = 0; k < count; k++) {
      pass.setBindGroup(0, this.uniBG, [k * SLOT]);
      pass.setPipeline(this.p2g.pipe); pass.setBindGroup(1, this.p2gBG); pass.dispatchWorkgroups(pw);
      pass.setPipeline(this.gridP.pipe); pass.setBindGroup(1, this.gridBG); pass.dispatchWorkgroups(this.gridWG);
      pass.setPipeline(this.g2p.pipe); pass.setBindGroup(1, this.g2pBG); pass.dispatchWorkgroups(pw);
    }
  }

  encodeAfter(pass, lastSlot) {
    pass.setBindGroup(0, this.uniBG, [lastSlot * SLOT]);
    pass.setPipeline(this.ao.pipe); pass.setBindGroup(1, this.aoBG);
    pass.dispatchWorkgroups(Math.ceil(this.aoDims[0] / 4), Math.ceil(this.aoDims[1] / 4), Math.ceil(this.aoDims[2] / 4));
    pass.setPipeline(this.stats.pipe); pass.setBindGroup(1, this.statsBG); pass.dispatchWorkgroups(this.partWG);
  }

  // copy stats to staging if free; returns true if a copy was encoded
  encodeReadback(enc) {
    if (this.readPending) return false;
    enc.copyBufferToBuffer(this.bodyImp, 0, this.staging, 0, 32);
    enc.copyBufferToBuffer(this.counters, 0, this.staging, 32, 16);
    enc.copyBufferToBuffer(this.part, 0, this.staging, 48, this.partWG * 32);
    enc.copyBufferToBuffer(this.gmPart, 0, this.staging, 48 + this.partWG * 32, this.gridWG * 4);
    this.readPending = true;
    return true;
  }

  async readStats() {
    const st = this.staging;
    await st.mapAsync(GPUMapMode.READ);
    const buf = st.getMappedRange().slice(0);
    st.unmap();
    this.readPending = false;
    const imp = new Int32Array(buf, 0, 8);
    const cnt = new Uint32Array(buf, 32, 4);
    const part = new Float32Array(buf, 48, this.partWG * 8);
    const gm = new Float32Array(buf, 48 + this.partWG * 32, this.gridWG);
    let nan = 0, ke = 0, vmax = 0, ysum = 0, below = 0, count = 0, outside = 0, wet = 0;
    for (let i = 0; i < this.partWG; i++) {
      const o = i * 8;
      nan += part[o]; ke += part[o + 1]; vmax = Math.max(vmax, part[o + 2]); ysum += part[o + 3];
      below += part[o + 4]; count += part[o + 5]; outside += part[o + 6]; wet += part[o + 7];
    }
    let gmass = 0; for (let i = 0; i < this.gridWG; i++) gmass += gm[i];
    return {
      imp0: [imp[0] / IMP_SCALE, imp[1] / IMP_SCALE, imp[2] / IMP_SCALE],
      imp1: [imp[3] / IMP_SCALE, imp[4] / IMP_SCALE, imp[5] / IMP_SCALE],
      nanRepairs: cnt[0], nan, ke, vmax, ymean: ysum / Math.max(count, 1), below, count, outside,
      wetMean: wet / Math.max(count, 1), gridMass: gmass,
    };
  }

  async readPositions() {
    const d = this.device;
    const st = d.createBuffer({ size: this.N * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.pos, 0, st, 0, this.N * 16);
    d.queue.submit([enc.finish()]);
    await st.mapAsync(GPUMapMode.READ);
    const a = new Float32Array(st.getMappedRange().slice(0));
    st.unmap(); st.destroy();
    return a;
  }

  destroy() {
    for (const k of ['pos', 'vel', 'C', 'F', 'tau', 'part', 'rank', 'order', 'bcount', 'bstart', 'grid', 'gridV', 'gmPart', 'bodyImp', 'counters', 'uniBuf', 'staging']) if (this[k]) this[k].destroy();
    this.aoTex.destroy();
  }
}
