// artifact_fetch.js: the fetch shim for the static walk artifact (written by tools/pack_walk_artifact.py).
// The artifact host does not serve .bin, so the walk's binary data ships as bundles: files concatenated, gzipped and
// base64-encoded into .txt (bundles/*.txt), with bundles/index.json mapping each original path to its pieces.
// This wraps window.fetch: a URL in the index fetches its bundle once (promise cache), decodes it (base64 -> bytes ->
// DecompressionStream('gzip')), slices the file out and answers with new Response(bytes). Everything else passes through.
// A terrain tile outside the packed corridor (world/tiles/L{n}/i_j.bin) is made from its parent level, upsampled, so the
// clipmap never sees a 404. Bundles load lazily: only when the walk first asks for one of their paths.
(() => {
  'use strict';
  const ROOT = new URL('../', document.currentScript.src);   // this file is <root>/walk/artifact_fetch.js
  const realFetch = window.fetch.bind(window);
  const TYPES = { bin: 'application/octet-stream', png: 'image/png', json: 'application/json', wav: 'audio/wav', f32: 'application/octet-stream' };
  const st = { bundles: 0, loaded: 0, bytes: 0, busy: new Set(), synth: 0, total: 0, err: '' };
  let line = null;
  const show = () => {
    if (!line) {
      const host = document.getElementById('status'); if (!host || !host.parentNode) return;
      line = document.createElement('small'); line.id = 'afetch'; host.parentNode.insertBefore(line, host.nextSibling);
    }
    const mb = (b) => (b / 1048576).toFixed(0);
    line.textContent = st.err ? 'data: ' + st.err
      : `data: ${st.loaded}/${st.total} bundles (${mb(st.bytes)} MB)` + (st.busy.size ? ', loading ' + [...st.busy].join(', ') : '') + (st.synth ? `, ${st.synth} far tiles from coarser levels` : '');
  };
  document.addEventListener('DOMContentLoaded', show);

  const index = realFetch(new URL('bundles/index.json', ROOT)).then((r) => { if (!r.ok) throw new Error('bundles/index.json ' + r.status); return r.json(); })
    .then((ix) => { st.total = Object.keys(ix.bundles).length; show(); return ix; });
  const cache = new Map();
  const b64 = (s) => {
    if (Uint8Array.fromBase64) return Uint8Array.fromBase64(s);
    const bin = atob(s), n = bin.length, u = new Uint8Array(n);
    for (let k = 0; k < n; k++) u[k] = bin.charCodeAt(k);
    return u;
  };
  function bundle(name) {
    if (cache.has(name)) return cache.get(name);
    const p = (async () => {
      const ix = await index; const info = ix.bundles[name];
      st.busy.add(name); show();
      try {
        // (6 Nov) each bundle is published as parts of about 5 MB (bigger uploads timed out); the parts' base64 is joined
        const names = info.parts || [info.file];
        const texts = await Promise.all(names.map(async (fn) => {
          const r = await realFetch(new URL('bundles/' + fn, ROOT));
          if (!r.ok) throw new Error(fn + ' ' + r.status);
          return r.text();
        }));
        const txt = texts.join('').replace(/\s+/g, '');
        const gz = b64(txt);
        const raw = new Uint8Array(await new Response(new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
        if (raw.byteLength !== info.raw) throw new Error(`${info.file}: ${raw.byteLength} bytes, expected ${info.raw}`);
        st.loaded++; st.bytes += raw.byteLength;
        return raw;
      } catch (e) { cache.delete(name); st.err = String(e.message || e); throw e; }
      finally { st.busy.delete(name); show(); }
    })();
    cache.set(name, p);
    return p;
  }
  async function bytesOf(ent) {
    const parts = await Promise.all(ent.parts.map(async ([b, off, len]) => (await bundle(b)).subarray(off, off + len)));
    if (parts.length === 1) return parts[0].slice();
    const out = new Uint8Array(ent.size); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  }
  // a terrain tile from its parent: bilinear 2x upsample of the parent's quadrant (nearest where a neighbour is no-data)
  const TILE = 256;
  async function tile(ix, L, i, j) {
    const ent = ix.files[`world/tiles/L${L}/${i}_${j}.bin`];
    if (ent) return new Uint16Array((await bytesOf(ent)).buffer);
    if (L >= ix.maxLevel) return new Uint16Array(TILE * TILE);
    const P = await tile(ix, L + 1, i >> 1, j >> 1), out = new Uint16Array(TILE * TILE), ox = (i & 1) * 128, oz = (j & 1) * 128;
    for (let z = 0; z < TILE; z++) {
      const pz = Math.min(Math.max(oz + (z + 0.5) / 2 - 0.5, 0), TILE - 1), z0 = Math.floor(pz), z1 = Math.min(z0 + 1, TILE - 1), fz = pz - z0;
      for (let x = 0; x < TILE; x++) {
        const px = Math.min(Math.max(ox + (x + 0.5) / 2 - 0.5, 0), TILE - 1), x0 = Math.floor(px), x1 = Math.min(x0 + 1, TILE - 1), fx = px - x0;
        const a = P[z0 * TILE + x0], b = P[z0 * TILE + x1], c = P[z1 * TILE + x0], d = P[z1 * TILE + x1];
        out[z * TILE + x] = (a === 65535 || b === 65535 || c === 65535 || d === 65535) ? P[(fz < 0.5 ? z0 : z1) * TILE + (fx < 0.5 ? x0 : x1)]
          : Math.round((a * (1 - fx) + b * fx) * (1 - fz) + (c * (1 - fx) + d * fx) * fz);
      }
    }
    return out;
  }
  const TILE_RE = /^world\/tiles\/L(\d)\/(\d+)_(\d+)\.bin$/;
  const keyOf = (input) => {
    let u;
    try { u = new URL(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url, document.baseURI); } catch (e) { return null; }
    if (u.origin !== ROOT.origin || !u.pathname.startsWith(ROOT.pathname)) return null;
    return decodeURIComponent(u.pathname.slice(ROOT.pathname.length));
  };
  const answer = (bytes, path) => new Response(bytes, { status: 200, headers: { 'Content-Type': TYPES[path.split('.').pop()] || 'application/octet-stream', 'Content-Length': String(bytes.byteLength) } });
  window.fetch = async function (input, init) {
    const method = ((init && init.method) || (input && input.method) || 'GET').toUpperCase();
    const k = method === 'GET' ? keyOf(input) : null;
    if (k === null || !(k.startsWith('world/') || k.startsWith('walk/tools/') || k.startsWith('walk/audio/clips/'))) return realFetch(input, init);
    const ix = await index;
    const ent = ix.files[k];
    if (ent) return answer(await bytesOf(ent), k);
    const m = TILE_RE.exec(k);
    if (m) { const t = await tile(ix, +m[1], +m[2], +m[3]); st.synth++; show(); return answer(new Uint8Array(t.buffer), k); }
    return realFetch(input, init);
  };
  window.__artifactFetch = { st, bundle, index };
})();
