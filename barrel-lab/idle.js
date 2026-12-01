// (v124) auto-pause: no frames while the tab is hidden; after `ms` without mouse, key, wheel or touch input a small
// "Paused - click to resume" overlay and no frames until the next input. raf(cb) stands in for requestAnimationFrame:
// while paused the callback is held and run on resume, so the render loop (and its GPU work) stops. ?pause=0 turns it off.
// (A copy of walk/idle.js.)
export function autoPause({ ms = 180000, onPause, onResume } = {}) {
  const off = new URLSearchParams(location.search).get('pause') === '0';
  let last = performance.now(), idle = false, hidden = !off && document.hidden, held = [];
  const ov = document.createElement('div');
  ov.textContent = 'Paused - click to resume';
  ov.style.cssText = 'position:fixed;left:50%;top:50%;transform:translate(-50%,-50%);padding:10px 16px;background:rgba(12,18,24,.86);color:#e8eef2;border:1px solid rgba(255,255,255,.18);border-radius:8px;font:14px/1.3 system-ui,sans-serif;display:none;z-index:1000;cursor:pointer;user-select:none';
  document.body.appendChild(ov);
  const paused = () => hidden || idle;
  const set = (h, i) => {
    const was = paused(); hidden = h; idle = i; ov.style.display = idle ? 'block' : 'none';
    const now = paused();
    if (now === was) return;
    try { (now ? onPause : onResume)?.(); } catch (e) { console.error(e); }
    if (!now) { const f = held; held = []; for (const cb of f) requestAnimationFrame(cb); }
  };
  const input = () => { last = performance.now(); if (idle) set(hidden, false); };
  if (!off) {
    for (const e of ['pointerdown', 'pointermove', 'mousemove', 'keydown', 'wheel', 'touchstart']) addEventListener(e, input, { capture: true, passive: true });
    document.addEventListener('visibilitychange', () => set(document.hidden, idle));
    setInterval(() => { if (!idle && performance.now() - last > ms) set(hidden, true); }, 1000);
  }
  const raf = (cb) => { if (paused()) held.push(cb); else requestAnimationFrame(cb); };
  return { raf, get paused() { return paused(); }, get idle() { return idle; }, poke: input, overlay: ov, force: (v) => set(hidden, !!v) };
}
