// Chip panel: draws the GW2A-18C tile map with the cells nextpnr placed, from a floorplan JSON
// written by scripts/floorplan.py in the fpga repo (see floorplan.js). Placement only, no routing.
// Loaded as a module after the page's main script. The panel is built here and opened from the
// header's "Chip" button; window.loadFloorplan(obj) loads a parsed file without the file chooser.
import {
  parseFloorplan, canvasSize, tileFromPoint, tileCenter, describeTile, pinLabels,
  legendRows, utilRows, CELL, MARGIN,
} from './floorplan.js';

const BASE = { L: '#1c2030', I: '#26324d', B: '#2d2640', D: '#2c3a2a', P: '#243f40', o: '#222638' };
const HINT = 'Load a floorplan JSON for a built project:\n' +
  '~/.apio/packages/oss-cad-suite/bin/tabbypy3 scripts/floorplan.py projects/<name> -o <file>.json\n' +
  '(run from the fpga repo; the project must be built). A sample for uart-adder is in ' +
  'visualizer/testdata/uart-adder-floorplan.json.';

const css = document.createElement('style');
css.textContent = `
#fp-overlay { position: fixed; inset: 0; z-index: 60; background: rgba(8,10,16,.72);
  display: none; align-items: center; justify-content: center; }
#fp-overlay.open { display: flex; }
#fp-dialog { background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  width: min(1100px, 96vw); max-height: 94vh; display: flex; flex-direction: column; overflow: hidden; }
#fp-head { display: flex; gap: 10px; align-items: center; padding: 10px 14px;
  border-bottom: 1px solid var(--border); font-size: 13px; }
#fp-head b { font-weight: 600; } #fp-head .sp { flex: 1; }
[hidden] { display: none !important; }
.fp-tab.active { color: var(--text); border-color: var(--accent); }
#fp-tab-core { display: flex; flex-direction: column; min-height: 0; overflow: auto; }
#fp-head input[type=file] { font-size: 11px; max-width: 220px; }
#fp-head select { font-size: 11px; max-width: 190px; }
#fp-body { display: flex; gap: 14px; padding: 12px 14px; overflow: auto; min-height: 0; }
#fp-canvaswrap { overflow: auto; flex: 0 1 auto; border: 1px solid var(--border); border-radius: 6px; background: var(--bg); }
#fp-canvas { display: block; }
#fp-side { width: 260px; flex-shrink: 0; display: flex; flex-direction: column; gap: 10px; font-size: 12px; }
#fp-side h4 { font-size: 10px; letter-spacing: .1em; text-transform: uppercase; color: var(--dim);
  border-top: 1px solid var(--border); padding-top: 8px; margin: 0; }
#fp-side table { width: 100%; border-collapse: collapse; }
#fp-side td { padding: 1px 0; } #fp-side td:last-child { text-align: right; color: var(--dim); font-variant-numeric: tabular-nums; }
.fp-sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }
#fp-hover { min-height: 64px; font-family: monospace; font-size: 11px; line-height: 1.5; }
#fp-hover b { color: var(--text); }
#fp-note { color: var(--dim); font-size: 11px; }
#fp-empty { color: var(--dim); white-space: pre-wrap; font-size: 12px; line-height: 1.5; max-width: 520px; padding: 10px; }
@media (max-width: 760px) { #fp-body { flex-direction: column; } #fp-side { width: auto; } }
`;
document.head.appendChild(css);

const overlay = document.createElement('div');
overlay.id = 'fp-overlay';
overlay.innerHTML = `
  <div id="fp-dialog" role="dialog" aria-label="Chip floorplan">
    <div id="fp-head">
      <b>Chip</b>
      <button class="ghost fp-tab" data-tab="core" title="the processor: step through a program on the chip">Processor</button>
      <button class="ghost fp-tab active" data-tab="floor" title="where nextpnr placed the design on the FPGA">Floorplan</button>
      <span id="fp-title" style="color:var(--dim)"></span><span class="sp"></span>
      <select id="fp-sample" title="floorplans of designs built for the board">
        <option value="">sample floorplan…</option>
        <option value="cmtz-core-step">cmtz-core-step (the processor)</option>
        <option value="uart-adder">uart-adder</option>
      </select>
      <input type="file" id="fp-file" accept="application/json,.json" title="floorplan JSON from scripts/floorplan.py">
      <button class="ghost" id="fp-close" title="Close (Esc)">✕</button>
    </div>
    <div id="fp-tab-core" hidden></div>
    <div id="fp-body">
      <div id="fp-canvaswrap"><canvas id="fp-canvas"></canvas><div id="fp-empty"></div></div>
      <div id="fp-side">
        <div><label><input type="checkbox" id="fp-crit" checked> critical path</label></div>
        <div id="fp-hover"></div>
        <h4>Design</h4><div id="fp-summary"></div>
        <h4>Modules (placed cells)</h4><table id="fp-legend"></table>
        <h4>Utilization</h4><table id="fp-util"></table>
        <div id="fp-note">Placement only: where each cell sits, not how it is routed. Hover a tile for its cells.</div>
      </div>
    </div>
  </div>`;
document.body.appendChild(overlay);

const $ = id => document.getElementById(id);
const canvas = $('fp-canvas'), ctx = canvas.getContext('2d');
let fp = null, hover = null;

function showTab(tab) {
  $('fp-tab-core').hidden = tab !== 'core';
  $('fp-body').hidden = tab !== 'floor';
  $('fp-file').hidden = tab !== 'floor';
  $('fp-sample').hidden = tab !== 'floor';
  document.querySelectorAll('.fp-tab').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  if (tab === 'floor' && fp) draw();
}
document.querySelectorAll('.fp-tab').forEach(b => b.addEventListener('click', () => showTab(b.dataset.tab)));
window.chipShowTab = showTab;

function open() { overlay.classList.add('open'); if (fp) draw(); }
function close() { overlay.classList.remove('open'); }

function setEmpty(text) {
  $('fp-empty').textContent = text; $('fp-empty').style.display = text ? '' : 'none';
  canvas.style.display = text ? 'none' : 'block';
}

function load(obj) {
  fp = parseFloorplan(obj);
  const { w, h } = canvasSize(fp);
  const dpr = window.devicePixelRatio || 1;
  canvas.width = w * dpr; canvas.height = h * dpr;
  canvas.style.width = w + 'px'; canvas.style.height = h + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  setEmpty('');
  fill();
  draw();
}

function fill() {
  const fm = Object.values(fp.fmax ?? {})[0];
  $('fp-title').textContent = `${fp.project ?? ''} · ${fp.device ?? ''}`;
  $('fp-summary').textContent = `${fp.cells_placed} cells on ${fp.usedMap.size} tiles` +
    (fm ? `, timing ${fm.achieved_mhz} MHz achieved` : '') +
    (fp.critical ? `, critical path ${fp.critical.delay_ns} ns` : '');
  $('fp-legend').innerHTML = legendRows(fp).map(r =>
    `<tr><td><span class="fp-sw" style="background:hsl(${r.hue} 70% 55%)"></span>${r.name}</td><td>${r.cells}</td></tr>`).join('');
  $('fp-util').innerHTML = utilRows(fp).map(r =>
    `<tr><td>${r.name}</td><td>${r.used} / ${r.available} (${r.pct < 0.1 ? '<0.1' : r.pct.toFixed(1)}%)</td></tr>`).join('');
  showHover(null);
}

function showHover(t) {
  const el = $('fp-hover');
  if (!fp || !t) { el.innerHTML = fp ? '<span style="color:var(--dim)">hover a tile</span>' : ''; return; }
  const d = describeTile(fp, t.x, t.y);
  el.innerHTML = `<b>${d.title}</b><br>` + d.lines.join('<br>');
}

function draw() {
  if (!fp) return;
  const { w, h } = canvasSize(fp);
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#0f1117'; ctx.fillRect(0, 0, w, h);
  for (let y = 0; y < fp.rows; y++) for (let x = 0; x < fp.cols; x++) {
    const c = BASE[fp.tiles[y][x]];
    if (!c) continue;
    ctx.fillStyle = c;
    ctx.fillRect(MARGIN + x * CELL, MARGIN + y * CELL, CELL - 1, CELL - 1);
  }
  for (const u of fp.usedMap.values()) {
    const n = (u.lut ?? 0) + (u.mux ?? 0) + (u.dff ?? 0) + (u.alu ?? 0) + (u.io ?? 0) + (u.buf ?? 0) + (u.other ?? 0);
    const a = 0.4 + 0.6 * Math.min(1, n / 12);
    ctx.fillStyle = `hsl(${fp.hueOf.get(u.group) ?? 0} 70% 55% / ${a})`;
    ctx.fillRect(MARGIN + u.x * CELL, MARGIN + u.y * CELL, CELL - 1, CELL - 1);
  }
  ctx.strokeStyle = '#4ade80'; ctx.lineWidth = 1.5;
  for (const k of fp.ioAt.keys()) {
    const [x, y] = k.split(',').map(Number);
    ctx.strokeRect(MARGIN + x * CELL - 0.5, MARGIN + y * CELL - 0.5, CELL, CELL);
  }
  ctx.fillStyle = '#9aa2c4'; ctx.font = '9px monospace'; ctx.textBaseline = 'middle';
  for (const p of pinLabels(fp)) {
    const { px, py } = tileCenter(p.x, p.y);
    if (p.side === 'left') { ctx.textAlign = 'right'; ctx.fillText(p.text, MARGIN - 4, py); }
    else if (p.side === 'right') { ctx.textAlign = 'left'; ctx.fillText(p.text, w - MARGIN + 4, py); }
    else { ctx.textAlign = 'center'; ctx.fillText(p.text, px, p.side === 'top' ? MARGIN - 8 : h - MARGIN + 8); }
  }
  if ($('fp-crit').checked && fp.critical?.points?.length > 1) {
    ctx.strokeStyle = '#f87171'; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.beginPath();
    fp.critical.points.forEach(([x, y], i) => {
      const { px, py } = tileCenter(x, y);
      i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    });
    ctx.stroke();
  }
  if (hover) {
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5;
    ctx.strokeRect(MARGIN + hover.x * CELL - 0.5, MARGIN + hover.y * CELL - 0.5, CELL, CELL);
  }
}

canvas.addEventListener('mousemove', e => {
  if (!fp) return;
  const r = canvas.getBoundingClientRect();
  const t = tileFromPoint(fp, (e.clientX - r.left) * canvas.clientWidth / r.width,
                              (e.clientY - r.top) * canvas.clientHeight / r.height);
  if (t?.x === hover?.x && t?.y === hover?.y) return;
  hover = t; showHover(t); draw();
});
canvas.addEventListener('mouseleave', () => { hover = null; showHover(null); draw(); });
$('fp-crit').addEventListener('change', draw);
$('fp-close').addEventListener('click', close);
overlay.addEventListener('click', e => { if (e.target === overlay) close(); });
document.addEventListener('keydown', e => { if (e.key === 'Escape') close(); });
$('fp-file').addEventListener('change', async e => {
  const f = e.target.files[0];
  if (!f) return;
  try { load(JSON.parse(await f.text())); }
  catch (err) { setEmpty(`could not load ${f.name}: ${err.message}\n\n${HINT}`); fp = null; }
});
$('fp-sample').addEventListener('change', async e => {
  const name = e.target.value;
  if (!name) return;
  try {
    const r = await fetch(`/testdata/${name}-floorplan.json`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    load(await r.json());
  } catch (err) { setEmpty(`could not load the ${name} floorplan: ${err.message}\n\n${HINT}`); fp = null; }
});
$('fp-toggle').addEventListener('click', open);

window.loadFloorplan = obj => { load(obj); open(); };
setEmpty(HINT);
