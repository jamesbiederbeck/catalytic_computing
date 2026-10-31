// Processor view of the Chip dialog: a cmtz-core (real board over Web Serial, or the server's
// simulated core) shown as a block diagram, the program with its pc, and the register files, with
// pause / step / run controls. A step is one clock of the debugger: the next instruction runs on
// the chip and the registers are read back, so what is on screen is what the FPGA holds.
//
// Loaded as a module after floorplan-ui.js (which owns the dialog and its tabs). The transport comes
// from the Board panel (protocol "cmtz-core"), through the 'cmtz-core-attach' event; the program from
// the page's 'cmtz-compiled' event, turned into an image by POST /api/core/image.
import { CoreClient, STATUS, statusName, ERROR_NAMES } from './core.js';
import { activity, changed, controlsFor, defaultInputs, defaultMatrix } from './core-view.js';

const css = document.createElement('style');
css.textContent = `
#cv { display: flex; flex-direction: column; gap: 10px; padding: 12px 14px; overflow: auto; min-height: 0; }
#cv .row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
#cv button { font-size: 12px; }
#cv button:disabled { opacity: .4; cursor: default; }
#cv .pill { padding: 2px 9px; border-radius: 10px; font-size: 11px; background: #2e3348; color: var(--text); }
#cv .pill.running { background: #1e5a3c; } #cv .pill.paused { background: #6b5a1e; }
#cv .pill.halted { background: #1e3f6b; } #cv .pill.error { background: #6b1e1e; }
#cv-counts, #cv-mode { font-family: monospace; font-size: 11px; color: var(--dim); }
#cv-msg { font-size: 12px; color: var(--dim); min-height: 16px; } #cv-msg.fail { color: #f87171; }
#cv-diagram { width: 100%; max-height: 250px; background: var(--bg); border: 1px solid var(--border); border-radius: 6px; }
#cv-diagram .blk { fill: #1c2030; stroke: #3a4060; stroke-width: 1; }
#cv-diagram .blk.on { stroke: #7c6af5; stroke-width: 2; fill: #232845; }
#cv-diagram .blk.read { stroke: #60a5fa; stroke-width: 2; } #cv-diagram .blk.write { stroke: #fb923c; stroke-width: 2; }
#cv-diagram text { fill: #aab0d0; font: 10px monospace; } #cv-diagram .t { fill: #e2e4f0; font-size: 11px; font-weight: 600; }
#cv-diagram .arr { stroke: #3a4060; stroke-width: 1.5; fill: none; } #cv-diagram .arr.on { stroke: #7c6af5; stroke-width: 2.5; }
#cv-cols { display: flex; gap: 14px; align-items: flex-start; flex-wrap: wrap; }
#cv-listing { flex: 1 1 340px; min-width: 300px; max-height: 340px; overflow: auto; border: 1px solid var(--border);
  border-radius: 6px; font-family: monospace; font-size: 11px; background: var(--bg); }
#cv-listing div { display: flex; gap: 8px; padding: 1px 8px; white-space: nowrap; }
#cv-listing .pc { color: var(--dim); width: 28px; text-align: right; } #cv-listing .txt { flex: 1; }
#cv-listing .cur { background: #3a2f6b; } #cv-listing .nxt { outline: 1px dashed #7c6af5; outline-offset: -1px; }
#cv-listing .mark { width: 10px; color: #facc15; }
#cv-state { flex: 0 0 auto; display: flex; flex-direction: column; gap: 8px; }
.cv-grid { display: grid; gap: 3px; font-family: monospace; font-size: 10px; }
.cv-grid.r { grid-template-columns: repeat(8, 44px); } .cv-grid.x { grid-template-columns: repeat(8, 44px); }
.cv-grid.m { grid-template-columns: repeat(8, 30px); }
.cv-cell { border: 1px solid #2e3348; border-radius: 3px; padding: 1px 3px; background: #1c2030; text-align: right; line-height: 1.25; }
.cv-cell b { display: block; color: var(--dim); font-weight: 400; text-align: left; font-size: 9px; }
.cv-cell.read { border-color: #60a5fa; box-shadow: inset 0 0 0 1px #60a5fa; }
.cv-cell.write { border-color: #fb923c; box-shadow: inset 0 0 0 1px #fb923c; }
.cv-cell.chg { background: #4a4a1c; } .cv-cell.zero { color: #5a6080; }
#cv h5 { margin: 0 0 3px; font-size: 10px; letter-spacing: .1em; text-transform: uppercase; color: var(--dim); font-weight: 600; }
#cv-inputs label { font-size: 11px; color: var(--dim); margin-right: 8px; }
#cv-inputs input { width: 46px; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 3px; }
`;
document.head.appendChild(css);

const $ = id => document.getElementById(id);
const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };

// ── state ────────────────────────────────────────────────────────────────────

let client = null, kind = null;
let compiled = null;               // last compile result (graph)
let prog = null;                   // { core, image, disasm } from /api/core/image, or { error }
let inputs = {};                   // lane name -> value written on Load
let snap = null, prev = null;      // board snapshots ({status, R, X}), the one before
let slotValues = {};               // matrix name -> flat values read back
let loaded = false, busy = false, autoTimer = null, pollTimer = null;
let mounted = false;

// ── mounting ─────────────────────────────────────────────────────────────────

function mount() {
  const host = $('fp-tab-core');
  if (!host || mounted) return !!host;
  mounted = true;
  host.innerHTML = `
  <div id="cv">
    <div class="row">
      <span id="cv-mode"></span>
      <button id="cv-load" title="Load the compiled program, write the inputs, and stop at the entry">Load</button>
      <button id="cv-pause" title="H: stop at the next instruction (a finished core is armed paused at its entry)">⏸ Pause</button>
      <button id="cv-step" class="primary" title="N: run one instruction on the chip, then read it back (key: n or space)">⏭ Step</button>
      <label class="bp-chk" title="Step by itself, four clocks a second"><input type="checkbox" id="cv-auto"> auto clock</label>
      <button id="cv-run" title="G: run on from here (from the entry when finished)">▶ Run</button>
      <button id="cv-irq" title="T: raise the interrupt">⚡ Interrupt</button>
      <button id="cv-abort" title="X: abort the run (error 7)">■ Abort</button>
      <span id="cv-status" class="pill">no core</span>
      <span id="cv-counts"></span>
    </div>
    <div class="row" id="cv-inputs"></div>
    <div id="cv-msg"></div>
    <svg id="cv-diagram" viewBox="0 0 760 208" preserveAspectRatio="xMidYMid meet"></svg>
    <div id="cv-cols">
      <div id="cv-listing"></div>
      <div id="cv-state">
        <div><h5>Field registers R0 to R31</h5><div class="cv-grid r" id="cv-R"></div></div>
        <div><h5>Index registers X0 to X15</h5><div class="cv-grid x" id="cv-X"></div></div>
        <div id="cv-mem"></div>
      </div>
    </div>
  </div>`;
  $('cv-load').onclick = () => act(doLoad);
  $('cv-pause').onclick = () => act(doPause);
  $('cv-step').onclick = () => act(doStep);
  $('cv-run').onclick = () => act(doRun);
  $('cv-irq').onclick = () => act(() => client.trigger());
  $('cv-abort').onclick = () => act(doAbort);
  $('cv-auto').onchange = e => setAuto(e.target.checked);
  document.addEventListener('keydown', e => {
    const open = $('fp-overlay')?.classList.contains('open') && !$('fp-tab-core').hidden;
    if (!open || !client || /input|textarea/i.test(e.target.tagName) || e.ctrlKey || e.metaKey) return;
    if (e.key === 'n' || e.key === ' ') { e.preventDefault(); if (!$('cv-step').disabled) $('cv-step').click(); }
  });
  buildDiagram();
  render();
  return true;
}

// ── actions ──────────────────────────────────────────────────────────────────

function msg(text, cls = '') { const m = $('cv-msg'); if (m) { m.textContent = text; m.className = cls; } }

async function act(fn) {
  if (busy || !client) return;
  busy = true; renderControls();
  try { await fn(); msg(''); }
  catch (e) { msg(e.message, 'fail'); setAuto(false); }
  finally { busy = false; renderControls(); }
}

async function refresh() {
  prev = snap?.R ? snap : prev;
  snap = await client.snapshot();
  if (snap.status.status !== STATUS.RUNNING) await readSlots();
  loaded = loaded || snap.status.status !== STATUS.IDLE;
  render();
}

async function readSlots() {
  slotValues = {};
  if (!prog?.image) return;
  const slots = { ...prog.image.matrices_in, ...prog.image.matrices_out };
  for (const [name, s] of Object.entries(slots)) {
    try { slotValues[name] = await client.readData(s.addr, s.n * s.n); } catch { /* not readable now */ }
  }
}

async function doLoad() {
  if (!prog?.image) throw new Error(prog?.error ?? 'compile a program first');
  const { image } = prog;
  readInputs();
  await client.load(image);
  for (const [name, r] of Object.entries(image.inputs)) await client.writeReg(r, inputs[name] ?? 0);
  for (const [name, s] of Object.entries(image.matrices_in)) {
    await client.writeData(s.addr, defaultMatrix(s.n, prog.core.p).flat());
  }
  loaded = true; prev = null; snap = null;
  try { await client.pause(); }                    // stop at the entry, so Step is the first thing that runs
  catch (e) { if (client.stepSupport !== false) throw e; msg(e.message, 'fail'); }
  await refresh();
}

async function doPause() { await client.pause(); prev = null; await refresh(); }

async function doStep() {
  await client.step();
  await refresh();
}

async function doRun() {
  setAuto(false);
  await client.go();
  loaded = true;
  clearInterval(pollTimer);
  pollTimer = setInterval(async () => {          // watch it run; stop when it is not running
    if (busy) return;
    try {
      const st = await client.status();
      snap = { status: st, R: null, X: null }; render();
      if (st.status !== STATUS.RUNNING) { clearInterval(pollTimer); await refresh(); }
    } catch (e) { clearInterval(pollTimer); msg(e.message, 'fail'); }
  }, 120);
}

async function doAbort() { clearInterval(pollTimer); await client.abort(); await refresh(); }

function setAuto(on) {
  clearInterval(autoTimer); autoTimer = null;
  const box = $('cv-auto'); if (box) box.checked = on;
  if (!on) return;
  autoTimer = setInterval(() => {
    if (busy) return;
    if (snap?.status.status !== STATUS.PAUSED) { setAuto(false); return; }
    act(doStep);
  }, 250);
}

function readInputs() {
  document.querySelectorAll('#cv-inputs input').forEach(i => {
    const v = parseInt(i.value, 10);
    inputs[i.dataset.name] = Number.isInteger(v) ? Math.max(0, Math.min(v, (prog?.core?.p ?? 17) - 1)) : 0;
  });
}

// ── drawing ──────────────────────────────────────────────────────────────────

const BLOCKS = {                                    // id: [x, y, w, h, title]
  pm: [10, 6, 170, 106, 'Program memory'], dec: [210, 6, 130, 106, 'Decode'],
  falu: [370, 6, 120, 48, 'Field ALU  F_p'], ialu: [370, 64, 120, 48, 'Index ALU  16 bit'],
  rf: [520, 6, 130, 48, 'R0..R31'], xf: [520, 64, 130, 48, 'X0..X15'],
  dm: [680, 6, 74, 106, 'Data mem'],
  ctl: [10, 126, 170, 76, 'Control'], stack: [210, 126, 130, 76, 'Return stack'],
  irq: [370, 126, 190, 76, 'Interrupt unit'],
};
const ARROWS = {                                    // id: [x1, y1, x2, y2]
  pm_dec: [180, 59, 210, 59], dec_falu: [340, 30, 370, 30], dec_ialu: [340, 88, 370, 88],
  falu_rf: [490, 30, 520, 30], ialu_xf: [490, 88, 520, 88], rf_dm: [650, 30, 680, 30],
  xf_dm: [650, 88, 680, 88], dec_stack: [275, 112, 275, 126], dec_irq: [340, 100, 420, 126],
  ctl_pm: [95, 126, 95, 112],
};

function buildDiagram() {
  const svg = $('cv-diagram');
  const ns = 'http://www.w3.org/2000/svg';
  svg.innerHTML = '';
  for (const [id, [x1, y1, x2, y2]] of Object.entries(ARROWS)) {
    const l = document.createElementNS(ns, 'line');
    l.setAttribute('id', 'a-' + id); l.setAttribute('class', 'arr');
    [['x1', x1], ['y1', y1], ['x2', x2], ['y2', y2]].forEach(([k, v]) => l.setAttribute(k, v));
    svg.appendChild(l);
  }
  for (const [id, [x, y, w, h, title]] of Object.entries(BLOCKS)) {
    const g = document.createElementNS(ns, 'g'); g.setAttribute('id', 'b-' + id);
    g.innerHTML = `<rect class="blk" x="${x}" y="${y}" width="${w}" height="${h}" rx="5"/>` +
      `<text class="t" x="${x + 8}" y="${y + 14}">${title}</text>` +
      `<text id="bt-${id}" x="${x + 8}" y="${y + 28}"></text><text id="bu-${id}" x="${x + 8}" y="${y + 41}"></text>` +
      `<text id="bv-${id}" x="${x + 8}" y="${y + 54}"></text>`;
    svg.appendChild(g);
  }
}

const setText = (id, t) => { const e = $(id); if (e) e.textContent = t ?? ''; };

function render() {
  if (!mounted) return;
  const st = snap?.status;
  $('cv-mode').textContent = client ? (kind === 'sim' ? 'simulated core (server)' : 'real board (Web Serial)') : 'not connected';
  const pill = $('cv-status');
  pill.textContent = st ? statusName(st.status) + (st.status === STATUS.ERROR ? `: ${ERROR_NAMES[st.error] ?? st.error}` : '') : (client ? 'unknown' : 'no core');
  pill.className = 'pill ' + (st ? statusName(st.status).split(' ')[0] : '');
  $('cv-counts').textContent = st ? `retired ${st.retired} · pc ${st.pc} · interrupts ${st.interrupts}` : '';
  renderInputs(); renderListing(); renderRegs(); renderDiagram(); renderControls();
}

function renderControls() {
  const c = controlsFor(snap?.status.status ?? 0, loaded, client?.stepSupport);
  const off = !client || busy;
  $('cv-load').disabled = off || !c.load || !prog?.image;
  $('cv-pause').disabled = off || !c.pause;
  $('cv-step').disabled = off || !c.step;
  $('cv-run').disabled = off || !c.run;
  $('cv-irq').disabled = off || !c.interrupt;
  $('cv-abort').disabled = off || !c.abort;
}

function renderInputs() {
  const box = $('cv-inputs');
  const names = prog?.image ? Object.keys(prog.image.inputs) : [];
  const key = names.join(',') + (prog?.image?.crc ?? '');
  if (box.dataset.key === key) return;
  box.dataset.key = key;
  box.innerHTML = names.length ? '<span style="font-size:11px;color:var(--dim)">inputs:</span> ' : '';
  for (const n of names) {
    const lab = el('label', '', `${n} `);
    const inp = el('input'); inp.type = 'number'; inp.min = 0; inp.dataset.name = n;
    inp.value = inputs[n] ?? 0; lab.appendChild(inp); box.appendChild(lab);
  }
  const mats = Object.keys(prog?.image?.matrices_in ?? {});
  if (mats.length) box.appendChild(el('span', '', `<span style="font-size:11px;color:var(--dim)">matrices ${mats.join(', ')}: filled 1, 2, 3, …</span>`));
}

function curRow() {
  const pc = snap?.status.pc;
  return prog?.disasm && pc != null ? prog.disasm[pc] : null;
}

function renderListing() {
  const box = $('cv-listing');
  if (!prog?.disasm) { box.textContent = prog?.error ? '' : 'compile a program'; return; }
  const st = snap?.status, pc = st?.pc, row = curRow();
  const a = row && snap?.R ? activity(row, pc, snap) : null;
  if (box.dataset.crc !== String(prog.image.crc)) {
    box.dataset.crc = String(prog.image.crc);
    box.innerHTML = '';
    for (const d of prog.disasm) {
      const r = el('div', '', `<span class="mark"></span><span class="pc">${d.pc}</span><span class="txt">${d.text}</span>`);
      r.id = 'l-' + d.pc; box.appendChild(r);
      if (d.pc === prog.image.entry) r.title = 'entry';
      if (prog.image.handler === d.pc) r.title = 'interrupt handler';
    }
  }
  box.querySelectorAll('.cur,.nxt').forEach(e => e.classList.remove('cur', 'nxt'));
  box.querySelectorAll('.mark').forEach(e => { e.textContent = ''; });
  if (prog.image.handler != null) $('l-' + prog.image.handler)?.querySelector('.mark')?.append('⚡');
  if (st && st.status !== STATUS.RUNNING && row) {
    const r = $('l-' + pc);
    r?.classList.add('cur');
    r?.scrollIntoView({ block: 'nearest' });
    if (a?.flow.next != null && a.flow.next !== pc) $('l-' + a.flow.next)?.classList.add('nxt');
  }
}

function cell(label, value, cls) {
  const c = el('div', 'cv-cell ' + cls, `<b>${label}</b>${value ?? '—'}`);
  if (value === 0) c.classList.add('zero');
  return c;
}

function renderRegs() {
  const R = snap?.R, X = snap?.X;
  const row = curRow(), pc = snap?.status.pc;
  const a = row && R ? activity(row, pc, snap) : null;
  const ch = changed(prev, snap);
  const mark = (file, i) => [
    a?.reads[file].includes(i) ? 'read' : '', a?.writes[file].includes(i) ? 'write' : '',
    (file === 'R' ? ch.R : ch.X).has(i) ? 'chg' : '',
  ].join(' ');
  $('cv-R').replaceChildren(...Array.from({ length: 32 }, (_, i) => cell('R' + i, R?.[i], mark('R', i))));
  $('cv-X').replaceChildren(...Array.from({ length: 16 }, (_, i) => cell('X' + i, X?.[i], mark('X', i))));
  const mem = $('cv-mem');
  mem.replaceChildren();
  for (const [name, s] of Object.entries({ ...prog?.image?.matrices_in, ...prog?.image?.matrices_out })) {
    const vals = slotValues[name];
    const g = el('div', 'cv-grid m');
    g.style.gridTemplateColumns = `repeat(${s.n}, 30px)`;
    for (let i = 0; i < s.n * s.n; i++) g.appendChild(cell('', vals?.[i], ''));
    const inOut = prog.image.matrices_out[name] ? 'out' : 'in';
    mem.appendChild(el('h5', '', `Data memory: ${name} (${inOut}, ${s.n}×${s.n} at ${s.addr})`));
    mem.appendChild(g);
  }
}

function renderDiagram() {
  const st = snap?.status, row = curRow();
  const live = st && st.status !== STATUS.RUNNING && row;
  const a = live && snap.R ? activity(row, st.pc, snap) : null;
  const on = (id, cls = 'on') => document.querySelector(`#b-${id} .blk`)?.setAttribute('class', 'blk ' + cls);
  for (const id of Object.keys(BLOCKS)) on(id, '');
  for (const id of Object.keys(ARROWS)) $('a-' + id)?.setAttribute('class', 'arr');
  const arrow = id => $('a-' + id)?.setAttribute('class', 'arr on');
  setText('bt-pm', st ? `pc ${st.pc}${row ? '  ' + row.text : ''}` : '');
  setText('bu-pm', prog?.image ? `${prog.image.words.length} words, entry ${prog.image.entry}` : '');
  setText('bt-dec', row?.op ?? ''); setText('bu-dec', row ? `a${row.a} b${row.b} c${row.c} imm ${row.imm}` : '');
  setText('bt-ctl', st ? `${statusName(st.status)}${st.status === STATUS.ERROR ? ' e' + st.error : ''}` : '');
  setText('bu-ctl', st ? `retired ${st.retired}` : ''); setText('bv-ctl', st ? `pc ${st.pc}` : '');
  setText('bt-irq', st ? `taken ${st.interrupts}` : '');
  setText('bu-irq', st && st.interrupts ? `last at retired ${st.dispRetired}, pc ${st.dispPc}` : '');
  setText('bv-irq', prog?.image?.handler != null ? `handler at ${prog.image.handler}` : 'no handler');
  setText('bt-stack', 'depth 8'); setText('bu-stack', 'not readable');
  setText('bt-rf', a ? `reads ${a.reads.R.map(i => 'R' + i).join(' ') || '–'}` : '');
  setText('bu-rf', a ? `writes ${a.writes.R.map(i => 'R' + i).join(' ') || '–'}` : '');
  setText('bt-xf', a ? `reads ${a.reads.X.map(i => 'X' + i).join(' ') || '–'}` : '');
  setText('bu-xf', a ? `writes ${a.writes.X.map(i => 'X' + i).join(' ') || '–'}` : '');
  setText('bt-dm', a?.dmem ? `${a.dmem} D[${a.memAddr}]` : '');
  setText('bt-falu', a?.alu === 'field' ? row.op : ''); setText('bt-ialu', a?.alu === 'index' ? row.op : '');
  if (!live) return;
  on('pm'); on('dec'); arrow('pm_dec'); on('ctl');
  if (a?.alu === 'field') { on('falu'); arrow('dec_falu'); }
  if (a?.alu === 'index') { on('ialu'); arrow('dec_ialu'); }
  if (a) {
    if (a.reads.R.length) on('rf', 'read'); if (a.writes.R.length) on('rf', 'write');
    if (a.reads.X.length) on('xf', 'read'); if (a.writes.X.length) on('xf', 'write');
    if (a.reads.R.length || a.writes.R.length) arrow('falu_rf');
    if (a.reads.X.length || a.writes.X.length) arrow('ialu_xf');
    if (a.dmem) { on('dm', a.dmem === 'read' ? 'read' : 'write'); arrow('rf_dm'); arrow('xf_dm'); }
    if (a.stack) { on('stack', a.stack === 'push' ? 'write' : 'read'); arrow('dec_stack'); }
    if (a.interrupt) { on('irq'); arrow('dec_irq'); }
  }
}

// ── connection and program events ────────────────────────────────────────────

async function attach(transport, k) {
  await detach();
  kind = k;
  client = new CoreClient(transport, {
    onTraffic: (dir, bytes) => window.dispatchEvent(new CustomEvent('cmtz-core-traffic', { detail: { dir, bytes } })),
  });
  loaded = false; snap = prev = null; slotValues = {};
  mount();
  window.chipShowTab?.('core');
  document.getElementById('fp-toggle')?.click();       // open the dialog
  await act(async () => {
    const info = await client.info();
    loaded = info.programLen > 0;
    msg(`found a cmtz-core: F_${info.p}, ${info.programLen ? info.programLen + ' words loaded' : 'no program loaded'}`);
    await refresh();
    if (!prog?.image) msg('compile a program to load');
  });
}

async function detach() {
  clearInterval(pollTimer); setAuto(false);
  client = null; snap = prev = null; slotValues = {}; loaded = false;
  if (mounted) render();
}

async function onCompiled(graph) {
  compiled = graph;
  prog = null;
  const source = graph?._source;
  if (!source) return;
  try {
    const r = await fetch('/api/core/image', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ source }),
    });
    const d = await r.json();
    prog = d.ok ? { core: d.core, image: d.image, disasm: d.disasm } : { error: d.error };
    if (d.ok) inputs = defaultInputs(d.image, graph, d.core.p);
  } catch (e) { prog = { error: e.message }; }
  if (mounted) { $('cv-inputs').dataset.key = ''; if (prog.error) msg(prog.error, 'fail'); else if (!client) msg(''); render(); }
}

window.addEventListener('cmtz-core-attach', e => attach(e.detail.transport, e.detail.kind));
window.addEventListener('cmtz-core-detach', () => detach());
window.addEventListener('cmtz-compiled', e => onCompiled(e.detail));
// the first compile may have finished before this module loaded
if (typeof graph !== 'undefined' && graph?._source) onCompiled(graph);
