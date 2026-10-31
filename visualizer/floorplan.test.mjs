// Run: node --test visualizer/floorplan.test.mjs
// testdata/uart-adder-floorplan.json comes from scripts/floorplan.py in the fpga repo
// (tabbypy3 scripts/floorplan.py projects/uart-adder -o ...).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  parseFloorplan, tileFromPoint, tileCenter, describeTile, pinLabels, canvasSize,
  legendRows, utilRows, groupHue, CELL, MARGIN,
} from './floorplan.js';

const raw = JSON.parse(readFileSync(new URL('./testdata/uart-adder-floorplan.json', import.meta.url)));
const fp = parseFloorplan(raw);

test('the tile map has the GW2A-18C size', () => {
  assert.equal(fp.cols, 56);
  assert.equal(fp.rows, 55);
  assert.equal(fp.tiles.length, 55);
  assert.ok(fp.tiles.every(r => r.length === 56));
  assert.equal(fp.tiles[0][1], 'I');       // top edge is I/O
  assert.equal(fp.tiles[9][10], 'B');      // block ram row
  assert.equal(fp.tiles[18][10], 'D');     // dsp row
  assert.equal(fp.tiles[5][5], 'L');
});

test('placement facts match the nextpnr run', () => {
  assert.equal(fp.cells_placed, 471);                       // 474 cells minus GND, VCC, GSR
  assert.equal(fp.utilization.LUT4.used, 228);
  assert.equal(fp.usedMap.size, 61);
  const sum = [...fp.usedMap.values()].reduce((a, u) => a + (u.lut ?? 0), 0);
  assert.equal(sum, 228);
  assert.deepEqual(fp.groups.map(g => g.name).sort(), ['add', 'top', 'u_rx', 'u_tx']);
});

test('pins are attached to the right I/O tiles', () => {
  const at = (name) => fp.io.find(e => e.name === name);
  assert.deepEqual([at('clk').x, at('clk').y, at('clk').pin], [0, 6, 4]);
  for (let i = 0; i < 6; i++) {
    const e = at(`leds[${i}]`);
    assert.equal(e.pin, 15 + i);
    assert.equal(e.x, 0);
    assert.equal(e.y, 46 + 2 * Math.floor(i / 2));          // two LEDs per tile: A and B
  }
  assert.equal(at('tx').pin, 69);
  assert.equal(at('rx').pin, 70);
});

test('canvas pixels map to tiles with y = 0 at the top', () => {
  assert.deepEqual(tileFromPoint(fp, MARGIN + 1, MARGIN + 1), { x: 0, y: 0 });
  assert.deepEqual(tileFromPoint(fp, MARGIN + 4.5 * CELL, MARGIN + 28.5 * CELL), { x: 4, y: 28 });
  assert.equal(tileFromPoint(fp, MARGIN - 1, MARGIN + 10), null);
  const { w, h } = canvasSize(fp);
  assert.equal(tileFromPoint(fp, w - MARGIN, 40), null);
  assert.equal(tileFromPoint(fp, 40, h - MARGIN), null);
  const c = tileCenter(4, 28);
  assert.deepEqual(tileFromPoint(fp, c.px, c.py), { x: 4, y: 28 });
});

test('the critical path starts on the tile nextpnr placed the register', () => {
  assert.deepEqual(fp.critical.points[0], [4, 28]);
  assert.ok(fp.critical.delay_ns > 0);
});

test('hover text names the cells and pins of a tile', () => {
  const t = describeTile(fp, 0, 46);
  assert.match(t.title, /X0 Y46: io/);
  assert.ok(t.lines.some(l => l.startsWith('leds[0]: pin 15')));
  assert.ok(t.lines.some(l => l.startsWith('leds[1]: pin 16')));
  const logic = describeTile(fp, 4, 28);
  assert.match(logic.title, /logic/);
  assert.ok(logic.lines[0].includes('dff'));
  assert.ok(logic.lines.some(l => l.startsWith('u_rx:')));
  assert.deepEqual(describeTile(fp, 30, 3).lines, ['unused']);
});

test('pin labels sit on the side of the chip the pad is on', () => {
  const labels = pinLabels(fp);
  const l = labels.find(p => p.x === 0 && p.y === 46);
  assert.deepEqual([l.side, l.text], ['left', '15,16']);
  assert.equal(labels.find(p => p.x === 49 && p.y === 0).side, 'top');
});

test('groups get distinct hues and tables are ready for the panel', () => {
  const hues = legendRows(fp).map(r => r.hue);
  assert.equal(new Set(hues).size, hues.length);
  assert.equal(groupHue(0), 200);
  const lut = utilRows(fp).find(r => r.name === 'LUT4');
  assert.equal(lut.used, 228);
  assert.ok(lut.pct > 1 && lut.pct < 1.2);
  assert.ok(!utilRows(fp).some(r => ['GND', 'VCC', 'GSR'].includes(r.name)));
});

test('a malformed file is rejected with a reason', () => {
  assert.throws(() => parseFloorplan({}), /no tile map/);
  assert.throws(() => parseFloorplan({ tiles: ['LL', 'L'] }), /different lengths/);
  assert.throws(() => parseFloorplan({ tiles: ['LL'], rows: 2, cols: 2 }), /1 x|2 x 1|file says/);
});
