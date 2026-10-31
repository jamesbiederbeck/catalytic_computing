// Floorplan data for the chip view: parse the JSON that scripts/floorplan.py (fpga repo) writes
// and answer geometry questions about it. No DOM here, so Node can test it (floorplan.test.mjs).
//
// The JSON is the GW2A-18C tile map (one letter per tile) plus where nextpnr placed each of the
// design's cells. It is placement only, not routing. Coordinates are nextpnr's: x is the column
// and y the row, with y = 0 at the top edge of the chip.

export const CELL = 12;          // pixels per tile
export const MARGIN = 40;        // room around the chip for pin labels

export const CLASS_NAMES = {
  L: 'logic', I: 'io', B: 'block ram', D: 'dsp', P: 'pll / clocking', o: 'other', '.': 'empty',
};

// Golden-angle steps keep neighbouring groups far apart in hue however many there are.
export const groupHue = i => Math.round((200 + i * 137.508) % 360);

export function parseFloorplan(d) {
  if (!d || !Array.isArray(d.tiles) || d.tiles.length === 0)
    throw new Error('not a floorplan file: no tile map');
  const rows = d.tiles.length, cols = d.tiles[0].length;
  if (d.tiles.some(r => r.length !== cols))
    throw new Error('tile map rows have different lengths');
  if (d.rows !== undefined && (d.rows !== rows || d.cols !== cols))
    throw new Error(`tile map is ${cols} x ${rows}, file says ${d.cols} x ${d.rows}`);

  const usedMap = new Map();
  for (const u of d.used ?? []) usedMap.set(`${u.x},${u.y}`, u);
  const ioAt = new Map();
  for (const e of d.io ?? []) {
    const k = `${e.x},${e.y}`;
    if (!ioAt.has(k)) ioAt.set(k, []);
    ioAt.get(k).push(e);
  }
  const groups = (d.groups ?? []).map((g, i) => ({ ...g, hue: groupHue(i) }));
  const hueOf = new Map(groups.map(g => [g.name, g.hue]));
  return { ...d, rows, cols, usedMap, ioAt, groups, hueOf };
}

export const canvasSize = fp => ({
  w: fp.cols * CELL + 2 * MARGIN, h: fp.rows * CELL + 2 * MARGIN,
});

// canvas pixel -> tile, or null outside the chip
export function tileFromPoint(fp, px, py) {
  const x = Math.floor((px - MARGIN) / CELL), y = Math.floor((py - MARGIN) / CELL);
  return x >= 0 && y >= 0 && x < fp.cols && y < fp.rows ? { x, y } : null;
}

export const tileCenter = (x, y) => ({ px: MARGIN + (x + 0.5) * CELL, py: MARGIN + (y + 0.5) * CELL });

export const tileClass = (fp, x, y) => fp.tiles[y][x];

// Text for the hover box: a title and one line per fact.
export function describeTile(fp, x, y) {
  const cls = tileClass(fp, x, y);
  const out = { title: `X${x} Y${y}: ${CLASS_NAMES[cls] ?? cls}`, lines: [] };
  const u = fp.usedMap.get(`${x},${y}`);
  if (u) {
    const counts = ['lut', 'mux', 'dff', 'alu', 'io', 'buf', 'other']
      .filter(k => u[k]).map(k => `${u[k]} ${k}`).join(', ');
    out.lines.push(counts);
    for (const [g, n] of Object.entries(u.groups ?? {}).sort((a, b) => b[1] - a[1]))
      out.lines.push(`${g}: ${n} cell${n === 1 ? '' : 's'}`);
  } else {
    out.lines.push('unused');
  }
  for (const e of fp.ioAt.get(`${x},${y}`) ?? [])
    out.lines.push(`${e.name}: pin ${e.pin ?? '?'}, ${e.dir}, ${e.bel}`);
  return out;
}

// Pin numbers to write next to a used I/O tile, and which side of the chip to put them on.
export function pinLabels(fp) {
  const out = [];
  for (const [k, list] of fp.ioAt) {
    const [x, y] = k.split(',').map(Number);
    const side = x === 0 ? 'left' : x === fp.cols - 1 ? 'right' : y === 0 ? 'top' : 'bottom';
    out.push({ x, y, side, text: list.map(e => e.pin ?? '?').join(',') });
  }
  return out;
}

// Rows for the legend and utilization tables.
export const legendRows = fp => fp.groups.map(g => ({ name: g.name, cells: g.cells, hue: g.hue }));
const CONSTANT_CELLS = new Set(['GND', 'VCC', 'GSR']);       // always "100%", says nothing about the design
export const utilRows = fp => Object.entries(fp.utilization ?? {})
  .filter(([name]) => !CONSTANT_CELLS.has(name))
  .map(([name, v]) => ({ name, used: v.used, available: v.available,
                         pct: v.available ? (100 * v.used / v.available) : 0 }));
